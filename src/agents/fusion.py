"""多模型统一融合决策 Agent（LightGBM + Feature Group Dropout + Platt/Conformal 校准）。

消费 TimesFM 分布、Kronos 路径、因果 HMM 体制与跨市场/微结构特征：
- 训练期支持对底座因子组随机整组置空（Feature Group Dropout），利用 LightGBM 原生 NaN 分裂实现单底座故障天然降级；
- 产物包含 manifest.json 与 export_checksum.json，加载时强制校验 SHA256 与底座血缘 parent_model_ids。
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit

from src.commons.logging import LogManager
from src.contracts.domains.feature import FactorSnapshot, FeatureSet, ModelPrediction
from src.contracts.domains.model_registry import FusionBarFeatureSource
from src.contracts.enums.trading import HoldingPeriod

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class FusionModelAgent:
    """加载多模型融合 LightGBM 校准产物并执行原生 NaN 降级推理的 Agent。"""

    _VERSION: ClassVar[str] = "fusion_lgb_v1"
    _HIDDEN_KEYS: ClassVar[frozenset[str]] = frozenset({"regressor", "classifier"})
    MANIFEST_NAME: ClassVar[str] = "manifest.json"
    CHECKSUM_NAME: ClassVar[str] = "export_checksum.json"
    TIMESFM_GROUP_PREFIX: ClassVar[str] = "timesfm_"
    KRONOS_GROUP_PREFIX: ClassVar[str] = "kronos_"
    HMM_GROUP_PREFIX: ClassVar[str] = "hmm_"

    def __init__(self, model_dir: str | Path, *, verify_checksum: bool = True) -> None:
        directory = Path(model_dir)
        manifest_path = directory / self.MANIFEST_NAME
        if not manifest_path.is_file():
            raise ValueError(f"未找到融合模型清单文件：{manifest_path}")
        if verify_checksum:
            self._verify_checksums(directory)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("version") != self._VERSION:
            raise ValueError(f"融合模型版本不匹配：{manifest.get('version')}")
        if not bool(manifest.get("serving_compatible", False)):
            raise ValueError("该融合模型产物未标记 serving_compatible=true，禁止上线加载")
        features = manifest.get("features")
        if not isinstance(features, list) or not features or len(set(features)) != len(features):
            raise ValueError("融合模型特征列表无效")
        horizons = manifest.get("horizons")
        if not isinstance(horizons, dict) or not horizons:
            raise ValueError("融合模型缺少可用持有期")

        self._model_dir = directory
        self._manifest: dict[str, Any] = manifest
        source = manifest.get("bar_feature_source")
        self._bar_feature_source = None if source is None else FusionBarFeatureSource.model_validate(source)
        if self._bar_feature_source is not None and (
            self._bar_feature_source.hmm_model_id is not None
            and self._bar_feature_source.hmm_model_id not in self.parent_model_ids
        ):
            raise ValueError("融合模型行情因子绑定的 HMM 必须属于产物底座血缘")
        if (
            self._bar_feature_source is not None
            and (base_spec := self._bar_feature_source.base_factors) is not None
            and not {base_spec.timesfm_model_id, base_spec.kronos_model_id}.issubset(self.parent_model_ids)
        ):
            raise ValueError("融合模型行情因子绑定的 TimesFM / Kronos 底座必须属于产物底座血缘")
        self._features: list[str] = [str(name) for name in features]
        self._models: dict[HoldingPeriod, tuple[lgb.Booster, lgb.Booster, dict[str, Any]]] = {}
        for h_key, entry in horizons.items():
            horizon = HoldingPeriod(h_key)
            reg_file = directory / str(entry["regressor_file"])
            clf_file = directory / str(entry["classifier_file"])
            if not reg_file.is_file() or not clf_file.is_file():
                raise ValueError(f"融合模型缺少 {h_key} 权重文件")
            reg = lgb.Booster(model_file=str(reg_file))
            clf = lgb.Booster(model_file=str(clf_file))
            self._models[horizon] = (reg, clf, dict(entry))

    @staticmethod
    def _sha256_file(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def _verify_checksums(cls, directory: Path) -> None:
        checksum_path = directory / cls.CHECKSUM_NAME
        if not checksum_path.is_file():
            raise ValueError(f"融合模型缺少校验和文件：{checksum_path}")
        checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
        if not isinstance(checksums, dict) or cls.MANIFEST_NAME not in checksums:
            raise ValueError("融合模型校验和清单格式无效")
        for filename, expected in checksums.items():
            target = directory / str(filename)
            if not target.is_file() or cls._sha256_file(target) != str(expected):
                raise ValueError(f"融合模型产物完整性校验失败：{filename}")

    @staticmethod
    def _fit_platt(raw_logits: NDArray[np.float64], labels: NDArray[np.float64]) -> tuple[float, float]:
        if len(raw_logits) < 4 or len(np.unique(labels)) < 2:
            return 1.0, 0.0

        def _nll(params: NDArray[np.float64]) -> float:
            a, b = float(params[0]), float(params[1])
            p = np.clip(expit(a * raw_logits + b), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))

        res = minimize(_nll, np.array([1.0, 0.0], dtype=np.float64), method="BFGS")
        if res.success and np.all(np.isfinite(res.x)):
            return float(res.x[0]), float(res.x[1])
        return 1.0, 0.0

    @classmethod
    def _apply_feature_group_dropout(
        cls,
        matrix: NDArray[np.float64],
        feature_names: Sequence[str],
        *,
        dropout_rate: float,
        seed: int,
    ) -> NDArray[np.float64]:
        """对 TimesFM 与 Kronos 因子组施加随机整组置空，使单一模型天然具备单底座故障降级能力。"""
        if dropout_rate <= 0.0:
            return matrix
        out = matrix.copy()
        rng = np.random.default_rng(seed)
        timesfm_cols = [i for i, name in enumerate(feature_names) if name.startswith(cls.TIMESFM_GROUP_PREFIX)]
        kronos_cols = [i for i, name in enumerate(feature_names) if name.startswith(cls.KRONOS_GROUP_PREFIX)]
        n_rows = out.shape[0]
        if timesfm_cols:
            mask = rng.random(n_rows) < dropout_rate
            out[np.ix_(mask, timesfm_cols)] = np.nan
        if kronos_cols:
            mask = rng.random(n_rows) < dropout_rate
            out[np.ix_(mask, kronos_cols)] = np.nan
        return out

    def _detect_degraded_groups(self, factors: Mapping[str, float | None]) -> list[str]:
        degraded: list[str] = []
        for prefix, tag in (
            (self.TIMESFM_GROUP_PREFIX, "DEGRADED_TIMESFM"),
            (self.KRONOS_GROUP_PREFIX, "DEGRADED_KRONOS"),
            (self.HMM_GROUP_PREFIX, "DEGRADED_HMM"),
        ):
            group_cols = [f for f in self._features if f.startswith(prefix)]
            if group_cols and all(
                factors.get(col) is None or not math.isfinite(float(factors[col] or 0.0)) for col in group_cols
            ):
                degraded.append(tag)
        return degraded

    def _vectorize(self, factors: Mapping[str, float | None]) -> NDArray[np.float64]:
        row = np.full((1, len(self._features)), np.nan, dtype=np.float64)
        for idx, name in enumerate(self._features):
            val = factors.get(name)
            if val is not None:
                fval = float(val)
                if math.isfinite(fval):
                    row[0, idx] = fval
        return row

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    def _validate_inference_time(
        self,
        horizon: HoldingPeriod,
        as_of: datetime | None,
        *,
        strict_calibration_gate: bool | None,
    ) -> None:
        """严格推理路径下校验预测时刻晚于对应期限的校准标签成熟边界。"""
        enforce = (
            strict_calibration_gate
            if strict_calibration_gate is not None
            else self._manifest.get("calibrated_until_source") == "label_maturity"
        )
        if not enforce or as_of is None:
            return
        if as_of.utcoffset() is None:
            raise ValueError("推理时间必须携带时区信息")
        _, _, entry = self._models[horizon]
        raw_cal = entry.get("calibrated_until") or self._manifest.get("calibrated_until")
        if not raw_cal:
            return
        cal_until = self._to_utc(datetime.fromisoformat(str(raw_cal)))
        if self._to_utc(as_of) <= cal_until:
            raise ValueError("推理时间必须晚于模型校准标签结束时间")

    @classmethod
    def calibration_start_index(cls, sample_count: int) -> int:
        """返回按时间切分训练与独立校准区间的边界。"""
        return min(max(8, int(sample_count * 0.75)), sample_count - 3)

    @classmethod
    def train_and_export(
        cls,
        *,
        output_dir: str | Path,
        instrument_id: str,
        feature_names: Sequence[str],
        samples_by_horizon: Mapping[HoldingPeriod, tuple[NDArray[np.float64], NDArray[np.float64]]],
        sample_timestamps_by_horizon: (
            Mapping[HoldingPeriod, tuple[Sequence[datetime], Sequence[datetime]]] | None
        ) = None,
        parent_model_ids: Sequence[str] = (),
        confidence_level: float = 0.90,
        group_dropout_rate: float = 0.15,
        num_boost_round: int = 120,
        learning_rate: float = 0.03,
        seed: int = 42,
        data_cutoff_at: datetime | None = None,
        calibrated_until: datetime | None = None,
        calibration_recent_samples: int | None = None,
        training_half_life_samples: int | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> tuple[Path, str]:
        """按持有期训练融合 LightGBM（Return + Profit），执行时间切分校准并导出带校验和产物。"""
        if not feature_names:
            raise ValueError("融合训练特征列表不能为空")
        if not samples_by_horizon:
            raise ValueError("融合训练样本集合不能为空")
        if calibration_recent_samples is not None and calibration_recent_samples < 16:
            raise ValueError("近期收益校准至少需要 16 条样本")
        if training_half_life_samples is not None and training_half_life_samples < 16:
            raise ValueError("训练样本权重半衰期至少需要 16 条样本")
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        logger.info(
            "开始训练并导出融合模型 instrument=%s horizons=%s features=%d rounds=%d output_dir=%s",
            instrument_id,
            [h.value for h in samples_by_horizon],
            len(feature_names),
            num_boost_round,
            directory,
        )
        feat_list = [str(name) for name in feature_names]
        horizons_meta: dict[str, Any] = {}
        checksums: dict[str, str] = {}

        for horizon, (x_all, y_all) in samples_by_horizon.items():
            x = np.asarray(x_all, dtype=np.float64)
            y = np.asarray(y_all, dtype=np.float64)
            if x.ndim != 2 or x.shape[1] != len(feat_list) or len(y) != x.shape[0] or len(y) < 12:
                raise ValueError(f"持有期 {horizon.value} 训练样本维度无效或样本量不足（至少 12 条）")
            split_idx = cls.calibration_start_index(len(y))
            purged_count = 0
            if sample_timestamps_by_horizon is not None and horizon in sample_timestamps_by_horizon:
                sample_times, label_available_times = sample_timestamps_by_horizon[horizon]
                if len(sample_times) != len(y) or len(label_available_times) != len(y):
                    raise ValueError(f"持有期 {horizon.value} 样本时间戳与标签成熟时间长度不匹配")
                cal_start_utc = cls._to_utc(sample_times[split_idx])
                keep_indices = [
                    idx for idx in range(split_idx) if cls._to_utc(label_available_times[idx]) <= cal_start_utc
                ]
                purged_count = split_idx - len(keep_indices)
                if len(keep_indices) < 4:
                    raise ValueError(
                        f"持有期 {horizon.value} 按校准窗口边界剔除未成熟标签后有效训练样本不足"
                        f"（剩余 {len(keep_indices)} 条）"
                    )
                x_train, y_train = x[keep_indices], y[keep_indices]
                horizon_trained_until = max(cls._to_utc(label_available_times[idx]) for idx in keep_indices)
                horizon_cal_until = max(cls._to_utc(t) for t in label_available_times[split_idx:])
            else:
                x_train, y_train = x[:split_idx], y[:split_idx]
                horizon_trained_until = None
                horizon_cal_until = None
            x_cal, y_cal = x[split_idx:], y[split_idx:]
            if calibration_recent_samples is not None:
                if len(y_cal) < 16:
                    raise ValueError(f"持有期 {horizon.value} 的成熟校准样本不足 16 条")
                x_cal, y_cal = x_cal[-calibration_recent_samples:], y_cal[-calibration_recent_samples:]
            x_train_drop = cls._apply_feature_group_dropout(
                x_train, feat_list, dropout_rate=group_dropout_rate, seed=seed
            )
            weights = (
                np.exp2(-np.arange(len(y_train) - 1, -1, -1, dtype=np.float64) / training_half_life_samples)
                if training_half_life_samples is not None
                else None
            )

            lgb_threads = 1 if sys.platform == "darwin" else 2
            # 针对大规模重叠标签的日内样本（>=2000）采用更强浅树与叶子正则化，抑制单日噪声过拟合
            is_large_intraday = len(y_train) >= 2000
            tree_max_depth = 2 if is_large_intraday else 5
            tree_num_leaves = 4 if is_large_intraday else 15
            tree_min_leaf = (
                max(20, min(100, len(y_train) // 100)) if is_large_intraday else max(4, min(20, len(y_train) // 4))
            )
            tree_lambda_l2 = 5.0 if is_large_intraday else 1.0
            reg_params = {
                "objective": "huber",
                "learning_rate": learning_rate,
                "num_leaves": tree_num_leaves,
                "max_depth": tree_max_depth,
                "min_data_in_leaf": tree_min_leaf,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "lambda_l1": 0.1,
                "lambda_l2": tree_lambda_l2,
                "num_threads": lgb_threads,
                "seed": seed,
                "verbose": -1,
            }
            ds_params = {"num_threads": lgb_threads, "verbose": -1}
            reg = lgb.train(
                reg_params,
                lgb.Dataset(x_train_drop, label=y_train, weight=weights, params=ds_params),
                num_boost_round=num_boost_round,
            )

            y_bin_train = (y_train > 0.0).astype(np.float64)
            y_bin_cal = (y_cal > 0.0).astype(np.float64)
            clf_params = {
                "objective": "binary",
                "learning_rate": learning_rate,
                "num_leaves": tree_num_leaves,
                "max_depth": tree_max_depth,
                "min_data_in_leaf": tree_min_leaf,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "lambda_l1": 0.1,
                "lambda_l2": tree_lambda_l2,
                "num_threads": lgb_threads,
                "seed": seed,
                "verbose": -1,
            }
            clf = lgb.train(
                clf_params,
                lgb.Dataset(x_train_drop, label=y_bin_train, weight=weights, params=ds_params),
                num_boost_round=num_boost_round,
            )

            cal_pred = np.asarray(reg.predict(x_cal, num_threads=lgb_threads), dtype=np.float64)
            residuals = y_cal - cal_pred
            net_return_bias = float(np.median(residuals)) if calibration_recent_samples is not None else 0.0
            alpha = 1.0 - confidence_level
            conformal_q = float(np.quantile(residuals - net_return_bias, alpha))
            residual_std = max(float(np.std(residuals)), 1e-5)

            cal_logits = np.asarray(clf.predict(x_cal, raw_score=True, num_threads=lgb_threads), dtype=np.float64)
            platt_a, platt_b = cls._fit_platt(cal_logits, y_bin_cal)

            reg_filename = f"model_return_{horizon.value}.txt"
            clf_filename = f"model_profit_{horizon.value}.txt"
            reg_path = directory / reg_filename
            clf_path = directory / clf_filename
            reg.save_model(str(reg_path))
            clf.save_model(str(clf_path))
            checksums[reg_filename] = cls._sha256_file(reg_path)
            checksums[clf_filename] = cls._sha256_file(clf_path)

            horizons_meta[horizon.value] = {
                "regressor_file": reg_filename,
                "classifier_file": clf_filename,
                "conformal_q": round(conformal_q, 6),
                "residual_std": round(residual_std, 6),
                "net_return_bias": round(net_return_bias, 6),
                "platt_a": round(platt_a, 6),
                "platt_b": round(platt_b, 6),
                "train_samples": int(len(y_train)),
                "purged_train_samples": int(purged_count),
                "cal_samples": int(len(y_cal)),
                "confidence_level": confidence_level,
                "trained_until": horizon_trained_until.isoformat() if horizon_trained_until else None,
                "calibrated_until": horizon_cal_until.isoformat() if horizon_cal_until else None,
            }

        now_utc = datetime.now(UTC)
        maturity_boundaries = [
            datetime.fromisoformat(str(meta["calibrated_until"]))
            for meta in horizons_meta.values()
            if meta.get("calibrated_until")
        ]
        if maturity_boundaries:
            resolved_calibrated_until = max(maturity_boundaries)
            cal_source = "label_maturity"
        elif calibrated_until is not None:
            resolved_calibrated_until = cls._to_utc(calibrated_until)
            cal_source = "explicit"
        else:
            resolved_calibrated_until = now_utc
            cal_source = "wall_clock_fallback"
        manifest: dict[str, Any] = {
            "version": cls._VERSION,
            "family": "fusion_lgb",
            "instrument_id": instrument_id,
            "serving_compatible": True,
            "features": feat_list,
            "parent_model_ids": list(parent_model_ids),
            "group_dropout_rate": group_dropout_rate,
            "data_cutoff_at": cls._to_utc(data_cutoff_at).isoformat() if data_cutoff_at else None,
            "calibrated_until": resolved_calibrated_until.isoformat(),
            "calibrated_until_source": cal_source,
            "calibration_recent_samples": calibration_recent_samples,
            "training_half_life_samples": training_half_life_samples,
            "horizons": horizons_meta,
        }
        if extra_metadata:
            manifest.update(extra_metadata)
        manifest_path = directory / cls.MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        checksums[cls.MANIFEST_NAME] = cls._sha256_file(manifest_path)

        checksum_path = directory / cls.CHECKSUM_NAME
        checksum_path.write_text(json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8")
        overall_sha = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode("utf-8")).hexdigest()
        return directory, overall_sha

    @property
    def bar_feature_source(self) -> FusionBarFeatureSource | None:
        """返回与产物绑定的行情因子口径。"""
        return self._bar_feature_source

    @property
    def parent_model_ids(self) -> list[str]:
        """返回训练 OOF 时强绑定的上游底座模型标识列表。"""
        raw = self._manifest.get("parent_model_ids")
        return [str(item) for item in raw] if isinstance(raw, list) else []

    def predict_from_factors(
        self,
        factors: Mapping[str, float | None],
        horizon: HoldingPeriod,
        *,
        as_of: datetime | None = None,
        strict_calibration_gate: bool | None = None,
    ) -> ModelPrediction:
        """基于统一因子字典执行融合净收益推理，自动容错缺失底座特征。"""
        if horizon not in self._models:
            raise ValueError(f"融合模型未训练 {horizon.value} 持有期")
        self._validate_inference_time(horizon, as_of, strict_calibration_gate=strict_calibration_gate)
        reg, clf, entry = self._models[horizon]
        vec = self._vectorize(factors)
        lgb_threads = 1 if sys.platform == "darwin" else 2
        expected = float(np.asarray(reg.predict(vec, num_threads=lgb_threads), dtype=np.float64)[0]) + float(
            entry.get("net_return_bias", 0.0)
        )
        raw_logit = float(np.asarray(clf.predict(vec, raw_score=True, num_threads=lgb_threads), dtype=np.float64)[0])
        platt_a = float(entry["platt_a"])
        platt_b = float(entry["platt_b"])
        win_prob = float(expit(max(-20.0, min(20.0, platt_a * raw_logit + platt_b))))
        lcb = expected + float(entry["conformal_q"])
        uncertainty = max(float(entry["residual_std"]), 1e-6)

        gains = reg.feature_importance(importance_type="gain")
        total_gain = float(np.sum(gains))
        importance = (
            {name: round(float(g / total_gain), 4) for name, g in zip(self._features, gains, strict=True) if g > 0}
            if total_gain > 0
            else {}
        )
        degraded = self._detect_degraded_groups(factors)
        for tag in degraded:
            importance[tag] = 0.0

        return ModelPrediction(
            model_version=str(self._manifest.get("run_id") or self._VERSION),
            is_calibrated=True,
            horizon=horizon,
            expected_net_return=round(expected, 6),
            net_return_lcb=round(lcb, 6),
            win_probability=round(max(0.0, min(1.0, win_prob)), 4),
            uncertainty=round(uncertainty, 6),
            feature_importance=importance,
        )

    def predict_snapshot(self, snapshot: FactorSnapshot) -> ModelPrediction:
        """直接消费 FactorSnapshot 执行融合推理，并透传快照时刻接受样本外时间门禁校验。"""
        return self.predict_from_factors(snapshot.factors, snapshot.horizon, as_of=snapshot.as_of)

    def predict(
        self,
        features: FeatureSet,
        horizon: HoldingPeriod,
        *,
        strict_calibration_gate: bool | None = None,
    ) -> ModelPrediction:
        """实现 NetReturnModelProtocol：优先读取与融合实验共享构建的 fusion_factors，缺失底座因子按 NaN 降级。"""
        factors: dict[str, float | None] = {}
        for name in FeatureSet.model_fields:
            if name in {"quote_id", "as_of", "fusion_factors"}:
                continue
            val = getattr(features, name)
            factors[name] = None if val is None else float(val)
        if features.fusion_factors:
            for key, val in features.fusion_factors.items():
                factors[key] = None if val is None else float(val)
        return self.predict_from_factors(
            factors,
            horizon,
            as_of=features.as_of,
            strict_calibration_gate=strict_calibration_gate,
        )

    def get_model_info(self) -> dict[str, Any]:
        """返回融合模型元信息、底座血缘与校准摘要。"""
        model_id = str(self._manifest.get("run_id") or self._VERSION)
        return {
            "model_id": model_id,
            "model_version": model_id,
            "backend": "fusion",
            "instrument_id": self._manifest.get("instrument_id"),
            "features": list(self._features),
            "parent_model_ids": self.parent_model_ids,
            "horizons": list(self._models.keys()),
            "calibrated_until": self._manifest.get("calibrated_until"),
            "model_dir": str(self._model_dir),
            "serving_compatible": True,
            "is_calibrated": True,
        }
