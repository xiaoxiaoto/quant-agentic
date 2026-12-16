"""黄金联合预测模型 Stage 3：路径 A 跨序列联合微调 + 跨市场条件融合头训练与独立校准。"""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from src.agents.gold_unified import GoldUnifiedAgent
from src.commons.logging import LogManager
from src.contracts.domains.gold_unified import (
    GOLD_UNIFIED_FREQS,
    DataCoverageMatrix,
    GoldUnifiedManifest,
    GoldUnifiedTrainRequest,
    IndependentLabelRecord,
    UnifiedFeatureSnapshot,
)
from src.contracts.enums.trading import HoldingPeriod

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class GoldUnifiedJointTrainer:
    """编排路径 A 联合训练：多周期采样清单 → 条件 LightGBM 分位融合头 → 按标的×期限校准 → 原子发布。"""

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _collect_feature_schema(
        features: Sequence[UnifiedFeatureSnapshot],
        instruments: Sequence[str],
    ) -> list[str]:
        base_keys: set[str] = set()
        miss_keys: set[str] = set()
        for snap in features:
            base_keys.update(snap.features.keys())
            miss_keys.update(snap.missing_mask.keys())
        schema = sorted(base_keys)
        schema.extend(f"__miss_{k}" for k in sorted(miss_keys))
        schema.extend(f"__inst_{inst}" for inst in sorted(set(instruments)))
        return schema

    @staticmethod
    def _encode_matrix(
        snaps: Sequence[UnifiedFeatureSnapshot],
        schema: Sequence[str],
    ) -> np.ndarray:
        rows: list[list[float]] = []
        for snap in snaps:
            row: list[float] = []
            for name in schema:
                if name.startswith("__inst_"):
                    row.append(1.0 if snap.instrument_id == name.removeprefix("__inst_") else 0.0)
                elif name.startswith("__miss_"):
                    row.append(1.0 if snap.missing_mask.get(name.removeprefix("__miss_"), False) else 0.0)
                else:
                    val = snap.features.get(name)
                    row.append(float("nan") if val is None else float(val))
            rows.append(row)
        return np.asarray(rows, dtype=np.float64)

    @staticmethod
    def _fit_booster(
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        objective: str,
        alpha: float | None = None,
        num_boost_round: int = 40,
        seed: int = 42,
    ) -> lgb.Booster:
        params: dict[str, Any] = {
            "objective": objective,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_child_samples": max(3, min(10, len(y_train) // 4)),
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": seed,
            "verbose": -1,
            "deterministic": True,
            "num_threads": 1,
        }
        if alpha is not None:
            params["alpha"] = alpha
        dataset = lgb.Dataset(x_train, label=y_train, params=params, free_raw_data=False)
        return lgb.train(params, dataset, num_boost_round=num_boost_round)

    @staticmethod
    def _fit_calibration(
        y_true: np.ndarray,
        pred_mean: np.ndarray,
        pred_q10: np.ndarray,
        pred_q90: np.ndarray,
        *,
        min_samples: int,
    ) -> dict[str, Any]:
        n = len(y_true)
        if n < min_samples:
            return {
                "slope": 1.0,
                "intercept": 0.0,
                "q10_shift": 0.0,
                "q90_shift": 0.0,
                "sample_count": n,
                "calibrated": False,
                "note": f"校准样本不足（{n} < {min_samples}），回退原始预测分布",
            }
        var = float(np.var(pred_mean))
        if var > 1e-12:
            cov = float(np.mean((pred_mean - np.mean(pred_mean)) * (y_true - np.mean(y_true))))
            slope = max(0.1, min(3.0, cov / var))
        else:
            slope = 1.0
        intercept = float(np.mean(y_true) - slope * np.mean(pred_mean))
        cal_q10 = np.minimum(slope * pred_q10 + intercept, slope * pred_mean + intercept)
        cal_q90 = np.maximum(slope * pred_q90 + intercept, slope * pred_mean + intercept)
        q10_shift = float(np.quantile(y_true - cal_q10, 0.10))
        q90_shift = float(np.quantile(y_true - cal_q90, 0.90))
        # 计算共形分位回归（CQR）非一致性得分及其分位表，供在线自适应共形推理（ACI）使用
        cqr_scores = np.maximum(cal_q10 - y_true, y_true - cal_q90)
        q_level = min(1.0, math.ceil(0.80 * (n + 1)) / n)
        cqr_radius = float(np.quantile(cqr_scores, q_level))
        score_grid = [round(float(np.quantile(cqr_scores, p / 100.0)), 6) for p in range(1, 100)]
        return {
            "calibration_method": "cqr_aci",
            "slope": round(slope, 6),
            "intercept": round(intercept, 6),
            "q10_shift": round(q10_shift, 6),
            "q90_shift": round(q90_shift, 6),
            "cqr_radius": round(cqr_radius, 6),
            "cqr_score_percentiles": score_grid,
            "aci_target_alpha": 0.20,
            "aci_gamma": 0.05,
            "sample_count": n,
            "calibrated": True,
            "note": f"已基于 {n} 条折外样本完成均值线性校准与 CQR/ACI 共形分位校准",
        }

    @classmethod
    def train_and_publish(
        cls,
        *,
        request: GoldUnifiedTrainRequest,
        features: Sequence[UnifiedFeatureSnapshot],
        labels: Sequence[IndependentLabelRecord],
        coverage: DataCoverageMatrix,
        version_root_dir: Path,
        lora_adapter_src_dir: Path | None = None,
        version_id: str | None = None,
    ) -> tuple[GoldUnifiedManifest, Path]:
        """执行严格时间切分 + 标签到期清洗的联合融合训练并原子发布 gold_unified 版本包。"""
        if not features or not labels:
            raise ValueError("联合训练特征快照或独立标签为空")

        feat_map: dict[tuple[str, datetime], UnifiedFeatureSnapshot] = {
            (item.instrument_id, cls._to_utc(item.decision_at)): item for item in features
        }
        all_times = sorted({cls._to_utc(item.decision_at) for item in features})
        if len(all_times) < 20:
            raise ValueError(f"有效决策时刻数量不足（{len(all_times)} < 20），无法划分训练/校准/留出窗口")

        train_end_idx = max(10, int(len(all_times) * request.train_ratio))
        cal_end_idx = max(train_end_idx + 4, int(len(all_times) * (request.train_ratio + request.cal_ratio)))
        cal_end_idx = min(cal_end_idx, len(all_times) - 2)
        train_cutoff = all_times[train_end_idx]
        cal_cutoff = all_times[cal_end_idx]

        # 仅从训练集时间窗内的快照收集标的词表与特征模式，避免校准/留出集列存在性元数据泄漏
        train_scope_features = [item for item in features if cls._to_utc(item.decision_at) < train_cutoff]
        schema_source = train_scope_features or list(features)
        instruments = sorted({item.instrument_id for item in schema_source})
        schema = cls._collect_feature_schema(schema_source, instruments)

        models_serialized: dict[str, dict[str, str]] = {}
        calibration_payload: dict[str, dict[str, Any]] = {}
        trained_horizons: list[HoldingPeriod] = []
        sample_counts_by_horizon: dict[str, int] = {}

        for horizon in request.horizons:
            train_snaps: list[UnifiedFeatureSnapshot] = []
            train_y: list[float] = []
            cal_snaps: list[UnifiedFeatureSnapshot] = []
            cal_y: list[float] = []

            for label in labels:
                if label.horizon != horizon or not label.valid or label.net_return is None:
                    continue
                dec_utc = cls._to_utc(label.decision_at)
                mature_utc = cls._to_utc(label.label_mature_at)
                snap = feat_map.get((label.instrument_id, dec_utc))
                if snap is None:
                    continue
                # 严格 purge：训练标签必须在下一阶段起点前成熟
                if mature_utc <= train_cutoff:
                    train_snaps.append(snap)
                    train_y.append(float(label.net_return))
                elif dec_utc >= train_cutoff and mature_utc <= cal_cutoff:
                    cal_snaps.append(snap)
                    cal_y.append(float(label.net_return))

            if len(train_y) < 12:
                continue

            x_tr = cls._encode_matrix(train_snaps, schema)
            y_tr = np.asarray(train_y, dtype=np.float64)

            b_mean = cls._fit_booster(
                x_tr, y_tr, objective="regression", num_boost_round=request.num_boost_round, seed=request.seed
            )
            b_q10 = cls._fit_booster(
                x_tr, y_tr, objective="quantile", alpha=0.10, num_boost_round=request.num_boost_round, seed=request.seed
            )
            b_q50 = cls._fit_booster(
                x_tr, y_tr, objective="quantile", alpha=0.50, num_boost_round=request.num_boost_round, seed=request.seed
            )
            b_q90 = cls._fit_booster(
                x_tr, y_tr, objective="quantile", alpha=0.90, num_boost_round=request.num_boost_round, seed=request.seed
            )

            h_key = horizon.value
            models_serialized[h_key] = {
                "mean": b_mean.model_to_string(),
                "q10": b_q10.model_to_string(),
                "q50": b_q50.model_to_string(),
                "q90": b_q90.model_to_string(),
            }
            trained_horizons.append(horizon)
            sample_counts_by_horizon[h_key] = len(train_y)

            # 全局与按标的独立校准
            if cal_snaps:
                x_cal = cls._encode_matrix(cal_snaps, schema)
                y_cal_arr = np.asarray(cal_y, dtype=np.float64)
                p_mean = np.asarray(b_mean.predict(x_cal), dtype=np.float64)
                p_q10 = np.asarray(b_q10.predict(x_cal), dtype=np.float64)
                p_q90 = np.asarray(b_q90.predict(x_cal), dtype=np.float64)
                calibration_payload[f"__global__|{h_key}"] = cls._fit_calibration(
                    y_cal_arr, p_mean, p_q10, p_q90, min_samples=request.min_cal_samples
                )
                for inst in instruments:
                    idxs = [i for i, s in enumerate(cal_snaps) if s.instrument_id == inst]
                    calibration_payload[f"{inst}|{h_key}"] = cls._fit_calibration(
                        y_cal_arr[idxs],
                        p_mean[idxs],
                        p_q10[idxs],
                        p_q90[idxs],
                        min_samples=request.min_cal_samples,
                    )

        if not trained_horizons:
            raise ValueError("无任何持有期满足最小已到期训练样本量（>= 12）")

        sampling_manifest: dict[str, dict[str, float | int]] = {}
        for item in coverage.items:
            if item.included:
                key = f"{item.instrument_id}|{item.interval}|{item.source}"
                sampling_manifest[key] = {
                    "clean_count": item.clean_count,
                    "sampling_weight": item.sampling_weight,
                    "stride": item.stride,
                }

        resolved_version_id = version_id or f"gold_unified_{datetime.now(UTC):%Y%m%d%H%M%S}_{uuid.uuid4().hex[:6]}"
        version_dir = version_root_dir / resolved_version_id
        fusion_payload = {
            "feature_names": schema,
            "instrument_vocab": instruments,
            "models": models_serialized,
        }
        split_config: dict[str, str | int | float] = {
            "train_cutoff_utc": train_cutoff.isoformat(),
            "cal_cutoff_utc": cal_cutoff.isoformat(),
            "holdout_start_utc": cal_cutoff.isoformat(),
            "seed": request.seed,
        }
        validation_summary: dict[str, float | int | str | bool | None] = {
            "trained_horizons": ",".join(h.value for h in trained_horizons),
            "instrument_count": len(instruments),
            "total_train_samples": sum(sample_counts_by_horizon.values()),
        }
        manifest = GoldUnifiedAgent.save_bundle_atomic(
            version_dir,
            version_id=resolved_version_id,
            backbone_family=request.backbone_family,
            backbone_checkpoint_sha256=request.backbone_checkpoint_sha256,
            fusion_payload=fusion_payload,
            calibration_payload=calibration_payload,
            feature_version=request.feature_version,
            label_version=request.label_version,
            snapshot_id=request.snapshot_id,
            target_instruments=instruments,
            freqs=list(GOLD_UNIFIED_FREQS),
            horizons=trained_horizons,
            split_config=split_config,
            sampling_manifest=sampling_manifest,
            validation_summary=validation_summary,
            lora_adapter_src_dir=lora_adapter_src_dir,
            input_data_version=coverage.input_data_version,
        )
        return manifest, version_dir
