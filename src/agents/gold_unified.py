"""黄金联合预测模型（gold_unified）产物加载、完整性校验与多标的多期限推理适配器。"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import lightgbm as lgb
import numpy as np

from src.commons.logging import LogManager
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.gold_unified import (
    BackboneKind,
    GoldUnifiedHorizonForecast,
    GoldUnifiedManifest,
    GoldUnifiedPredictionResponse,
    UnifiedFeatureSnapshot,
)
from src.contracts.enums.trading import HoldingPeriod

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class GoldUnifiedAgent:
    """加载并运行单一版本的黄金联合模型（底座绑定 + LoRA + 跨市场融合头 + 独立校准）。"""

    MANIFEST_NAME: ClassVar[str] = "manifest.json"
    FUSION_HEAD_NAME: ClassVar[str] = "fusion_head.json"
    CALIBRATION_NAME: ClassVar[str] = "calibration.json"

    def __init__(self, model_dir: str | Path, *, verify_checksum: bool = True) -> None:
        self._model_dir = Path(model_dir)
        self._manifest = self._load_manifest(verify_checksum=verify_checksum)
        self._feature_names: list[str] = []
        self._instrument_vocab: list[str] = []
        self._boosters: dict[str, dict[str, lgb.Booster]] = {}
        self._calibration: dict[str, dict[str, Any]] = {}
        self._aci_alpha_state: dict[str, float] = {}
        self._load_artifacts(verify_checksum=verify_checksum)

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _sigmoid(value: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(min(value, 20.0), -20.0)))

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """将时间对象规整为 UTC 时区。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    def _load_manifest(self, *, verify_checksum: bool) -> GoldUnifiedManifest:
        manifest_path = self._model_dir / self.MANIFEST_NAME
        if not manifest_path.is_file():
            raise ValueError(f"黄金联合模型清单缺失：{manifest_path}")
        manifest = GoldUnifiedManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        if verify_checksum:
            fusion_path = self._model_dir / manifest.fusion_head_relpath
            cal_path = self._model_dir / manifest.calibration_relpath
            if not fusion_path.is_file() or self._sha256_file(fusion_path) != manifest.fusion_head_sha256:
                raise ValueError("黄金联合模型融合头 SHA256 校验失败")
            if not cal_path.is_file() or self._sha256_file(cal_path) != manifest.calibration_sha256:
                raise ValueError("黄金联合模型校准文件 SHA256 校验失败")
            if manifest.lora_adapter_relpath and manifest.lora_adapter_sha256:
                lora_cfg = self._model_dir / manifest.lora_adapter_relpath / "lora_config.json"
                if not lora_cfg.is_file():
                    raise ValueError(f"黄金联合模型缺少绑定 LoRA 清单：{lora_cfg}")
                cfg_data = json.loads(lora_cfg.read_text(encoding="utf-8"))
                if str(cfg_data.get("weights_sha256", "")) != manifest.lora_adapter_sha256:
                    raise ValueError("黄金联合模型 LoRA 权重 SHA256 校验失败")
        return manifest

    def _load_artifacts(self, *, verify_checksum: bool) -> None:
        _ = verify_checksum
        fusion_path = self._model_dir / self._manifest.fusion_head_relpath
        fusion_payload = json.loads(fusion_path.read_text(encoding="utf-8"))
        self._feature_names = [str(name) for name in fusion_payload.get("feature_names", [])]
        self._instrument_vocab = [str(inst) for inst in fusion_payload.get("instrument_vocab", [])]
        models_raw: dict[str, dict[str, str]] = fusion_payload.get("models", {})
        for horizon_key, quantile_map in models_raw.items():
            self._boosters[horizon_key] = {
                q_name: lgb.Booster(model_str=model_str) for q_name, model_str in quantile_map.items()
            }

        cal_path = self._model_dir / self._manifest.calibration_relpath
        self._calibration = dict(json.loads(cal_path.read_text(encoding="utf-8")))

    def _calibrated_until(self) -> datetime | None:
        """提取模型清单中的校准截止时刻（UTC），用于样本外推理与回测门禁。"""
        raw = self._manifest.split_config.get("cal_cutoff_utc")
        if raw is None:
            return None
        if not isinstance(raw, str):
            raise ValueError(f"黄金联合模型清单校准截止时间格式无效：{raw!r}")
        raw_text = raw.strip()
        if not raw_text:
            return None
        try:
            parsed = datetime.fromisoformat(raw_text)
        except ValueError as exc:
            raise ValueError(f"黄金联合模型清单校准截止时间格式无效：{raw!r}") from exc
        return self._to_utc(parsed)

    def _validate_inference_time(
        self,
        decision_at: datetime,
        *,
        strict_calibration_gate: bool,
    ) -> None:
        """严格门禁下校验推理决策时刻不早于模型校准截止时刻。"""
        if not strict_calibration_gate:
            return
        cal_until = self._calibrated_until()
        if cal_until is None:
            return
        dec_utc = self._to_utc(decision_at)
        if dec_utc < cal_until:
            raise ValueError(
                f"推理决策时刻 {dec_utc.isoformat()} 早于黄金联合模型校准截止时刻 "
                f"{cal_until.isoformat()}，禁止样本内预测"
            )

    def _build_feature_vector(
        self,
        instrument_id: str,
        features: dict[str, float | None],
        missing_mask: dict[str, bool],
    ) -> np.ndarray:
        row: list[float] = []
        for name in self._feature_names:
            if name.startswith("__inst_"):
                target = name.removeprefix("__inst_")
                row.append(1.0 if instrument_id == target else 0.0)
            elif name.startswith("__miss_"):
                key = name.removeprefix("__miss_")
                row.append(1.0 if missing_mask.get(key, False) else 0.0)
            else:
                val = features.get(name)
                row.append(float("nan") if val is None else float(val))
        return np.asarray([row], dtype=np.float64)

    @property
    def manifest(self) -> GoldUnifiedManifest:
        """返回黄金联合模型版本清单。"""
        return self._manifest

    @property
    def model_dir(self) -> Path:
        """返回产物目录路径。"""
        return self._model_dir

    def get_model_info(self) -> dict[str, object]:
        """返回运行期与注册表所需的模型元信息。"""
        cal_until = self._calibrated_until()
        return {
            "model_family": "gold_unified",
            "version_id": self._manifest.version_id,
            "backbone_family": self._manifest.backbone_family,
            "feature_version": self._manifest.feature_version,
            "label_version": self._manifest.label_version,
            "snapshot_id": self._manifest.snapshot_id,
            "target_instruments": list(self._manifest.target_instruments),
            "freqs": list(self._manifest.freqs),
            "horizons": [h.value for h in self._manifest.horizons],
            "calibrated_until": cal_until.isoformat() if cal_until is not None else None,
            "model_dir": str(self._model_dir),
        }

    def predict_unified(
        self,
        snapshot: UnifiedFeatureSnapshot,
        horizons: Sequence[HoldingPeriod] | None = None,
        *,
        strict_calibration_gate: bool = True,
    ) -> GoldUnifiedPredictionResponse:
        """对指定标的与决策时刻的多期限收益分布和下行风险执行联合推理。"""
        self._validate_inference_time(snapshot.decision_at, strict_calibration_gate=strict_calibration_gate)
        req_horizons = list(horizons) if horizons else list(self._manifest.horizons)
        vec = self._build_feature_vector(snapshot.instrument_id, snapshot.features, snapshot.missing_mask)

        forecasts: list[GoldUnifiedHorizonForecast] = []
        for horizon in req_horizons:
            h_key = horizon.value
            q_models = self._boosters.get(h_key)
            if not q_models:
                continue
            raw_mean = float(np.asarray(q_models["mean"].predict(vec), dtype=np.float64).ravel()[0])
            raw_q10 = float(np.asarray(q_models["q10"].predict(vec), dtype=np.float64).ravel()[0])
            raw_q50 = float(np.asarray(q_models["q50"].predict(vec), dtype=np.float64).ravel()[0])
            raw_q90 = float(np.asarray(q_models["q90"].predict(vec), dtype=np.float64).ravel()[0])

            cal_key = f"{snapshot.instrument_id}|{h_key}"
            cal = self._calibration.get(cal_key) or self._calibration.get(f"__global__|{h_key}") or {}
            slope = float(cal.get("slope", 1.0))
            intercept = float(cal.get("intercept", 0.0))
            q10_shift = float(cal.get("q10_shift", 0.0))
            q90_shift = float(cal.get("q90_shift", 0.0))
            calibrated = bool(cal.get("calibrated", False))
            cal_note = str(cal.get("note", "未校准，使用原始输出"))

            expected = slope * raw_mean + intercept
            q50 = slope * raw_q50 + intercept
            base_q10 = min(q50, slope * raw_q10 + intercept)
            base_q90 = max(q50, slope * raw_q90 + intercept)
            if calibrated and cal.get("calibration_method") == "cqr_aci":
                percentiles = cal.get("cqr_score_percentiles")
                alpha_t = self._aci_alpha_state.get(cal_key, float(cal.get("aci_target_alpha", 0.20)))
                if isinstance(percentiles, list) and len(percentiles) == 99:
                    pct_idx = max(0, min(98, int(round((1.0 - max(0.01, min(0.99, alpha_t))) * 100.0)) - 1))
                    radius = float(percentiles[pct_idx])
                else:
                    radius = float(cal.get("cqr_radius", 0.0))
                q10 = min(q50, base_q10 - radius)
                q90 = max(q50, base_q90 + radius)
            else:
                q10 = min(q50, slope * raw_q10 + intercept + q10_shift)
                q90 = max(q50, slope * raw_q90 + intercept + q90_shift)
            downside = min(q10, expected - max(0.0, q50 - q10))

            forecasts.append(
                GoldUnifiedHorizonForecast(
                    horizon=horizon,
                    expected_return=round(expected, 6),
                    q10_return=round(q10, 6),
                    q50_return=round(q50, 6),
                    q90_return=round(q90, 6),
                    downside_risk=round(downside, 6),
                    is_executable_net_return=not snapshot.missing_mask.get("bilateral_ask", True),
                    calibrated=calibrated,
                    calibration_note=cal_note,
                )
            )

        return GoldUnifiedPredictionResponse(
            model_version=self._manifest.version_id,
            feature_version=self._manifest.feature_version,
            instrument_id=snapshot.instrument_id,
            as_of=snapshot.decision_at,
            quality_flag=snapshot.quality_flag,
            data_coverage={k: not v for k, v in snapshot.missing_mask.items()},
            forecasts=forecasts,
        )

    def update_aci_feedback(
        self,
        *,
        instrument_id: str,
        horizon: HoldingPeriod,
        realized_return: float,
        q10_return: float,
        q90_return: float,
    ) -> float:
        """根据已实现收益对在线自适应共形推理（ACI）置信水平 alpha_t 执行一步因果更新。"""
        cal_key = f"{instrument_id}|{horizon.value}"
        cal = self._calibration.get(cal_key) or self._calibration.get(f"__global__|{horizon.value}") or {}
        target_alpha = float(cal.get("aci_target_alpha", 0.20))
        gamma = float(cal.get("aci_gamma", 0.05))
        cur_alpha = self._aci_alpha_state.get(cal_key, target_alpha)
        miscovered = 1.0 if (realized_return < q10_return or realized_return > q90_return) else 0.0
        next_alpha = max(0.01, min(0.99, cur_alpha + gamma * (target_alpha - miscovered)))
        self._aci_alpha_state[cal_key] = round(next_alpha, 6)
        return self._aci_alpha_state[cal_key]

    def predict(
        self,
        features: FeatureSet,
        horizon: HoldingPeriod,
        *,
        instrument_id: str | None = None,
        strict_calibration_gate: bool = True,
    ) -> ModelPrediction:
        """实现 NetReturnModelProtocol，优先复用离线一致的融合特征并在回退时对齐波动率尺度。"""
        fusion = features.fusion_factors or {}
        fallback_vol = (
            features.realized_volatility / math.sqrt(252.0) if features.realized_volatility is not None else None
        )
        factor_map: dict[str, float | None] = {
            "target_ret_1": fusion.get("target_ret_1", features.return_1d),
            "target_ret_5": fusion.get(
                "target_ret_5",
                features.return_3d if features.return_3d is not None else features.return_1d,
            ),
            "target_ret_20": fusion.get("target_ret_20", features.return_1w),
            "target_vol_20": fusion.get("target_vol_20", fallback_vol),
            "spread_pct": fusion.get("spread_pct", features.spread_pct),
        }
        for k, v in fusion.items():
            factor_map.setdefault(k, v)
        resolved_instrument = instrument_id or (
            self._manifest.target_instruments[0] if self._manifest.target_instruments else "XAUUSD"
        )
        as_of_utc = self._to_utc(features.as_of)
        snap = UnifiedFeatureSnapshot(
            snapshot_key=f"runtime|{resolved_instrument}|{features.as_of.isoformat()}|{self._manifest.feature_version}",
            instrument_id=resolved_instrument,
            decision_at=as_of_utc,
            feature_version=self._manifest.feature_version,
            available_at=as_of_utc,
            features=factor_map,
            missing_mask={"target": False, "bilateral_ask": False},
        )
        resp = self.predict_unified(
            snap,
            horizons=[horizon],
            strict_calibration_gate=strict_calibration_gate,
        )
        if not resp.forecasts:
            raise ValueError(f"黄金联合模型不支持请求的持有期：{horizon.value}")
        fc = resp.forecasts[0]
        uncertainty = max(abs(fc.q90_return - fc.q10_return) / 2.5632, 1e-4)
        z_win = fc.expected_return / uncertainty
        return ModelPrediction(
            horizon=horizon,
            expected_net_return=fc.expected_return,
            net_return_lcb=fc.q10_return,
            win_probability=round(self._sigmoid(z_win * 1.5), 4),
            uncertainty=round(uncertainty, 6),
            feature_importance={"gold_unified_fusion": 1.0},
        )

    @classmethod
    def save_bundle_atomic(
        cls,
        output_dir: Path,
        *,
        version_id: str,
        backbone_family: BackboneKind,
        backbone_checkpoint_sha256: str,
        fusion_payload: dict[str, Any],
        calibration_payload: dict[str, Any],
        feature_version: str,
        label_version: str,
        snapshot_id: str,
        target_instruments: Sequence[str],
        freqs: Sequence[str],
        horizons: Sequence[HoldingPeriod],
        split_config: dict[str, str | int | float],
        sampling_manifest: dict[str, dict[str, float | int]],
        validation_summary: dict[str, float | int | str | bool | None],
        lora_adapter_src_dir: Path | None = None,
        input_data_version: dict[str, str | int | None] | None = None,
    ) -> GoldUnifiedManifest:
        """临时目录落盘 → 校验回读与冒烟推理 → 原子重命名发布至正式版本目录（拒绝覆盖既有版本目录）。"""
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        if output_dir.exists():
            raise FileExistsError(f"正式版本目录已存在，拒绝覆盖既有产物：{output_dir}")
        logger.info(
            "开始原子落盘 GoldUnified 模型包 version_id=%s backbone=%s output_dir=%s",
            version_id,
            backbone_family,
            output_dir,
        )
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}_tmp_", dir=output_dir.parent))
        try:
            fusion_path = tmp_dir / cls.FUSION_HEAD_NAME
            fusion_path.write_text(json.dumps(fusion_payload, ensure_ascii=False), encoding="utf-8")
            cal_path = tmp_dir / cls.CALIBRATION_NAME
            cal_path.write_text(json.dumps(calibration_payload, ensure_ascii=False, indent=2), encoding="utf-8")

            lora_rel: str | None = None
            lora_sha: str | None = None
            if lora_adapter_src_dir is not None and lora_adapter_src_dir.is_dir():
                lora_rel = "lora_adapter"
                shutil.copytree(lora_adapter_src_dir, tmp_dir / lora_rel)
                lora_cfg = json.loads((tmp_dir / lora_rel / "lora_config.json").read_text(encoding="utf-8"))
                lora_sha = str(lora_cfg.get("weights_sha256", "")) or None

            manifest = GoldUnifiedManifest(
                version_id=version_id,
                backbone_family=backbone_family,
                backbone_checkpoint_sha256=backbone_checkpoint_sha256,
                lora_adapter_relpath=lora_rel,
                lora_adapter_sha256=lora_sha,
                fusion_head_relpath=cls.FUSION_HEAD_NAME,
                fusion_head_sha256=cls._sha256_file(fusion_path),
                calibration_relpath=cls.CALIBRATION_NAME,
                calibration_sha256=cls._sha256_file(cal_path),
                feature_version=feature_version,
                label_version=label_version,
                snapshot_id=snapshot_id,
                target_instruments=list(target_instruments),
                freqs=list(freqs),
                horizons=list(horizons),
                split_config=dict(split_config),
                sampling_manifest=dict(sampling_manifest),
                validation_summary=dict(validation_summary),
                input_data_version=dict(input_data_version or {}),
                created_at=datetime.now(UTC),
            )
            (tmp_dir / cls.MANIFEST_NAME).write_text(
                json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            # 加载回读 + 冒烟测试
            smoke_agent = cls(tmp_dir, verify_checksum=True)
            smoke_snap = UnifiedFeatureSnapshot(
                snapshot_key=f"smoke|{version_id}",
                instrument_id=target_instruments[0] if target_instruments else "XAUUSD",
                decision_at=datetime.now(UTC),
                feature_version=feature_version,
                available_at=datetime.now(UTC),
                features={},
                missing_mask={"target": False},
            )
            smoke_resp = smoke_agent.predict_unified(smoke_snap)
            if not smoke_resp.forecasts:
                raise ValueError("黄金联合模型发布前冒烟测试失败：无可用预测输出")

            if output_dir.exists():
                raise FileExistsError(f"正式版本目录已存在，拒绝覆盖既有产物：{output_dir}")
            try:
                tmp_dir.rename(output_dir)
            except OSError as exc:
                if output_dir.exists():
                    raise FileExistsError(f"正式版本目录已存在，拒绝覆盖既有产物：{output_dir}") from exc
                raise
            return manifest
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
