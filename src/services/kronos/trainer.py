"""Kronos 多周期 K 线训练器：Walk-Forward 滚动评估、可选主干微调与多持有期收益校准。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from uuid import uuid4

import numpy as np

from src.agents.kronos import KronosAgent
from src.commons.logging import LogManager
from src.contracts.domains.kronos import (
    KronosDatasetManifest,
    KronosExperimentRecord,
    KronosFinetuneSummary,
)
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.exceptions import KronosDatasetError
from src.contracts.schemas.kronos import KronosTrainReport, KronosTrainRequest
from src.contracts.schemas.model import WalkForwardFoldReport
from src.repositories.kronos_experiment import KronosExperimentRepository
from src.services.kronos.dataset_builder import KronosDatasetBuilder

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class KronosTrainer:
    """对多周期 Kronos 数据集执行严格时序切分、可选微调、多持有期校准与实验登记。"""

    _FINETUNE_POOL_RATIO: ClassVar[float] = 0.5
    _FINETUNE_TRAIN_RATIO: ClassVar[float] = 0.8

    def __init__(
        self,
        builder: KronosDatasetBuilder,
        kronos_agent: KronosAgent,
        experiment_repo: KronosExperimentRepository,
        experiment_dir: Path,
        *,
        agent_factory: Callable[[Path | None], KronosAgent] | None = None,
    ) -> None:
        self._builder = builder
        self._agent = kronos_agent
        self._repo = experiment_repo
        self._experiment_dir = experiment_dir
        self._agent_factory = agent_factory

    @staticmethod
    def _utc(epoch: float) -> datetime:
        return datetime.fromtimestamp(float(epoch), UTC)

    def _create_isolated_agent(self, checkpoint_path: Path | None = None) -> KronosAgent:
        if self._agent_factory is not None:
            return self._agent_factory(checkpoint_path)
        return self._agent.clone_isolated(model_path=checkpoint_path)

    def _build_finetune_samples(
        self,
        arrays: dict[str, np.ndarray],
        indices: np.ndarray,
        context_length: int,
        pred_steps: int,
    ) -> list[tuple[list[list[float]], list[datetime]]]:
        samples: list[tuple[list[list[float]], list[datetime]]] = []
        times = arrays["times"]
        for raw_idx in indices:
            idx = int(raw_idx)
            start = idx - context_length + 1
            end = idx + pred_steps + 1
            if start < 0 or end > len(times):
                continue
            values = [
                [
                    float(arrays["open"][pos]),
                    float(arrays["high"][pos]),
                    float(arrays["low"][pos]),
                    float(arrays["close"][pos]),
                    float(arrays["volume"][pos]),
                    float(arrays["turnover"][pos]),
                ]
                for pos in range(start, end)
            ]
            stamps = [self._utc(float(times[pos])) for pos in range(start, end)]
            samples.append((values, stamps))
        return samples

    def extract_returns(
        self,
        arrays: dict[str, np.ndarray],
        manifest: KronosDatasetManifest,
        indices: np.ndarray,
        steps: int,
        *,
        agent: KronosAgent,
        seed: int = 42,
        sample_count: int = 8,
    ) -> np.ndarray:
        """对指定样本索引批量提取 Kronos 原始多步收益率预测。"""
        times = arrays["times"]
        ctx = manifest.context_length
        outputs: list[float] = []
        for raw_idx in indices:
            idx = int(raw_idx)
            start = max(0, idx - ctx + 1)
            values = [
                [
                    float(arrays["open"][pos]),
                    float(arrays["high"][pos]),
                    float(arrays["low"][pos]),
                    float(arrays["close"][pos]),
                    float(arrays["volume"][pos]),
                    float(arrays["turnover"][pos]),
                ]
                for pos in range(start, idx + 1)
            ]
            history = [self._utc(float(times[pos])) for pos in range(start, idx + 1)]
            if idx + steps < len(times):
                future = [self._utc(float(times[pos])) for pos in range(idx + 1, idx + steps + 1)]
            else:
                future = KronosAgent.build_future_timestamps(history[-1], manifest.freq, steps)
            raw_ret, _ = agent.forecast_return(values, history, future, seed=seed, sample_count=sample_count)
            outputs.append(float(raw_ret))
        return np.asarray(outputs, dtype=np.float64)

    def train_and_record(self, request: KronosTrainRequest, *, dataset_dir: Path) -> KronosTrainReport:
        """执行 Walk-Forward 滚动评估、可选主干微调、多持有期收益校准并登记实验。"""
        manifest, arrays = self._builder.load_dataset(dataset_dir)
        horizons = list(request.horizons or manifest.horizons)
        for horizon in horizons:
            if horizon not in manifest.horizons:
                raise KronosDatasetError(f"数据集中不包含持有期 {horizon.value}")

        run_id = f"kronos_{datetime.now(UTC):%Y%m%d%H%M%S}_{uuid4().hex[:8]}"
        staging_dir = self._experiment_dir / run_id
        staging_dir.mkdir(parents=True, exist_ok=True)

        times = arrays["times"]
        holdout_cutoff_pos = max(1, int(len(times) * (1.0 - request.holdout_ratio)))
        holdout_boundary = float(times[min(holdout_cutoff_pos, len(times) - 1)])
        holdout_start_at = self._utc(holdout_boundary) if request.holdout_ratio > 0 else None
        holdout_end_at = self._utc(float(times[-1])) if request.holdout_ratio > 0 else None

        finetune_summary = KronosFinetuneSummary()
        checkpoint_relpath: str | None = None
        finetune_cutoff_epoch: float | None = None
        eval_agent = self._create_isolated_agent(None)

        if request.train_mode == "backbone_finetune":
            if request.finetune_horizon is not None:
                if request.finetune_horizon not in horizons:
                    raise KronosDatasetError(
                        f"主干微调目标持有期 {request.finetune_horizon.value} 不在本次训练持有期列表中"
                    )
                primary_horizon = request.finetune_horizon
            else:
                primary_horizon = HoldingPeriod.W1 if HoldingPeriod.W1 in horizons else horizons[0]
            steps = manifest.horizon_steps[primary_horizon.value]
            h_idx = arrays[f"idx_{primary_horizon.value}"]
            h_end = arrays[f"label_end_{primary_horizon.value}"]
            pool_mask = (h_end <= holdout_boundary) if request.holdout_ratio > 0 else np.ones(len(h_idx), dtype=bool)
            ft_pool_idx = h_idx[pool_mask]
            ft_pool_end = h_end[pool_mask]
            # 仅在训练池前段微调主干，为后段滚动评估与收益校准保留严格样本外区间
            ft_pool_count = int(len(ft_pool_idx) * self._FINETUNE_POOL_RATIO)
            ft_idx = ft_pool_idx[:ft_pool_count]
            ft_end = ft_pool_end[:ft_pool_count]
            if request.max_samples is not None and len(ft_idx) > request.max_samples:
                picked = np.linspace(0, len(ft_idx) - 1, request.max_samples, dtype=np.int64)
                ft_idx = ft_idx[picked]
                ft_end = ft_end[picked]
            if len(ft_idx) < 2:
                raise KronosDatasetError("微调样本不足，无法划分训练集与验证集")
            split = max(1, int(len(ft_idx) * self._FINETUNE_TRAIN_RATIO))
            ft_train_idx = ft_idx[:split]
            # 在微调训练集与验证集之间施加 purge 清洗间隔，避免尾部标签与验证起点重叠
            ft_train_last_end = float(ft_end[split - 1])
            val_mask = times[ft_idx[split:]] > ft_train_last_end
            ft_val_idx = ft_idx[split:][val_mask]
            ft_val_end = ft_end[split:][val_mask]
            train_samples = self._build_finetune_samples(arrays, ft_train_idx, manifest.context_length, steps)
            val_samples = self._build_finetune_samples(arrays, ft_val_idx, manifest.context_length, steps)
            if not train_samples or not val_samples:
                raise KronosDatasetError("微调样本不足，无法划分训练集与验证集")
            finetune_cutoff_epoch = float(ft_val_end[-1])
            checkpoint_dir = staging_dir / "checkpoint"
            finetune_summary = eval_agent.finetune(
                train_samples,
                val_samples,
                output=checkpoint_dir,
                pred_steps=steps,
                epochs=request.finetune_epochs,
                lr=request.finetune_lr,
                batch_size=request.finetune_batch_size,
                weight_decay=request.finetune_weight_decay,
                grad_clip=request.finetune_grad_clip,
                seed=request.seed,
                use_lora=request.use_lora,
                lora_rank=request.lora_rank,
                lora_alpha=request.lora_alpha,
                lora_dropout=request.lora_dropout,
                lora_target_modules=request.lora_target_modules,
            ).model_copy(update={"finetune_horizon": primary_horizon})
            if finetune_summary.checkpoint_saved:
                checkpoint_relpath = "checkpoint"
                eval_agent = self._create_isolated_agent(checkpoint_dir)

        sample_counts: dict[str, int] = {}
        walk_forward_folds: dict[str, list[WalkForwardFoldReport]] = {}
        oos_summary: dict[str, dict[str, float]] = {}
        horizon_entries: dict[str, dict[str, Any]] = {}
        latest_calibrated_epoch = float(times[0])

        for horizon in horizons:
            key = horizon.value
            steps = manifest.horizon_steps[key]
            h_idx = arrays[f"idx_{key}"]
            h_label = arrays[f"label_{key}"]
            h_end = arrays[f"label_end_{key}"]
            keep = (h_end <= holdout_boundary) if request.holdout_ratio > 0 else np.ones(len(h_idx), dtype=bool)
            if finetune_cutoff_epoch is not None:
                # 校准与滚动评估仅使用严格晚于主干微调结束时刻的后段样本
                keep = keep & (times[h_idx] > finetune_cutoff_epoch)
            pool_idx = h_idx[keep]
            pool_label = h_label[keep]
            pool_end = h_end[keep]
            if request.max_samples is not None and len(pool_idx) > request.max_samples:
                picked = np.linspace(0, len(pool_idx) - 1, request.max_samples, dtype=np.int64)
                pool_idx = pool_idx[picked]
                pool_label = pool_label[picked]
                pool_end = pool_end[picked]
            if len(pool_idx) < 6:
                raise KronosDatasetError(f"持有期 {key} 训练池样本不足（{len(pool_idx)} 条），至少需要 6 条")
            sample_counts[key] = len(pool_idx)

            raw_preds = self.extract_returns(
                arrays,
                manifest,
                pool_idx,
                steps,
                agent=eval_agent,
                seed=request.seed,
                sample_count=request.sample_count,
            )

            fold_reports: list[WalkForwardFoldReport] = []
            fold_size = max(2, len(pool_idx) // (request.n_splits + 1))
            for fold_no in range(request.n_splits):
                train_end = fold_size * (fold_no + 1)
                val_end = min(len(pool_idx), train_end + fold_size)
                if train_end < 3 or val_end - train_end < 2:
                    continue
                val_start_epoch = float(times[pool_idx[train_end]])
                # 裁剪训练窗仅保留在验证起始决策时刻之前已实现标签的样本，避免前视泄漏
                train_keep = pool_end[:train_end] < val_start_epoch
                purged_train_count = int(train_keep.sum())
                if purged_train_count < 3:
                    continue
                purged_idx = pool_idx[:train_end][train_keep]
                purged_end = pool_end[:train_end][train_keep]
                entry = KronosAgent.fit_calibration_entry(
                    predicted_returns=raw_preds[:train_end][train_keep],
                    actual_returns=pool_label[:train_end][train_keep],
                    confidence_level=request.confidence_level,
                    steps=steps,
                    trained_until=self._utc(float(times[purged_idx[-1]])),
                    calibrated_until=self._utc(float(purged_end.max())),
                )
                calibrated = [
                    eval_agent.calibrate_return(float(val), horizon, entry=entry)
                    for val in raw_preds[train_end:val_end]
                ]
                cal_preds = np.asarray([pred.expected_net_return for pred in calibrated], dtype=np.float64)
                win_probs = np.asarray([pred.win_probability for pred in calibrated], dtype=np.float64)
                lcb_preds = np.asarray([pred.net_return_lcb for pred in calibrated], dtype=np.float64)
                val_actual = pool_label[train_end:val_end]
                fold_reports.append(
                    WalkForwardFoldReport(
                        fold_index=fold_no + 1,
                        train_count=purged_train_count,
                        test_count=int(val_end - train_end),
                        test_start_at=self._utc(val_start_epoch),
                        test_end_at=self._utc(float(times[pool_idx[val_end - 1]])),
                        mae=round(float(np.mean(np.abs(cal_preds - val_actual))), 6),
                        directional_accuracy=round(float(np.mean((cal_preds > 0) == (val_actual > 0))), 4),
                        brier_score=round(float(np.mean((win_probs - (val_actual > 0)) ** 2)), 6),
                        lcb_coverage=round(float(np.mean(val_actual >= lcb_preds)), 4),
                        mean_predicted_return=round(float(np.mean(cal_preds)), 6),
                        mean_actual_return=round(float(np.mean(val_actual)), 6),
                    )
                )
            walk_forward_folds[key] = fold_reports
            if fold_reports:
                oos_summary[key] = {
                    "mean_mae": round(float(np.mean([f.mae for f in fold_reports])), 6),
                    "mean_directional_accuracy": round(
                        float(np.mean([f.directional_accuracy for f in fold_reports])), 4
                    ),
                    "mean_lcb_coverage": round(float(np.mean([f.lcb_coverage for f in fold_reports])), 4),
                }

            cal_start = max(0, int(len(pool_idx) * 0.2)) if len(pool_idx) >= 10 else 0
            cal_end_epoch = float(pool_end[-1])
            latest_calibrated_epoch = max(latest_calibrated_epoch, cal_end_epoch)
            horizon_entries[key] = KronosAgent.fit_calibration_entry(
                predicted_returns=raw_preds[cal_start:],
                actual_returns=pool_label[cal_start:],
                confidence_level=request.confidence_level,
                steps=steps,
                trained_until=self._utc(float(times[pool_idx[-1]])),
                calibrated_until=self._utc(cal_end_epoch),
            )

        active_assets = self._repo.get_active_assets()
        assets_payload: dict[str, Any] = (
            active_assets.model_dump(mode="json", exclude_none=True) if active_assets is not None else {}
        )
        if not assets_payload.get("source"):
            assets_payload["source"] = str(self._repo.upstream_source_dir)

        artifact_manifest: dict[str, Any] = {
            "run_id": run_id,
            "experiment_name": request.experiment_name,
            "dataset_id": manifest.dataset_id,
            "product_code": manifest.product_code,
            "freq": manifest.freq,
            "kline_source": manifest.kline_source,
            "context_length": manifest.context_length,
            "spread_pct": manifest.spread_pct,
            "buy_fee_rate": manifest.buy_fee_rate,
            "sell_fee_rate": manifest.sell_fee_rate,
            "train_mode": request.train_mode,
            "seed": request.seed,
            "sample_count": request.sample_count,
            "calibrated_until": self._utc(latest_calibrated_epoch).isoformat(),
            "checkpoint": checkpoint_relpath,
            "assets": assets_payload,
            "horizons": horizon_entries,
        }
        KronosAgent.save_artifact(staging_dir, manifest=artifact_manifest)

        record = KronosExperimentRecord(
            experiment_name=request.experiment_name,
            run_id=run_id,
            dataset_id=manifest.dataset_id,
            dataset_dir=manifest.dataset_dir,
            product_code=manifest.product_code,
            freq=manifest.freq,
            train_mode=request.train_mode,
            context_length=manifest.context_length,
            horizons=horizons,
            holdout_ratio=request.holdout_ratio,
            holdout_start_at=holdout_start_at,
            holdout_end_at=holdout_end_at,
            oos_summary=oos_summary,
            finetune_summary=finetune_summary,
            staging_dir=str(staging_dir.resolve()),
            exported_model_dir=None,
            created_at=datetime.now(UTC),
        )
        self._repo.append(record)
        model_info = KronosAgent(
            is_enabled=True,
            model_dir=staging_dir,
            manifest=artifact_manifest,
            context_length=manifest.context_length,
        ).get_model_info()
        return KronosTrainReport(
            experiment=record,
            sample_counts=sample_counts,
            walk_forward_folds=walk_forward_folds,
            trained_model_info=model_info,
        )
