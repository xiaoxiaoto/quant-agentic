"""Qlib 离线量化研究编排服务：数据导出、表达式因子评估、滚动训练与实验管理。"""

from __future__ import annotations

import math
import operator
import statistics
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
from scipy.stats import spearmanr

from src.agents.qlib import QlibAgent
from src.contracts.domains.product import FeeRule
from src.contracts.domains.qlib import (
    QlibExperimentRecord,
    QlibFactorMetric,
    QlibFactorPreset,
    QlibLabelMode,
    QlibModelFrequency,
    QlibWindowMode,
)
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.exceptions import QlibDatasetError
from src.contracts.schemas.model import WalkForwardFoldReport
from src.contracts.schemas.qlib import (
    QlibExportReport,
    QlibExportRequest,
    QlibFactorEvaluateReport,
    QlibFactorEvaluateRequest,
    QlibStatusResponse,
    QlibTrainReport,
    QlibTrainRequest,
)
from src.repositories.qlib_experiment import QlibExperimentRepository
from src.services.qlib.dataset_builder import QlibDatasetBuilder
from src.services.qlib.factor_library import QlibFactorLibrary
from src.services.qlib.runtime_bridge import QlibRuntimeBridge
from src.services.qlib.trainer import QlibTrainer


class QlibPipelineService:
    """编排 Qlib 数据导出、因子评估、Purged Walk-Forward 训练、校准导出与实验登记。"""

    def __init__(
        self,
        *,
        exporter: QlibDatasetBuilder,
        bridge: QlibRuntimeBridge,
        provider_uri: Path,
        experiment_dir: Path,
        fee_rule: FeeRule,
        trainer: QlibTrainer | None = None,
        experiment_repo: QlibExperimentRepository | None = None,
        qlib_enabled: bool = False,
        predictor_backend: str = "auto",
        external_provider_uri: Path | None = None,
        active_model_dir: str | None = None,
    ) -> None:
        self._exporter = exporter
        self._bridge = bridge
        self.trainer = trainer or QlibTrainer()
        self._provider_uri = provider_uri
        self._experiment_dir = experiment_dir
        self._experiment_repo = experiment_repo or QlibExperimentRepository(experiment_dir)
        self._fee_rule = fee_rule
        self._qlib_enabled = qlib_enabled
        self._predictor_backend = predictor_backend
        self._external_provider_uri = external_provider_uri
        self._active_model_dir = active_model_dir

    def _resolve_provider_uri(
        self,
        source_type: Literal["local_sqlite", "external_qlib"],
        override_uri: str | None,
    ) -> Path:
        if override_uri is not None:
            path = Path(override_uri)
        elif source_type == "external_qlib":
            if self._external_provider_uri is None:
                raise QlibDatasetError("未配置外部 Qlib 数据源路径（QLIB_EXTERNAL_PROVIDER_URI）")
            path = self._external_provider_uri
        else:
            path = self._provider_uri
        with self._exporter.get_target_lock(path):
            if not path.exists():
                raise QlibDatasetError(f"Qlib 数据集目录不存在：{path}")
        return path

    def _resolve_instruments(
        self,
        provider_uri: Path,
        source_type: Literal["local_sqlite", "external_qlib"],
        requested: list[str] | None,
    ) -> list[str]:
        if requested:
            return list(dict.fromkeys(item.strip() for item in requested if item.strip()))
        manifest = self._exporter.inspect_dataset(provider_uri, source_type=source_type)
        if manifest is None or not manifest.instruments:
            raise QlibDatasetError(f"无法从数据目录 {provider_uri} 解析可用标的列表")
        return manifest.instruments

    @staticmethod
    def _coerce_utc_datetime(raw_ts: Any) -> datetime:
        if hasattr(raw_ts, "to_pydatetime"):
            dt = raw_ts.to_pydatetime()
        elif isinstance(raw_ts, datetime):
            dt = raw_ts
        else:
            dt = datetime.fromisoformat(str(raw_ts))
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @classmethod
    def _extract_matrix_rows(
        cls,
        frame: Any,
        *,
        feature_count: int,
        label_end_by_entry: dict[datetime, datetime],
    ) -> list[tuple[datetime, datetime, np.ndarray, float]]:
        """仅保留标签在请求截止时间内结束的有效训练样本。"""
        values = np.asarray(frame.to_numpy(dtype=np.float64), dtype=np.float64)
        rows: list[tuple[datetime, datetime, np.ndarray, float]] = []
        for key, row in zip(frame.index, values, strict=True):
            entry_dt = cls._coerce_utc_datetime(key[1] if isinstance(key, tuple) else key)
            label_end = label_end_by_entry.get(entry_dt)
            label = float(row[feature_count])
            feats = row[:feature_count]
            if label_end is not None and math.isfinite(label) and label > -1.0 and np.any(np.isfinite(feats)):
                rows.append((entry_dt, label_end, feats, label))
        rows.sort(key=operator.itemgetter(0))
        return rows

    @staticmethod
    def _default_minute_train_window(freq: QlibModelFrequency, horizon: HoldingPeriod) -> int | None:
        """计算分钟级频率的默认滚动训练窗口长度，非分钟频率返回 None。"""
        if not freq.endswith("min"):
            return None
        return min(5_000, 2 * QlibFactorLibrary.horizon_steps(horizon, freq) + 240)

    @staticmethod
    def _bar_minutes(freq: QlibModelFrequency) -> int | None:
        """返回日内 K 线周期对应的分钟跨度，日频返回 None。"""
        if freq == "1h":
            return 60
        if freq.endswith("min"):
            return int(freq[:-3])
        return None

    @staticmethod
    def _is_date_only(raw_time: str) -> bool:
        """判断时间字符串是否为不含时刻与时区的纯日期格式。"""
        try:
            date.fromisoformat(raw_time)
        except ValueError:
            return False
        return True

    @classmethod
    def _normalize_query_time(
        cls,
        raw_time: str | None,
        *,
        freq: QlibModelFrequency,
        is_end: bool,
    ) -> str | None:
        """将起止时间统一转换为与 Qlib tz-naive UTC 日历一致的无时区字符串。"""
        if raw_time is None:
            return None
        cleaned = raw_time.strip()
        if not cleaned:
            return None
        dt = cls._coerce_utc_datetime(cleaned)
        date_only = cls._is_date_only(cleaned)
        bar_minutes = cls._bar_minutes(freq)
        if is_end and bar_minutes is not None:
            # 日内周期在 Qlib 中以开盘时刻索引；纯日期扩展至日末最后一根，显式时刻回退一根 K 线防前视泄漏
            if date_only:
                dt += timedelta(days=1)
            return (dt - timedelta(minutes=bar_minutes)).strftime("%Y-%m-%d %H:%M:%S")
        if freq == "day" and date_only:
            return dt.strftime("%Y-%m-%d")
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    def _fetch_labeled_features(
        self,
        *,
        provider_uri: Path,
        instruments: list[str],
        expressions: list[str],
        freq: QlibModelFrequency,
        horizon: HoldingPeriod,
        start_time: str | None,
        end_time: str | None,
    ) -> tuple[Any, dict[datetime, datetime]]:
        """按规范化起止时间加载特征矩阵与标签到期时间映射，未指定起点时对分钟线自动截断近期回看窗口。"""
        step = QlibFactorLibrary.horizon_steps(horizon, freq)
        start_time = self._normalize_query_time(start_time, freq=freq, is_end=False)
        end_time = self._normalize_query_time(end_time, freq=freq, is_end=True)
        with self._bridge.dataset_lock():
            calendar = self._bridge.fetch_calendar(
                provider_uri=provider_uri,
                freq=freq,
                start_time=start_time,
                end_time=end_time,
                experiment_dir=self._experiment_dir,
            )
            if freq.endswith("min") and start_time is None:
                # 为训练、校准和样本外评估留足跨窗口标签剔除后的数据。
                lookback = max(3_000, 12 * step)
                if len(calendar) > lookback:
                    calendar = calendar[-lookback:]
                    start_time = str(calendar[0])
            frame = self._bridge.fetch_features(
                provider_uri=provider_uri,
                instruments=instruments,
                expressions=expressions,
                freq=freq,
                start_time=start_time,
                end_time=end_time,
                experiment_dir=self._experiment_dir,
            )
        stamps = [self._coerce_utc_datetime(value) for value in calendar]
        return frame, dict(zip(stamps[:-step], stamps[step:], strict=True))

    def _append_experiment(self, record: QlibExperimentRecord) -> None:
        self._experiment_repo.append(record)

    def get_status(self) -> QlibStatusResponse:
        """返回 Qlib 运行时安装状态、本地/外部数据集清单及实验统计。"""
        local_ds = self._exporter.inspect_dataset(self._provider_uri, source_type="local_sqlite")
        external_ds = (
            self._exporter.inspect_dataset(self._external_provider_uri, source_type="external_qlib")
            if self._external_provider_uri is not None
            else None
        )
        return QlibStatusResponse(
            pyqlib_installed=self._bridge.is_available(),
            pyqlib_version=self._bridge.get_version(),
            qlib_enabled=self._qlib_enabled,
            predictor_backend=self._predictor_backend,
            provider_uri=str(self._provider_uri),
            external_provider_uri=str(self._external_provider_uri) if self._external_provider_uri else None,
            active_model_dir=self._active_model_dir,
            local_dataset=local_ds,
            external_dataset=external_ds,
            experiment_count=self._experiment_repo.count(),
        )

    def export_dataset(self, request: QlibExportRequest, *, target_dir: Path | None = None) -> QlibExportReport:
        """将本地 SQLite 历史行情导出为标准 Qlib 二进制目录。"""
        resolved_dir = target_dir or (Path(request.output_dir) if request.output_dir else self._provider_uri)
        return self._exporter.export_local_dataset(
            request,
            target_dir=resolved_dir,
            swap_lock=self._bridge.dataset_lock(),
            on_swapped=lambda: self._bridge.invalidate(resolved_dir),
        )

    def evaluate_factors(
        self,
        request: QlibFactorEvaluateRequest,
        *,
        provider_uri_override: Path | None = None,
    ) -> QlibFactorEvaluateReport:
        """调用 Qlib 表达式引擎评估各因子对扣费净收益标签的 IC、RankIC 与覆盖率。"""
        provider_uri = provider_uri_override or self._resolve_provider_uri(request.source_type, request.provider_uri)
        instruments = self._resolve_instruments(provider_uri, request.source_type, request.instruments)
        specs = QlibFactorLibrary.get_factors(
            request.factor_preset,
            freq=request.freq,
            custom_expressions=request.custom_expressions,
        )
        label_expr = QlibFactorLibrary.build_net_return_label_expression(
            horizon=request.horizon,
            freq=request.freq,
            fee_rule=self._fee_rule,
            source_type=request.source_type,
            label_mode=request.label_mode,
        )
        expressions = [spec.expression for spec in specs] + [label_expr]
        frame, label_end_by_entry = self._fetch_labeled_features(
            provider_uri=provider_uri,
            instruments=instruments,
            expressions=expressions,
            freq=request.freq,
            start_time=request.start_time,
            end_time=request.end_time,
            horizon=request.horizon,
        )
        if hasattr(frame, "index") and getattr(frame.index, "names", None) and "datetime" in frame.index.names:
            frame = frame.sort_index(level="datetime")
        values = np.asarray(frame.to_numpy(dtype=np.float64), dtype=np.float64)
        total_rows = len(values)
        labels = values[:, -1] if total_rows > 0 else np.array([], dtype=np.float64)

        label_in_range = np.array(
            [
                self._coerce_utc_datetime(key[1] if isinstance(key, tuple) else key) in label_end_by_entry
                for key in frame.index
            ],
            dtype=bool,
        )
        metrics: list[QlibFactorMetric] = []
        for idx, spec in enumerate(specs):
            col = values[:, idx] if total_rows > 0 else np.array([], dtype=np.float64)
            valid_mask = label_in_range & np.isfinite(col) & np.isfinite(labels)
            valid_count = int(np.sum(valid_mask))
            coverage = round(valid_count / total_rows, 4) if total_rows > 0 else 0.0
            ic_val: float | None = None
            rank_ic_val: float | None = None
            icir_val: float | None = None
            if valid_count >= 5:
                x = col[valid_mask]
                y = labels[valid_mask]
                if float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12:
                    corr = float(np.corrcoef(x, y)[0, 1])
                    if math.isfinite(corr):
                        ic_val = round(corr, 6)
                    spearman_res: Any = spearmanr(x, y)
                    sp_corr = float(getattr(spearman_res, "statistic", spearman_res[0]))
                    if math.isfinite(sp_corr):
                        rank_ic_val = round(sp_corr, 6)
                    # 按时间顺序切分 5 段计算分段 IC 均值/标准差作为 ICIR
                    chunks = np.array_split(np.column_stack([x, y]), min(5, max(1, valid_count // 10)))
                    chunk_ics: list[float] = []
                    for chunk in chunks:
                        if (
                            len(chunk) >= 3
                            and float(np.std(chunk[:, 0])) > 1e-12
                            and float(np.std(chunk[:, 1])) > 1e-12
                        ):
                            c = float(np.corrcoef(chunk[:, 0], chunk[:, 1])[0, 1])
                            if math.isfinite(c):
                                chunk_ics.append(c)
                    if len(chunk_ics) >= 2:
                        ic_std = statistics.stdev(chunk_ics)
                        if ic_std > 1e-12:
                            icir_val = round(statistics.mean(chunk_ics) / ic_std, 4)
            metrics.append(
                QlibFactorMetric(
                    factor_name=spec.name,
                    description=spec.description,
                    expression=spec.expression,
                    sample_count=valid_count,
                    coverage_ratio=coverage,
                    ic=ic_val,
                    rank_ic=rank_ic_val,
                    icir=icir_val,
                )
            )

        return QlibFactorEvaluateReport(
            source_type=request.source_type,
            provider_uri=str(provider_uri),
            freq=request.freq,
            horizon=request.horizon,
            factor_preset=request.factor_preset,
            instruments=instruments,
            metrics=metrics,
        )

    def train_and_record(
        self,
        request: QlibTrainRequest,
        *,
        provider_uri_override: Path | None = None,
        output_model_dir_override: Path | None = None,
    ) -> QlibTrainReport:
        """执行 Qlib 特征提取、Purged Walk-Forward 验证、概率/LCB 校准与实验记录。"""
        provider_uri = provider_uri_override or self._resolve_provider_uri(request.source_type, request.provider_uri)
        instruments = self._resolve_instruments(provider_uri, request.source_type, request.instruments)
        specs = QlibFactorLibrary.get_factors(
            request.factor_preset,
            freq=request.freq,
            custom_expressions=request.custom_expressions,
        )
        feature_names = [spec.name for spec in specs]
        serving_compatible = request.source_type == "local_sqlite" and request.factor_preset == "gold_core"

        sample_counts: dict[str, int] = {}
        folds_by_horizon: dict[str, list[WalkForwardFoldReport]] = {}
        oos_summary: dict[str, dict[str, float]] = {}
        calibrated_entries: dict[str, dict[str, Any]] = {}
        calibration_errors: dict[str, str] = {}

        deduped_horizons = list(dict.fromkeys(request.horizons))
        for horizon in deduped_horizons:
            label_expr = QlibFactorLibrary.build_net_return_label_expression(
                horizon=horizon,
                freq=request.freq,
                fee_rule=self._fee_rule,
                source_type=request.source_type,
                spread_pct=request.spread_pct,
                label_mode=request.label_mode,
            )
            frame, label_end_by_entry = self._fetch_labeled_features(
                provider_uri=provider_uri,
                instruments=instruments,
                expressions=[spec.expression for spec in specs] + [label_expr],
                freq=request.freq,
                start_time=request.start_time,
                end_time=request.end_time,
                horizon=horizon,
            )
            rows = self._extract_matrix_rows(
                frame,
                feature_count=len(feature_names),
                label_end_by_entry=label_end_by_entry,
            )
            train_window = request.train_window_bars or self._default_minute_train_window(request.freq, horizon)
            sample_counts[horizon.value] = len(rows)
            folds, summary, _oos_preds = self.trainer.walk_forward_horizon(
                rows,
                feature_names=feature_names,
                model_type=request.model_type,
                n_splits=request.n_splits,
                num_boost_round=request.num_boost_round,
                confidence_level=request.confidence_level,
                window_mode=request.window_mode,
                train_window_bars=train_window,
                step_bars=request.step_bars,
                use_robust_zscore=request.use_robust_zscore,
                lgb_learning_rate=request.lgb_learning_rate,
                lgb_max_depth=request.lgb_max_depth,
                lgb_num_leaves=request.lgb_num_leaves,
                lgb_min_data_in_leaf=request.lgb_min_data_in_leaf,
                lgb_reg_alpha=request.lgb_reg_alpha,
                lgb_reg_lambda=request.lgb_reg_lambda,
                lgb_feature_fraction=request.lgb_feature_fraction,
                lgb_bagging_fraction=request.lgb_bagging_fraction,
                ridge_alpha=request.ridge_alpha,
            )
            folds_by_horizon[horizon.value] = folds
            if summary:
                oos_summary[horizon.value] = summary

            if output_model_dir_override is not None or request.output_model_dir is not None:
                fit_rows = rows[-train_window:] if request.window_mode == "rolling" and train_window else rows
                fit_kwargs: dict[str, Any] = {
                    "feature_names": feature_names,
                    "model_type": request.model_type,
                    "num_boost_round": request.num_boost_round,
                    "confidence_level": request.confidence_level,
                    "use_robust_zscore": request.use_robust_zscore,
                    "lgb_learning_rate": request.lgb_learning_rate,
                    "lgb_max_depth": request.lgb_max_depth,
                    "lgb_num_leaves": request.lgb_num_leaves,
                    "lgb_min_data_in_leaf": request.lgb_min_data_in_leaf,
                    "lgb_reg_alpha": request.lgb_reg_alpha,
                    "lgb_reg_lambda": request.lgb_reg_lambda,
                    "lgb_feature_fraction": request.lgb_feature_fraction,
                    "lgb_bagging_fraction": request.lgb_bagging_fraction,
                    "ridge_alpha": request.ridge_alpha,
                }
                try:
                    try:
                        calibrated_entries[horizon.value] = self.trainer.fit_and_calibrate_window(
                            fit_rows, **fit_kwargs
                        )
                    except ValueError:
                        # 滚动窗口过短或近期样本单边时，回退到全部样本重新拟合与校准
                        if len(fit_rows) >= len(rows):
                            raise
                        calibrated_entries[horizon.value] = self.trainer.fit_and_calibrate_window(rows, **fit_kwargs)
                except ValueError as exc:
                    # 单一持有期样本单边（如净收益标签全部亏损）时跳过该持有期，避免拖垮整体训练
                    calibration_errors[horizon.value] = str(exc)

        if calibration_errors and not calibrated_entries:
            detail = "；".join(f"{h}: {msg}" for h, msg in calibration_errors.items())
            raise ValueError(f"所有持有期均无法完成校准 —— {detail}")

        run_id = f"qlib_{uuid4().hex[:12]}"
        flat_metrics = {f"{h}_{k}": v for h, m in oos_summary.items() for k, v in m.items()}
        recorder_id = self._bridge.log_recorder_metrics(
            experiment_name=request.experiment_name,
            params={
                "source_type": request.source_type,
                "model_type": request.model_type,
                "factor_preset": request.factor_preset,
                "freq": request.freq,
                "horizons": ",".join(h.value for h in deduped_horizons),
            },
            metrics=flat_metrics,
        )

        trained_model_info: dict[str, object] | None = None
        model_dir_str: str | None = None
        target_model_dir = output_model_dir_override or (
            Path(request.output_model_dir) if request.output_model_dir else None
        )
        if target_model_dir is not None:
            saved_dir = QlibAgent.save_artifact(
                target_model_dir,
                model_type=request.model_type,
                features=feature_names,
                horizons=calibrated_entries,
                experiment_name=request.experiment_name,
                run_id=run_id,
                source_type=request.source_type,
                factor_preset=request.factor_preset,
                serving_compatible=serving_compatible,
            )
            model_dir_str = str(saved_dir)
            if serving_compatible:
                trained_model_info = QlibAgent(saved_dir).get_model_info()
            else:
                trained_model_info = {
                    "model_version": "qlib_v1",
                    "model_type": request.model_type,
                    "serving_compatible": False,
                    "run_id": run_id,
                    "horizons": list(calibrated_entries.keys()),
                }

        record = QlibExperimentRecord(
            experiment_name=request.experiment_name,
            run_id=run_id,
            source_type=request.source_type,
            provider_uri=str(provider_uri),
            model_type=request.model_type,
            factor_preset=request.factor_preset,
            instruments=instruments,
            freq=request.freq,
            horizons=deduped_horizons,
            serving_compatible=serving_compatible,
            oos_summary=oos_summary,
            model_output_dir=model_dir_str,
            qlib_recorder_id=recorder_id,
            created_at=datetime.now(UTC),
        )
        self._append_experiment(record)
        return QlibTrainReport(
            experiment=record,
            sample_counts=sample_counts,
            walk_forward_folds=folds_by_horizon,
            trained_model_info=trained_model_info,
        )

    def run_rolling_predictions(
        self,
        *,
        source_type: Literal["local_sqlite", "external_qlib"],
        provider_uri_override: Path | None,
        provider_uri_raw: str | None,
        instrument: str,
        freq: QlibModelFrequency,
        horizon: HoldingPeriod,
        factor_preset: QlibFactorPreset,
        label_mode: QlibLabelMode,
        custom_expressions: dict[str, str],
        model_type: Literal["lgb", "linear"],
        window_mode: QlibWindowMode,
        train_window_bars: int | None,
        step_bars: int | None,
        use_robust_zscore: bool,
        n_splits: int,
        num_boost_round: int,
        lgb_learning_rate: float = 0.05,
        lgb_max_depth: int = 4,
        lgb_num_leaves: int = 12,
        lgb_min_data_in_leaf: int = 5,
        lgb_reg_alpha: float = 0.0,
        lgb_reg_lambda: float = 1.0,
        lgb_feature_fraction: float = 0.8,
        lgb_bagging_fraction: float = 0.8,
        ridge_alpha: float = 1.0,
        confidence_level: float = 0.9,
        spread_pct: float = 0.002,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> tuple[
        Path,
        list[WalkForwardFoldReport],
        list[tuple[datetime, float, float, float, float]],
        dict[datetime, float],
        dict[datetime, tuple[float, float, float, float]],
    ]:
        """运行单标的滚动样本外预测并返回逐期预测序列、收盘价及 OHLC K 线映射（供单标的择时回测消费）。"""
        provider_uri = provider_uri_override or self._resolve_provider_uri(source_type, provider_uri_raw)
        specs = QlibFactorLibrary.get_factors(factor_preset, freq=freq, custom_expressions=custom_expressions)
        feature_names = [spec.name for spec in specs]
        label_expr = QlibFactorLibrary.build_net_return_label_expression(
            horizon=horizon,
            freq=freq,
            fee_rule=self._fee_rule,
            source_type=source_type,
            spread_pct=spread_pct,
            label_mode=label_mode,
        )
        frame, label_end_by_entry = self._fetch_labeled_features(
            provider_uri=provider_uri,
            instruments=[instrument],
            expressions=[spec.expression for spec in specs] + [label_expr, "$open", "$high", "$low", "$close"],
            freq=freq,
            start_time=start_time,
            end_time=end_time,
            horizon=horizon,
        )
        values = np.asarray(frame.to_numpy(dtype=np.float64), dtype=np.float64)
        n_cols = values.shape[1] if values.ndim == 2 else 0
        has_ohlc_cols = n_cols >= len(feature_names) + 5
        closes_by_dt: dict[datetime, float] = {}
        ohlc_by_dt: dict[datetime, tuple[float, float, float, float]] = {}
        for idx in range(len(values)):
            key = frame.index[idx]
            raw_dt = key[1] if isinstance(key, tuple) and len(key) >= 2 else key
            dt = self._coerce_utc_datetime(raw_dt)
            close_val = float(values[idx, -1])
            if math.isfinite(close_val) and close_val > 0:
                closes_by_dt[dt] = close_val
                if has_ohlc_cols:
                    open_val = float(values[idx, -4])
                    high_val = float(values[idx, -3])
                    low_val = float(values[idx, -2])
                    o = open_val if math.isfinite(open_val) and open_val > 0 else close_val
                    h = max(high_val if math.isfinite(high_val) and high_val > 0 else close_val, o, close_val)
                    low = min(low_val if math.isfinite(low_val) and low_val > 0 else close_val, o, close_val)
                    ohlc_by_dt[dt] = (o, h, low, close_val)
                else:
                    ohlc_by_dt[dt] = (close_val, close_val, close_val, close_val)

        feature_label_frame = frame.iloc[:, : len(feature_names) + 1]
        rows = self._extract_matrix_rows(
            feature_label_frame,
            feature_count=len(feature_names),
            label_end_by_entry=label_end_by_entry,
        )
        folds, _summary, oos_preds = self.trainer.walk_forward_horizon(
            rows,
            feature_names=feature_names,
            model_type=model_type,
            n_splits=n_splits,
            num_boost_round=num_boost_round,
            confidence_level=confidence_level,
            window_mode=window_mode,
            train_window_bars=train_window_bars or self._default_minute_train_window(freq, horizon),
            step_bars=step_bars,
            use_robust_zscore=use_robust_zscore,
            lgb_learning_rate=lgb_learning_rate,
            lgb_max_depth=lgb_max_depth,
            lgb_num_leaves=lgb_num_leaves,
            lgb_min_data_in_leaf=lgb_min_data_in_leaf,
            lgb_reg_alpha=lgb_reg_alpha,
            lgb_reg_lambda=lgb_reg_lambda,
            lgb_feature_fraction=lgb_feature_fraction,
            lgb_bagging_fraction=lgb_bagging_fraction,
            ridge_alpha=ridge_alpha,
        )
        return provider_uri, folds, oos_preds, closes_by_dt, ohlc_by_dt

    def fetch_latest_features(
        self,
        *,
        source_type: Literal["local_sqlite", "external_qlib"],
        provider_uri_override: Path | None,
        provider_uri_raw: str | None,
        instrument: str,
        freq: QlibModelFrequency,
        factor_preset: QlibFactorPreset,
        custom_expressions: dict[str, str] | None = None,
    ) -> tuple[datetime, float, dict[str, float | None]]:
        """从 Qlib 数据目录提取目标品种最新一期的特征快照与收盘价。"""
        provider_uri = provider_uri_override or self._resolve_provider_uri(source_type, provider_uri_raw)
        specs = QlibFactorLibrary.get_factors(factor_preset, freq=freq, custom_expressions=custom_expressions)
        start_time = None
        with self._bridge.dataset_lock():
            if freq.endswith("min"):
                calendar = self._bridge.fetch_calendar(
                    provider_uri=provider_uri, freq=freq, end_time=None, experiment_dir=self._experiment_dir
                )
                if calendar:
                    start_time = str(calendar[-min(64, len(calendar))])
            frame = self._bridge.fetch_features(
                provider_uri=provider_uri,
                instruments=[instrument],
                expressions=[spec.expression for spec in specs] + ["$close"],
                freq=freq,
                start_time=start_time,
                experiment_dir=self._experiment_dir,
            )
        values = np.asarray(frame.to_numpy(dtype=np.float64), dtype=np.float64)
        if len(values) == 0:
            raise QlibDatasetError(f"在 {provider_uri} 中未找到品种 {instrument} 的有效特征数据")
        for idx in range(len(values) - 1, -1, -1):
            close_val = float(values[idx, -1])
            if not math.isfinite(close_val) or close_val <= 0:
                continue
            key = frame.index[idx]
            raw_dt = key[1] if isinstance(key, tuple) and len(key) >= 2 else key
            as_of = self._coerce_utc_datetime(raw_dt)
            feature_map: dict[str, float | None] = {}
            for col_idx, spec in enumerate(specs):
                val = float(values[idx, col_idx])
                feature_map[spec.name] = val if math.isfinite(val) else None
            return as_of, close_val, feature_map
        raise QlibDatasetError(f"品种 {instrument} 缺少有效收盘价，无法生成信号")

    def list_experiments(self, *, limit: int = 50) -> list[QlibExperimentRecord]:
        """按创建时间倒序读取本地登记的 Qlib 实验记录。"""
        return self._experiment_repo.list_recent(limit=limit)

    def count_experiments(self) -> int:
        """返回本地登记的 Qlib 实验总数。"""
        return self._experiment_repo.count()
