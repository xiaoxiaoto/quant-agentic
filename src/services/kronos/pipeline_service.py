"""Kronos 多周期 K 线流水线门面：资产初始化、数据准备、训练、回测、导出、直接预测与实验管理。"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

from src.agents.kronos import KronosAgent
from src.clients.kronos_assets import KronosAssetsClient
from src.commons.logging import LogManager
from src.contracts.domains.kronos import KronosActiveAssets, KronosDatasetManifest, KronosExperimentRecord
from src.contracts.exceptions import KronosDatasetError
from src.contracts.schemas.kronos import (
    KronosBacktestReport,
    KronosBacktestRequest,
    KronosExportReport,
    KronosExportRequest,
    KronosForecastRequest,
    KronosForecastResponse,
    KronosFullPipelineReport,
    KronosFullPipelineRequest,
    KronosPrepareReport,
    KronosPrepareRequest,
    KronosStatusResponse,
    KronosTrainReport,
    KronosTrainRequest,
)
from src.repositories.kronos_experiment import KronosExperimentRepository
from src.services.kronos.backtest_engine import KronosBacktestEngine
from src.services.kronos.dataset_builder import KronosDatasetBuilder
from src.services.kronos.trainer import KronosTrainer

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class KronosPipelineService:
    """统一编排 Kronos 多周期 K 线研究全链路，与 TimesFMPipelineService 对称。"""

    _CHECKSUM_NAME: ClassVar[str] = KronosAgent.CHECKSUM_NAME

    def __init__(
        self,
        *,
        builder: KronosDatasetBuilder,
        trainer: KronosTrainer,
        backtest: KronosBacktestEngine,
        experiment_repo: KronosExperimentRepository,
        kronos_agent: KronosAgent,
        data_root: Path,
        dataset_dir: Path,
        experiment_dir: Path,
        kronos_enabled: bool = False,
        predictor_backend: str = "auto",
        active_model_dir: str | None = None,
        device: str = "auto",
        default_model_output_dir: Callable[[], Path] | None = None,
    ) -> None:
        self._builder = builder
        self._trainer = trainer
        self._backtest = backtest
        self._repo = experiment_repo
        self._agent = kronos_agent
        self._data_root = data_root
        self._dataset_dir = dataset_dir
        self._experiment_dir = experiment_dir
        self._kronos_enabled = kronos_enabled
        self._predictor_backend = predictor_backend
        self._active_model_dir = active_model_dir
        self._device = device
        self._default_model_output_dir = default_model_output_dir

    def _resolve(self, raw: str | None) -> Path | None:
        if raw is None:
            return None
        path = Path(raw)
        return path if path.is_absolute() else self._data_root / path

    def _latest_dataset(self) -> KronosDatasetManifest | None:
        if not self._dataset_dir.is_dir():
            return None
        candidates = sorted(
            (p for p in self._dataset_dir.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in candidates:
            manifest = self._builder.inspect_dataset(path)
            if manifest is not None:
                return manifest
        return None

    def _record_for(self, run_id: str | None) -> KronosExperimentRecord:
        record = self._repo.get_by_run_id(run_id) if run_id else next(iter(self._repo.list_recent(limit=1)), None)
        if record is None:
            raise KronosDatasetError("未找到可用的 Kronos 实验记录，请先执行训练")
        return record

    def _load_model_agent(self, model_dir: Path, *, exported: bool = False) -> KronosAgent:
        return KronosAgent.from_model_dir(
            model_dir,
            source=self._repo.upstream_source_dir,
            device=self._device,
            exported=exported,
            kline_loader=self._builder.load_pit_window,
        )

    def get_status(self) -> KronosStatusResponse:
        """返回 Kronos 多周期研究运行时状态总览。"""
        return KronosStatusResponse(
            kronos_enabled=self._kronos_enabled,
            predictor_backend=self._predictor_backend,
            active_model_dir=self._active_model_dir,
            assets_ready=self._repo.get_active_assets() is not None,
            dataset_dir=str(self._dataset_dir),
            experiment_dir=str(self._experiment_dir),
            experiment_count=self._repo.count(),
            latest_dataset=self._latest_dataset(),
        )

    def bootstrap(
        self,
        model_revision: str | None = None,
        tokenizer_revision: str | None = None,
        *,
        model_name: str,
    ) -> KronosActiveAssets:
        """下载并登记预训练权重与分词器；未指定 revision 时自动解析最新完整提交 SHA。"""
        resolved_model_revision = KronosAssetsClient.resolve_revision(model_name, model_revision)
        resolved_tokenizer_revision = KronosAssetsClient.resolve_revision(
            KronosAssetsClient.TOKENIZER,
            tokenizer_revision,
        )
        model, tokenizer = KronosAssetsClient.bootstrap(
            self._repo.upstream_source_dir,
            resolved_model_revision,
            resolved_tokenizer_revision,
            model_name=model_name,
        )
        record = KronosActiveAssets(
            source=str(self._repo.upstream_source_dir),
            model=str(model),
            model_name=model_name,
            tokenizer=str(tokenizer),
            model_revision=resolved_model_revision,
            tokenizer_revision=resolved_tokenizer_revision,
        )
        self._repo.save_active_assets(record)
        return record

    def prepare_dataset(self, request: KronosPrepareRequest) -> KronosPrepareReport:
        """从本地多周期 K 线按 PIT 构造 Kronos 数据集。"""
        target = self._resolve(request.output_dir)
        if target is None:
            stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
            target = self._dataset_dir / f"ds_{request.freq}_{stamp}_{uuid4().hex[:6]}"
        return self._builder.prepare_dataset(request, target_dir=target)

    def export_model(self, request: KronosExportRequest) -> KronosExportReport:
        """将暂存产物原子导出为不可变模型包，写入 SHA-256 校验文件并回读自检。"""
        record = self._record_for(request.run_id)
        if request.output_model_dir is None:
            if self._default_model_output_dir is None:
                raise KronosDatasetError("未指定模型导出目录")
            target = self._default_model_output_dir()
        else:
            target = self._resolve(request.output_model_dir) or Path(request.output_model_dir)
        if target.exists():
            if not target.is_dir() or any(target.iterdir()):
                raise KronosDatasetError("导出目录已存在非空内容或模型产物，请使用新的版本目录")
            target.rmdir()
        staging = Path(record.staging_dir)
        if not (staging / KronosAgent.MANIFEST_NAME).is_file():
            raise KronosDatasetError(f"暂存产物不存在：{staging}")
        manifest = KronosAgent.load_manifest(staging)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = target.parent / f".{target.name}.tmp_{uuid4().hex[:8]}"
        temp_dir.mkdir(parents=True, exist_ok=False)
        try:
            shutil.copy2(staging / KronosAgent.MANIFEST_NAME, temp_dir / KronosAgent.MANIFEST_NAME)
            checkpoint = staging / "checkpoint"
            if checkpoint.is_dir():
                shutil.copytree(checkpoint, temp_dir / "checkpoint")
            assets = manifest.get("assets", {})
            for key, dest_name in (("model", "pretrained"), ("tokenizer", "tokenizer")):
                raw_asset = assets.get(key)
                if isinstance(raw_asset, str) and Path(raw_asset).is_dir():
                    shutil.copytree(raw_asset, temp_dir / dest_name)
            files = {
                str(path.relative_to(temp_dir)): KronosAgent.sha256_file(path)
                for path in sorted(temp_dir.rglob("*"))
                if path.is_file() and path.name != self._CHECKSUM_NAME
            }
            (temp_dir / self._CHECKSUM_NAME).write_text(
                json.dumps(files, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            info = self._load_model_agent(temp_dir, exported=True).get_model_info()
            temp_dir.rename(target)
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        checksum_path = target / self._CHECKSUM_NAME
        self._repo.append(record.model_copy(update={"exported_model_dir": str(target)}))
        return KronosExportReport(
            run_id=record.run_id,
            output_model_dir=str(target),
            checksum_path=str(checksum_path),
            files=files,
            model_info=info,
            verified=True,
        )

    def train_and_record(self, request: KronosTrainRequest) -> KronosTrainReport:
        """训练、滚动评估并登记实验；指定输出目录时一步导出模型包。"""
        dataset_dir = self._resolve(request.dataset_dir)
        if dataset_dir is None:
            latest = self._latest_dataset()
            if latest is None:
                raise KronosDatasetError("未指定数据集目录且没有可用数据集，请先执行数据准备")
            dataset_dir = Path(latest.dataset_dir)
        logger.info("开始执行 Kronos 训练与实验登记 dataset_dir=%s", dataset_dir)
        report = self._trainer.train_and_record(request, dataset_dir=dataset_dir)
        if request.output_model_dir is not None:
            exported = self.export_model(
                KronosExportRequest(run_id=report.experiment.run_id, output_model_dir=request.output_model_dir)
            )
            report = report.model_copy(
                update={
                    "experiment": report.experiment.model_copy(update={"exported_model_dir": exported.output_model_dir})
                }
            )
        return report

    def run_backtest(self, request: KronosBacktestRequest) -> KronosBacktestReport:
        """执行严格样本外 PIT 回测。"""
        model_dir = self._resolve(request.model_dir)
        record: KronosExperimentRecord | None = None
        if model_dir is None:
            record = self._record_for(request.run_id)
            model_dir = Path(record.exported_model_dir or record.staging_dir)
        logger.info("开始执行 Kronos 样本外回测 run_id=%s model_dir=%s", request.run_id, model_dir)
        model = self._load_model_agent(model_dir)
        run_id = model.manifest.get("run_id")
        if request.run_id is not None and run_id is not None and request.run_id != run_id:
            raise KronosDatasetError("实验批次号与指定 Kronos 模型不一致")
        dataset_dir = self._resolve(request.dataset_dir)
        if dataset_dir is None:
            if record is None and isinstance(run_id, str):
                record = self._repo.get_by_run_id(run_id)
            if record is None or record.dataset_id != model.manifest.get("dataset_id"):
                raise KronosDatasetError("无法定位该模型的训练数据集，请显式指定回测数据集目录")
            dataset_dir = Path(record.dataset_dir)
        return self._backtest.run(request, model=model, dataset_dir=dataset_dir, run_id=run_id or request.run_id)

    def run_full_pipeline(self, request: KronosFullPipelineRequest) -> KronosFullPipelineReport:
        """串联数据准备、训练、样本外回测与可选导出。"""
        prepared = self.prepare_dataset(request.prepare)
        train_request = request.train.model_copy(
            update={"dataset_dir": prepared.manifest.dataset_dir, "output_model_dir": None}
        )
        trained = self.train_and_record(train_request)
        run_id = trained.experiment.run_id
        backtest_request = request.backtest.model_copy(
            update={"run_id": run_id, "model_dir": None, "dataset_dir": prepared.manifest.dataset_dir}
        )
        backtest = self.run_backtest(backtest_request)
        exported = (
            self.export_model(KronosExportRequest(run_id=run_id, output_model_dir=request.output_model_dir))
            if request.output_model_dir
            else None
        )
        return KronosFullPipelineReport(prepare=prepared, train=trained, backtest=backtest, export=exported)

    def forecast_klines(self, request: KronosForecastRequest) -> KronosForecastResponse:
        """对指定标的与周期的本地 K 线执行多步完整 OHLC 预测。"""
        as_of = request.as_of or datetime.now(UTC)
        bars = self._builder.load_pit_window(
            request.product_code,
            request.freq,
            as_of,
            request.lookback,
            source=request.kline_source,
        )
        if len(bars) < min(16, request.lookback):
            raise KronosDatasetError(
                f"标的 {request.product_code} 周期 {request.freq} 历史 K 线不足（{len(bars)} 根），无法预测"
            )
        model_dir = self._resolve(request.model_dir)
        agent = self._load_model_agent(model_dir) if model_dir is not None else self._agent
        values = [
            [
                float(bar.open_price),
                float(bar.high_price),
                float(bar.low_price),
                float(bar.close_price),
                float(bar.volume or 0.0),
                float(bar.turnover or 0.0),
            ]
            for bar in bars
        ]
        history = [bar.bar_time for bar in bars]
        future = KronosAgent.build_future_timestamps(history[-1], request.freq, request.pred_len)
        raw_return, predicted_bars = agent.forecast_return(
            values,
            history,
            future,
            seed=request.seed,
            sample_count=request.sample_count,
        )
        return KronosForecastResponse(
            product_code=request.product_code,
            freq=request.freq,
            as_of=as_of,
            history_bar_count=len(bars),
            last_close=float(bars[-1].close_price),
            predicted_bars=predicted_bars,
            predicted_return=round(float(raw_return), 6),
            model_info=agent.get_model_info(),
        )

    def list_experiments(self, *, limit: int = 50) -> list[KronosExperimentRecord]:
        """按时间倒序返回去重后的实验记录。"""
        return self._repo.list_recent(limit=limit)

    def count_experiments(self) -> int:
        """返回按 run_id 去重后的实验总数。"""
        return self._repo.count()
