"""Kronos 日频研究流水线门面：数据准备、训练、回测、不可变模型包导出与实验管理。"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from src.agents.kronos import KronosAgent
from src.clients.kronos_assets import KronosAssetsClient
from src.contracts.domains.kronos import KronosCalibratedForecast, KronosExperimentRecord
from src.contracts.schemas.kronos import (
    KronosBacktestReport,
    KronosBacktestRequest,
    KronosExportReport,
    KronosExportRequest,
    KronosFullPipelineReport,
    KronosFullPipelineRequest,
    KronosPrepareReport,
    KronosPrepareRequest,
    KronosStatusResponse,
    KronosTrainReport,
    KronosTrainRequest,
)
from src.services.kronos.backtest_engine import KronosBacktestEngine
from src.services.kronos.dataset_builder import KronosDatasetBuilder
from src.services.kronos.execution import KronosExecution
from src.services.kronos.market import KronosMarket
from src.services.kronos.trainer import KronosTrainer


class KronosPipelineService:
    """统一编排 Kronos 日频研究全链路，与实盘启用相互独立。"""

    def __init__(
        self,
        *,
        builder: KronosDatasetBuilder,
        trainer: KronosTrainer,
        backtest: KronosBacktestEngine,
        market: KronosMarket,
        execution: KronosExecution,
        device: str = "cpu",
    ) -> None:
        self.builder = builder
        self.trainer = trainer
        self.backtest = backtest
        self.market = market
        self.execution = execution
        self.state = market.state
        self._device = device

    @staticmethod
    def _write_json(path: Path, value: object) -> None:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    def _directory(self, raw: str | None, kind: str) -> Path:
        return Path(raw) if raw else self.state.root / kind / f"{datetime.now(UTC):%Y%m%d%H%M%S}_{uuid4().hex[:8]}"

    def _record_for(self, run_id: str | None) -> dict[str, Any]:
        records = self.state.list("experiment", limit=1) if run_id is None else [self.state.get("experiment", run_id)]
        if not records or records[0] is None:
            raise ValueError("Kronos 实验不存在，请先训练")
        return records[0]

    def _agent(
        self,
        weights: dict[str, Any],
        *,
        model: Path | None = None,
        model_dir: Path | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> KronosAgent:
        return KronosAgent(
            self.state.root / ".upstream",
            model or Path(weights["model"]),
            Path(weights["tokenizer"]),
            device=self._device,
            model_dir=model_dir,
            manifest=manifest,
        )

    def _read_model(self, request: KronosBacktestRequest) -> tuple[Path, dict[str, Any]]:
        path = (
            Path(request.model_dir)
            if request.model_dir
            else Path(
                self._record_for(request.run_id)["staging_dir"],
            )
        )
        model = self.load_manifest(path)
        record = self._record_for(model["run_id"])
        registered = {Path(record["staging_dir"]).resolve()}
        exports = record.get("exported_model_dirs", [record.get("exported_model_dir")])
        registered.update(Path(value).resolve() for value in exports if value)
        if path.resolve() not in registered:
            raise ValueError("Kronos 模型必须来自已登记的暂存或导出目录")
        if request.run_id is not None and model["run_id"] != request.run_id:
            raise ValueError("Kronos 模型与实验批次不一致")
        return path, model

    @staticmethod
    def calibrated(prices: list[float], fit: dict[str, Any], version: str) -> KronosCalibratedForecast | None:
        """把两步价格路径变换为可审计的预期净收益及盈利概率。"""
        return KronosAgent.calibrate_forecast(prices, fit, version)

    def bootstrap(self, model_revision: str, tokenizer_revision: str) -> dict[str, Any]:
        """下载并登记固定权重版本。"""
        model, tokenizer = KronosAssetsClient.bootstrap(
            self.state.root / ".upstream", model_revision, tokenizer_revision
        )
        record = {
            "model": str(model),
            "tokenizer": str(tokenizer),
            "model_revision": model_revision,
            "tokenizer_revision": tokenizer_revision,
        }
        self.state.put("assets", "active", record, replace=True)
        return record

    def get_status(self) -> KronosStatusResponse:
        """返回 Kronos 日频研究运行时状态与最近数据集。"""
        return KronosStatusResponse(
            freq="day",
            model_product=self.market.INPUT,
            execution_product=self.market.BANK,
            assets_ready=self.state.get("assets", "active") is not None,
            latest_dataset=self.builder.inspect_latest_dataset(),
            experiment_count=self.count_experiments(),
        )

    def prepare_dataset(self, request: KronosPrepareRequest) -> KronosPrepareReport:
        """从本地 SQLite 行情按 PIT 冻结 Kronos 日频数据集。"""
        target = self._directory(request.output_dir, "datasets")
        return self.builder.prepare_dataset(request, target_dir=target)

    def train_and_record(self, request: KronosTrainRequest) -> KronosTrainReport:
        """训练候选主干、执行 Walk-Forward 验证并登记实验。"""
        return self.trainer.train_and_record(
            request,
            agent_factory=lambda weights, model=None: self._agent(weights, model=model),
        )

    def load_manifest(self, path: Path, *, exported: bool = False) -> dict[str, Any]:
        """加载并核验导出模型包中的文件内容。"""
        return KronosAssetsClient.load_manifest(path, exported=exported)

    def model_agent(self, path: Path, manifest: dict[str, Any]) -> KronosAgent:
        """从暂存或导出目录构造离线模型实例。"""
        assets, checkpoint_path = KronosAssetsClient.resolve_artifact_assets(path, manifest)
        return self._agent(assets, model=checkpoint_path, model_dir=path, manifest=manifest)

    def run_backtest(self, request: KronosBacktestRequest) -> KronosBacktestReport:
        """执行严格样本外 PIT 回测。"""
        path, manifest = self._read_model(request)
        agent = self.model_agent(path, manifest)
        baseline_assets, _ = KronosAssetsClient.resolve_artifact_assets(path, manifest)
        baseline = (
            self._agent(baseline_assets, model_dir=path, manifest=manifest) if manifest.get("checkpoint") else agent
        )
        return self.backtest.run(request, manifest=manifest, agent=agent, baseline=baseline)

    def export_model(self, request: KronosExportRequest) -> KronosExportReport:
        """原子发布可验证、可离线装配的不可变模型包。"""
        record = self._record_for(request.run_id)
        source = Path(record["staging_dir"])
        target = self._directory(request.output_model_dir, "models")
        if target.exists():
            raise ValueError("Kronos 模型导出目录已存在，请使用新的版本目录")
        manifest = self.load_manifest(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=".kronos-export-") as temporary:
            exported = Path(temporary) / "model"
            shutil.copytree(source, exported)
            for key, name in (("model", "pretrained"), ("tokenizer", "tokenizer")):
                shutil.copytree(manifest["assets"][key], exported / name)
            files = {
                str(file.relative_to(exported)): KronosAssetsClient.sha256_file(file)
                for file in sorted(exported.rglob("*"))
                if file.is_file()
            }
            self._write_json(exported / KronosAssetsClient.CHECKSUM_NAME, files)
            loaded = self.load_manifest(exported, exported=True)
            self.model_agent(exported, loaded)
            exported.rename(target)
        prior_exports = record.get("exported_model_dirs", [record.get("exported_model_dir")])
        exported_dirs = [value for value in prior_exports if value] + [str(target)]
        self.state.put(
            "experiment",
            record["run_id"],
            {**record, "exported_model_dir": str(target), "exported_model_dirs": exported_dirs},
            replace=True,
        )
        return KronosExportReport(run_id=record["run_id"], output_model_dir=str(target), files=files, verified=True)

    def run_full_pipeline(self, request: KronosFullPipelineRequest) -> KronosFullPipelineReport:
        """串联数据准备、训练、样本外回测与导出。"""
        prepared = self.prepare_dataset(request.prepare)
        dataset_dir = prepared.manifest.dataset_dir
        trained = self.train_and_record(request.train.model_copy(update={"dataset_dir": dataset_dir}))
        run_id = trained.experiment.run_id
        tested = self.run_backtest(
            request.backtest.model_copy(update={"run_id": run_id, "dataset_dir": dataset_dir, "model_dir": None})
        )
        exported = self.export_model(KronosExportRequest(run_id=run_id, output_model_dir=request.output_model_dir))
        return KronosFullPipelineReport(prepare=prepared, train=trained, backtest=tested, export=exported)

    def list_experiments(self, *, limit: int = 50) -> list[KronosExperimentRecord]:
        """按时间倒序返回已持久化的 Kronos 实验记录。"""
        return [KronosExperimentRecord.model_validate(item) for item in self.state.list("experiment", limit=limit)]

    def count_experiments(self) -> int:
        """返回已持久化的 Kronos 实验总数。"""
        return len(self.state.list("experiment"))
