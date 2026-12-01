"""Kronos 日频训练器：滚动 Walk-Forward 验证、可选主干微调、收益校准拟合与实验登记。"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import numpy as np

from src.agents.kronos import KronosAgent
from src.clients.kronos_assets import KronosAssetsClient
from src.contracts.domains.kronos import KronosExperimentRecord, KronosFoldMetrics
from src.contracts.schemas.kronos import KronosTrainReport, KronosTrainRequest
from src.services.kronos.dataset_builder import KronosDatasetBuilder
from src.services.kronos.execution import KronosExecution
from src.services.kronos.market import KronosMarket


class KronosTrainer:
    """隔离滚动折、校准段与最终留出集，训练 Kronos 候选主干并拟合收益校准。"""

    def __init__(
        self,
        builder: KronosDatasetBuilder,
        market: KronosMarket,
        execution: KronosExecution,
        *,
        device: str = "cpu",
        agent_factory: Callable[[dict[str, Any], Path | None], KronosAgent] | None = None,
    ) -> None:
        self._builder = builder
        self._market = market
        self._execution = execution
        self._state = market.state
        self._device = device
        self._agent_factory = agent_factory

    @staticmethod
    def _write_json(path: Path, value: object) -> None:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    @staticmethod
    def _xy(samples: list[dict[str, Any]]) -> list[tuple[list[list[float]], list[str]]]:
        return [(row["inputs"] + row["labels"], row["history"] + row["target"]) for row in samples]

    @staticmethod
    def _predict(agent: KronosAgent, row: dict[str, Any], seed: int) -> list[float]:
        return agent.forecast(row["inputs"], row["history"], row["target"], seed)

    @staticmethod
    def _error(row: dict[str, Any], prediction: list[float]) -> float:
        return float(
            np.mean([abs(actual[3] - estimate) for actual, estimate in zip(row["labels"], prediction, strict=True)])
        )

    def _weights(self) -> dict[str, Any]:
        record = self._state.get("assets", "active")
        if record is None:
            raise ValueError("请先通过 Kronos CLI bootstrap 安装固定版本的权重")
        return record

    def _create_agent(self, weights: dict[str, Any], *, model: Path | None = None) -> KronosAgent:
        if self._agent_factory is not None:
            return self._agent_factory(weights, model)
        return KronosAgent(
            self._state.root / ".upstream",
            model or Path(weights["model"]),
            Path(weights["tokenizer"]),
            device=self._device,
        )

    def _actual_return(self, sample: dict[str, Any], quotes: dict[str, Any], *, proxy: bool) -> float | None:
        mode = "proxy" if proxy else "bank"
        first, second = (quotes.get(day, {}).get(mode) for day in sample["target"])
        if proxy:
            if not sample["labels"] and second is None:
                return None
            entry = first["ask_price"] if first else sample["inputs"][-1][3] * 1.001
            exit_ = second["bid_price"] if second else sample["labels"][0][3] * 0.999
        elif first is not None and second is not None:
            entry, exit_ = first["ask_price"], second["bid_price"]
        else:
            return None
        return exit_ * (1 - self._execution.fee.sell_fee_rate) / (entry * (1 + self._execution.fee.buy_fee_rate)) - 1

    def _calibrate(
        self,
        strategy: list[dict[str, Any]],
        predicts: list[list[float]],
        *,
        proxy: bool,
        quotes: dict[str, Any],
    ) -> dict[str, Any]:
        entries = []
        for sample, prices in zip(strategy, predicts, strict=True):
            signal = prices[1] / prices[0] - 1
            net = self._actual_return(sample, quotes, proxy=proxy)
            if net is not None:
                entries.append((signal, net))
        if len(entries) < 10:
            return {"sample_count": len(entries), "eligible": False}
        x, y = (np.asarray(values) for values in zip(*entries, strict=True))
        matrix = np.column_stack((np.ones(len(entries)), x))
        intercept, coef = np.linalg.lstsq(matrix, y, rcond=None)[0]
        residuals = y - matrix @ [intercept, coef]
        return {
            "sample_count": len(entries),
            "eligible": True,
            "proxy": proxy,
            "intercept": float(intercept),
            "coefficient": float(coef),
            "residuals": residuals.tolist(),
            "residual_std": float(residuals.std()),
            "q10": float(np.quantile(residuals, 0.1)),
        }

    def train_and_record(
        self,
        request: KronosTrainRequest,
        *,
        agent_factory: Callable[[dict[str, Any], Path | None], KronosAgent] | None = None,
    ) -> KronosTrainReport:
        """训练候选主干、执行 Walk-Forward 验证、拟合校准参数并登记实验。"""
        data = self._builder.load_dataset(request.dataset_dir)
        days = data["manifest"]["days"]
        if len(days) < request.lookback + request.holdout_days + 80:
            raise ValueError("有效日期不足，无法划分训练、校准、滚动验证与留出集")
        samples = self._builder.build_samples(data, request.lookback, proxy=True)
        assets = self._weights()
        run_id = f"kronos_{uuid4().hex}"
        staging = self._state.root / "staging" / run_id
        staging.mkdir(parents=True)
        holdout = days[-request.holdout_days]
        development = days[: -request.holdout_days]
        step = max(10, (len(development) - request.lookback) // 8)
        folds: list[dict[str, Any]] = []
        build_agent = (
            (lambda weights, model=None: agent_factory(weights, model))
            if agent_factory is not None
            else (lambda weights, model=None: self._create_agent(weights, model=model))
        )
        baseline = build_agent(assets)
        candidate_checkpoint: str | None = None
        agent = baseline
        calibration: list[dict[str, Any]] = []
        calibration_date = holdout
        for index in range(4):
            boundary = development[-step * (3 - index)] if index < 3 else holdout
            next_boundary = development[-step * (2 - index)] if index < 2 else holdout
            prefix = [row for row in samples if row["target"][-1] < boundary]
            if len(prefix) < 30:
                raise ValueError("日线断档导致训练、验证或校准样本不足")
            cal_start = min(len(prefix) - 10, int(len(prefix) * 0.9))
            val_start = min(cal_start - 5, int(len(prefix) * 0.8))
            validation_date, calibration_date = prefix[val_start]["day"], prefix[cal_start]["day"]
            training = [row for row in prefix[:val_start] if row["target"][-1] < validation_date]
            validation = [row for row in prefix[val_start:cal_start] if row["target"][-1] < calibration_date]
            calibration = prefix[cal_start:]
            agent = baseline
            if request.train_mode == "backbone_finetune":
                agent = build_agent(assets)
                with TemporaryDirectory(dir=staging) as temporary:
                    checkpoint = Path(temporary) / "checkpoint"
                    agent.finetune(
                        self._xy(training),
                        self._xy(validation),
                        output=checkpoint,
                        epochs=request.finetune_epochs,
                        seed=request.seed,
                    )
                    if index == 3:
                        candidate_checkpoint = "checkpoint"
                        shutil.copytree(checkpoint, staging / candidate_checkpoint)
            if index < 3:
                evaluation = [row for row in samples if row["day"] >= boundary and row["target"][-1] < next_boundary]
            else:
                evaluation = [row for row in samples if row["day"] >= holdout]
            if not evaluation:
                raise ValueError("滚动验证或最终留出集没有连续可评估窗口")
            base_mae = float(
                np.mean([self._error(row, self._predict(baseline, row, request.seed)) for row in evaluation])
            )
            mae = (
                base_mae
                if agent is baseline
                else float(np.mean([self._error(row, self._predict(agent, row, request.seed)) for row in evaluation]))
            )
            folds.append(
                {
                    "eval_start": boundary,
                    "eval_end": evaluation[-1]["target"][-1],
                    "samples": len(evaluation),
                    "train_samples": len(training),
                    "validation_samples": len(validation),
                    "training_until": training[-1]["target"][-1] if training else None,
                    "validation_until": validation[-1]["target"][-1] if validation else None,
                    "calibration_until": calibration[-1]["target"][-1],
                    "mae": mae,
                    "zero_shot_mae": base_mae,
                }
            )
        candidates = [self._predict(agent, row, request.seed) for row in calibration]
        proxy_cal = self._calibrate(calibration, candidates, proxy=True, quotes=data.get("quotes", {}))
        strict = self._builder.build_samples(data, request.lookback, proxy=False)
        strict = [row for row in strict if row["day"] >= calibration_date and row["target"][-1] < holdout]
        bank_cal = self._calibrate(
            strict,
            [self._predict(agent, row, request.seed) for row in strict],
            proxy=False,
            quotes=data.get("quotes", {}),
        )
        promoted = request.train_mode == "calibration_only" or (
            sum(fold["mae"] for fold in folds[:3]) < sum(fold["zero_shot_mae"] for fold in folds[:3])
            and folds[-1]["mae"] < folds[-1]["zero_shot_mae"]
        )
        manifest: dict[str, Any] = {
            "run_id": run_id,
            "dataset_id": data["manifest"]["dataset_id"],
            "dataset_dir": data["manifest"]["dataset_dir"],
            "upstream": KronosAssetsClient.UPSTREAM,
            "assets": assets,
            "checkpoint": candidate_checkpoint,
            "config": request.model_dump(mode="json"),
            "holdout_start": holdout,
            "calibrated_until": folds[-1]["calibration_until"],
            "proxy_calibration": proxy_cal,
            "bank_calibration": bank_cal,
            "eligible_candidate": promoted,
            "folds": folds,
            "execution_product": self._market.BANK,
            "horizon": "1d",
        }
        self._write_json(staging / KronosAssetsClient.MANIFEST_NAME, manifest)
        record = {**manifest, "staging_dir": str(staging), "experiment_name": request.experiment_name}
        self._state.put("experiment", run_id, record)
        return KronosTrainReport(
            experiment=KronosExperimentRecord.model_validate(record),
            walk_forward_folds=[KronosFoldMetrics.model_validate(fold) for fold in folds[:3]],
            holdout=KronosFoldMetrics.model_validate(folds[-1]),
            sample_count=len(samples),
        )
