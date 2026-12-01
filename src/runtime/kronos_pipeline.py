"""Kronos 日频研究流水线命令行入口（权重安装、数据准备、训练、回测、导出、一键串联与交易运维）。

用法示例：
    uv run --extra kronos python -m src.runtime.kronos_pipeline status
    uv run --extra kronos python -m src.runtime.kronos_pipeline bootstrap
    uv run --extra kronos python -m src.runtime.kronos_pipeline prepare --start-date 2024-01-01
    uv run --extra kronos python -m src.runtime.kronos_pipeline train --train-mode calibration_only
    uv run --extra kronos python -m src.runtime.kronos_pipeline backtest --run-id <run_id> --execution bank
    uv run --extra kronos python -m src.runtime.kronos_pipeline export --run-id <run_id>
    uv run --extra kronos python -m src.runtime.kronos_pipeline run-all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime
from typing import Any

from src.clients.kronos_assets import KronosAssetsClient
from src.configs.settings import Settings
from src.contracts.schemas.kronos import (
    KronosBacktestRequest,
    KronosExportRequest,
    KronosFullPipelineRequest,
    KronosPrepareRequest,
    KronosTrainRequest,
)
from src.runtime.bootstrap import RuntimeBootstrap


class KronosPipelineCommand:
    """Kronos 日频研究与运维全链路统一 CLI 编排入口。"""

    @staticmethod
    def _parse_date(raw: str | None) -> date | None:
        if raw is None:
            return None
        return date.fromisoformat(raw)

    @staticmethod
    def _parse_params(raw: str | None) -> dict[str, Any]:
        if not raw:
            return {}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("--params 必须为 JSON 对象")
        return parsed

    @classmethod
    def _add_prepare_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--start-date", default=None, help="起始交易日（YYYY-MM-DD）")
        parser.add_argument("--end-date", default=None, help="结束交易日（YYYY-MM-DD）")
        parser.add_argument("--output-dir", default=None, help="数据集输出目录（留空自动生成）")

    @classmethod
    def _add_train_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--experiment-name", default="kronos_gold_daily")
        parser.add_argument(
            "--train-mode", choices=("calibration_only", "backbone_finetune"), default="calibration_only"
        )
        parser.add_argument("--lookback", type=int, default=128)
        parser.add_argument("--holdout-days", type=int, default=126)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--finetune-epochs", type=int, default=1)

    @classmethod
    def _add_backtest_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--execution", choices=("proxy", "bank"), default="proxy")
        parser.add_argument("--backtest-start-date", default=None, help="回测起始日期（YYYY-MM-DD）")
        parser.add_argument("--backtest-end-date", default=None, help="回测结束日期（YYYY-MM-DD）")

    @classmethod
    def _prepare_request(cls, args: argparse.Namespace) -> KronosPrepareRequest:
        params = cls._parse_params(getattr(args, "params", None))
        if params:
            return KronosPrepareRequest.model_validate(params)
        return KronosPrepareRequest(
            start_date=cls._parse_date(args.start_date),
            end_date=cls._parse_date(args.end_date),
            output_dir=args.output_dir,
        )

    @classmethod
    def _train_request(cls, args: argparse.Namespace) -> KronosTrainRequest:
        params = cls._parse_params(getattr(args, "params", None))
        if params:
            return KronosTrainRequest.model_validate(params)
        return KronosTrainRequest(
            dataset_dir=getattr(args, "dataset_dir", None),
            experiment_name=args.experiment_name,
            train_mode=args.train_mode,
            lookback=args.lookback,
            holdout_days=args.holdout_days,
            seed=args.seed,
            finetune_epochs=args.finetune_epochs,
        )

    @classmethod
    def _backtest_request(cls, args: argparse.Namespace) -> KronosBacktestRequest:
        params = cls._parse_params(getattr(args, "params", None))
        if params:
            return KronosBacktestRequest.model_validate(params)
        start_raw = getattr(args, "start_date", None) if args.command == "backtest" else args.backtest_start_date
        end_raw = getattr(args, "end_date", None) if args.command == "backtest" else args.backtest_end_date
        return KronosBacktestRequest(
            run_id=getattr(args, "run_id", None),
            dataset_dir=getattr(args, "dataset_dir", None) if args.command == "backtest" else None,
            model_dir=getattr(args, "model_dir", None),
            start_date=cls._parse_date(start_raw),
            end_date=cls._parse_date(end_raw),
            execution=args.execution,
        )

    @classmethod
    def _export_request(cls, args: argparse.Namespace) -> KronosExportRequest:
        params = cls._parse_params(getattr(args, "params", None))
        if params:
            return KronosExportRequest.model_validate(params)
        return KronosExportRequest(
            run_id=args.run_id,
            output_model_dir=args.output_dir,
        )

    @classmethod
    def _full_pipeline_request(cls, args: argparse.Namespace) -> KronosFullPipelineRequest:
        params = cls._parse_params(getattr(args, "params", None))
        if params:
            return KronosFullPipelineRequest.model_validate(params)
        return KronosFullPipelineRequest(
            prepare=cls._prepare_request(args),
            train=cls._train_request(args),
            backtest=cls._backtest_request(args),
            output_model_dir=args.output_model,
        )

    @classmethod
    def build_parser(cls) -> argparse.ArgumentParser:
        """构建 Kronos 日频流水线 CLI 参数解析器。"""
        parser = argparse.ArgumentParser(
            prog="quant-agentic-kronos",
            description="Kronos 积存金日频：权重安装、数据准备、训练、样本外回测、模型导出与交易运维",
        )
        sub = parser.add_subparsers(dest="command", required=True)
        sub.add_parser("status", help="查看 Kronos 运行时、最近数据集与实验统计")

        p_boot = sub.add_parser("bootstrap", help="下载并登记固定版本预训练权重与分词器")
        p_boot.add_argument("--model-revision", default=KronosAssetsClient.MODEL_REVISION)
        p_boot.add_argument("--tokenizer-revision", default=KronosAssetsClient.TOKENIZER_REVISION)

        p_prep = sub.add_parser("prepare", help="从本地 SQLite 日线按 PIT 冻结 Kronos 数据集")
        cls._add_prepare_args(p_prep)
        p_prep.add_argument("--params", default=None, help="可选：与 HTTP 请求一致的 JSON 对象")

        p_train = sub.add_parser("train", help="执行 Walk-Forward 滚动验证、可选主干微调与收益校准")
        p_train.add_argument("--dataset-dir", default=None)
        cls._add_train_args(p_train)
        p_train.add_argument("--params", default=None, help="可选：与 HTTP 请求一致的 JSON 对象")

        p_bt = sub.add_parser("backtest", help="执行严格样本外 PIT 回测（预测层与交易层）")
        p_bt.add_argument("--run-id", default=None)
        p_bt.add_argument("--model-dir", default=None)
        p_bt.add_argument("--dataset-dir", default=None)
        p_bt.add_argument("--start-date", default=None)
        p_bt.add_argument("--end-date", default=None)
        p_bt.add_argument("--execution", choices=("proxy", "bank"), default="proxy")
        p_bt.add_argument("--params", default=None, help="可选：与 HTTP 请求一致的 JSON 对象")

        p_exp = sub.add_parser("export", help="导出不可变模型包并写入 SHA-256 校验")
        p_exp.add_argument("--run-id", default=None, help="缺省使用最近一次实验")
        p_exp.add_argument("--output-dir", default=None, help="导出目录（留空自动生成带版本号目录）")
        p_exp.add_argument("--params", default=None, help="可选：与 HTTP 请求一致的 JSON 对象")

        p_all = sub.add_parser("run-all", help="一键串联 prepare -> train -> backtest -> export")
        cls._add_prepare_args(p_all)
        cls._add_train_args(p_all)
        cls._add_backtest_args(p_all)
        p_all.add_argument("--output-model", default=None, help="导出目录（留空自动生成带版本号目录）")
        p_all.add_argument("--params", default=None, help="可选：与 HTTP 请求一致的 JSON 对象")

        p_list = sub.add_parser("experiments", help="列出历史 Kronos 实验记录")
        p_list.add_argument("--limit", type=int, default=20)

        sub.add_parser("shadow-step", help="触发一次 Kronos 日频影子执行步骤")

        p_rec = sub.add_parser("reconcile", help="查询或重试 Kronos 影子与实盘对账报告")
        p_rec.add_argument("--limit", type=int, default=20)
        p_rec.add_argument("--retry-shadow", action="store_true")

        p_resume = sub.add_parser("resume", help="解除影子或实盘风控暂停状态")
        p_resume.add_argument("scope", choices=("shadow", "live"))
        return parser

    @classmethod
    def run(cls, argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
        """执行指定子命令并输出格式化 JSON。"""
        args = cls.build_parser().parse_args(list(argv) if argv is not None else None)
        RuntimeBootstrap.prepare_native_runtime()
        from src.runtime.dependencies import RuntimeDependencies

        resolved = settings or Settings(news_enabled=False, live_quotes_enabled=False)
        runtime = RuntimeDependencies(resolved)
        pipeline = runtime.kronos_pipeline
        try:
            if args.command == "status":
                payload: Any = pipeline.get_status().model_dump(mode="json")
            elif args.command == "experiments":
                if args.limit < 1:
                    raise ValueError("limit 必须为正整数")
                payload = {
                    "items": [r.model_dump(mode="json") for r in pipeline.list_experiments(limit=args.limit)],
                    "total": pipeline.count_experiments(),
                }
            elif args.command == "shadow-step":
                payload = runtime.kronos_trading.step(datetime.now(UTC))
            elif args.command == "reconcile":
                payload = (
                    runtime.kronos_trading.retry_shadow_reconciliation(datetime.now(UTC))
                    if args.retry_shadow
                    else runtime.kronos_trading.reports(args.limit)
                )
            elif args.command == "resume":
                runtime.kronos_trading.resume(args.scope)
                payload = {"status": "RESUMED"}
            else:
                with pipeline.state.locked("research"):
                    if args.command == "bootstrap":
                        payload = pipeline.bootstrap(args.model_revision, args.tokenizer_revision)
                    elif args.command == "prepare":
                        payload = pipeline.prepare_dataset(cls._prepare_request(args)).model_dump(mode="json")
                    elif args.command == "train":
                        payload = pipeline.train_and_record(cls._train_request(args)).model_dump(mode="json")
                    elif args.command == "backtest":
                        payload = pipeline.run_backtest(cls._backtest_request(args)).model_dump(mode="json")
                    elif args.command == "export":
                        payload = pipeline.export_model(cls._export_request(args)).model_dump(mode="json")
                    else:
                        payload = pipeline.run_full_pipeline(cls._full_pipeline_request(args)).model_dump(mode="json")
            print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        except (ValueError, KeyError, BlockingIOError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        finally:
            asyncio.run(runtime.close())

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> None:
        """进程入口。"""
        raise SystemExit(cls.run(argv))


if __name__ == "__main__":
    KronosPipelineCommand.main()
