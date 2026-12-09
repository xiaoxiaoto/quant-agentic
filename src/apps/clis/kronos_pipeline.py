"""Kronos 多周期 K 线模型研究流水线命令行入口（资产初始化、数据准备、训练、回测、导出、预测与一键串联）。

用法示例：
    uv run python -m src.apps.clis.kronos_pipeline bootstrap
    uv run python -m src.apps.clis.kronos_pipeline prepare --product WG-XAUUSD --freq m60
    uv run python -m src.apps.clis.kronos_pipeline train --dataset-dir data/kronos_datasets/<id>
    uv run python -m src.apps.clis.kronos_pipeline backtest --run-id <run_id>
    uv run python -m src.apps.clis.kronos_pipeline export --run-id <run_id> --output-dir data/models/kronos/v1
    uv run python -m src.apps.clis.kronos_pipeline forecast --product SGE-Au99.99 --freq day --pred-len 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from contextlib import nullcontext, redirect_stdout
from datetime import datetime
from typing import get_args

from src.commons.logging import LogManager
from src.configs.settings import Settings
from src.contracts.domains.kronos import KronosFreq, KronosTrainMode
from src.contracts.domains.market_bar import SGE_AU9999_PRODUCT, KLineSource
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.exceptions import KronosDatasetError, KronosTrainingError
from src.contracts.schemas.kronos import (
    KronosBacktestRequest,
    KronosExportRequest,
    KronosForecastRequest,
    KronosFullPipelineRequest,
    KronosPrepareRequest,
    KronosTrainRequest,
)
from src.runtime.bootstrap import RuntimeBootstrap

logger = LogManager.get_logger(__name__)


@LogManager.trace_class(level="INFO")
class KronosPipelineCommand:
    """Kronos 多周期 K 线研究全链路统一 CLI 编排入口，与 TimesFMPipelineCommand 对称。"""

    _LOCKED_COMMANDS: frozenset[str] = frozenset({"bootstrap", "prepare", "train", "backtest", "export", "run-all"})

    @staticmethod
    def _parse_time(raw: str | None) -> datetime | None:
        if raw is None:
            return None
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            raise ValueError("时间参数必须包含时区，例如 2026-10-01T00:00:00+00:00")
        return parsed

    @classmethod
    def _add_prepare_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--product", default=SGE_AU9999_PRODUCT, help="标的编码（如 SGE-Au99.99、WG-XAUUSD）")
        parser.add_argument("--freq", choices=get_args(KronosFreq), default="day")
        parser.add_argument("--kline-source", choices=get_args(KLineSource), default=None)
        parser.add_argument("--context-length", type=int, default=64)
        parser.add_argument("--stride", type=int, default=1)
        parser.add_argument("--horizons", nargs="+", default=["1d", "1w"])
        parser.add_argument("--spread-pct", type=float, default=0.002)
        parser.add_argument("--start-time", default=None)
        parser.add_argument("--end-time", default=None)
        parser.add_argument("--output-dir", default=None)

    @classmethod
    def _add_train_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--experiment-name", default="gold_kronos_kline")
        parser.add_argument("--train-mode", choices=get_args(KronosTrainMode), default="calibration_only")
        parser.add_argument("--train-horizons", nargs="+", default=None, help="缺省使用数据集全部持有期")
        parser.add_argument("--splits", type=int, default=3)
        parser.add_argument("--holdout-ratio", type=float, default=0.2)
        parser.add_argument("--confidence", type=float, default=0.9)
        parser.add_argument("--max-samples", type=int, default=None)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--sample-count", type=int, default=8)
        parser.add_argument("--epochs", type=int, default=5)
        parser.add_argument("--finetune-horizon", default=None, help="主干微调目标持有期（缺省优先对齐 1w）")
        parser.add_argument("--lr", type=float, default=3e-4)
        parser.add_argument("--finetune-batch-size", type=int, default=4)
        parser.add_argument("--finetune-weight-decay", type=float, default=0.01)
        parser.add_argument("--finetune-grad-clip", type=float, default=3.0)
        parser.add_argument("--use-lora", action="store_true")
        parser.add_argument("--lora-rank", type=int, default=16)
        parser.add_argument("--lora-alpha", type=float, default=32.0)
        parser.add_argument("--lora-dropout", type=float, default=0.05)
        parser.add_argument("--lora-target-modules", nargs="+", default=None)

    @classmethod
    def _add_backtest_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--initial-cash", type=float, default=100000.0)
        parser.add_argument("--trade-grams", type=float, default=2.0)
        parser.add_argument("--dca-interval", type=int, default=5)
        parser.add_argument("--edge-threshold", type=float, default=0.001, help="开仓净收益门槛")
        parser.add_argument("--exit-threshold", type=float, default=-0.005, help="平仓净收益恶化阈值")
        parser.add_argument(
            "--use-lcb-gate",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="开仓是否启用收益置信下界（LCB）门禁（默认关闭）",
        )
        parser.add_argument("--apply-news-risk", action="store_true", help="历史回测启用实时新闻风控拦截")
        parser.add_argument("--bt-start-time", default=None)
        parser.add_argument("--bt-end-time", default=None)

    @classmethod
    def _prepare_request(cls, args: argparse.Namespace) -> KronosPrepareRequest:
        return KronosPrepareRequest(
            product_code=args.product,
            freq=args.freq,
            kline_source=args.kline_source,
            context_length=args.context_length,
            stride=args.stride,
            horizons=[HoldingPeriod(h) for h in args.horizons],
            spread_pct=args.spread_pct,
            start_time=cls._parse_time(args.start_time),
            end_time=cls._parse_time(args.end_time),
            output_dir=args.output_dir,
        )

    @classmethod
    def _train_request(cls, args: argparse.Namespace) -> KronosTrainRequest:
        return KronosTrainRequest(
            dataset_dir=getattr(args, "dataset_dir", None),
            experiment_name=args.experiment_name,
            train_mode=args.train_mode,
            horizons=[HoldingPeriod(h) for h in args.train_horizons] if args.train_horizons else None,
            n_splits=args.splits,
            holdout_ratio=args.holdout_ratio,
            confidence_level=args.confidence,
            max_samples=args.max_samples,
            seed=args.seed,
            sample_count=args.sample_count,
            finetune_epochs=args.epochs,
            finetune_horizon=HoldingPeriod(args.finetune_horizon) if args.finetune_horizon else None,
            finetune_lr=args.lr,
            finetune_batch_size=args.finetune_batch_size,
            finetune_weight_decay=args.finetune_weight_decay,
            finetune_grad_clip=args.finetune_grad_clip,
            use_lora=args.use_lora,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lora_target_modules=args.lora_target_modules,
            output_model_dir=getattr(args, "output_model", None) if args.command == "train" else None,
        )

    @classmethod
    def _backtest_request(cls, args: argparse.Namespace) -> KronosBacktestRequest:
        return KronosBacktestRequest(
            run_id=getattr(args, "run_id", None),
            model_dir=getattr(args, "model_dir", None),
            dataset_dir=getattr(args, "dataset_dir", None) if args.command == "backtest" else None,
            initial_cash=args.initial_cash,
            trade_grams_per_order=args.trade_grams,
            dca_step_interval=args.dca_interval,
            edge_threshold=args.edge_threshold,
            exit_threshold=args.exit_threshold,
            use_lcb_gate=args.use_lcb_gate,
            apply_news_risk=args.apply_news_risk,
            start_time=cls._parse_time(args.bt_start_time),
            end_time=cls._parse_time(args.bt_end_time),
        )

    @classmethod
    def build_parser(cls) -> argparse.ArgumentParser:
        """构建 Kronos 多周期研究流水线 CLI 参数解析器。"""
        parser = argparse.ArgumentParser(
            prog="quant-agentic-kronos",
            description="Kronos 多周期 K 线模型：资产初始化、数据准备、训练、严格样本外回测、导出与预测",
        )
        sub = parser.add_subparsers(dest="command", required=True)
        sub.add_parser("status", help="查看 Kronos 运行时、最近数据集与实验统计")

        p_boot = sub.add_parser("bootstrap", help="下载并登记固定版本预训练权重与分词器")
        p_boot.add_argument("--model-name", default=None)
        p_boot.add_argument("--model-revision", default=None)
        p_boot.add_argument("--tokenizer-revision", default=None)

        cls._add_prepare_args(sub.add_parser("prepare", help="从本地 SQLite 多周期 K 线按 PIT 构造数据集"))

        p_train = sub.add_parser("train", help="执行 Walk-Forward 滚动验证、可选微调与收益校准")
        p_train.add_argument("--dataset-dir", default=None)
        p_train.add_argument("--output-model", default=None, help="可选：训练后一步导出不可变模型包")
        cls._add_train_args(p_train)

        p_bt = sub.add_parser("backtest", help="严格样本外 PIT 回测（预测层与主流程交易层）")
        p_bt.add_argument("--run-id", default=None)
        p_bt.add_argument("--model-dir", default=None)
        p_bt.add_argument("--dataset-dir", default=None)
        cls._add_backtest_args(p_bt)

        p_exp = sub.add_parser("export", help="导出不可变模型包并写入 SHA-256 校验")
        p_exp.add_argument("--run-id", default=None, help="缺省使用最近一次实验")
        p_exp.add_argument("--output-dir", default=None, help="导出目录（留空自动生成带版本号目录）")

        p_all = sub.add_parser("run-all", help="一键串联 prepare -> train -> backtest -> export")
        cls._add_prepare_args(p_all)
        cls._add_train_args(p_all)
        cls._add_backtest_args(p_all)
        p_all.add_argument("--output-model", default=None, help="导出目录（留空自动生成带版本号目录）")

        p_fc = sub.add_parser("forecast", help="直接预测指定标的与周期未来多根完整 K 线")
        p_fc.add_argument("--product", default=SGE_AU9999_PRODUCT)
        p_fc.add_argument("--freq", choices=get_args(KronosFreq), default="day")
        p_fc.add_argument("--kline-source", choices=get_args(KLineSource), default=None)
        p_fc.add_argument("--lookback", type=int, default=64)
        p_fc.add_argument("--pred-len", type=int, default=5)
        p_fc.add_argument("--as-of", default=None)
        p_fc.add_argument("--model-dir", default=None)
        p_fc.add_argument("--seed", type=int, default=42)
        p_fc.add_argument("--sample-count", type=int, default=8)

        p_list = sub.add_parser("experiments", help="列出历史 Kronos 实验记录")
        p_list.add_argument("--limit", type=int, default=20)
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
            # 写操作与重计算子命令统一获取跨进程研究文件锁，与 API 路由互斥
            lock_ctx = runtime.kronos_file_lock("research") if args.command in cls._LOCKED_COMMANDS else nullcontext()
            # 上游模型加载提示写入标准错误，确保标准输出只有 JSON 报告。
            with lock_ctx, redirect_stdout(sys.stderr):
                if args.command == "status":
                    payload: object = pipeline.get_status().model_dump(mode="json")
                elif args.command == "bootstrap":
                    payload = pipeline.bootstrap(
                        args.model_revision or resolved.kronos_model_revision,
                        args.tokenizer_revision or resolved.kronos_tokenizer_revision,
                        model_name=args.model_name or resolved.kronos_model_name,
                    ).model_dump(mode="json")
                elif args.command == "prepare":
                    payload = pipeline.prepare_dataset(cls._prepare_request(args)).model_dump(mode="json")
                elif args.command == "train":
                    payload = pipeline.train_and_record(cls._train_request(args)).model_dump(mode="json")
                elif args.command == "backtest":
                    payload = pipeline.run_backtest(cls._backtest_request(args)).model_dump(mode="json")
                elif args.command == "export":
                    export_req = KronosExportRequest(
                        run_id=args.run_id,
                        output_model_dir=args.output_dir or str(runtime.default_model_output_dir("kronos")),
                    )
                    payload = pipeline.export_model(export_req).model_dump(mode="json")
                elif args.command == "run-all":
                    full = KronosFullPipelineRequest(
                        prepare=cls._prepare_request(args),
                        train=cls._train_request(args),
                        backtest=cls._backtest_request(args),
                        output_model_dir=args.output_model or str(runtime.default_model_output_dir("kronos")),
                    )
                    payload = pipeline.run_full_pipeline(full).model_dump(mode="json")
                elif args.command == "forecast":
                    fc_req = KronosForecastRequest(
                        product_code=args.product,
                        freq=args.freq,
                        kline_source=args.kline_source,
                        lookback=args.lookback,
                        pred_len=args.pred_len,
                        as_of=cls._parse_time(args.as_of),
                        model_dir=args.model_dir,
                        seed=args.seed,
                        sample_count=args.sample_count,
                    )
                    payload = pipeline.forecast_klines(fc_req).model_dump(mode="json")
                else:
                    if args.limit < 1:
                        raise ValueError("limit 必须为正整数")
                    records = pipeline.list_experiments(limit=args.limit)
                    payload = {
                        "total": pipeline.count_experiments(),
                        "experiments": [r.model_dump(mode="json") for r in records],
                    }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        except BlockingIOError:
            print(
                json.dumps({"error": "当前已有 Kronos 任务正在执行，请等待完成后重试"}, ensure_ascii=False, indent=2),
                file=sys.stderr,
            )
            return 2
        except (KronosDatasetError, KronosTrainingError, ValueError) as exc:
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
