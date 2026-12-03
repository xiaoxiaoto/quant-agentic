"""主流程参数搜索离线命令行入口。

用法示例：
    OMP_NUM_THREADS=1 uv run python -m src.apps.clis.fusion_pipeline_search \
      --instrument-id SGE_AU9999 \
      --kline-product SGE-Au99.99 \
      --kline-interval day \
      --kline-source sge_daily \
      --as-of 2026-11-26T07:30:00Z
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import datetime

from src.commons.logging import LogManager
from src.configs.settings import Settings
from src.contracts.schemas.fusion import FullPipelineSearchRequest
from src.repositories.fusion_pipeline_search import FusionPipelineSearchRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.product import ProductRepository
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_search import FullPipelineSearchService

logger = LogManager.get_logger(__name__)


@LogManager.trace_class(level="INFO")
class FusionPipelineSearchCommand:
    """运行离线主流程参数搜索并将可追溯报告原子写入 DATA_DIR/fusion_pipeline_search/。"""

    @classmethod
    def build_parser(cls) -> argparse.ArgumentParser:
        """构建主流程参数搜索参数解析器。"""
        parser = argparse.ArgumentParser(
            prog="quant-agentic-fusion-pipeline-search",
            description="对 E11 融合主流程执行三折滚动验证参数搜索与独立留出集单次验收",
        )
        parser.add_argument("--instrument-id", default="SGE_AU9999", help="目标交易标的编码（默认 SGE_AU9999）")
        parser.add_argument("--kline-product", default=None, help="K 线品种编码（留空按标的自动映射）")
        parser.add_argument(
            "--kline-interval",
            default="day",
            choices=["day", "m60", "m15"],
            help="K 线周期（默认 day）",
        )
        parser.add_argument("--kline-source", required=True, help="单一 K 线来源标识（如 sge_daily）")
        parser.add_argument(
            "--as-of",
            required=True,
            help="固定行情快照截止时刻（带时区 ISO8601，如 2026-11-26T07:30:00Z）",
        )
        parser.add_argument("--spread-pct", type=float, default=0.002, help="固定双边点差比例（默认 0.002）")
        parser.add_argument(
            "--group-dropout-rate",
            type=float,
            default=0.15,
            help="固定底座因子组置空比例（默认 0.15）",
        )
        parser.add_argument(
            "--other-instruments-exposure-cny",
            type=float,
            default=0.0,
            help="固定组合内其他黄金标的已占用敞口（元，默认 0.0）",
        )
        parser.add_argument("--seed", type=int, default=42, choices=[42], help="固定随机种子（固定为 42）")
        parser.add_argument("--max-candidates", type=int, default=24, help="最多评估的去重候选数量（默认 24）")
        return parser

    @classmethod
    def run(cls, argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
        """执行参数搜索并写入报告，推荐返回 0，数据不足或未通过返回 2，异常返回 1。"""
        try:
            args = cls.build_parser().parse_args(list(argv) if argv is not None else None)
            as_of = datetime.fromisoformat(args.as_of)
            search_request = FullPipelineSearchRequest(
                instrument_id=args.instrument_id,
                kline_product=args.kline_product,
                kline_interval=args.kline_interval,
                kline_source=args.kline_source,
                as_of=as_of,
                spread_pct=args.spread_pct,
                group_dropout_rate=args.group_dropout_rate,
                other_instruments_exposure_cny=args.other_instruments_exposure_cny,
                seed=args.seed,
                max_candidates=args.max_candidates,
            )
        except (SystemExit, ValueError) as exc:
            if isinstance(exc, SystemExit):
                return 0 if exc.code == 0 else 1
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        try:
            resolved = settings or Settings(
                timesfm_enabled=False,
                news_enabled=False,
                live_quotes_enabled=False,
                market_bars_enabled=False,
                jd_holdings_sync_enabled=False,
                news_sync_enabled=False,
            )
            market_bars = MarketBarRepository(resolved.database_path)
            products = ProductRepository(database_path=resolved.database_path)
            evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)
            search_service = FullPipelineSearchService(evaluator=evaluator)
            repo = FusionPipelineSearchRepository(resolved.resolved_data_dir / "fusion_pipeline_search")

            report = search_service.search(search_request)
            report_path = repo.save(report)
            holdout_summary = None
            if report.holdout is not None:
                holdout_by_code = {row.experiment_code: row for row in report.holdout.candidate_ablations}
                e11 = holdout_by_code.get("E11")
                e00 = holdout_by_code.get("E00")
                e01 = holdout_by_code.get("E01")
                holdout_summary = {
                    "passed": report.holdout.passed,
                    "candidate_id": report.holdout.candidate_id,
                    "e11_return_pct": e11.total_net_return_pct if e11 else None,
                    "e11_max_drawdown_pct": e11.max_drawdown_pct if e11 else None,
                    "e11_trade_count": e11.trade_count if e11 else None,
                    "baseline_e11_return_pct": (
                        report.holdout.baseline_e11.total_net_return_pct if report.holdout.baseline_e11 else None
                    ),
                    "baseline_e11_max_drawdown_pct": (
                        report.holdout.baseline_e11.max_drawdown_pct if report.holdout.baseline_e11 else None
                    ),
                    "e00_return_pct": e00.total_net_return_pct if e00 else None,
                    "e01_return_pct": e01.total_net_return_pct if e01 else None,
                    "failure_reasons": report.holdout.failure_reasons,
                }
            output = {
                "run_id": report.run_id,
                "status": report.status,
                "report_path": str(report_path),
                "instrument_id": report.instrument_id,
                "kline_product": report.kline_product,
                "kline_interval": report.kline_interval,
                "kline_source": report.kline_source,
                "as_of": report.as_of.isoformat(),
                "data_hash": report.data_evidence.data_hash if report.data_evidence else None,
                "total_bars": report.data_evidence.total_bars if report.data_evidence else 0,
                "factor_coverage": report.data_evidence.factor_coverage if report.data_evidence else {},
                "candidates_evaluated": len(report.candidates),
                "selected_candidate_id": report.selected_candidate_id,
                "holdout": holdout_summary,
                "failure_reasons": report.failure_reasons,
            }
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0 if report.status == "recommended" else 2
        except Exception as exc:
            logger.exception("主流程参数搜索执行失败")
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> None:
        """命令行主入口。"""
        raise SystemExit(cls.run(argv))


if __name__ == "__main__":
    FusionPipelineSearchCommand.main()
