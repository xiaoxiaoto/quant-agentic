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
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from src.commons.logging import LogManager
from src.configs.settings import Settings
from src.contracts.enums.trading import HoldingPeriod, SessionFactorAblation, SessionMode
from src.contracts.schemas.fusion import FullPipelineSearchRequest, IntradayPreflightReport
from src.repositories.fusion_pipeline_search import FusionPipelineSearchRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.repositories.product import ProductRepository
from src.repositories.quote import QuoteRepository
from src.runtime.base_model_dependencies import BaseModelDependencies
from src.runtime.bootstrap import RuntimeBootstrap
from src.services.prediction.base_model_factors import BaseModelSelector
from src.services.research.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.research.full_pipeline_search import FullPipelineSearchService
from src.services.research.swing_research_workflow import SwingResearchWorkflowService

logger = LogManager.get_logger(__name__)


@LogManager.trace_class(level="INFO")
class FusionPipelineSearchCommand:
    """运行离线主流程参数搜索并将可追溯报告原子写入 DATA_DIR/fusion_pipeline_search/。"""

    @staticmethod
    def _parse_candidate_horizons(raw: str | None) -> list[HoldingPeriod] | None:
        """解析逗号分隔的候选持有期参数（支持简写 swing 映射全部波段周期 1d/3d/1w/2w/1m）。"""
        if raw is None:
            return None
        cleaned = raw.strip()
        if not cleaned:
            return None
        if cleaned.lower() == "swing":
            return list(FullPipelineEvaluator.SWING_HORIZON_POOL)
        tokens = [token.strip() for token in cleaned.split(",") if token.strip()]
        if not tokens:
            return None
        return [HoldingPeriod(token) for token in tokens]

    @classmethod
    def _run_preflight_readonly(
        cls,
        search_request: FullPipelineSearchRequest,
        *,
        resolved: Settings,
        report_dir: Path,
        stable_intraday_registry_dir: Path,
    ) -> int:
        """在构造任何可写仓储之前分流到严格只读预检，禁止建表、改权限、写 WAL、同步 JSONL 或建锁文件。"""
        resolved_product = FullPipelineEvaluator.resolve_kline_product(
            search_request.instrument_id, search_request.kline_product
        )
        as_of_utc = search_request.as_of.astimezone(UTC)
        db_path = resolved.database_path
        if not db_path.is_file():
            report = IntradayPreflightReport(
                instrument_id=search_request.instrument_id,
                kline_product=resolved_product,
                kline_interval=search_request.kline_interval,
                kline_source=search_request.kline_source,
                as_of=as_of_utc,
                execution_mode=search_request.execution_mode,
                enable_base_models=bool(search_request.enable_base_models),
                min_trading_days_required=search_request.min_trading_days,
                quote_product_code=search_request.quote_product_code,
                quote_source_id=search_request.quote_source_id,
                evaluation_status="blocked",
                ready=False,
                missing_items=[f"冻结 SQLite 快照不存在：{db_path}"],
            )
            print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
            return 2

        try:
            market_bars = MarketBarRepository(db_path, read_only=True)
            products = ProductRepository(
                database_path=db_path,
                read_only=True,
                strict_persisted=search_request.intraday_mode,
            )
            base_selector = (
                BaseModelSelector(ModelRegistryRepository(db_path, read_only=True), verify_checksum=True)
                if search_request.enable_base_models
                else None
            )
            evaluator = FullPipelineEvaluator(
                market_bars=market_bars,
                products=products,
                base_selector=base_selector,
                base_factor_service=None,
            )
            repo = FusionPipelineSearchRepository(
                report_dir,
                registry_dir=stable_intraday_registry_dir if search_request.intraday_mode else None,
            )
            quote_repo = (
                QuoteRepository(
                    resolved.resolved_data_dir / "quotes",
                    database_path=db_path,
                    read_only=True,
                )
                if search_request.execution_mode == "bank_quote_v1"
                else None
            )
            search_service = FullPipelineSearchService(
                evaluator=evaluator,
                quote_repo=quote_repo,
                search_repo=repo if search_request.intraday_mode else None,
            )
            preflight_report = search_service.preflight(search_request)
        except (FileNotFoundError, SQLAlchemyError, ValueError, OSError) as exc:
            preflight_report = IntradayPreflightReport(
                instrument_id=search_request.instrument_id,
                kline_product=resolved_product,
                kline_interval=search_request.kline_interval,
                kline_source=search_request.kline_source,
                as_of=as_of_utc,
                execution_mode=search_request.execution_mode,
                enable_base_models=bool(search_request.enable_base_models),
                min_trading_days_required=search_request.min_trading_days,
                quote_product_code=search_request.quote_product_code,
                quote_source_id=search_request.quote_source_id,
                evaluation_status="blocked",
                ready=False,
                missing_items=[f"冻结 SQLite 快照或登记结构不完整/不可读：{exc}"],
            )
        print(json.dumps(preflight_report.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0 if preflight_report.ready else 2

    @classmethod
    def _run_research_phase(cls, args: argparse.Namespace) -> int:
        """执行 --research-run 驱动的波段离线研究阶段命令（freeze/preflight/validate/accept/verify-report）。"""
        run_dir = Path(args.research_run)
        phase = args.phase
        if not phase:
            print(
                json.dumps({"error": "使用 --research-run 时必须同时指定 --phase"}, ensure_ascii=False), file=sys.stderr
            )
            return 1
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        try:
            if phase == "freeze":
                source_db = Path(args.source_db or "data/quant-agentic.sqlite3")
                result = SwingResearchWorkflowService.freeze(
                    run_dir=run_dir,
                    source_db=source_db,
                    instrument_id=args.instrument_id if args.instrument_id != "SGE_AU9999" else "CZBANK_GOLD",
                    holdout_start_utc=args.holdout_start,
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0
            if phase == "preflight":
                result = SwingResearchWorkflowService.preflight(run_dir=run_dir)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0 if result.get("development_ready") else 2
            if phase in {"validate", "accept", "historical-replay"}:
                manifest = json.loads((run_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
                snapshot_db = Path(manifest["snapshot_db"])
                registry_db = run_dir / "base_models_registry.sqlite3"
                market_bars = MarketBarRepository(snapshot_db, read_only=True)
                products = ProductRepository(database_path=snapshot_db, read_only=True, strict_persisted=False)
                base_deps: BaseModelDependencies | None = None
                if registry_db.exists():
                    RuntimeBootstrap.prepare_native_runtime()
                    isolated_settings = Settings(
                        data_dir=str(run_dir.resolve()),
                        timesfm_enabled=True,
                        kronos_enabled=True,
                        news_enabled=False,
                        live_quotes_enabled=False,
                        market_bars_enabled=False,
                        jd_holdings_sync_enabled=False,
                        news_sync_enabled=False,
                    )
                    base_deps = BaseModelDependencies(
                        isolated_settings,
                        model_registry_repo=ModelRegistryRepository(registry_db, read_only=True),
                        verify_frozen_assets=True,
                    )
                evaluator = FullPipelineEvaluator(
                    market_bars=market_bars,
                    products=products,
                    base_selector=base_deps.base_model_selector if base_deps is not None else None,
                    base_factor_service=base_deps.base_model_factors if base_deps is not None else None,
                )
                if phase == "validate":
                    stride = args.base_factor_stride if args.base_factor_stride > 1 else 96
                    result = SwingResearchWorkflowService.validate(
                        run_dir=run_dir,
                        evaluator=evaluator,
                        max_candidates=args.max_candidates if args.max_candidates is not None else 192,
                        base_factor_stride=stride,
                        kronos_sample_count=args.kronos_sample_count,
                    )
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                    return 0
                if phase == "historical-replay":
                    result = SwingResearchWorkflowService.historical_replay(run_dir=run_dir, evaluator=evaluator)
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                    return 0
                result = SwingResearchWorkflowService.accept(run_dir=run_dir, evaluator=evaluator)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0
            if phase == "verify-report":
                result = SwingResearchWorkflowService.verify_report(run_dir=run_dir)
                hist_json = run_dir / "historical_replay.json"
                if hist_json.is_file():
                    hist_res = SwingResearchWorkflowService.verify_report(
                        run_dir=run_dir,
                        evaluation_filename="historical_replay.json",
                        report_filename="historical_replay_report.md",
                    )
                    result["historical_replay_verification"] = hist_res
                    if not hist_res.get("passed"):
                        result["passed"] = False
                        result["errors"] = [*result.get("errors", []), *hist_res.get("errors", [])]
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0 if result.get("passed") else 2
            print(json.dumps({"error": f"不支持的研究阶段：{phase}"}, ensure_ascii=False), file=sys.stderr)
            return 1
        except Exception as exc:
            logger.exception("波段研究阶段 %s 执行失败", phase)
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1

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
        parser.add_argument("--kline-source", required=False, default=None, help="单一 K 线来源标识（如 sge_daily）")
        parser.add_argument(
            "--as-of",
            required=False,
            default=None,
            help="固定行情快照截止时刻（带时区 ISO8601，如 2026-11-26T07:30:00Z）",
        )
        parser.add_argument(
            "--research-run",
            default=None,
            help="波段离线研究隔离目录（启用多阶段 freeze/preflight/validate/accept/verify-report 闭环）",
        )
        parser.add_argument(
            "--phase",
            default=None,
            choices=["freeze", "preflight", "validate", "historical-replay", "accept", "verify-report"],
            help="配合 --research-run 指定执行的离线研究阶段",
        )
        parser.add_argument(
            "--source-db",
            default=None,
            help="配合 --phase freeze 指定授权只读源数据库路径（默认 data/quant-agentic.sqlite3）",
        )
        parser.add_argument(
            "--holdout-start",
            default=None,
            help="配合 --phase freeze 显式指定全新独立留出窗起点（带时区 ISO8601，如 2026-10-20T00:00:00Z）",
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
        parser.add_argument(
            "--max-candidates",
            type=int,
            default=None,
            help="最多评估的去重候选数量（常规搜索默认 24，--phase validate 默认 192 即每基座组 48）",
        )
        parser.add_argument(
            "--candidate-horizons",
            default=None,
            help="逗号分隔的待搜索候选持有期（如 1d,3d,1w,2w,1m 或简写 swing；留空沿用默认空间）",
        )
        parser.add_argument(
            "--intraday-mode",
            action="store_true",
            default=False,
            help="启用同日平仓日内研究搜索模式（默认关闭）",
        )
        parser.add_argument(
            "--session-mode",
            default=None,
            choices=[m.value for m in SessionMode],
            help="主流程盘型选择模式：asia / europe / us / fused（留空保持历史兼容口径）",
        )
        parser.add_argument(
            "--session-ablation",
            default=None,
            choices=[m.value for m in SessionFactorAblation],
            help="盘段因子消融分组控制（留空时按 session-mode 自动匹配）",
        )
        parser.add_argument(
            "--no-basis-factors",
            action="store_true",
            default=False,
            help="禁用境内外黄金基差因子（默认启用）",
        )
        parser.add_argument(
            "--include-cross-market-factors",
            action="store_true",
            default=False,
            help="启用 8 维跨市场基差与分数阶差分中短线因子（默认关闭）",
        )
        parser.add_argument(
            "--all-session-modes",
            action="store_true",
            default=False,
            help="独立运行全部四种盘型（asia/europe/us/fused）参数搜索并在同折共享通用底座",
        )
        parser.add_argument(
            "--execution-mode",
            default="proxy_v0",
            choices=["proxy_v0", "bank_quote_v1"],
            help="日内执行回放模式：proxy_v0（代理价）或 bank_quote_v1（银行双边报价）",
        )
        parser.add_argument(
            "--enable-base-models",
            action="store_true",
            default=False,
            help="日内研究模式显式启用 TimesFM / Kronos 通用底座因子（默认关闭）",
        )
        parser.add_argument(
            "--base-factor-group",
            default="both_bases",
            choices=["tabular_only", "timesfm_only", "kronos_only", "both_bases"],
            help="启用通用底座时使用的底座因子组（默认 both_bases）",
        )
        parser.add_argument(
            "--trailing-stop-vol-scale",
            default="bar",
            choices=["bar", "daily_atr"],
            help="动态追踪止损与止盈的波动率尺度：bar（柱级波幅）或 daily_atr（因果日级 ATR，默认 bar）",
        )
        parser.add_argument(
            "--preflight-only",
            action="store_true",
            default=False,
            help="仅执行只读预检，输出交易日、拟用切分、最早底座截止与缺项，不读取留出结果或不消耗窗口",
        )
        parser.add_argument("--base-factor-stride", type=int, default=1, help="底座因子推理步长（默认 1）")
        parser.add_argument("--kronos-sample-count", type=int, default=8, help="Kronos 多路径采样次数（默认 8）")
        parser.add_argument(
            "--min-base-factor-coverage",
            type=float,
            default=0.90,
            help="启用底座时每折与留出最低有限值覆盖率门槛（默认 0.90）",
        )
        parser.add_argument(
            "--no-require-interval-training-evidence",
            action="store_true",
            default=False,
            help="跳过底座清单中目标周期训练证据检查（仅用于特殊兼容研究）",
        )
        parser.add_argument("--execution-delay-seconds", type=float, default=60.0, help="信号至可成交的执行延迟（秒）")
        parser.add_argument(
            "--no-new-entry-before-close-minutes",
            type=int,
            default=30,
            help="日内边界前禁止新开仓的提前分钟数（默认 30）",
        )
        parser.add_argument(
            "--force-exit-before-close-minutes",
            type=int,
            default=15,
            help="日内边界前触发强制平仓的提前分钟数（默认 15）",
        )
        parser.add_argument("--quote-product-code", default=None, help="V1 银行双边报价产品编码")
        parser.add_argument("--quote-source-id", default=None, help="V1 授权银行双边报价源标识")
        parser.add_argument("--max-quote-age-seconds", type=float, default=60.0, help="V1 双边报价最大允许陈旧秒数")
        parser.add_argument("--min-trading-days", type=int, default=60, help="日内研究最低完整交易日数门槛（默认 60）")
        parser.add_argument("--min-fold-trades", type=int, default=5, help="日内单验证折最低往返交易笔数（默认 5）")
        parser.add_argument("--min-fold-trade-days", type=int, default=3, help="日内单验证折最低活跃交易日数（默认 3）")
        parser.add_argument("--min-holdout-trades", type=int, default=15, help="日内留出集最低往返交易笔数（默认 15）")
        parser.add_argument(
            "--min-holdout-trade-days", type=int, default=10, help="日内留出集最低活跃交易日数（默认 10）"
        )
        parser.add_argument(
            "--min-new-trading-days-for-reeval",
            type=int,
            default=20,
            help="连续复评所需新增未验收交易日数（默认 20）",
        )
        parser.add_argument(
            "--max-drawdown-budget-pct", type=float, default=5.0, help="日内最大回撤风险预算（%%，默认 5.0）"
        )
        parser.add_argument(
            "--output-dir",
            default=None,
            help="隔离研究报告输出目录（日内模式默认写入 DATA_DIR/fusion_pipeline_search/intraday）",
        )
        return parser

    @classmethod
    def run(cls, argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
        """执行参数搜索并写入报告，推荐返回 0，数据不足或未通过返回 2，异常返回 1。"""
        try:
            args = cls.build_parser().parse_args(list(argv) if argv is not None else None)
            if args.research_run:
                return cls._run_research_phase(args)
            if not args.kline_source or not args.as_of:
                raise ValueError("未指定 --research-run 时必须同时提供 --kline-source 与 --as-of")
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
                max_candidates=args.max_candidates if args.max_candidates is not None else 24,
                candidate_horizons=cls._parse_candidate_horizons(args.candidate_horizons),
                intraday_mode=args.intraday_mode,
                session_mode=SessionMode(args.session_mode) if args.session_mode else None,
                session_ablation=SessionFactorAblation(args.session_ablation) if args.session_ablation else None,
                include_basis_factors=not args.no_basis_factors,
                include_cross_market_factors=bool(args.include_cross_market_factors),
                execution_mode=args.execution_mode,
                enable_base_models=bool(args.enable_base_models),
                base_factor_group=args.base_factor_group,
                trailing_stop_vol_scale=args.trailing_stop_vol_scale,
                base_factor_stride=args.base_factor_stride,
                kronos_sample_count=args.kronos_sample_count,
                min_base_factor_coverage=args.min_base_factor_coverage,
                require_interval_training_evidence=not args.no_require_interval_training_evidence,
                execution_delay_seconds=args.execution_delay_seconds,
                no_new_entry_before_close_minutes=args.no_new_entry_before_close_minutes,
                force_exit_before_close_minutes=args.force_exit_before_close_minutes,
                quote_product_code=args.quote_product_code,
                quote_source_id=args.quote_source_id,
                max_quote_age_seconds=args.max_quote_age_seconds,
                min_trading_days=args.min_trading_days,
                min_fold_trades=args.min_fold_trades,
                min_fold_trade_days=args.min_fold_trade_days,
                min_holdout_trades=args.min_holdout_trades,
                min_holdout_trade_days=args.min_holdout_trade_days,
                min_new_trading_days_for_reeval=args.min_new_trading_days_for_reeval,
                max_drawdown_budget_pct=args.max_drawdown_budget_pct,
            )
        except (SystemExit, ValueError) as exc:
            if isinstance(exc, SystemExit):
                return 0 if exc.code == 0 else 1
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        try:
            need_bases = bool(search_request.enable_base_models) and search_request.base_factor_group != "tabular_only"
            resolved = settings or Settings(
                timesfm_enabled=need_bases and not args.preflight_only,
                kronos_enabled=need_bases and not args.preflight_only,
                news_enabled=False,
                live_quotes_enabled=False,
                market_bars_enabled=False,
                jd_holdings_sync_enabled=False,
                news_sync_enabled=False,
            )
            stable_intraday_registry_dir = resolved.resolved_data_dir / "fusion_pipeline_search" / "intraday"
            if args.output_dir:
                report_dir = Path(args.output_dir)
            elif search_request.intraday_mode:
                report_dir = stable_intraday_registry_dir
            else:
                report_dir = resolved.resolved_data_dir / "fusion_pipeline_search"

            if args.preflight_only:
                return cls._run_preflight_readonly(
                    search_request,
                    resolved=resolved,
                    report_dir=report_dir,
                    stable_intraday_registry_dir=stable_intraday_registry_dir,
                )

            if need_bases:
                RuntimeBootstrap.prepare_native_runtime()
            market_bars = MarketBarRepository(resolved.database_path)
            products = ProductRepository(
                database_path=resolved.database_path,
                strict_persisted=search_request.intraday_mode,
            )
            base_deps = (
                BaseModelDependencies(resolved, verify_frozen_assets=search_request.intraday_mode)
                if need_bases
                else None
            )
            evaluator = FullPipelineEvaluator(
                market_bars=market_bars,
                products=products,
                base_selector=base_deps.base_model_selector if base_deps is not None else None,
                base_factor_service=base_deps.base_model_factors if base_deps is not None else None,
            )
            repo = FusionPipelineSearchRepository(
                report_dir,
                registry_dir=stable_intraday_registry_dir if search_request.intraday_mode else None,
            )
            quote_repo = (
                QuoteRepository(resolved.resolved_data_dir / "quotes", database_path=resolved.database_path)
                if search_request.execution_mode == "bank_quote_v1"
                else None
            )
            search_service = FullPipelineSearchService(
                evaluator=evaluator,
                quote_repo=quote_repo,
                search_repo=repo if search_request.intraday_mode else None,
            )

            if args.all_session_modes:
                multi_report = search_service.search_four_modes(search_request)
                mode_outputs: dict[str, dict[str, object]] = {}
                for mode_key, mode_rep in multi_report.modes.items():
                    if mode_rep.reused_from_run_id:
                        m_path = repo.resolve_report_path_for_run(mode_rep.reused_from_run_id)
                    else:
                        m_path = repo.save(mode_rep)
                    m_e11 = (
                        next(
                            (r for r in mode_rep.holdout.candidate_ablations if r.experiment_code == "E11"),
                            None,
                        )
                        if mode_rep.holdout is not None
                        else None
                    )
                    mode_outputs[mode_key] = {
                        "run_id": mode_rep.run_id,
                        "status": mode_rep.status,
                        "report_path": str(m_path),
                        "selected_candidate_id": mode_rep.selected_candidate_id,
                        "holdout_e11_return_pct": m_e11.total_net_return_pct if m_e11 else None,
                        "session_diagnostics": (
                            mode_rep.session_diagnostics.model_dump(mode="json")
                            if mode_rep.session_diagnostics
                            else None
                        ),
                        "failure_reasons": mode_rep.failure_reasons,
                    }
                multi_output = {
                    "run_id": multi_report.run_id,
                    "instrument_id": multi_report.instrument_id,
                    "kline_product": multi_report.kline_product,
                    "kline_interval": multi_report.kline_interval,
                    "kline_source": multi_report.kline_source,
                    "as_of": multi_report.as_of.isoformat(),
                    "enable_base_models": multi_report.enable_base_models,
                    "frozen_base_models": (
                        multi_report.frozen_base_models.model_dump(mode="json")
                        if multi_report.frozen_base_models
                        else None
                    ),
                    "best_mode": multi_report.best_mode.value if multi_report.best_mode else None,
                    "modes": mode_outputs,
                }
                print(json.dumps(multi_output, ensure_ascii=False, indent=2))
                return 0 if multi_report.best_mode is not None else 2

            report = search_service.search(search_request)
            if report.reused_from_run_id:
                report_path = repo.resolve_report_path_for_run(report.reused_from_run_id)
            else:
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
                "intraday_mode": report.intraday_mode,
                "session_mode": report.session_mode.value if report.session_mode else None,
                "session_ablation": report.session_ablation.value if report.session_ablation else None,
                "session_diagnostics": (
                    report.session_diagnostics.model_dump(mode="json") if report.session_diagnostics else None
                ),
                "execution_mode": report.execution_mode,
                "model_integration_signed_off": report.model_integration_signed_off,
                "retrospective_replay": report.retrospective_replay,
                "frozen_base_models": (
                    report.frozen_base_models.model_dump(mode="json") if report.frozen_base_models else None
                ),
                "paired_ablation_summary": [row.model_dump(mode="json") for row in report.paired_ablation_summary],
                "reused_from_run_id": report.reused_from_run_id,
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
