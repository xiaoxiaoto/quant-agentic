"""全流程端到端融合实验与 E00-E11 消融回测编排服务。

从本地 SQLite 历史 K 线出发，支持两种运行模式：
1. registered 模式：训练并登记 HMM 与融合头至 SQLite model_registry，写入 OOF 因子与实验记录，可选自动晋升；
2. research 模式：锁定单一来源与截止时刻，采用临时目录无副作用执行严格 70%/30% 隔离复盘，不写任何持久化状态。
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from numpy.typing import NDArray

from src.agents.fusion import FusionModelAgent
from src.agents.hmm import HMMRegimeAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import FactorSnapshot, HMMRegimeState, ModelPrediction
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.model_registry import BaseFactorSpec, ExperimentRunEntry, FusionBarFeatureSource
from src.contracts.domains.product import FeeRule, SessionConfig
from src.contracts.enums.trading import HoldingPeriod, SessionMode
from src.contracts.schemas.fusion import (
    FullPipelineDefaultsResponse,
    FullPipelineExperimentReport,
    FullPipelineExperimentRequest,
    FullPipelinePresetSummary,
    FullPipelineSearchReport,
    PipelineStageSummary,
)
from src.repositories.fusion_pipeline_search import FusionPipelineSearchRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.repositories.product import ProductRepository
from src.repositories.quote import QuoteRepository
from src.services.execution.intraday_replay import IntradayReplayEngine
from src.services.market.cost_calculator import CostCalculator
from src.services.prediction.fusion_factors import FusionFactorBuilder
from src.services.prediction.fusion_training import FusionTrainingService
from src.services.prediction.model_registry_service import ModelRegistryService
from src.services.research.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.research.full_pipeline_search import FullPipelineSearchService

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class FullPipelineExperimentService:
    """面向整个两级融合主流程的端到端训练、严格复盘、消融回测与默认参数服务。"""

    def __init__(
        self,
        *,
        market_bars: MarketBarRepository,
        products: ProductRepository,
        fusion_training: FusionTrainingService,
        model_registry_repo: ModelRegistryRepository,
        model_registry_service: ModelRegistryService,
        evaluator: FullPipelineEvaluator | None = None,
        preset_reports: Mapping[tuple[str, str, str], FullPipelineSearchReport] | None = None,
        search_repo: FusionPipelineSearchRepository | None = None,
        intraday_search_repo: FusionPipelineSearchRepository | None = None,
        quote_repo: QuoteRepository | None = None,
    ) -> None:
        self._market_bars = market_bars
        self._products = products
        self._fusion_training = fusion_training
        self._registry_repo = model_registry_repo
        self._registry_service = model_registry_service
        self._evaluator = evaluator or FullPipelineEvaluator(market_bars=market_bars, products=products)
        self._quote_repo = quote_repo
        self._preset_reports: dict[tuple[str, str, str], FullPipelineSearchReport] = (
            dict(preset_reports) if preset_reports else {}
        )
        self._search_repo = search_repo
        self._intraday_search_repo = intraday_search_repo

    @classmethod
    def _generate_oof_hmm_states(
        cls,
        hmm_obs: NDArray[Any],
        *,
        split_idx: int,
        n_states: int,
        seed: int = 42,
    ) -> tuple[int, dict[int, HMMRegimeState]]:
        """委托共享评估器执行滚动折外 HMM 拟合。"""
        return FullPipelineEvaluator.generate_oof_hmm_states(
            hmm_obs,
            split_idx=split_idx,
            n_states=n_states,
            seed=seed,
        )

    @classmethod
    def _simulate_strategy(
        cls,
        *,
        bars: Sequence[KLineBar],
        start_idx: int,
        signals: Sequence[int],
        fee_rule: FeeRule,
        spread_pct: float,
        use_state_machine: bool,
        use_portfolio_gate: bool,
        max_gold_exposure_pct: float,
        instrument_id: str,
        cooldown_seconds: float = 0.0,
        proposed_position_pct: float = 0.50,
        other_instruments_exposure_cny: float = 0.0,
        execution_log: list[dict[str, Any]] | None = None,
    ) -> tuple[float, float, float, float, int, float, int]:
        """委托共享评估器执行严格扣费策略回放。"""
        return FullPipelineEvaluator.simulate_strategy(
            bars=bars,
            start_idx=start_idx,
            signals=signals,
            fee_rule=fee_rule,
            spread_pct=spread_pct,
            use_state_machine=use_state_machine,
            use_portfolio_gate=use_portfolio_gate,
            max_gold_exposure_pct=max_gold_exposure_pct,
            instrument_id=instrument_id,
            cooldown_seconds=cooldown_seconds,
            proposed_position_pct=proposed_position_pct,
            other_instruments_exposure_cny=other_instruments_exposure_cny,
            execution_log=execution_log,
        )

    @staticmethod
    def _build_preset_summary(report: FullPipelineSearchReport) -> FullPipelinePresetSummary:
        """从已通过留出集验收的搜索报告构造前端展示摘要。"""
        evidence = report.data_evidence
        holdout = report.holdout
        selected = next((c for c in report.candidates if c.candidate_id == report.selected_candidate_id), None)
        val_start = None
        val_end = None
        if selected and selected.folds:
            valid_folds = [f for f in selected.folds if f.valid]
            if valid_folds:
                val_start = valid_folds[0].test_start_time
                val_end = valid_folds[-1].test_end_time
        holdout_by_code = {row.experiment_code: row for row in (holdout.candidate_ablations if holdout else [])}
        e11 = holdout_by_code.get("E11")
        e00 = holdout_by_code.get("E00")
        e01 = holdout_by_code.get("E01")
        return FullPipelinePresetSummary(
            run_id=report.run_id,
            schema_version=report.schema_version,
            kline_source=report.kline_source,
            as_of=report.as_of,
            data_hash=evidence.data_hash if evidence else "",
            total_bars=evidence.total_bars if evidence else 0,
            validation_start_time=val_start,
            validation_end_time=val_end,
            holdout_start_time=holdout.test_start_time if holdout else None,
            holdout_end_time=holdout.test_end_time if holdout else None,
            holdout_e11_return_pct=e11.total_net_return_pct if e11 else None,
            holdout_e11_max_drawdown_pct=e11.max_drawdown_pct if e11 else None,
            holdout_e11_sharpe_ratio=e11.sharpe_ratio if e11 else None,
            holdout_e11_trade_count=e11.trade_count if e11 else None,
            holdout_baseline_e11_return_pct=(
                holdout.baseline_e11.total_net_return_pct if (holdout and holdout.baseline_e11) else None
            ),
            holdout_e00_return_pct=e00.total_net_return_pct if e00 else None,
            holdout_e01_return_pct=e01.total_net_return_pct if e01 else None,
            factor_coverage=evidence.factor_coverage if evidence else {},
            executed_at=report.executed_at,
        )

    def _find_latest_non_recommended_report(
        self,
        *,
        instrument_id: str,
        kline_product: str,
        kline_interval: str,
    ) -> FullPipelineSearchReport | None:
        """查找同作用域最近一次被拒绝或数据不足的搜索报告，用于返回具体回退原因。"""
        if self._search_repo is None:
            return None
        for run_id in self._search_repo.list_run_ids():
            try:
                report = self._search_repo.load(run_id)
            except (OSError, ValueError):
                continue
            if (
                report.instrument_id == instrument_id
                and report.kline_product == kline_product
                and report.kline_interval == kline_interval
                and report.status in ("rejected", "insufficient_data")
            ):
                return report
        return None

    def _verify_preset_binding(
        self,
        *,
        request: FullPipelineExperimentRequest,
        kline_product: str,
        data_hash: str,
        execution_time_policy: str,
        product_config_version: str,
        buy_fee_rate: float,
        sell_fee_rate: float,
        kline_source: str,
        as_of: datetime,
    ) -> tuple[str | None, Literal["matched", "invalidated", "not_applicable"], list[str]]:
        """仅对当前作用域已加载且通过验收校验的推荐报告核对快照哈希、执行口径与费用一致性。"""
        scope_key = (request.instrument_id, kline_product, request.kline_interval)
        bound_preset = self._preset_reports.get(scope_key)
        target_run_id = request.preset_run_id or (bound_preset.run_id if bound_preset is not None else None)
        if target_run_id is None:
            return None, "not_applicable", []

        if bound_preset is None or bound_preset.run_id != target_run_id:
            detail_reason = f"报告 {target_run_id} 未作为当前作用域 {scope_key} 的已验收推荐配置加载"
            if self._search_repo is not None:
                try:
                    inspected = self._search_repo.load(target_run_id)
                except (OSError, ValueError):
                    inspected = None
                if inspected is not None:
                    try:
                        FullPipelineSearchService.validate_recommended_report(inspected)
                    except ValueError as exc:
                        detail_reason = str(exc)
                    else:
                        inspected_scope = (
                            inspected.instrument_id,
                            inspected.kline_product,
                            inspected.kline_interval,
                        )
                        if inspected_scope != scope_key:
                            detail_reason = (
                                f"报告 {target_run_id} 作用域 {inspected_scope} 与当前请求 {scope_key} 不一致"
                            )
            return target_run_id, "invalidated", [detail_reason]

        try:
            FullPipelineSearchService.validate_recommended_report(bound_preset)
        except ValueError as exc:
            return target_run_id, "invalidated", [str(exc)]

        ev = bound_preset.data_evidence
        if ev is None:
            return target_run_id, "invalidated", [f"原验收报告 {target_run_id} 缺少数据证据"]

        reasons: list[str] = []
        accepted = bound_preset.recommended_params
        if accepted is not None and (
            request.training_cutoff_at != accepted.training_cutoff_at
            or request.training_lookback_bars != accepted.training_lookback_bars
            or request.training_half_life_samples != accepted.training_half_life_samples
        ):
            reasons.append("训练截止时间或训练窗口已变更")
        if accepted is not None and (
            request.intraday_mode != accepted.intraday_mode
            or request.execution_mode != accepted.execution_mode
            or request.base_factor_group != accepted.base_factor_group
            or request.frozen_timesfm_model_id != accepted.frozen_timesfm_model_id
            or request.frozen_kronos_model_id != accepted.frozen_kronos_model_id
        ):
            reasons.append("日内研究模式、执行口径或冻结底座版本已变更")
        if accepted is not None and request.max_holding_days != accepted.max_holding_days:
            reasons.append("最长持仓期限已变更")
        if accepted is not None and request.calibration_recent_samples != accepted.calibration_recent_samples:
            reasons.append("近期收益校准窗口已变更")
        if accepted is not None and request.enable_base_models != accepted.enable_base_models:
            reasons.append(
                f"底座因子开关已变更（当前 {request.enable_base_models} != 验收 {accepted.enable_base_models}）"
            )
        if accepted is not None and request.kronos_sample_count != accepted.kronos_sample_count:
            reasons.append(
                f"Kronos 采样次数已变更（当前 {request.kronos_sample_count} != 验收 {accepted.kronos_sample_count}）"
            )
        if accepted is not None and request.base_factor_stride != accepted.base_factor_stride:
            reasons.append(
                f"底座因子推理步长已变更（当前 {request.base_factor_stride} != 验收 {accepted.base_factor_stride}）"
            )
        if data_hash != ev.data_hash:
            reasons.append(f"行情快照哈希已变更（当前 {data_hash[:12]} != 验收 {ev.data_hash[:12]}）")
        if execution_time_policy != ev.execution_time_policy:
            reasons.append(f"执行开盘时间口径已变更（当前 {execution_time_policy} != 验收 {ev.execution_time_policy}）")
        if product_config_version != ev.product_config_version:
            reasons.append(f"产品配置版本已变更（当前 {product_config_version} != 验收 {ev.product_config_version}）")
        if not math.isclose(buy_fee_rate, ev.buy_fee_rate, rel_tol=0.0, abs_tol=1e-12):
            reasons.append(f"买入费率已变更（当前 {buy_fee_rate:.6f} != 验收 {ev.buy_fee_rate:.6f}）")
        if not math.isclose(sell_fee_rate, ev.sell_fee_rate, rel_tol=0.0, abs_tol=1e-12):
            reasons.append(f"卖出费率已变更（当前 {sell_fee_rate:.6f} != 验收 {ev.sell_fee_rate:.6f}）")
        if not math.isclose(request.spread_pct, ev.spread_pct, rel_tol=0.0, abs_tol=1e-12):
            reasons.append(f"模拟点差已变更（当前 {request.spread_pct:.6f} != 验收 {ev.spread_pct:.6f}）")
        if not math.isclose(
            request.other_instruments_exposure_cny,
            ev.other_instruments_exposure_cny,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            reasons.append(
                f"其他标的敞口已变更（当前 {request.other_instruments_exposure_cny:.2f} "
                f"!= 验收 {ev.other_instruments_exposure_cny:.2f}）"
            )
        if kline_source != bound_preset.kline_source:
            reasons.append(f"K 线来源已变更（当前 {kline_source} != 验收 {bound_preset.kline_source}）")
        if as_of.astimezone(UTC) != bound_preset.as_of.astimezone(UTC):
            reasons.append(f"快照截止时刻已变更（当前 {as_of.isoformat()} != 验收 {bound_preset.as_of.isoformat()}）")

        if reasons:
            return target_run_id, "invalidated", reasons
        return target_run_id, "matched", []

    @staticmethod
    def _split_snapshot(
        bars: Sequence[KLineBar],
        request: FullPipelineExperimentRequest,
        *,
        session_config: SessionConfig | None = None,
    ) -> tuple[int, int, int]:
        """从已按可用时间排序的严格快照解析滚动复训与回放的边界。"""
        if request.intraday_mode:
            _, (h_fit_end, h_test_start, h_test_end, _, _), _ = FullPipelineEvaluator.compute_intraday_splits(
                bars=bars,
                session_config=session_config,
                kline_interval=request.kline_interval,
                horizons=request.horizons,
                execution_delay_seconds=request.execution_delay_seconds,
                no_new_entry_before_close_minutes=request.no_new_entry_before_close_minutes,
            )
            return h_fit_end, h_test_start, h_test_end
        cutoff = request.training_cutoff_at
        fit_end = (
            sum(FullPipelineEvaluator.bar_available_at_utc(bar) <= cutoff for bar in bars)
            if cutoff is not None
            else None
        )
        return FullPipelineEvaluator.compute_holdout_split(
            total_bars=len(bars), kline_interval=request.kline_interval, horizons=request.horizons, fit_end=fit_end
        )

    def _run_research_pipeline(
        self,
        request: FullPipelineExperimentRequest,
        *,
        run_id: str,
        now: datetime,
    ) -> FullPipelineExperimentReport:
        """执行无持久化副作用的严格研究复盘分支。"""
        if not request.kline_source or request.as_of is None:
            raise ValueError("严格研究模式必须提供单一 kline_source 与带时区的 as_of")
        snapshot = self._evaluator.load_strict_snapshot(
            instrument_id=request.instrument_id,
            kline_product=request.kline_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source,
            as_of=request.as_of,
            spread_pct=request.spread_pct,
            other_instruments_exposure_cny=request.other_instruments_exposure_cny,
        )
        bars = snapshot.bars
        if len(bars) < 60:
            raise ValueError(
                f"固定快照 {snapshot.evidence.kline_product} "
                f"({request.kline_interval}/{snapshot.evidence.kline_source}) "
                f"K 线不足：当前 {len(bars)} 根，至少需要 60 根"
            )
        bound_report: FullPipelineSearchReport | None = None
        if request.preset_run_id:
            repos_to_try = (
                [r for r in (self._intraday_search_repo, self._search_repo) if r is not None]
                if request.intraday_mode
                else ([self._search_repo] if self._search_repo is not None else [])
            )
            last_load_err: ValueError | None = None
            for candidate_repo in repos_to_try:
                try:
                    bound_report = candidate_repo.load(request.preset_run_id)
                    break
                except ValueError as exc:
                    last_load_err = exc
            if bound_report is None and last_load_err is not None and request.intraday_mode:
                for preset in self._preset_reports.values():
                    if preset.run_id == request.preset_run_id:
                        bound_report = preset
                        break
                if bound_report is None:
                    raise ValueError(
                        f"无法加载原日内研究报告 {request.preset_run_id}：{last_load_err}"
                    ) from last_load_err
            if bound_report is None:
                for preset in self._preset_reports.values():
                    if preset.run_id == request.preset_run_id:
                        bound_report = preset
                        break
            if bound_report is None and request.intraday_mode:
                raise ValueError(f"无法定位原日内研究报告 {request.preset_run_id}（缺少绑定报告或 search_repo）")

        if bound_report is not None and request.intraday_mode:
            if request.replay_fold_index is not None:
                target_cand = next(
                    (c for c in bound_report.candidates if c.candidate_id == bound_report.selected_candidate_id),
                    bound_report.candidates[0] if bound_report.candidates else None,
                )
                target_fold = (
                    next((f for f in target_cand.folds if f.fold_index == request.replay_fold_index), None)
                    if target_cand is not None
                    else None
                )
                if target_fold is None:
                    raise ValueError(
                        f"原研究报告 {bound_report.run_id} 中不存在第 {request.replay_fold_index} 折切分，无法复盘"
                    )
                fit_end, test_start, test_end = target_fold.fit_end, target_fold.test_start, target_fold.test_end
            elif bound_report.holdout is not None:
                fit_end = bound_report.holdout.fit_end
                test_start = bound_report.holdout.test_start
                test_end = bound_report.holdout.test_end
            else:
                raise ValueError(f"原研究报告 {bound_report.run_id} 缺少留出切分证据，且未指定 replay_fold_index")
            if (
                request.frozen_fit_end is not None
                or request.frozen_test_start is not None
                or request.frozen_test_end is not None
            ):
                if (
                    request.frozen_fit_end != fit_end
                    or request.frozen_test_start != test_start
                    or request.frozen_test_end != test_end
                ):
                    raise ValueError(
                        f"原研究报告 {bound_report.run_id} 绑定切分 [{fit_end}, {test_start}, {test_end}) "
                        f"与显式请求切分 [{request.frozen_fit_end}, {request.frozen_test_start}, "
                        f"{request.frozen_test_end}) 冲突，禁止篡改切分复盘"
                    )
        elif (
            request.frozen_fit_end is not None
            and request.frozen_test_start is not None
            and request.frozen_test_end is not None
        ):
            fit_end, test_start, test_end = (
                request.frozen_fit_end,
                request.frozen_test_start,
                request.frozen_test_end,
            )
        else:
            fit_end, test_start, test_end = self._split_snapshot(
                bars,
                request,
                session_config=snapshot.session_config,
            )
        purge_steps = test_start - fit_end
        if fit_end < 30 or test_start >= test_end - 1 or test_end > len(bars):
            raise ValueError(
                f"固定快照样本量 {len(bars)} 不足以支持切分 [{fit_end}, {test_start}, {test_end}) "
                f"与 {purge_steps} 步严格隔离期"
            )

        effective_req = request.model_copy(
            update={
                "kline_product": snapshot.evidence.kline_product,
                "kline_source": snapshot.evidence.kline_source,
                "as_of": snapshot.evidence.as_of,
                "auto_promote": False,
            }
        )
        # 绑定原日内研究报告时严格核验行情哈希、规则版本、执行口径与冻结底座身份
        if bound_report is not None and effective_req.intraday_mode:
            replay_mismatches: list[str] = []
            if bound_report.instrument_id != effective_req.instrument_id:
                replay_mismatches.append(
                    f"交易标的不符（原报告 {bound_report.instrument_id}，当前 {effective_req.instrument_id}）"
                )
            if bound_report.kline_product != snapshot.evidence.kline_product:
                replay_mismatches.append(
                    f"K 线品种不符（原报告 {bound_report.kline_product}，当前 {snapshot.evidence.kline_product}）"
                )
            if bound_report.kline_source != snapshot.evidence.kline_source:
                replay_mismatches.append(
                    f"K 线来源不符（原报告 {bound_report.kline_source}，当前 {snapshot.evidence.kline_source}）"
                )
            if bound_report.data_evidence is None:
                replay_mismatches.append("原报告缺少行情快照证据（data_evidence）")
            else:
                if bound_report.data_evidence.data_hash != snapshot.evidence.data_hash:
                    replay_mismatches.append(
                        f"行情快照哈希不符（原报告 {bound_report.data_evidence.data_hash[:12]}，"
                        f"当前 {snapshot.evidence.data_hash[:12]}）"
                    )
                if bound_report.data_evidence.product_config_version != snapshot.evidence.product_config_version:
                    replay_mismatches.append(
                        f"产品费率规则版本不符（原报告 {bound_report.data_evidence.product_config_version}，"
                        f"当前 {snapshot.evidence.product_config_version}）"
                    )
            if bound_report.intraday_evidence is not None:
                if bound_report.intraday_evidence.calendar_version != snapshot.calendar_version:
                    replay_mismatches.append(
                        f"交易日历版本不符（原报告 {bound_report.intraday_evidence.calendar_version}，"
                        f"当前 {snapshot.calendar_version}）"
                    )
                if effective_req.execution_mode == "bank_quote_v1":
                    if (
                        bound_report.intraday_evidence.quote_product_code
                        and effective_req.quote_product_code != bound_report.intraday_evidence.quote_product_code
                    ):
                        replay_mismatches.append(
                            f"V1 报价产品编码不符（原报告 {bound_report.intraday_evidence.quote_product_code}，"
                            f"当前 {effective_req.quote_product_code}）"
                        )
                    if (
                        bound_report.intraday_evidence.quote_source_id
                        and effective_req.quote_source_id != bound_report.intraday_evidence.quote_source_id
                    ):
                        replay_mismatches.append(
                            f"V1 报价来源不符（原报告 {bound_report.intraday_evidence.quote_source_id}，"
                            f"当前 {effective_req.quote_source_id}）"
                        )
            if bound_report.execution_mode != effective_req.execution_mode:
                replay_mismatches.append(
                    f"执行模式不符（原报告 {bound_report.execution_mode}，当前 {effective_req.execution_mode}）"
                )
            selected_cand = next(
                (c for c in bound_report.candidates if c.candidate_id == bound_report.selected_candidate_id),
                None,
            )
            expected_params = bound_report.recommended_params or (
                selected_cand.params if selected_cand is not None else None
            )
            if expected_params is not None:
                expected_enable_base = bool(
                    expected_params.enable_base_models and expected_params.base_factor_group != "tabular_only"
                )
            else:
                expected_enable_base = bound_report.frozen_base_models is not None
            if expected_enable_base and not effective_req.enable_base_models:
                replay_mismatches.append("原报告选定候选启用了冻结通用底座，绑定复盘禁止关闭 enable_base_models")
            elif not expected_enable_base and effective_req.enable_base_models:
                replay_mismatches.append("原报告选定候选未启用通用底座，绑定复盘禁止开启 enable_base_models")
            if expected_params is not None:
                if effective_req.base_factor_group != expected_params.base_factor_group:
                    replay_mismatches.append(
                        f"底座消融组别不符（原报告 {expected_params.base_factor_group}，"
                        f"当前 {effective_req.base_factor_group}）"
                    )
                if not math.isclose(
                    effective_req.execution_delay_seconds,
                    expected_params.execution_delay_seconds,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                ):
                    replay_mismatches.append(
                        f"执行延迟不符（原报告 {expected_params.execution_delay_seconds}s，"
                        f"当前 {effective_req.execution_delay_seconds}s）"
                    )
                if not math.isclose(
                    effective_req.max_quote_age_seconds,
                    expected_params.max_quote_age_seconds,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                ):
                    replay_mismatches.append(
                        f"V1 报价最大陈旧秒数不符（原报告 {expected_params.max_quote_age_seconds}s，"
                        f"当前 {effective_req.max_quote_age_seconds}s）"
                    )
                if not math.isclose(effective_req.spread_pct, expected_params.spread_pct, rel_tol=0.0, abs_tol=1e-12):
                    replay_mismatches.append(
                        f"点差比例不符（原报告 {expected_params.spread_pct}，当前 {effective_req.spread_pct}）"
                    )
                if (
                    effective_req.no_new_entry_before_close_minutes != expected_params.no_new_entry_before_close_minutes
                    or effective_req.force_exit_before_close_minutes != expected_params.force_exit_before_close_minutes
                    or effective_req.is_programmatic_execution != expected_params.is_programmatic_execution
                ):
                    replay_mismatches.append("日内禁开仓/强平边界或程序化执行口径与原报告选定候选不符")
                if (
                    list(effective_req.horizons) != list(expected_params.horizons)
                    or effective_req.enable_hmm != expected_params.enable_hmm
                    or effective_req.hmm_n_states != expected_params.hmm_n_states
                    or effective_req.num_boost_round != expected_params.num_boost_round
                    or not math.isclose(
                        effective_req.learning_rate, expected_params.learning_rate, rel_tol=0.0, abs_tol=1e-12
                    )
                    or not math.isclose(
                        effective_req.entry_threshold, expected_params.entry_threshold, rel_tol=0.0, abs_tol=1e-12
                    )
                    or not math.isclose(
                        effective_req.exit_threshold, expected_params.exit_threshold, rel_tol=0.0, abs_tol=1e-12
                    )
                    or not math.isclose(
                        effective_req.cost_deadband_multiplier,
                        expected_params.cost_deadband_multiplier,
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                    or not math.isclose(
                        effective_req.lambda_downside, expected_params.lambda_downside, rel_tol=0.0, abs_tol=1e-12
                    )
                    or not math.isclose(
                        effective_req.lambda_uncertainty, expected_params.lambda_uncertainty, rel_tol=0.0, abs_tol=1e-12
                    )
                    or not math.isclose(
                        effective_req.proposed_position_pct,
                        expected_params.proposed_position_pct,
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                    or not math.isclose(
                        effective_req.max_gold_exposure_pct,
                        expected_params.max_gold_exposure_pct,
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                    or effective_req.cooldown_seconds != expected_params.cooldown_seconds
                ):
                    replay_mismatches.append("策略训练或信号风控参数与原报告选定候选不符")
            if expected_enable_base and bound_report.frozen_base_models is not None:
                fb = bound_report.frozen_base_models
                if (
                    effective_req.frozen_timesfm_model_id
                    and effective_req.frozen_timesfm_model_id != fb.timesfm_model_id
                ):
                    replay_mismatches.append(
                        f"TimesFM 冻结模型 ID 不符（原报告 {fb.timesfm_model_id}，"
                        f"当前 {effective_req.frozen_timesfm_model_id}）"
                    )
                if effective_req.frozen_kronos_model_id and effective_req.frozen_kronos_model_id != fb.kronos_model_id:
                    replay_mismatches.append(
                        f"Kronos 冻结模型 ID 不符（原报告 {fb.kronos_model_id}，"
                        f"当前 {effective_req.frozen_kronos_model_id}）"
                    )
                effective_req = effective_req.model_copy(
                    update={
                        "frozen_timesfm_model_id": effective_req.frozen_timesfm_model_id or fb.timesfm_model_id,
                        "frozen_kronos_model_id": effective_req.frozen_kronos_model_id or fb.kronos_model_id,
                        "base_factor_stride": fb.base_factor_stride,
                        "kronos_sample_count": fb.kronos_sample_count,
                    }
                )
            if replay_mismatches:
                raise ValueError(f"原日内研究报告 {bound_report.run_id} 不可复盘：{'；'.join(replay_mismatches)}")

        preset_run_id, preset_status, invalidation_reasons = self._verify_preset_binding(
            request=effective_req,
            kline_product=snapshot.evidence.kline_product,
            data_hash=snapshot.evidence.data_hash,
            execution_time_policy=snapshot.evidence.execution_time_policy,
            product_config_version=snapshot.evidence.product_config_version,
            buy_fee_rate=snapshot.evidence.buy_fee_rate,
            sell_fee_rate=snapshot.evidence.sell_fee_rate,
            kline_source=snapshot.evidence.kline_source,
            as_of=snapshot.evidence.as_of,
        )
        v1_quotes = None
        if effective_req.intraday_mode:
            actual_snap_id, actual_map_digest = self._evaluator.load_and_verify_authorized_snapshot(
                instrument_id=effective_req.instrument_id,
                kline_product=snapshot.evidence.kline_product,
                kline_interval=effective_req.kline_interval,
                kline_source=snapshot.evidence.kline_source,
                execution_mode=effective_req.execution_mode,
                quote_product_code=effective_req.quote_product_code,
                quote_source_id=effective_req.quote_source_id,
            )
            if bound_report is not None and bound_report.intraday_evidence is not None:
                ie = bound_report.intraday_evidence
                if ie.snapshot_id and actual_snap_id != ie.snapshot_id:
                    raise ValueError(f"授权快照 ID 不符（原报告 {ie.snapshot_id}，当前 {actual_snap_id}），不可复盘")
                if ie.authorized_mapping_digest and actual_map_digest != ie.authorized_mapping_digest:
                    raise ValueError("授权快照映射声明摘要不符，不可复盘")
        if effective_req.intraday_mode and effective_req.execution_mode == "bank_quote_v1":
            if self._quote_repo is None or not effective_req.quote_product_code or not effective_req.quote_source_id:
                raise ValueError("无法绑定原 V1 银行双边报价（缺少 QuoteRepository 或报价标识），日内 V1 研究不可复盘")
            raw_quotes = self._quote_repo.query_frozen_pit_series(
                start_time=FullPipelineEvaluator.bar_time_utc(bars[0]),
                end_time=snapshot.evidence.as_of,
                as_of=snapshot.evidence.as_of,
                product_code=effective_req.quote_product_code,
                valid_only=True,
                exclude_synthetic=True,
            )
            v1_quotes = IntradayReplayEngine.filter_v1_quotes(
                raw_quotes,
                product_code=effective_req.quote_product_code,
                source_id=effective_req.quote_source_id,
                as_of=snapshot.evidence.as_of,
            )
            if not v1_quotes:
                raise ValueError(
                    f"无法绑定原 V1 银行双边报价（{effective_req.quote_product_code}/{effective_req.quote_source_id} "
                    "无真实非合成报价），日内 V1 研究不可复盘"
                )
            if bound_report is not None and bound_report.intraday_evidence is not None:
                expected_qhash = bound_report.intraday_evidence.quote_hash
                actual_qhash = IntradayReplayEngine.compute_quotes_hash(v1_quotes)
                if expected_qhash and actual_qhash != expected_qhash:
                    raise ValueError(
                        f"原 V1 银行双边报价哈希不符（原报告 {expected_qhash[:12]}，当前 {actual_qhash[:12]}），"
                        "日内 V1 研究不可复盘"
                    )
            v1_gaps = FullPipelineSearchService.validate_v1_quote_window_coverage(
                bars=bars,
                v1_quotes=v1_quotes,
                windows=[("复盘窗口", test_start, test_end)],
                session_config=snapshot.session_config,
                no_new_entry_before_close_minutes=effective_req.no_new_entry_before_close_minutes,
                force_exit_before_close_minutes=effective_req.force_exit_before_close_minutes,
                max_quote_age_seconds=effective_req.max_quote_age_seconds,
                execution_delay_seconds=effective_req.execution_delay_seconds,
                is_programmatic=effective_req.is_programmatic_execution,
            )
            if v1_gaps:
                raise ValueError(f"V1 银行双边报价窗口覆盖不足，日内 V1 研究不可复盘：{'；'.join(v1_gaps)}")

        frozen_models = None
        if (
            effective_req.enable_base_models
            and effective_req.base_factor_group != "tabular_only"
            and effective_req.frozen_timesfm_model_id
            and effective_req.frozen_kronos_model_id
        ):
            min_ctx = 1
            if bound_report is not None and bound_report.frozen_base_models is not None:
                min_ctx = min(
                    bound_report.frozen_base_models.timesfm_context_length,
                    bound_report.frozen_base_models.kronos_context_length,
                )
            earliest_cutoff = FullPipelineEvaluator.earliest_factor_anchor_cutoff(
                bars,
                stride=effective_req.base_factor_stride,
                earliest_train_start_idx=10,
                min_context=min_ctx,
                end_idx=test_end,
            )
            if earliest_cutoff is not None:
                frozen_models = self._evaluator.resolve_frozen_base_models(
                    timesfm_model_id=effective_req.frozen_timesfm_model_id,
                    kronos_model_id=effective_req.frozen_kronos_model_id,
                    cutoff=earliest_cutoff,
                    kline_interval=effective_req.kline_interval,
                    require_interval_evidence=effective_req.require_interval_training_evidence,
                )
                if bound_report is not None and bound_report.frozen_base_models is not None:
                    fb = bound_report.frozen_base_models
                    if (
                        fb.timesfm_checksum_sha256
                        and frozen_models.timesfm.checksum_sha256 != fb.timesfm_checksum_sha256
                    ):
                        raise ValueError("冻结 TimesFM 底座 SHA256 与原研究报告不一致，不可复盘")
                    if fb.kronos_checksum_sha256 and frozen_models.kronos.checksum_sha256 != fb.kronos_checksum_sha256:
                        raise ValueError("冻结 Kronos 底座 SHA256 与原研究报告不一致，不可复盘")

        ablation_rows, degradation_ok, factor_coverage = self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            effective_req,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=effective_req.seed,
            fee_rule=snapshot.fee_rule,
            quotes=v1_quotes,
            trade_rule=snapshot.trade_rule,
            session_config=snapshot.session_config,
            frozen_base_models=frozen_models,
        )
        by_code = {row.experiment_code: row for row in ablation_rows}
        e11_ret = by_code["E11"].total_net_return_pct
        e00_ret = by_code["E00"].total_net_return_pct
        e01_ret = by_code["E01"].total_net_return_pct
        if effective_req.intraday_mode:
            e11_beats = by_code["E11"].execution_accepted and e11_ret > 0.0 and e11_ret > e01_ret
        else:
            e11_beats = e11_ret >= e00_ret and e11_ret >= e01_ret
        test_len = test_end - test_start
        train_len = min(fit_end, effective_req.training_lookback_bars or fit_end)

        stages = [
            PipelineStageSummary(
                stage="Stage A · Snapshot",
                title="固定行情快照校验与可用时间检查",
                detail=(
                    f"来源 {snapshot.evidence.kline_source}，共 {len(bars)} 根 K 线，"
                    f"哈希 {snapshot.evidence.data_hash[:12]}"
                ),
            ),
            PipelineStageSummary(
                stage="Stage B · Strict Fold",
                title="临时目录隔离训练与降级校验（无落库副作用）",
                detail=(
                    f"训练期 [{fit_end - train_len}, {fit_end})，隔离 {purge_steps} 步，种子 {effective_req.seed}，"
                    f"TimesFM/Kronos 覆盖率 {factor_coverage.get('timesfm', 0.0):.0%}/"
                    f"{factor_coverage.get('kronos', 0.0):.0%}，"
                    f"降级校验={'通过' if degradation_ok else '失败'}"
                ),
            ),
            PipelineStageSummary(
                stage="Stage C · E00-E11 消融",
                title="同留出窗口严格扣费回放对比",
                detail=f"留出区间 {test_len} 根 K 线：E11={e11_ret:+.2f}% vs E00={e00_ret:+.2f}% / E01={e01_ret:+.2f}%",
            ),
        ]
        if preset_status == "invalidated":
            stages.append(
                PipelineStageSummary(
                    stage="Stage D · 验收核对",
                    title="原验收推荐已失效（独立研究回放）",
                    status="skipped",
                    detail="；".join(invalidation_reasons),
                )
            )

        session_diag = (
            FullPipelineEvaluator.compute_session_diagnostics(
                bars=bars[test_start:test_end],
                session_mode=effective_req.session_mode,
                session_ablation=effective_req.session_ablation,
                spread_pct=effective_req.spread_pct,
                execution_mode=effective_req.execution_mode,
                quotes=v1_quotes,
                max_quote_age_seconds=effective_req.max_quote_age_seconds,
            )
            if effective_req.session_mode is not None
            else None
        )
        return FullPipelineExperimentReport(
            run_id=run_id,
            evaluation_mode="research",
            instrument_id=effective_req.instrument_id,
            kline_product=snapshot.evidence.kline_product,
            kline_interval=effective_req.kline_interval,
            kline_source=snapshot.evidence.kline_source,
            as_of=snapshot.evidence.as_of,
            data_hash=snapshot.evidence.data_hash,
            product_config_version=snapshot.evidence.product_config_version,
            buy_fee_rate=snapshot.evidence.buy_fee_rate,
            sell_fee_rate=snapshot.evidence.sell_fee_rate,
            preset_run_id=preset_run_id,
            preset_verification_status=preset_status,
            preset_invalidation_reasons=invalidation_reasons,
            total_bars=len(bars),
            train_bars=train_len,
            test_bars=test_len,
            oof_factors_written=0,
            registered_model_ids=[],
            degradation_check_passed=degradation_ok,
            e11_beats_baseline=e11_beats,
            promoted=False,
            factor_coverage=factor_coverage,
            effective_request=effective_req,
            session_mode=effective_req.session_mode,
            session_ablation=effective_req.session_ablation,
            session_diagnostics=session_diag,
            stages=stages,
            ablations=ablation_rows,
            executed_at=now,
        )

    def get_defaults(
        self,
        *,
        instrument_id: str,
        kline_interval: Literal["day", "m60", "m15"] = "day",
        kline_product: str | None = None,
        session_mode: SessionMode | None = None,
    ) -> FullPipelineDefaultsResponse:
        """按标的、品种、周期与盘型返回已验收的推荐参数或各盘内置默认参数。"""
        resolved_product = FullPipelineEvaluator.resolve_kline_product(instrument_id, kline_product)
        key = (instrument_id, resolved_product, kline_interval)
        preset = self._preset_reports.get(key)
        if preset is not None and preset.recommended_params is not None and session_mode is None:
            defaults = preset.recommended_params.model_copy(
                update={
                    "evaluation_mode": "research",
                    "preset_run_id": preset.run_id,
                    "seed": 42,
                    "auto_promote": False,
                }
            )
            return FullPipelineDefaultsResponse(
                instrument_id=instrument_id,
                kline_product=resolved_product,
                kline_interval=kline_interval,
                source="preset_report",
                reason=None,
                defaults=defaults,
                preset_report=self._build_preset_summary(preset),
            )

        default_horizons = [HoldingPeriod.D3] if kline_interval == "day" else [HoldingPeriod.H4, HoldingPeriod.D1]
        builtin_kwargs: dict[str, Any] = {
            "evaluation_mode": "registered",
            "instrument_id": instrument_id,
            "kline_product": resolved_product,
            "kline_interval": kline_interval,
            "horizons": default_horizons,
            "regime_drawdown_gate_pct": 0.03,
            "regime_drawdown_force_exit": True,
            "regime_drawdown_reentry_ratio": 0.33,
            "allow_horizon_rollover": True,
            "session_mode": session_mode,
        }
        mode_overrides = FullPipelineEvaluator.default_params_for_session_mode(session_mode)
        if mode_overrides:
            builtin_kwargs.update(mode_overrides)
        builtin = FullPipelineExperimentRequest(**builtin_kwargs)
        latest_failed = self._find_latest_non_recommended_report(
            instrument_id=instrument_id,
            kline_product=resolved_product,
            kline_interval=kline_interval,
        )
        if latest_failed is not None:
            status_label = "数据不足" if latest_failed.status == "insufficient_data" else "未通过验收"
            detail = "；".join(latest_failed.failure_reasons) if latest_failed.failure_reasons else status_label
            reason = f"最近搜索报告 {latest_failed.run_id}（{status_label}）：{detail}；当前使用内置默认研究参数"
        else:
            reason = (
                f"当前作用域 {instrument_id} / {resolved_product} / {kline_interval} "
                "未配置通过留出集验收的推荐报告，使用内置默认研究参数"
            )
        return FullPipelineDefaultsResponse(
            instrument_id=instrument_id,
            kline_product=resolved_product,
            kline_interval=kline_interval,
            source="builtin_default",
            reason=reason,
            defaults=builtin,
            preset_report=None,
        )

    def run_full_pipeline(self, request: FullPipelineExperimentRequest) -> FullPipelineExperimentReport:
        """执行全流程实验：research 模式无副作用严格复盘，registered 模式训练并登记至 SQLite。"""
        now = datetime.now(UTC)
        run_id = f"fullpipe_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        if request.evaluation_mode == "research":
            return self._run_research_pipeline(request, run_id=run_id, now=now)

        product_cfg = self._products.get_product_config(request.instrument_id)
        fee_rule = product_cfg.fee_rule if product_cfg is not None else FeeRule()
        cost_calc = CostCalculator(fee_rule)

        kline_product = FullPipelineEvaluator.resolve_kline_product(request.instrument_id, request.kline_product)
        snapshot = None
        if (
            request.kline_source is not None
            and FullPipelineEvaluator.is_verified_open_time_source(request.kline_source)
            and request.as_of is not None
        ):
            snapshot = self._evaluator.load_strict_snapshot(
                instrument_id=request.instrument_id,
                kline_product=kline_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=request.as_of,
                spread_pct=request.spread_pct,
                other_instruments_exposure_cny=request.other_instruments_exposure_cny,
            )
            bars = snapshot.bars
        else:
            raw_bars = self._market_bars.query_klines(
                kline_product,
                request.kline_interval,
                source=request.kline_source,
                end_time=request.as_of,
                limit=None,
            )
            bars = FullPipelineEvaluator.dedupe_bars(raw_bars)
            if request.as_of is not None:
                cutoff_utc = (
                    request.as_of.astimezone(UTC)
                    if request.as_of.tzinfo is not None
                    else request.as_of.replace(tzinfo=UTC)
                )
                bars = [bar for bar in bars if FullPipelineEvaluator.bar_available_at_utc(bar) <= cutoff_utc]
        if len(bars) < 60:
            raise ValueError(
                f"SQLite 品种 {kline_product} ({request.kline_interval}) K 线不足：当前 {len(bars)} 根，至少需要 60 根"
            )

        stages: list[PipelineStageSummary] = []
        enable_session_factors = request.session_mode is not None or request.session_ablation is not None
        cross_market_series = (
            self._evaluator.load_cross_market_series(as_of=FullPipelineEvaluator.bar_available_at_utc(bars[-1]))
            if request.include_cross_market_factors
            else None
        )
        base_feats, hmm_obs = FusionFactorBuilder.build_bar_series_factors(
            bars,
            spread_pct=request.spread_pct,
            hmm_n_states=request.hmm_n_states if request.enable_hmm else None,
            include_swing_factors=not request.intraday_mode,
            include_session_factors=enable_session_factors,
            session_mode=request.session_mode,
            session_ablation=request.session_ablation,
            include_basis_factors=request.include_basis_factors,
            include_cross_market_factors=request.include_cross_market_factors,
            cross_market_series=cross_market_series,
        )
        if snapshot is not None:
            split_idx, test_start, _ = self._split_snapshot(bars, request)
        else:
            if request.training_cutoff_at is not None:
                raise ValueError("training_cutoff_at 需要已验证开盘时间与可用时间的严格快照")
            max_step = max(FullPipelineEvaluator.horizon_steps(h, request.kline_interval) for h in request.horizons)
            split_idx = int(len(bars) * 0.70)
            test_start = min(len(bars) - 10, split_idx + max_step)
        if split_idx < 30 or test_start >= len(bars) - 5:
            raise ValueError(f"K 线样本量 {len(bars)} 不足以支持 70%/30% 时间切分与 purge 隔断")

        # Stage A: 先完成所有可预判的折外 HMM 与样本量校验，再执行首笔持久化，避免失败时残留产物
        registered_ids: list[str] = []
        parent_ids: list[str] = []
        hmm_test_states: list[HMMRegimeState] | None = None
        fit_start = max(0, split_idx - (request.training_lookback_bars or split_idx))
        train_start_idx = max(10, fit_start)
        oof_hmm_states: dict[int, HMMRegimeState] = {}
        if request.enable_hmm:
            oof_start, oof_hmm_states = FullPipelineEvaluator.generate_oof_hmm_states(
                hmm_obs,
                split_idx=split_idx,
                n_states=request.hmm_n_states,
                fit_start=fit_start,
            )
            train_start_idx = max(train_start_idx, oof_start)

        has_sufficient_horizon = any(
            (split_idx - FullPipelineEvaluator.horizon_steps(h, request.kline_interval) - train_start_idx) >= 12
            for h in request.horizons
        )
        if not has_sufficient_horizon:
            raise ValueError("有效训练样本不足（每个持有期至少需要 12 条已到期扣费净收益样本）")

        # Stage A2 前置：在任何持久化之前选用 LoRA 通用底座并生成严格折外因子，缺少合规底座时不残留产物
        base_attached = self._evaluator.attach_base_factors(
            bars, base_feats, request, train_start_idx=train_start_idx, end_idx=len(bars)
        )

        if request.enable_hmm:
            for idx, state in oof_hmm_states.items():
                base_feats[idx].update(
                    {k: round(float(v), 6) for k, v in HMMRegimeAgent.to_factor_dict(state, prefix="hmm").items()}
                )

        # Stage A (续): 与研究模式共用开盘价口径构建扣费净收益标签，对已验证来源强制开盘白名单
        strict_open_time = FullPipelineEvaluator.is_verified_open_time_source(bars[0].source)
        feature_names = sorted(base_feats[train_start_idx].keys())
        fit_cutoff_avail = FullPipelineEvaluator.bar_available_at_utc(bars[split_idx - 1])
        np_samples_by_horizon, timestamps_by_horizon, _, indices_by_horizon = (
            FullPipelineEvaluator.build_open_aligned_horizon_samples(
                bars=bars,
                base_feats=base_feats,
                feature_names=feature_names,
                horizons=request.horizons,
                kline_interval=request.kline_interval,
                spread_pct=request.spread_pct,
                cost_calc=cost_calc,
                train_start_idx=train_start_idx,
                fit_end=split_idx,
                fit_cutoff_avail=fit_cutoff_avail,
                min_samples=12,
                strict_min_samples=snapshot is not None,
                strict_open_time=strict_open_time,
            )
        )
        samples_by_horizon: dict[HoldingPeriod, tuple[list[list[float]], list[float]]] = {
            horizon: (x_arr.tolist(), y_arr.tolist()) for horizon, (x_arr, y_arr) in np_samples_by_horizon.items()
        }
        oof_snapshots: list[FactorSnapshot] = []
        for horizon, (_, y_list) in samples_by_horizon.items():
            sample_times, label_avail_times = timestamps_by_horizon[horizon]
            for src_idx, net_ret, entry_avail, exit_avail in zip(
                indices_by_horizon[horizon], y_list, sample_times, label_avail_times, strict=True
            ):
                bar_ts = FullPipelineEvaluator.bar_time_utc(bars[src_idx])
                clean_factors: dict[str, float | None] = {
                    k: (None if v is None else float(v)) for k, v in base_feats[src_idx].items()
                }
                oof_snapshots.append(
                    FactorSnapshot(
                        instrument_id=request.instrument_id,
                        bar_freq=request.kline_interval,
                        as_of=bar_ts,
                        available_at=entry_avail,
                        horizon=horizon,
                        model_version=run_id,
                        is_oof=True,
                        factors=clean_factors,
                        label_net_return=float(net_ret),
                        label_available_at=exit_avail,
                    )
                )

        if not samples_by_horizon:
            raise ValueError("有效训练样本不足（每个持有期至少需要 12 条已到期扣费净收益样本）")

        if request.calibration_recent_samples is not None:
            for horizon, (_, labels) in samples_by_horizon.items():
                cal_start = FusionModelAgent.calibration_start_index(len(labels))
                if len(labels) - cal_start < 16:
                    raise ValueError(f"持有期 {horizon.value} 的成熟校准样本不足 16 条")

        if request.enable_hmm:
            hmm_agent, hmm_entry = self._fusion_training.train_and_register_hmm(
                instrument_id=request.instrument_id,
                observations=hmm_obs[fit_start:split_idx].tolist(),
                n_states=request.hmm_n_states,
                data_cutoff_at=FullPipelineEvaluator.bar_available_at_utc(bars[split_idx - 1]),
            )
            hmm_test_states = hmm_agent.filter_causal(hmm_obs)
            registered_ids.append(hmm_entry.model_id)
            parent_ids.append(hmm_entry.model_id)
            for idx in range(split_idx, len(bars)):
                base_feats[idx].update(
                    {
                        k: round(float(v), 6)
                        for k, v in HMMRegimeAgent.to_factor_dict(hmm_test_states[idx], prefix="hmm").items()
                    }
                )
            stages.append(
                PipelineStageSummary(
                    stage="Stage A · HMM",
                    title="滚动折外 HMM 体制拟合与前向过滤",
                    detail=(
                        f"滚动产出 {len(oof_hmm_states)} 条严格折外状态，并登记部署模型 {hmm_entry.model_id}"
                        f"（训练期 {split_idx - fit_start} 根 K 线）"
                    ),
                )
            )
        else:
            stages.append(
                PipelineStageSummary(
                    stage="Stage A · HMM",
                    title="因果 HMM 体制识别",
                    status="skipped",
                    detail="已按请求关闭 HMM",
                )
            )

        # Stage A2: 登记底座血缘并输出阶段摘要
        base_spec: BaseFactorSpec | None = None
        if base_attached is not None:
            base_models, base_spec = base_attached
            parent_ids.extend(base_models.parent_ids)
            stages.append(
                PipelineStageSummary(
                    stage="Stage A2 · Base Models",
                    title="TimesFM / Kronos LoRA 通用底座折外因子",
                    detail=(
                        f"TimesFM {base_spec.timesfm_model_id} + Kronos {base_spec.kronos_model_id}，"
                        f"预测 {base_spec.forecast_steps} 步，步长 {base_spec.stride}，"
                        "底座截止不晚于 "
                        f"{FullPipelineEvaluator.bar_available_at_utc(bars[train_start_idx]).isoformat()}"
                    ),
                )
            )
        else:
            stages.append(
                PipelineStageSummary(
                    stage="Stage A2 · Base Models",
                    title="TimesFM / Kronos LoRA 通用底座折外因子",
                    status="skipped",
                    detail="已按请求关闭底座因子",
                )
            )

        oof_written = self._fusion_training.store_oof_factors(oof_snapshots)
        stages.append(
            PipelineStageSummary(
                stage="Stage A · OOF FactorStore",
                title="PIT / OOF 因子入库 SQLite",
                detail=f"写入 {oof_written} 条 OOF 因子快照至 factor_snapshots（特征维度 {len(feature_names)}）",
            )
        )

        # Stage B: 训练融合头（含校准边界 purge 与 Feature Group Dropout）并登记 SQLite model_registry
        bar_feature_source = (
            FusionBarFeatureSource(
                product_code=kline_product,
                interval=request.kline_interval,
                source=snapshot.evidence.kline_source,
                first_bar_time=FullPipelineEvaluator.bar_time_utc(bars[0]),
                spread_pct=request.spread_pct,
                hmm_model_id=next((pid for pid in parent_ids if pid.startswith("hmm_")), None),
                base_factors=base_spec,
                session_mode=request.session_mode,
                session_ablation=request.session_ablation,
            )
            if snapshot is not None
            else None
        )
        fusion_agent, fusion_entry = self._fusion_training.train_and_register_fusion(
            instrument_id=request.instrument_id,
            feature_names=feature_names,
            samples_by_horizon=samples_by_horizon,
            sample_timestamps_by_horizon=timestamps_by_horizon,
            parent_model_ids=parent_ids,
            group_dropout_rate=request.group_dropout_rate,
            num_boost_round=request.num_boost_round,
            learning_rate=request.learning_rate,
            data_cutoff_at=FullPipelineEvaluator.bar_available_at_utc(bars[split_idx - 1]),
            experiment_code="E06",
            notes=f"全流程实验 {run_id} 融合头产物",
            calibration_recent_samples=request.calibration_recent_samples,
            training_half_life_samples=request.training_half_life_samples,
            bar_feature_source=bar_feature_source,
        )
        registered_ids.append(fusion_entry.model_id)

        # 验证单底座置空降级（TimesFM / Kronos 逐组）
        primary_h = next(iter(samples_by_horizon.keys()))
        test_start_avail = FullPipelineEvaluator.bar_available_at_utc(bars[test_start])
        degradation_ok = FullPipelineEvaluator.check_group_degradation(
            fusion_agent, base_feats[test_start], primary_h, test_start_avail
        )

        stages.append(
            PipelineStageSummary(
                stage="Stage B · Fusion",
                title="融合 LightGBM 训练、校准与降级校验",
                detail=(
                    f"注册 {fusion_entry.model_id}（Dropout={request.group_dropout_rate:.0%}，"
                    f"降级校验={'通过' if degradation_ok else '失败'}）"
                ),
            )
        )

        # Stage C: 同一样本外测试区间跑 E00 / E01 / E06 / E09 / E11 横向消融对比
        test_len = len(bars) - test_start
        effective_horizons = list(samples_by_horizon.keys())
        effective_req = request.model_copy(update={"kline_product": kline_product, "horizons": effective_horizons})
        predictions_by_offset: list[dict[HoldingPeriod, ModelPrediction]] = [
            {
                h: fusion_agent.predict_from_factors(
                    base_feats[test_start + offset],
                    h,
                    as_of=FullPipelineEvaluator.bar_available_at_utc(bars[test_start + offset]),
                    strict_calibration_gate=True,
                )
                for h in effective_horizons
            }
            for offset in range(test_len)
        ]
        ablation_rows = FullPipelineEvaluator.evaluate_ablation_signals(
            bars=bars,
            base_feats=base_feats,
            hmm_test_states=hmm_test_states,
            predictions_by_offset=predictions_by_offset,
            request=effective_req,
            fee_rule=fee_rule,
            test_start=test_start,
            test_end=len(bars),
            strict_open_time=strict_open_time,
        )
        for row in ablation_rows:
            self._registry_repo.record_experiment(
                ExperimentRunEntry(
                    run_id=f"{run_id}_{row.experiment_code}",
                    experiment_code=row.experiment_code,
                    backend=row.backend,
                    instrument_id=request.instrument_id,
                    metrics={
                        "total_net_return_pct": row.total_net_return_pct,
                        "sharpe_ratio": row.sharpe_ratio,
                        "max_drawdown_pct": row.max_drawdown_pct,
                        "win_rate": row.win_rate,
                        "trade_count": row.trade_count,
                        "fee_drag_pct": row.fee_drag_pct,
                        "blocked": row.blocked_by_state_or_risk,
                    },
                    notes=row.name,
                    created_at=now,
                )
            )

        by_code = {r.experiment_code: r for r in ablation_rows}
        e11_ret = by_code["E11"].total_net_return_pct
        e00_ret = by_code["E00"].total_net_return_pct
        e01_ret = by_code["E01"].total_net_return_pct
        e11_beats = e11_ret >= e00_ret and e11_ret >= e01_ret
        stages.append(
            PipelineStageSummary(
                stage="Stage C · E00-E11 消融",
                title="同窗口扣费样本外全流程消融对比",
                detail=f"样本外 {test_len} 根 K 线：E11={e11_ret:+.2f}% vs E00={e00_ret:+.2f}% / E01={e01_ret:+.2f}%",
            )
        )

        promoted = False
        if request.auto_promote and degradation_ok and e11_beats:
            self._registry_service.promote(fusion_entry.model_id)
            promoted = True
            stages.append(
                PipelineStageSummary(
                    stage="Stage D · 晋升",
                    title="准入通过并热切换为 Champion",
                    detail=f"已将 {fusion_entry.model_id} 原子晋升为线上 Champion",
                )
            )

        data_hash = FullPipelineEvaluator.compute_bars_hash(bars, include_exec_open_time=strict_open_time)
        factor_coverage = FullPipelineEvaluator.compute_factor_coverage(base_feats[test_start:])
        session_diag = (
            FullPipelineEvaluator.compute_session_diagnostics(
                bars=bars[test_start:],
                session_mode=request.session_mode,
                session_ablation=request.session_ablation,
                spread_pct=request.spread_pct,
                execution_mode=request.execution_mode,
                quotes=None,
                max_quote_age_seconds=request.max_quote_age_seconds,
            )
            if request.session_mode is not None
            else None
        )
        return FullPipelineExperimentReport(
            run_id=run_id,
            evaluation_mode="registered",
            instrument_id=request.instrument_id,
            kline_product=kline_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source or (bars[0].source if bars else None),
            as_of=request.as_of,
            data_hash=data_hash,
            product_config_version=snapshot.evidence.product_config_version if snapshot is not None else None,
            buy_fee_rate=fee_rule.buy_fee_rate,
            sell_fee_rate=fee_rule.sell_fee_rate,
            total_bars=len(bars),
            train_bars=split_idx - fit_start,
            test_bars=test_len,
            oof_factors_written=oof_written,
            registered_model_ids=registered_ids,
            degradation_check_passed=degradation_ok,
            e11_beats_baseline=e11_beats,
            promoted=promoted,
            factor_coverage=factor_coverage,
            effective_request=effective_req,
            session_mode=request.session_mode,
            session_ablation=request.session_ablation,
            session_diagnostics=session_diag,
            stages=stages,
            ablations=ablation_rows,
            executed_at=now,
        )
