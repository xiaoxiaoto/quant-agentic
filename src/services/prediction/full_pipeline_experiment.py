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

from src.agents.hmm import HMMRegimeAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import FactorSnapshot, HMMRegimeState, ModelPrediction
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.model_registry import ExperimentRunEntry
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import HoldingPeriod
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
from src.services.decision.cost_calculator import CostCalculator
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_search import FullPipelineSearchService
from src.services.prediction.fusion_factors import FusionFactorBuilder
from src.services.prediction.fusion_training import FusionTrainingService
from src.services.prediction.model_registry_service import ModelRegistryService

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
    ) -> None:
        self._market_bars = market_bars
        self._products = products
        self._fusion_training = fusion_training
        self._registry_repo = model_registry_repo
        self._registry_service = model_registry_service
        self._evaluator = evaluator or FullPipelineEvaluator(market_bars=market_bars, products=products)
        self._preset_reports: dict[tuple[str, str, str], FullPipelineSearchReport] = (
            dict(preset_reports) if preset_reports else {}
        )
        self._search_repo = search_repo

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
        fit_end, test_start, test_end = FullPipelineEvaluator.compute_holdout_split(
            total_bars=len(bars),
            kline_interval=request.kline_interval,
            horizons=request.horizons,
        )
        purge_steps = test_start - fit_end
        if fit_end < 30 or test_start >= test_end - 1:
            raise ValueError(f"固定快照样本量 {len(bars)} 不足以支持 70%/30% 切分与 {purge_steps} 步严格隔离期")

        effective_req = request.model_copy(
            update={
                "kline_product": snapshot.evidence.kline_product,
                "kline_source": snapshot.evidence.kline_source,
                "as_of": snapshot.evidence.as_of,
                "auto_promote": False,
            }
        )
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
        ablation_rows, degradation_ok, factor_coverage = self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            effective_req,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=effective_req.seed,
            fee_rule=snapshot.fee_rule,
        )
        by_code = {row.experiment_code: row for row in ablation_rows}
        e11_ret = by_code["E11"].total_net_return_pct
        e00_ret = by_code["E00"].total_net_return_pct
        e01_ret = by_code["E01"].total_net_return_pct
        e11_beats = e11_ret >= e00_ret and e11_ret >= e01_ret
        test_len = test_end - test_start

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
                    f"训练期 [0, {fit_end})，隔离 {purge_steps} 步，种子 {effective_req.seed}，"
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
            train_bars=fit_end,
            test_bars=test_len,
            oof_factors_written=0,
            registered_model_ids=[],
            degradation_check_passed=degradation_ok,
            e11_beats_baseline=e11_beats,
            promoted=False,
            factor_coverage=factor_coverage,
            effective_request=effective_req,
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
    ) -> FullPipelineDefaultsResponse:
        """按标的、品种与周期返回已验收的推荐参数或内置研究默认值。"""
        resolved_product = FullPipelineEvaluator.resolve_kline_product(instrument_id, kline_product)
        key = (instrument_id, resolved_product, kline_interval)
        preset = self._preset_reports.get(key)
        if preset is not None and preset.recommended_params is not None:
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

        default_horizons = (
            [HoldingPeriod.D1, HoldingPeriod.W1] if kline_interval == "day" else [HoldingPeriod.H4, HoldingPeriod.D1]
        )
        builtin = FullPipelineExperimentRequest(
            evaluation_mode="registered",
            instrument_id=instrument_id,
            kline_product=resolved_product,
            kline_interval=kline_interval,
            horizons=default_horizons,
        )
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
        raw_bars = self._market_bars.query_klines(
            kline_product,
            request.kline_interval,
            source=request.kline_source,
            end_time=request.as_of,
            limit=None,
        )
        bars = FullPipelineEvaluator.dedupe_bars(raw_bars)
        if len(bars) < 60:
            raise ValueError(
                f"SQLite 品种 {kline_product} ({request.kline_interval}) K 线不足：当前 {len(bars)} 根，至少需要 60 根"
            )

        stages: list[PipelineStageSummary] = []
        base_feats, hmm_obs = FusionFactorBuilder.build_bar_series_factors(
            bars,
            spread_pct=request.spread_pct,
            hmm_n_states=request.hmm_n_states if request.enable_hmm else None,
        )
        max_step = max(FullPipelineEvaluator.horizon_steps(h, request.kline_interval) for h in request.horizons)
        split_idx = int(len(bars) * 0.70)
        test_start = min(len(bars) - 10, split_idx + max_step)
        if split_idx < 30 or test_start >= len(bars) - 5:
            raise ValueError(f"K 线样本量 {len(bars)} 不足以支持 70%/30% 时间切分与 purge 隔断")

        # Stage A: 先完成所有可预判的折外 HMM 与样本量校验，再执行首笔持久化，避免失败时残留产物
        registered_ids: list[str] = []
        parent_ids: list[str] = []
        hmm_test_states: list[HMMRegimeState] | None = None
        train_start_idx = 10
        oof_hmm_states: dict[int, HMMRegimeState] = {}
        if request.enable_hmm:
            oof_start, oof_hmm_states = FullPipelineEvaluator.generate_oof_hmm_states(
                hmm_obs,
                split_idx=split_idx,
                n_states=request.hmm_n_states,
            )
            train_start_idx = max(train_start_idx, oof_start)

        has_sufficient_horizon = any(
            (split_idx - FullPipelineEvaluator.horizon_steps(h, request.kline_interval) - train_start_idx) >= 12
            for h in request.horizons
        )
        if not has_sufficient_horizon:
            raise ValueError("有效训练样本不足（每个持有期至少需要 12 条已到期扣费净收益样本）")

        if request.enable_hmm:
            for idx, state in oof_hmm_states.items():
                base_feats[idx].update(
                    {k: round(float(v), 6) for k, v in HMMRegimeAgent.to_factor_dict(state, prefix="hmm").items()}
                )

            hmm_agent, hmm_entry = self._fusion_training.train_and_register_hmm(
                instrument_id=request.instrument_id,
                observations=hmm_obs[:split_idx].tolist(),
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
                        f"（训练期 {split_idx} 根 K 线）"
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

        # Stage A (续): 与研究模式共用开盘价口径构建扣费净收益标签，对已验证来源强制开盘白名单
        strict_open_time = bars[0].source in FullPipelineEvaluator._VERIFIED_OPEN_TIME_SOURCES
        feature_names = sorted(base_feats[train_start_idx].keys())
        fit_cutoff_avail = FullPipelineEvaluator.bar_available_at_utc(bars[split_idx - 1])
        np_samples_by_horizon, timestamps_by_horizon, _label_rejections = (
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
                strict_min_samples=False,
                strict_open_time=strict_open_time,
            )
        )
        samples_by_horizon: dict[HoldingPeriod, tuple[list[list[float]], list[float]]] = {
            horizon: (x_arr.tolist(), y_arr.tolist()) for horizon, (x_arr, y_arr) in np_samples_by_horizon.items()
        }
        oof_snapshots: list[FactorSnapshot] = []
        for horizon, (x_list, y_list) in samples_by_horizon.items():
            sample_times, label_avail_times = timestamps_by_horizon[horizon]
            step = FullPipelineEvaluator.horizon_steps(horizon, request.kline_interval)
            for idx_offset, (net_ret, entry_avail, exit_avail) in enumerate(
                zip(y_list, sample_times, label_avail_times, strict=True)
            ):
                src_idx = min(split_idx - step - 1, train_start_idx + idx_offset)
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
                        label_net_return=round(float(net_ret), 6),
                        label_available_at=exit_avail,
                    )
                )

        if not samples_by_horizon:
            raise ValueError("有效训练样本不足（每个持有期至少需要 12 条已到期扣费净收益样本）")

        oof_written = self._fusion_training.store_oof_factors(oof_snapshots)
        stages.append(
            PipelineStageSummary(
                stage="Stage A · OOF FactorStore",
                title="PIT / OOF 因子入库 SQLite",
                detail=f"写入 {oof_written} 条 OOF 因子快照至 factor_snapshots（特征维度 {len(feature_names)}）",
            )
        )

        # Stage B: 训练融合头（含校准边界 purge 与 Feature Group Dropout）并登记 SQLite model_registry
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
        )
        registered_ids.append(fusion_entry.model_id)

        # 验证单底座置空降级（TimesFM 缺失）
        primary_h = next(iter(samples_by_horizon.keys()))
        degraded_input: dict[str, float | None] = {
            k: (None if v is None else float(v)) for k, v in base_feats[test_start].items()
        }
        for key in list(degraded_input.keys()):
            if key.startswith("timesfm_"):
                degraded_input[key] = None
        test_start_avail = FullPipelineEvaluator.bar_available_at_utc(bars[test_start])
        degraded_pred = fusion_agent.predict_from_factors(
            degraded_input,
            primary_h,
            as_of=test_start_avail,
            strict_calibration_gate=True,
        )
        degradation_ok = (
            math.isfinite(degraded_pred.expected_net_return) and "DEGRADED_TIMESFM" in degraded_pred.feature_importance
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
        return FullPipelineExperimentReport(
            run_id=run_id,
            evaluation_mode="registered",
            instrument_id=request.instrument_id,
            kline_product=kline_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source or (bars[0].source if bars else None),
            as_of=request.as_of,
            data_hash=data_hash,
            buy_fee_rate=fee_rule.buy_fee_rate,
            sell_fee_rate=fee_rule.sell_fee_rate,
            total_bars=len(bars),
            train_bars=split_idx,
            test_bars=test_len,
            oof_factors_written=oof_written,
            registered_model_ids=registered_ids,
            degradation_check_passed=degradation_ok,
            e11_beats_baseline=e11_beats,
            promoted=promoted,
            factor_coverage=factor_coverage,
            effective_request=effective_req,
            stages=stages,
            ablations=ablation_rows,
            executed_at=now,
        )
