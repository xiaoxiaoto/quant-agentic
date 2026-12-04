"""主流程分阶段参数搜索、三折滚动验证排序与独立留出集单次验收服务。"""

from __future__ import annotations

import math
import statistics
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, ClassVar

from src.commons.logging import LogManager
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.schemas.fusion import (
    AblationMetricRow,
    FullPipelineCandidateResult,
    FullPipelineExperimentRequest,
    FullPipelineFoldMetrics,
    FullPipelineHoldoutResult,
    FullPipelineSearchReport,
    FullPipelineSearchRequest,
)
from src.services.prediction.full_pipeline_evaluator import (
    FoldPredictionCacheEntry,
    FullPipelineEvaluator,
)

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class FullPipelineSearchService:
    """针对 E11 融合主流程执行固定切分三折滚动参数搜索与独立留出集单次验收。"""

    _DAY_HORIZON_CANDIDATES: ClassVar[tuple[tuple[HoldingPeriod, ...], ...]] = (
        (HoldingPeriod.D1, HoldingPeriod.W1),
        (HoldingPeriod.D1,),
        (HoldingPeriod.D1, HoldingPeriod.D3, HoldingPeriod.W1),
    )
    _INTRADAY_HORIZON_CANDIDATES: ClassVar[tuple[tuple[HoldingPeriod, ...], ...]] = (
        (HoldingPeriod.H4, HoldingPeriod.D1),
        (HoldingPeriod.H4,),
        (HoldingPeriod.H1, HoldingPeriod.H4, HoldingPeriod.D1),
    )
    _HMM_CANDIDATES: ClassVar[tuple[tuple[bool, int], ...]] = (
        (True, 3),
        (False, 3),
        (True, 2),
        (True, 4),
    )
    _LGB_CANDIDATES: ClassVar[tuple[tuple[int, float], ...]] = (
        (80, 0.03),
        (40, 0.03),
        (120, 0.03),
        (80, 0.06),
    )
    _LAMBDA_DOWNSIDE_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.1, 0.25, 0.5)
    _LAMBDA_UNCERTAINTY_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.1, 0.25, 0.5)
    _ENTRY_THRESHOLD_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.0005, 0.001)
    _EXIT_THRESHOLD_VALUES: ClassVar[tuple[float, ...]] = (-0.001, -0.0025, -0.004)
    _HMM_SWITCH_VALUES: ClassVar[tuple[float, ...]] = (0.35, 0.50)
    _HMM_PENALTY_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.0005, 0.001, 0.002)
    _COOLDOWN_VALUES: ClassVar[tuple[float, ...]] = (0.0, 86400.0, 259200.0)
    _POSITION_VALUES: ClassVar[tuple[float, ...]] = (0.25, 0.40, 0.50)
    _EXPOSURE_VALUES: ClassVar[tuple[float, ...]] = (0.45, 0.60)
    _FOLD_SPLIT_RATIOS: ClassVar[tuple[tuple[float, float], ...]] = (
        (0.40, 0.50),
        (0.50, 0.60),
        (0.60, 0.70),
    )
    _MIN_FIT_BARS: ClassVar[int] = 30
    _MIN_HOLDOUT_TRADES: ClassVar[int] = 3

    def __init__(self, *, evaluator: FullPipelineEvaluator) -> None:
        self._evaluator = evaluator

    @classmethod
    def _horizon_candidates_for_interval(cls, interval: str) -> tuple[tuple[HoldingPeriod, ...], ...]:
        """返回与 K 线周期匹配的持有期候选集合。"""
        return (
            FullPipelineEvaluator.DAY_HORIZON_CANDIDATES
            if interval == "day"
            else FullPipelineEvaluator.INTRADAY_HORIZON_CANDIDATES
        )

    @classmethod
    def _build_baseline_params(
        cls,
        request: FullPipelineSearchRequest,
        *,
        kline_product: str,
        as_of_utc: datetime,
    ) -> FullPipelineExperimentRequest:
        """构造用于对照与搜索起点的内置默认参数配置。"""
        default_horizons = list(cls._horizon_candidates_for_interval(request.kline_interval)[0])
        return FullPipelineExperimentRequest(
            evaluation_mode="research",
            instrument_id=request.instrument_id,
            kline_product=kline_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source,
            as_of=as_of_utc,
            horizons=default_horizons,
            spread_pct=request.spread_pct,
            enable_hmm=True,
            hmm_n_states=3,
            group_dropout_rate=request.group_dropout_rate,
            num_boost_round=80,
            learning_rate=0.03,
            lambda_downside=0.5,
            lambda_uncertainty=0.5,
            entry_threshold=0.0,
            exit_threshold=-0.0025,
            hmm_switch_prob_threshold=0.35,
            hmm_entry_penalty=0.002,
            max_gold_exposure_pct=0.60,
            proposed_position_pct=0.50,
            other_instruments_exposure_cny=request.other_instruments_exposure_cny,
            cooldown_seconds=86400.0,
            auto_promote=False,
        )

    @staticmethod
    def _param_fingerprint(params: FullPipelineExperimentRequest) -> tuple[Any, ...]:
        """生成用于候选去重的规范化参数指纹。"""
        return (
            tuple(h.value for h in params.horizons),
            params.enable_hmm,
            params.hmm_n_states if params.enable_hmm else 0,
            params.num_boost_round,
            round(params.learning_rate, 6),
            round(params.lambda_downside, 6),
            round(params.lambda_uncertainty, 6),
            round(params.entry_threshold, 6),
            round(params.exit_threshold, 6),
            round(params.hmm_switch_prob_threshold, 6) if params.enable_hmm else 0.0,
            round(params.hmm_entry_penalty, 6) if params.enable_hmm else 0.0,
            round(params.cooldown_seconds, 2),
            round(params.proposed_position_pct, 6),
            round(params.max_gold_exposure_pct, 6),
        )

    @staticmethod
    def _row_metrics_finite(row: AblationMetricRow) -> bool:
        """检查单条消融指标的全部数值字段是否均为有限浮点数。"""
        values = (
            row.total_net_return_pct,
            row.sharpe_ratio,
            row.max_drawdown_pct,
            row.win_rate,
            row.fee_drag_pct,
        )
        return all(math.isfinite(v) for v in values)

    @staticmethod
    def _rank_key(candidate: FullPipelineCandidateResult) -> tuple[float, float, int]:
        """按三折净收益中位数降序、最差折最大回撤升序、生成顺序升序排序。"""
        median_ret = candidate.median_e11_return_pct if candidate.median_e11_return_pct is not None else -1e18
        worst_mdd = candidate.worst_fold_max_drawdown_pct if candidate.worst_fold_max_drawdown_pct is not None else 1e18
        return (-median_ret, worst_mdd, candidate.generation_order)

    @classmethod
    def _pick_best_qualified(
        cls,
        candidates: Sequence[FullPipelineCandidateResult],
    ) -> FullPipelineCandidateResult | None:
        """从所有合格候选中返回排名第一的候选。"""
        qualified = [c for c in candidates if c.qualified]
        if not qualified:
            return None
        return min(qualified, key=cls._rank_key)

    def _evaluate_candidate_on_folds(
        self,
        *,
        candidate_id: str,
        stage: str,
        generation_order: int,
        params: FullPipelineExperimentRequest,
        bars: Sequence[KLineBar],
        fee_rule: FeeRule,
        fold_ranges: Sequence[tuple[int, int, int]],
        seed: int,
        prediction_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry],
    ) -> FullPipelineCandidateResult:
        """在三折固定滚动验证集上评估单个候选并计算汇总准入指标。"""
        fold_results: list[FullPipelineFoldMetrics] = []
        e11_returns: list[float] = []
        e11_mdds: list[float] = []
        trade_counts: list[int] = []
        invalid_reasons: list[str] = []

        for fold_idx, (fit_end, test_start, test_end) in enumerate(fold_ranges):
            fit_end_time = FullPipelineEvaluator.bar_time_utc(bars[fit_end - 1])
            test_start_time = FullPipelineEvaluator.bar_time_utc(bars[test_start])
            test_end_time = FullPipelineEvaluator.bar_time_utc(bars[test_end - 1])
            try:
                rows, _, _ = self._evaluator.evaluate_fold_with_diagnostics(
                    bars,
                    params,
                    fit_end=fit_end,
                    test_start=test_start,
                    test_end=test_end,
                    seed=seed,
                    fee_rule=fee_rule,
                    prediction_cache=prediction_cache,
                )
            except ValueError as exc:
                reason = f"第 {fold_idx + 1} 折评估无效：{exc}"
                invalid_reasons.append(reason)
                fold_results.append(
                    FullPipelineFoldMetrics(
                        fold_index=fold_idx,
                        fit_end=fit_end,
                        test_start=test_start,
                        test_end=test_end,
                        fit_end_time=fit_end_time,
                        test_start_time=test_start_time,
                        test_end_time=test_end_time,
                        valid=False,
                        invalid_reason=str(exc),
                    )
                )
                continue

            e11 = next((r for r in rows if r.experiment_code == "E11"), None)
            if e11 is None or not self._row_metrics_finite(e11):
                reason = f"第 {fold_idx + 1} 折 E11 指标缺失或非有限"
                invalid_reasons.append(reason)
                fold_results.append(
                    FullPipelineFoldMetrics(
                        fold_index=fold_idx,
                        fit_end=fit_end,
                        test_start=test_start,
                        test_end=test_end,
                        fit_end_time=fit_end_time,
                        test_start_time=test_start_time,
                        test_end_time=test_end_time,
                        e11=e11,
                        ablations=rows,
                        valid=False,
                        invalid_reason=reason,
                    )
                )
                continue

            e11_returns.append(e11.total_net_return_pct)
            e11_mdds.append(e11.max_drawdown_pct)
            trade_counts.append(e11.trade_count)
            fold_results.append(
                FullPipelineFoldMetrics(
                    fold_index=fold_idx,
                    fit_end=fit_end,
                    test_start=test_start,
                    test_end=test_end,
                    fit_end_time=fit_end_time,
                    test_start_time=test_start_time,
                    test_end_time=test_end_time,
                    e11=e11,
                    ablations=rows,
                    valid=True,
                )
            )

        min_trades = min(trade_counts) if trade_counts and len(trade_counts) == len(fold_ranges) else 0
        median_ret = round(float(statistics.median(e11_returns)), 4) if len(e11_returns) == len(fold_ranges) else None
        worst_mdd = round(max(e11_mdds), 4) if len(e11_mdds) == len(fold_ranges) else None

        qualified = False
        disqualification_reason: str | None = None
        if invalid_reasons:
            disqualification_reason = "；".join(invalid_reasons)
        elif min_trades < 1:
            disqualification_reason = "存在验证折往返交易次数不足 1 笔"
        else:
            qualified = True

        return FullPipelineCandidateResult(
            candidate_id=candidate_id,
            stage=stage,
            generation_order=generation_order,
            params=params,
            folds=fold_results,
            qualified=qualified,
            disqualification_reason=disqualification_reason,
            median_e11_return_pct=median_ret,
            worst_fold_max_drawdown_pct=worst_mdd,
            min_fold_trade_count=min_trades,
        )

    def _evaluate_holdout_once(
        self,
        *,
        selected: FullPipelineCandidateResult,
        baseline_params: FullPipelineExperimentRequest,
        bars: Sequence[KLineBar],
        fee_rule: FeeRule,
        fit_end: int,
        test_start: int,
        test_end: int,
        seed: int,
    ) -> tuple[FullPipelineHoldoutResult, dict[str, float]]:
        """在独立 30% 留出集上仅执行一次冻结首选与内置对照评估。"""
        holdout_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] = {}
        fit_end_time = FullPipelineEvaluator.bar_time_utc(bars[fit_end - 1])
        test_start_time = FullPipelineEvaluator.bar_time_utc(bars[test_start])
        test_end_time = FullPipelineEvaluator.bar_time_utc(bars[test_end - 1])

        cand_rows, _, coverage = self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            selected.params,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=seed,
            fee_rule=fee_rule,
            prediction_cache=holdout_cache,
        )
        # 基线对照仅回放内置 E11，不重复回放 E00/E01/E06/E09
        base_rows, _, _ = self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            baseline_params,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=seed,
            fee_rule=fee_rule,
            prediction_cache=holdout_cache,
            ablation_codes=("E11",),
        )
        by_code = {r.experiment_code: r for r in cand_rows}
        e11 = by_code["E11"]
        e00 = by_code["E00"]
        e01 = by_code["E01"]
        baseline_e11 = next(r for r in base_rows if r.experiment_code == "E11")
        failure_reasons = self.evaluate_holdout_gates(
            e11=e11,
            e00=e00,
            e01=e01,
            baseline_e11=baseline_e11,
        )

        return (
            FullPipelineHoldoutResult(
                fit_end=fit_end,
                test_start=test_start,
                test_end=test_end,
                fit_end_time=fit_end_time,
                test_start_time=test_start_time,
                test_end_time=test_end_time,
                candidate_id=selected.candidate_id,
                candidate_ablations=cand_rows,
                baseline_e11=baseline_e11,
                passed=not failure_reasons,
                failure_reasons=failure_reasons,
            ),
            coverage,
        )

    @classmethod
    def compute_validation_fold_ranges(
        cls,
        *,
        total_bars: int,
        kline_interval: str,
    ) -> list[tuple[int, int, int]]:
        """计算三折固定滚动验证的左闭右开边界（40%/50%/60% -> 50%/60%/70%）。"""
        global_max_step = FullPipelineEvaluator.global_purge_steps(kline_interval)
        return [
            (int(total_bars * fit_ratio), int(total_bars * fit_ratio) + global_max_step, int(total_bars * end_ratio))
            for fit_ratio, end_ratio in cls._FOLD_SPLIT_RATIOS
        ]

    @classmethod
    def evaluate_holdout_gates(
        cls,
        *,
        e11: AblationMetricRow,
        e00: AblationMetricRow,
        e01: AblationMetricRow,
        baseline_e11: AblationMetricRow,
    ) -> list[str]:
        """校验留出集全部准入门槛，返回未通过原因列表（空列表表示通过）。"""
        failure_reasons: list[str] = []
        if not (
            cls._row_metrics_finite(e11)
            and cls._row_metrics_finite(baseline_e11)
            and cls._row_metrics_finite(e00)
            and cls._row_metrics_finite(e01)
        ):
            failure_reasons.append("留出集绩效指标包含非有限数值")
        if e11.trade_count < cls._MIN_HOLDOUT_TRADES:
            failure_reasons.append(
                f"留出集 E11 往返交易笔数仅 {e11.trade_count} 笔，低于最低要求 {cls._MIN_HOLDOUT_TRADES} 笔"
            )
        if e11.total_net_return_pct <= 0.0:
            failure_reasons.append(f"留出集 E11 扣费净收益为 {e11.total_net_return_pct:+.2f}%，未达到正收益要求")
        if e11.total_net_return_pct <= baseline_e11.total_net_return_pct:
            failure_reasons.append(
                f"留出集 E11 扣费净收益 {e11.total_net_return_pct:+.2f}% "
                f"未超过内置默认 E11 ({baseline_e11.total_net_return_pct:+.2f}%)"
            )
        if e11.total_net_return_pct < e00.total_net_return_pct:
            failure_reasons.append(
                f"留出集 E11 扣费净收益 {e11.total_net_return_pct:+.2f}% "
                f"低于买入持有 E00 ({e00.total_net_return_pct:+.2f}%)"
            )
        if e11.total_net_return_pct < e01.total_net_return_pct:
            failure_reasons.append(
                f"留出集 E11 扣费净收益 {e11.total_net_return_pct:+.2f}% "
                f"低于表格动量基线 E01 ({e01.total_net_return_pct:+.2f}%)"
            )
        if e11.max_drawdown_pct > baseline_e11.max_drawdown_pct:
            failure_reasons.append(
                f"留出集 E11 最大回撤 {e11.max_drawdown_pct:.2f}% "
                f"高于内置默认 E11 ({baseline_e11.max_drawdown_pct:.2f}%)"
            )
        return failure_reasons

    @classmethod
    def validate_recommended_report(cls, report: FullPipelineSearchReport) -> None:
        """对推荐报告执行完整验收核验（版本、作用域、三折边界与排序、留出边界与绩效门槛）。"""
        run_id = report.run_id
        if report.schema_version != FullPipelineSearchReport.SCHEMA_VERSION:
            raise ValueError(
                f"搜索报告 {run_id} 版本不受支持：{report.schema_version!r}，"
                f"期望 {FullPipelineSearchReport.SCHEMA_VERSION!r}"
            )
        if (
            report.status != "recommended"
            or report.holdout is None
            or not report.holdout.passed
            or report.recommended_params is None
        ):
            raise ValueError(f"搜索报告 {run_id} 未通过留出集验收，禁止配置为研究默认参数")
        if (
            report.data_evidence is None
            or report.data_evidence.total_bars <= 0
            or len(report.data_evidence.data_hash) != 64
        ):
            raise ValueError(f"搜索报告 {run_id} 缺少有效的快照数据证据")
        expected_policy = FullPipelineEvaluator.execution_time_policy_for(report.kline_source, report.kline_interval)
        if report.data_evidence.execution_time_policy != expected_policy:
            raise ValueError(
                f"搜索报告 {run_id} 执行时间口径 {report.data_evidence.execution_time_policy!r} "
                f"与当前要求 {expected_policy!r} 不一致"
            )
        if not report.selected_candidate_id:
            raise ValueError(f"搜索报告 {run_id} 缺少冻结首选候选标识")
        if report.holdout.candidate_id != report.selected_candidate_id:
            raise ValueError(
                f"搜索报告 {run_id} 留出结果候选 {report.holdout.candidate_id!r} "
                f"与冻结首选 {report.selected_candidate_id!r} 不一致"
            )

        matched_candidates = [c for c in report.candidates if c.candidate_id == report.selected_candidate_id]
        if len(matched_candidates) != 1 or not matched_candidates[0].qualified:
            raise ValueError(f"搜索报告 {run_id} 缺少唯一合格冻结候选 {report.selected_candidate_id!r}")
        selected = matched_candidates[0]
        if selected.params.model_dump(mode="json") != report.recommended_params.model_dump(mode="json"):
            raise ValueError(f"搜索报告 {run_id} 推荐参数与冻结候选参数不一致")

        top_scope = (
            report.instrument_id,
            report.kline_product,
            report.kline_interval,
            report.kline_source,
            report.as_of.astimezone(UTC),
        )
        ev = report.data_evidence
        ev_scope = (ev.instrument_id, ev.kline_product, ev.kline_interval, ev.kline_source, ev.as_of.astimezone(UTC))
        rec = report.recommended_params
        rec_as_of = rec.as_of.astimezone(UTC) if rec.as_of is not None else None
        rec_scope = (rec.instrument_id, rec.kline_product, rec.kline_interval, rec.kline_source, rec_as_of)
        if ev_scope != top_scope or rec_scope != top_scope:
            raise ValueError(f"搜索报告 {run_id} 内部作用域、数据证据或推荐参数口径不一致")

        expected_folds = cls.compute_validation_fold_ranges(
            total_bars=ev.total_bars,
            kline_interval=report.kline_interval,
        )
        if len(selected.folds) != len(expected_folds):
            raise ValueError(f"搜索报告 {run_id} 冻结候选缺少完整的三折验证记录")
        fold_returns: list[float] = []
        fold_mdds: list[float] = []
        for idx, (fold, expected_bounds) in enumerate(zip(selected.folds, expected_folds, strict=True)):
            actual_bounds = (fold.fit_end, fold.test_start, fold.test_end)
            if actual_bounds != expected_bounds:
                raise ValueError(
                    f"搜索报告 {run_id} 第 {idx + 1} 折边界 {actual_bounds} 与预期 {expected_bounds} 不一致"
                )
            if not fold.valid or fold.e11 is None or not cls._row_metrics_finite(fold.e11):
                raise ValueError(f"搜索报告 {run_id} 第 {idx + 1} 折 E11 指标无效或非有限")
            if fold.e11.trade_count < 1:
                raise ValueError(f"搜索报告 {run_id} 第 {idx + 1} 折往返交易次数不足 1 笔")
            fold_returns.append(fold.e11.total_net_return_pct)
            fold_mdds.append(fold.e11.max_drawdown_pct)
        recomputed_median = round(float(statistics.median(fold_returns)), 4)
        recomputed_mdd = round(max(fold_mdds), 4)
        if selected.median_e11_return_pct is None or not math.isclose(
            selected.median_e11_return_pct, recomputed_median, abs_tol=1e-4
        ):
            raise ValueError(f"搜索报告 {run_id} 冻结候选中位数收益与逐折记录不一致")
        if selected.worst_fold_max_drawdown_pct is None or not math.isclose(
            selected.worst_fold_max_drawdown_pct, recomputed_mdd, abs_tol=1e-4
        ):
            raise ValueError(f"搜索报告 {run_id} 冻结候选最差回撤与逐折记录不一致")
        top_ranked = cls._pick_best_qualified(report.candidates)
        if top_ranked is None or top_ranked.candidate_id != selected.candidate_id:
            raise ValueError(f"搜索报告 {run_id} 冻结候选并非验证排序第一名")

        expected_holdout = FullPipelineEvaluator.compute_holdout_split(
            total_bars=ev.total_bars,
            kline_interval=report.kline_interval,
        )
        actual_holdout = (report.holdout.fit_end, report.holdout.test_start, report.holdout.test_end)
        if actual_holdout != expected_holdout:
            raise ValueError(f"搜索报告 {run_id} 留出集边界 {actual_holdout} 与预期 {expected_holdout} 不一致")
        if report.holdout.baseline_e11 is None:
            raise ValueError(f"搜索报告 {run_id} 留出结果缺少内置默认 E11 对照指标")
        code_map: dict[str, AblationMetricRow] = {}
        for row in report.holdout.candidate_ablations:
            if row.experiment_code in code_map:
                raise ValueError(f"搜索报告 {run_id} 留出消融指标存在重复代号：{row.experiment_code}")
            code_map[row.experiment_code] = row
        for required_code in ("E00", "E01", "E11"):
            if required_code not in code_map:
                raise ValueError(f"搜索报告 {run_id} 留出结果缺少必需消融指标 {required_code}")
        gate_failures = cls.evaluate_holdout_gates(
            e11=code_map["E11"],
            e00=code_map["E00"],
            e01=code_map["E01"],
            baseline_e11=report.holdout.baseline_e11,
        )
        if gate_failures:
            raise ValueError(f"搜索报告 {run_id} 未满足留出集验收门槛：{'；'.join(gate_failures)}")

    def search(self, request: FullPipelineSearchRequest) -> FullPipelineSearchReport:
        """执行分阶段滚动验证参数搜索并完成独立留出集单次验收。"""
        now = datetime.now(UTC)
        run_id = f"fsearch_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        resolved_product = FullPipelineEvaluator.resolve_kline_product(request.instrument_id, request.kline_product)
        as_of_utc = request.as_of.astimezone(UTC)
        baseline_params = self._build_baseline_params(
            request,
            kline_product=resolved_product,
            as_of_utc=as_of_utc,
        )

        try:
            snapshot = self._evaluator.load_strict_snapshot(
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                spread_pct=request.spread_pct,
                other_instruments_exposure_cny=request.other_instruments_exposure_cny,
            )
        except ValueError as exc:
            return FullPipelineSearchReport(
                run_id=run_id,
                status="insufficient_data",
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                seed=request.seed,
                data_evidence=None,
                baseline_params=baseline_params,
                failure_reasons=[str(exc)],
                executed_at=now,
            )

        bars = snapshot.bars
        horizon_sets = self._horizon_candidates_for_interval(request.kline_interval)
        global_max_step = FullPipelineEvaluator.global_purge_steps(request.kline_interval)

        # 校验三折固定切分（40%/50%/60% -> 50%/60%/70%）与独立 30% 留出集边界
        total_bars = len(bars)
        fold_ranges: list[tuple[int, int, int]] = []
        split_errors: list[str] = []
        for idx, (fit_ratio, end_ratio) in enumerate(self._FOLD_SPLIT_RATIOS):
            fit_end = int(total_bars * fit_ratio)
            val_end = int(total_bars * end_ratio)
            test_start = fit_end + global_max_step
            if fit_end < self._MIN_FIT_BARS:
                split_errors.append(f"第 {idx + 1} 折训练长度 {fit_end} 不足最低要求 {self._MIN_FIT_BARS}")
            if test_start >= val_end - 1:
                split_errors.append(
                    f"第 {idx + 1} 折隔离后验证窗口不足"
                    f"（fit_end={fit_end}, purge={global_max_step}, val_end={val_end}）"
                )
            fold_ranges.append((fit_end, test_start, val_end))

        holdout_fit_end, holdout_test_start, holdout_test_end = FullPipelineEvaluator.compute_holdout_split(
            total_bars=total_bars,
            kline_interval=request.kline_interval,
        )
        if holdout_fit_end < self._MIN_FIT_BARS or holdout_test_start >= holdout_test_end - 1:
            split_errors.append(
                f"留出集样本不足（total={total_bars}, fit_end={holdout_fit_end}, purge={global_max_step}）"
            )

        if split_errors:
            return FullPipelineSearchReport(
                run_id=run_id,
                status="insufficient_data",
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                seed=request.seed,
                data_evidence=snapshot.evidence,
                baseline_params=baseline_params,
                failure_reasons=split_errors,
                executed_at=now,
            )

        prediction_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] = {}
        evaluated: list[FullPipelineCandidateResult] = []
        seen_fingerprints: set[tuple[Any, ...]] = set()
        generation_counter = 0

        def _eval_batch(stage_name: str, proposals: Sequence[FullPipelineExperimentRequest]) -> None:
            nonlocal generation_counter
            for proposal in proposals:
                if len(evaluated) >= request.max_candidates:
                    break
                fp = self._param_fingerprint(proposal)
                if fp in seen_fingerprints:
                    continue
                seen_fingerprints.add(fp)
                generation_counter += 1
                cand_id = f"cand_{generation_counter:02d}"
                res = self._evaluate_candidate_on_folds(
                    candidate_id=cand_id,
                    stage=stage_name,
                    generation_order=generation_counter,
                    params=proposal,
                    bars=bars,
                    fee_rule=snapshot.fee_rule,
                    fold_ranges=fold_ranges,
                    seed=request.seed,
                    prediction_cache=prediction_cache,
                )
                evaluated.append(res)

        def _current_anchor() -> FullPipelineExperimentRequest:
            best = self._pick_best_qualified(evaluated)
            return best.params if best is not None else baseline_params

        # 阶段 1a：HMM 开关与状态数
        _eval_batch(
            "stage1_hmm",
            [
                baseline_params.model_copy(update={"enable_hmm": enable_hmm, "hmm_n_states": n_states})
                for enable_hmm, n_states in self._HMM_CANDIDATES
            ],
        )

        # 阶段 1b：持有期组合
        anchor_1b = _current_anchor()
        _eval_batch(
            "stage1_horizons",
            [anchor_1b.model_copy(update={"horizons": list(h_tuple)}) for h_tuple in horizon_sets],
        )

        # 阶段 2：融合 LightGBM 训练参数
        anchor_2 = _current_anchor()
        _eval_batch(
            "stage2_fusion_lgb",
            [
                anchor_2.model_copy(update={"num_boost_round": rounds, "learning_rate": lr})
                for rounds, lr in self._LGB_CANDIDATES
            ],
        )

        # 阶段 3：多周期仲裁与进出场信号参数
        anchor_3 = _current_anchor()
        stage3_proposals: list[FullPipelineExperimentRequest] = [
            anchor_3.model_copy(update={"lambda_downside": 0.0, "lambda_uncertainty": 0.0, "hmm_entry_penalty": 0.0}),
            anchor_3.model_copy(update={"lambda_downside": 0.1, "lambda_uncertainty": 0.1, "hmm_entry_penalty": 0.0}),
            *(anchor_3.model_copy(update={"lambda_downside": val}) for val in self._LAMBDA_DOWNSIDE_VALUES),
            *(anchor_3.model_copy(update={"lambda_uncertainty": val}) for val in self._LAMBDA_UNCERTAINTY_VALUES),
            *(anchor_3.model_copy(update={"entry_threshold": val}) for val in self._ENTRY_THRESHOLD_VALUES),
            *(anchor_3.model_copy(update={"exit_threshold": val}) for val in self._EXIT_THRESHOLD_VALUES),
        ]
        if anchor_3.enable_hmm:
            stage3_proposals.extend(
                anchor_3.model_copy(update={"hmm_entry_penalty": val}) for val in self._HMM_PENALTY_VALUES
            )
            stage3_proposals.extend(
                anchor_3.model_copy(update={"hmm_switch_prob_threshold": val}) for val in self._HMM_SWITCH_VALUES
            )
        _eval_batch("stage3_arbitration_signal", stage3_proposals)

        # 阶段 4：持仓冷却与组合敞口参数
        anchor_4 = _current_anchor()
        stage4_proposals: list[FullPipelineExperimentRequest] = [
            *(anchor_4.model_copy(update={"cooldown_seconds": val}) for val in self._COOLDOWN_VALUES),
            *(anchor_4.model_copy(update={"proposed_position_pct": val}) for val in self._POSITION_VALUES),
            *(anchor_4.model_copy(update={"max_gold_exposure_pct": val}) for val in self._EXPOSURE_VALUES),
            anchor_4.model_copy(update={"proposed_position_pct": 0.40, "max_gold_exposure_pct": 0.45}),
        ]
        _eval_batch("stage4_state_portfolio", stage4_proposals)

        selected = self._pick_best_qualified(evaluated)
        if selected is None:
            observed_coverage = next(
                (entry.factor_coverage for entry in prediction_cache.values() if entry.factor_coverage),
                {},
            )
            updated_evidence = snapshot.evidence.model_copy(update={"factor_coverage": observed_coverage})
            return FullPipelineSearchReport(
                run_id=run_id,
                status="rejected",
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                seed=request.seed,
                data_evidence=updated_evidence,
                baseline_params=baseline_params,
                candidates=evaluated,
                selected_candidate_id=None,
                recommended_params=None,
                holdout=None,
                failure_reasons=["三折滚动验证中无满足最低交易次数与有限指标要求的合格候选"],
                executed_at=now,
            )

        # 冻结首选，在独立 30% 留出集上仅执行一次验收评估
        holdout, coverage = self._evaluate_holdout_once(
            selected=selected,
            baseline_params=baseline_params,
            bars=bars,
            fee_rule=snapshot.fee_rule,
            fit_end=holdout_fit_end,
            test_start=holdout_test_start,
            test_end=holdout_test_end,
            seed=request.seed,
        )
        updated_evidence = snapshot.evidence.model_copy(update={"factor_coverage": coverage})
        status = "recommended" if holdout.passed else "rejected"
        return FullPipelineSearchReport(
            run_id=run_id,
            status=status,
            instrument_id=request.instrument_id,
            kline_product=resolved_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source,
            as_of=as_of_utc,
            seed=request.seed,
            data_evidence=updated_evidence,
            baseline_params=baseline_params,
            candidates=evaluated,
            selected_candidate_id=selected.candidate_id,
            recommended_params=selected.params if holdout.passed else None,
            holdout=holdout,
            failure_reasons=list(holdout.failure_reasons),
            executed_at=now,
        )
