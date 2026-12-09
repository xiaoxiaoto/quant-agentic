"""黄金联合预测模型 Stage 4：分组评估、扣费回放、特征组/高频消融与晋升门槛核验。"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from src.agents.gold_unified import GoldUnifiedAgent
from src.commons.logging import LogManager
from src.contracts.domains.gold_unified import IndependentLabelRecord, UnifiedFeatureSnapshot
from src.contracts.enums.trading import HoldingPeriod
from src.services.gold_unified.baseline_comparator import (
    BaselineCandidateReport,
    CandidateForecastPoint,
    GoldUnifiedBaselineComparator,
)

logger = LogManager.get_logger(__name__)


class PromotionThresholds(BaseModel):
    """在打开最终留出集前锁定的模型晋升门槛配置。"""

    max_pinball_loss: float = Field(default=0.02, gt=0.0)
    min_directional_accuracy: float = Field(default=0.50, ge=0.0, le=1.0)
    min_interval_coverage_80: float = Field(default=0.65, ge=0.0, le=1.0)
    max_interval_coverage_80: float = Field(default=0.95, ge=0.0, le=1.0)
    max_avg_latency_ms: float = Field(default=50.0, gt=0.0)
    max_degradation_mae_ratio: float = Field(default=2.0, ge=1.0)


class CostBacktestSummary(BaseModel):
    """具备可执行报价口径标的的扣费回放指标摘要。"""

    instrument_id: str
    total_opportunities: int = Field(ge=0)
    trade_count: int = Field(ge=0)
    no_trade_ratio: float = Field(ge=0.0, le=1.0)
    cumulative_net_return: float
    max_drawdown: float
    win_rate: float = Field(ge=0.0, le=1.0)


class AblationDeltaItem(BaseModel):
    """屏蔽单一特征组（如国际金、宏观、事件或 1m/5m 高频）后的增益与降级评估。"""

    group_name: str
    masked_prefixes: list[str] = Field(default_factory=list)
    baseline_pinball: float
    masked_pinball: float
    pinball_delta: float
    baseline_mae: float
    masked_mae: float
    degradation_mae_ratio: float


class VolatilityRegimeMetrics(BaseModel):
    """按波动状态（低/中/高波动）分层的留出集指标。"""

    regime: str
    sample_count: int = Field(ge=0)
    mae: float
    directional_accuracy: float
    interval_coverage_80: float


class Stage4EvaluationReport(BaseModel):
    """Stage 4 完整评估、消融、回放、跨合约泛化与晋升门槛结论报告。"""

    model_version: str
    snapshot_id: str
    holdout_start_at: datetime
    overall: BaselineCandidateReport
    volatility_regimes: list[VolatilityRegimeMetrics] = Field(default_factory=list)
    cost_backtest: dict[str, CostBacktestSummary] = Field(default_factory=dict)
    ablations: list[AblationDeltaItem] = Field(default_factory=list)
    seen_instruments_mae: float | None = None
    unseen_instruments_mae: float | None = None
    promotion_passed: bool = False
    promotion_checks: dict[str, bool] = Field(default_factory=dict)
    promotion_reasons: list[str] = Field(default_factory=list)


@LogManager.trace_class
class GoldUnifiedEvaluator:
    """对冻结版本执行分组评估、扣费回放、特征组消融、留出合约泛化与锁定门槛核验。"""

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _make_agent_predictor(agent: GoldUnifiedAgent):
        def _predict(snap: UnifiedFeatureSnapshot, horizon: HoldingPeriod) -> CandidateForecastPoint:
            resp = agent.predict_unified(snap, horizons=[horizon])
            if not resp.forecasts:
                return CandidateForecastPoint(expected_return=0.0, q10_return=0.0, q50_return=0.0, q90_return=0.0)
            fc = resp.forecasts[0]
            return CandidateForecastPoint(
                expected_return=fc.expected_return,
                q10_return=fc.q10_return,
                q50_return=fc.q50_return,
                q90_return=fc.q90_return,
            )

        return _predict

    @staticmethod
    def _mask_feature_group(
        features: Sequence[UnifiedFeatureSnapshot],
        prefixes: Sequence[str],
        group_name: str,
    ) -> list[UnifiedFeatureSnapshot]:
        masked_list: list[UnifiedFeatureSnapshot] = []
        for snap in features:
            new_feats = dict(snap.features)
            for key in list(new_feats):
                if any(key.startswith(prefix) for prefix in prefixes):
                    new_feats[key] = None
            new_mask = dict(snap.missing_mask)
            new_mask[group_name] = True
            masked_list.append(snap.model_copy(update={"features": new_feats, "missing_mask": new_mask}))
        return masked_list

    @classmethod
    def _run_cost_backtest(
        cls,
        agent: GoldUnifiedAgent,
        pairs: Sequence[tuple[UnifiedFeatureSnapshot, IndependentLabelRecord]],
        *,
        entry_threshold: float = 0.0,
    ) -> dict[str, CostBacktestSummary]:
        by_inst: dict[str, list[tuple[UnifiedFeatureSnapshot, IndependentLabelRecord]]] = {}
        for feat, lbl in pairs:
            by_inst.setdefault(lbl.instrument_id, []).append((feat, lbl))

        out: dict[str, CostBacktestSummary] = {}
        for inst_id, rows in sorted(by_inst.items()):
            rows_sorted = sorted(rows, key=lambda pair: cls._to_utc(pair[1].decision_at))
            equity = 1.0
            peak = 1.0
            max_dd = 0.0
            trades = 0
            wins = 0
            for feat, lbl in rows_sorted:
                assert lbl.net_return is not None
                resp = agent.predict_unified(feat, horizons=[lbl.horizon])
                if not resp.forecasts:
                    continue
                fc = resp.forecasts[0]
                if fc.expected_return > entry_threshold:
                    trades += 1
                    ret = float(lbl.net_return)
                    if ret > 0.0:
                        wins += 1
                    equity *= max(0.01, 1.0 + ret)
                    peak = max(peak, equity)
                    dd = (equity - peak) / peak
                    max_dd = min(max_dd, dd)
            total = len(rows_sorted)
            out[inst_id] = CostBacktestSummary(
                instrument_id=inst_id,
                total_opportunities=total,
                trade_count=trades,
                no_trade_ratio=round(1.0 - (trades / total), 6) if total > 0 else 1.0,
                cumulative_net_return=round(equity - 1.0, 6),
                max_drawdown=round(max_dd, 6),
                win_rate=round(wins / trades, 6) if trades > 0 else 0.0,
            )
        return out

    @classmethod
    def _evaluate_volatility_regimes(
        cls,
        agent: GoldUnifiedAgent,
        pairs: Sequence[tuple[UnifiedFeatureSnapshot, IndependentLabelRecord]],
    ) -> list[VolatilityRegimeMetrics]:
        if not pairs:
            return []
        vols = sorted(float(feat.features.get("target_vol_20") or 0.0) for feat, _ in pairs)
        low_cut = vols[len(vols) // 3]
        high_cut = vols[(2 * len(vols)) // 3]
        buckets: dict[str, list[tuple[float, CandidateForecastPoint]]] = {"low_vol": [], "mid_vol": [], "high_vol": []}
        pred_fn = cls._make_agent_predictor(agent)
        for feat, lbl in pairs:
            assert lbl.net_return is not None
            vol = float(feat.features.get("target_vol_20") or 0.0)
            regime = "low_vol" if vol < low_cut else ("high_vol" if vol > high_cut else "mid_vol")
            buckets[regime].append((float(lbl.net_return), pred_fn(feat, lbl.horizon)))

        results: list[VolatilityRegimeMetrics] = []
        for regime in ("low_vol", "mid_vol", "high_vol"):
            rows = buckets[regime]
            if not rows:
                continue
            mae = statistics.mean(abs(y - p.expected_return) for y, p in rows)
            dir_acc = statistics.mean(1.0 if (y >= 0.0) == (p.expected_return >= 0.0) else 0.0 for y, p in rows)
            cov = statistics.mean(1.0 if p.q10_return <= y <= p.q90_return else 0.0 for y, p in rows)
            results.append(
                VolatilityRegimeMetrics(
                    regime=regime,
                    sample_count=len(rows),
                    mae=round(mae, 6),
                    directional_accuracy=round(dir_acc, 6),
                    interval_coverage_80=round(cov, 6),
                )
            )
        return results

    @classmethod
    def evaluate_release_candidate(
        cls,
        *,
        agent: GoldUnifiedAgent,
        snapshot_id: str,
        features: Sequence[UnifiedFeatureSnapshot],
        labels: Sequence[IndependentLabelRecord],
        holdout_start_at: datetime,
        ablation_groups: dict[str, Sequence[str]] | None = None,
        thresholds: PromotionThresholds | None = None,
    ) -> Stage4EvaluationReport:
        """执行 Stage 4 全量评估并返回是否通过事先锁定的晋升门槛。"""
        cutoff = cls._to_utc(holdout_start_at)
        raw_cal_cutoff = agent.manifest.split_config.get("cal_cutoff_utc")
        if isinstance(raw_cal_cutoff, str) and raw_cal_cutoff.strip():
            cal_cutoff = cls._to_utc(datetime.fromisoformat(raw_cal_cutoff))
            if cutoff < cal_cutoff:
                raise ValueError(
                    f"留出评估起始时间 {cutoff.isoformat()} 早于模型校准截止时刻 "
                    f"{cal_cutoff.isoformat()}，禁止样本内评估"
                )
        gate = thresholds or PromotionThresholds()
        pred_fn = cls._make_agent_predictor(agent)

        base_cmp = GoldUnifiedBaselineComparator.evaluate_candidates(
            snapshot_id=snapshot_id,
            features=features,
            labels=labels,
            holdout_start_at=cutoff,
            predictors={agent.manifest.version_id: pred_fn},
        )
        overall = base_cmp.candidates[0]

        feat_index = {(f.instrument_id, cls._to_utc(f.decision_at)): f for f in features}
        eval_pairs: list[tuple[UnifiedFeatureSnapshot, IndependentLabelRecord]] = []
        for lbl in labels:
            if not lbl.valid or lbl.net_return is None or cls._to_utc(lbl.decision_at) < cutoff:
                continue
            feat = feat_index.get((lbl.instrument_id, cls._to_utc(lbl.decision_at)))
            if feat is not None:
                eval_pairs.append((feat, lbl))

        vol_regimes = cls._evaluate_volatility_regimes(agent, eval_pairs)
        cost_bt = cls._run_cost_backtest(agent, eval_pairs)

        # 特征组与高频消融 + 缺失降级检验
        ablations: list[AblationDeltaItem] = []
        for group_name, prefixes in (ablation_groups or {}).items():
            masked_feats = cls._mask_feature_group(features, prefixes, group_name)
            masked_cmp = GoldUnifiedBaselineComparator.evaluate_candidates(
                snapshot_id=snapshot_id,
                features=masked_feats,
                labels=labels,
                holdout_start_at=cutoff,
                predictors={"masked": pred_fn},
            )
            masked_rep = masked_cmp.candidates[0]
            ratio = (masked_rep.overall_mae / overall.overall_mae) if overall.overall_mae > 1e-12 else 1.0
            ablations.append(
                AblationDeltaItem(
                    group_name=group_name,
                    masked_prefixes=list(prefixes),
                    baseline_pinball=overall.overall_pinball_loss,
                    masked_pinball=masked_rep.overall_pinball_loss,
                    pinball_delta=round(masked_rep.overall_pinball_loss - overall.overall_pinball_loss, 6),
                    baseline_mae=overall.overall_mae,
                    masked_mae=masked_rep.overall_mae,
                    degradation_mae_ratio=round(ratio, 6),
                )
            )

        # 区分有训练历史品种与留出未训练品种
        trained_set = set(agent.manifest.target_instruments)
        seen_errs = [
            abs(float(lbl.net_return) - pred_fn(feat, lbl.horizon).expected_return)
            for feat, lbl in eval_pairs
            if lbl.net_return is not None and lbl.instrument_id in trained_set
        ]
        unseen_errs = [
            abs(float(lbl.net_return) - pred_fn(feat, lbl.horizon).expected_return)
            for feat, lbl in eval_pairs
            if lbl.net_return is not None and lbl.instrument_id not in trained_set
        ]
        seen_mae = round(statistics.mean(seen_errs), 6) if seen_errs else None
        unseen_mae = round(statistics.mean(unseen_errs), 6) if unseen_errs else None

        max_deg = max((item.degradation_mae_ratio for item in ablations), default=1.0)
        checks = {
            "pinball_loss": overall.overall_pinball_loss <= gate.max_pinball_loss,
            "directional_accuracy": overall.overall_directional_accuracy >= gate.min_directional_accuracy,
            "interval_coverage_80": gate.min_interval_coverage_80
            <= overall.overall_interval_coverage_80
            <= gate.max_interval_coverage_80,
            "latency_ms": overall.avg_latency_ms <= gate.max_avg_latency_ms,
            "missing_degradation": max_deg <= gate.max_degradation_mae_ratio,
        }
        reasons = [f"未通过门槛：{k}" for k, passed in checks.items() if not passed]

        return Stage4EvaluationReport(
            model_version=agent.manifest.version_id,
            snapshot_id=snapshot_id,
            holdout_start_at=cutoff,
            overall=overall,
            volatility_regimes=vol_regimes,
            cost_backtest=cost_bt,
            ablations=ablations,
            seen_instruments_mae=seen_mae,
            unseen_instruments_mae=unseen_mae,
            promotion_passed=all(checks.values()),
            promotion_checks=checks,
            promotion_reasons=reasons,
        )
