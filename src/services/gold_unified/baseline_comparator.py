"""黄金联合预测模型 Stage 2：同快照统一基线（动量/单品种/Kronos/TimesFM）对照器。"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from src.commons.logging import LogManager
from src.contracts.domains.gold_unified import IndependentLabelRecord, UnifiedFeatureSnapshot
from src.contracts.enums.trading import HoldingPeriod

logger = LogManager.get_logger(__name__)


class CandidateForecastPoint(BaseModel):
    """单个候选模型在统一快照样本上的收益分布预测点。"""

    expected_return: float
    q10_return: float
    q50_return: float
    q90_return: float


class GroupEvaluationMetrics(BaseModel):
    """按标的×期限分组的样本外评估指标。"""

    instrument_id: str
    horizon: HoldingPeriod
    sample_count: int = Field(ge=0)
    mae: float
    rmse: float
    directional_accuracy: float
    ic: float
    pinball_q10: float
    pinball_q50: float
    pinball_q90: float
    interval_coverage_80: float
    avg_latency_ms: float


class BaselineCandidateReport(BaseModel):
    """单个基线或底座模型在相同冻结快照与留出集上的评估报告。"""

    candidate_name: str
    total_samples: int = Field(ge=0)
    overall_mae: float
    overall_directional_accuracy: float
    overall_pinball_loss: float
    overall_interval_coverage_80: float
    avg_latency_ms: float
    groups: list[GroupEvaluationMetrics] = Field(default_factory=list)


class BackboneComparisonReport(BaseModel):
    """同快照多基线与底座（Kronos / TimesFM）对比汇总报告。"""

    snapshot_id: str
    holdout_start_at: datetime
    candidates: list[BaselineCandidateReport] = Field(default_factory=list)
    recommended_candidate: str = ""
    selection_reason: str = ""


PredictFn = Callable[[UnifiedFeatureSnapshot, HoldingPeriod], CandidateForecastPoint]


@LogManager.trace_class
class GoldUnifiedBaselineComparator:
    """在完全相同的冻结 PIT 快照、切分日期与标签口径下公平对比基线与底座。"""

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _pinball(y_true: float, y_pred: float, q: float) -> float:
        diff = y_true - y_pred
        return max(q * diff, (q - 1.0) * diff)

    @staticmethod
    def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
        if len(xs) < 2 or len(xs) != len(ys):
            return 0.0
        mx = statistics.mean(xs)
        my = statistics.mean(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
        den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
        den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
        if den_x <= 1e-12 or den_y <= 1e-12:
            return 0.0
        return num / (den_x * den_y)

    @classmethod
    def momentum_predictor(cls, snapshot: UnifiedFeatureSnapshot, horizon: HoldingPeriod) -> CandidateForecastPoint:
        """简单动量基准预测器：复用 PIT 历史收益与已实现波动率构造收益分布。"""
        r1 = float(snapshot.features.get("target_ret_1") or 0.0)
        r5 = float(snapshot.features.get("target_ret_5") or 0.0)
        r20 = float(snapshot.features.get("target_ret_20") or 0.0)
        vol = max(float(snapshot.features.get("target_vol_20") or 0.005), 0.001)
        horizon_scale = {HoldingPeriod.H1: 0.5, HoldingPeriod.D1: 1.0, HoldingPeriod.W1: 2.0}.get(horizon, 1.0)
        expected = (0.2 * r1 + 0.4 * r5 + 0.4 * r20) * horizon_scale
        band = 1.2816 * vol * math.sqrt(horizon_scale)
        return CandidateForecastPoint(
            expected_return=round(expected, 6),
            q10_return=round(expected - band, 6),
            q50_return=round(expected, 6),
            q90_return=round(expected + band, 6),
        )

    @classmethod
    def evaluate_candidates(
        cls,
        *,
        snapshot_id: str,
        features: Sequence[UnifiedFeatureSnapshot],
        labels: Sequence[IndependentLabelRecord],
        holdout_start_at: datetime,
        predictors: dict[str, PredictFn],
    ) -> BackboneComparisonReport:
        """在统一留出窗口（decision_at >= holdout_start_at 且标签有效）上评估全部候选模型。"""
        cutoff = cls._to_utc(holdout_start_at)
        feat_index: dict[tuple[str, datetime], UnifiedFeatureSnapshot] = {
            (item.instrument_id, cls._to_utc(item.decision_at)): item for item in features
        }
        eval_pairs: list[tuple[UnifiedFeatureSnapshot, IndependentLabelRecord]] = []
        for label in labels:
            if not label.valid or label.net_return is None:
                continue
            dec_utc = cls._to_utc(label.decision_at)
            if dec_utc < cutoff:
                continue
            feat = feat_index.get((label.instrument_id, dec_utc))
            if feat is not None:
                eval_pairs.append((feat, label))

        reports: list[BaselineCandidateReport] = []
        for name, fn in predictors.items():
            grouped: dict[tuple[str, HoldingPeriod], list[tuple[float, CandidateForecastPoint, float]]] = {}
            all_y: list[float] = []
            all_pred: list[float] = []
            all_pb: list[float] = []
            all_cov: list[float] = []
            all_lat: list[float] = []
            for feat, label in eval_pairs:
                assert label.net_return is not None
                t0 = time.perf_counter()
                pred = fn(feat, label.horizon)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                y = float(label.net_return)
                grouped.setdefault((label.instrument_id, label.horizon), []).append((y, pred, lat_ms))
                all_y.append(y)
                all_pred.append(pred.expected_return)
                pb = (
                    cls._pinball(y, pred.q10_return, 0.1)
                    + cls._pinball(y, pred.q50_return, 0.5)
                    + cls._pinball(y, pred.q90_return, 0.9)
                ) / 3.0
                all_pb.append(pb)
                all_cov.append(1.0 if pred.q10_return <= y <= pred.q90_return else 0.0)
                all_lat.append(lat_ms)

            group_reports: list[GroupEvaluationMetrics] = []
            for (inst_id, horizon), rows in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1].value)):
                ys = [r[0] for r in rows]
                ps = [r[1].expected_return for r in rows]
                errs = [abs(y - p) for y, p in zip(ys, ps, strict=True)]
                sq_errs = [(y - p) ** 2 for y, p in zip(ys, ps, strict=True)]
                dir_hits = [1.0 if (y >= 0.0) == (p >= 0.0) else 0.0 for y, p in zip(ys, ps, strict=True)]
                pb10 = [cls._pinball(y, r[1].q10_return, 0.1) for y, r in zip(ys, rows, strict=True)]
                pb50 = [cls._pinball(y, r[1].q50_return, 0.5) for y, r in zip(ys, rows, strict=True)]
                pb90 = [cls._pinball(y, r[1].q90_return, 0.9) for y, r in zip(ys, rows, strict=True)]
                cov = [1.0 if r[1].q10_return <= y <= r[1].q90_return else 0.0 for y, r in zip(ys, rows, strict=True)]
                lats = [r[2] for r in rows]
                group_reports.append(
                    GroupEvaluationMetrics(
                        instrument_id=inst_id,
                        horizon=horizon,
                        sample_count=len(rows),
                        mae=round(statistics.mean(errs), 6),
                        rmse=round(math.sqrt(statistics.mean(sq_errs)), 6),
                        directional_accuracy=round(statistics.mean(dir_hits), 6),
                        ic=round(cls._pearson(ys, ps), 6),
                        pinball_q10=round(statistics.mean(pb10), 6),
                        pinball_q50=round(statistics.mean(pb50), 6),
                        pinball_q90=round(statistics.mean(pb90), 6),
                        interval_coverage_80=round(statistics.mean(cov), 6),
                        avg_latency_ms=round(statistics.mean(lats), 4),
                    )
                )

            if all_y:
                o_mae = statistics.mean(abs(y - p) for y, p in zip(all_y, all_pred, strict=True))
                o_dir = statistics.mean(
                    1.0 if (y >= 0.0) == (p >= 0.0) else 0.0 for y, p in zip(all_y, all_pred, strict=True)
                )
                o_pb = statistics.mean(all_pb)
                o_cov = statistics.mean(all_cov)
                o_lat = statistics.mean(all_lat)
            else:
                o_mae = o_dir = o_pb = o_cov = o_lat = 0.0

            reports.append(
                BaselineCandidateReport(
                    candidate_name=name,
                    total_samples=len(all_y),
                    overall_mae=round(o_mae, 6),
                    overall_directional_accuracy=round(o_dir, 6),
                    overall_pinball_loss=round(o_pb, 6),
                    overall_interval_coverage_80=round(o_cov, 6),
                    avg_latency_ms=round(o_lat, 4),
                    groups=group_reports,
                )
            )

        recommended = ""
        reason = "无可用评估样本"
        valid_reports = [r for r in reports if r.total_samples > 0]
        if valid_reports:
            # 综合分位损失（越低越好）与 80% 区间覆盖偏差（越接近 0.80 越好）排序
            best = min(
                valid_reports,
                key=lambda r: (r.overall_pinball_loss, abs(r.overall_interval_coverage_80 - 0.80), r.overall_mae),
            )
            recommended = best.candidate_name
            reason = (
                f"综合分位损失最低（{best.overall_pinball_loss:.6f}），"
                f"80% 区间覆盖率 {best.overall_interval_coverage_80:.2%}，平均时延 {best.avg_latency_ms:.2f}ms"
            )

        return BackboneComparisonReport(
            snapshot_id=snapshot_id,
            holdout_start_at=cutoff,
            candidates=reports,
            recommended_candidate=recommended,
            selection_reason=reason,
        )
