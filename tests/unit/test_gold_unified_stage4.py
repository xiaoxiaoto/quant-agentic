"""Stage 4 分组评估、波动分层、扣费回放、特征组消融与留出合约泛化单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.agents.gold_unified import GoldUnifiedAgent
from src.contracts.domains.gold_unified import (
    DataCoverageMatrix,
    IndependentLabelRecord,
    SeriesCoverageItem,
    UnifiedFeatureSnapshot,
)
from src.contracts.enums.trading import HoldingPeriod
from src.services.gold_unified.evaluator import GoldUnifiedEvaluator, PromotionThresholds
from src.services.gold_unified.joint_trainer import GoldUnifiedJointTrainer, GoldUnifiedTrainRequest


def test_stage4_evaluator_ablation_backtest_regimes_and_unseen_contract(tmp_path: Path) -> None:
    """验证分组评估、波动分层、扣费回放、特征组/高频消融与未训练合约留出泛化统计。"""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    train_feats: list[UnifiedFeatureSnapshot] = []
    train_labels: list[IndependentLabelRecord] = []

    for inst in ("XAUUSD", "SGE_AU9999"):
        for i in range(60):
            dec = base + timedelta(days=i)
            sig = 0.008 if i % 2 == 0 else -0.007
            train_feats.append(
                UnifiedFeatureSnapshot(
                    snapshot_key=f"{inst}|{dec.isoformat()}|v1",
                    instrument_id=inst,
                    decision_at=dec,
                    feature_version="gold_feat_v1",
                    available_at=dec,
                    features={
                        "target_ret_1": sig,
                        "target_ret_5": sig * 0.6,
                        "target_vol_20": 0.004 + (i % 3) * 0.004,
                        "aux_intl_ret_1": sig * 0.9,
                        "hf_m1_ret": sig * 0.5,
                    },
                    missing_mask={"target": False, "bilateral_ask": False},
                )
            )
            train_labels.append(
                IndependentLabelRecord(
                    instrument_id=inst,
                    decision_at=dec,
                    horizon=HoldingPeriod.D1,
                    label_version="gold_label_v1",
                    net_return=sig,
                    downside_risk=-0.01,
                    label_mature_at=dec + timedelta(days=1),
                    valid=True,
                )
            )

    coverage = DataCoverageMatrix(
        snapshot_id="snap_s4",
        created_at=base + timedelta(days=70),
        as_of_cutoff=base + timedelta(days=70),
        items=[
            SeriesCoverageItem(
                instrument_id="XAUUSD",
                product_code="WG-XAUUSD",
                interval="day",
                source="dukascopy_bid",
                raw_count=60,
                clean_count=60,
                included=True,
                sampling_weight=0.5,
                stride=1,
            ),
            SeriesCoverageItem(
                instrument_id="SGE_AU9999",
                product_code="SGE-Au99.99",
                interval="day",
                source="sge_daily",
                raw_count=60,
                clean_count=60,
                included=True,
                sampling_weight=0.5,
                stride=1,
            ),
        ],
    )
    req = GoldUnifiedTrainRequest(
        snapshot_id="snap_s4",
        horizons=[HoldingPeriod.D1],
        num_boost_round=15,
        min_cal_samples=5,
    )
    _, version_dir = GoldUnifiedJointTrainer.train_and_publish(
        request=req,
        features=train_feats,
        labels=train_labels,
        coverage=coverage,
        version_root_dir=tmp_path / "versions",
    )
    agent = GoldUnifiedAgent(version_dir, verify_checksum=True)

    # 追加未参与训练的留出参考合约（CMBC_REF）用于跨品种泛化测试
    eval_feats = list(train_feats)
    eval_labels = list(train_labels)
    for i in range(48, 60):
        dec = base + timedelta(days=i)
        sig = 0.008 if i % 2 == 0 else -0.007
        eval_feats.append(
            UnifiedFeatureSnapshot(
                snapshot_key=f"CMBC_REF|{dec.isoformat()}|v1",
                instrument_id="CMBC_REF",
                decision_at=dec,
                feature_version="gold_feat_v1",
                available_at=dec,
                features={
                    "target_ret_1": sig,
                    "target_ret_5": sig * 0.6,
                    "target_vol_20": 0.006,
                    "aux_intl_ret_1": sig * 0.9,
                    "hf_m1_ret": sig * 0.5,
                },
                missing_mask={"target": False, "bilateral_ask": True},
            )
        )
        eval_labels.append(
            IndependentLabelRecord(
                instrument_id="CMBC_REF",
                decision_at=dec,
                horizon=HoldingPeriod.D1,
                label_version="gold_label_v1",
                net_return=sig,
                downside_risk=-0.01,
                label_mature_at=dec + timedelta(days=1),
                valid=True,
            )
        )

    report = GoldUnifiedEvaluator.evaluate_release_candidate(
        agent=agent,
        snapshot_id="snap_s4",
        features=eval_feats,
        labels=eval_labels,
        holdout_start_at=base + timedelta(days=48),
        ablation_groups={"intl_gold": ["aux_intl_"], "high_freq_m1_m5": ["hf_m1_"]},
        thresholds=PromotionThresholds(
            max_pinball_loss=0.05,
            min_directional_accuracy=0.5,
            min_interval_coverage_80=0.0,
            max_interval_coverage_80=1.0,
            max_avg_latency_ms=200.0,
            max_degradation_mae_ratio=10.0,
        ),
    )
    assert report.overall.total_samples > 0
    assert len(report.volatility_regimes) == 3
    assert "XAUUSD" in report.cost_backtest
    assert "CMBC_REF" in report.cost_backtest
    assert len(report.ablations) == 2
    assert report.seen_instruments_mae is not None
    assert report.unseen_instruments_mae is not None
    assert report.promotion_passed is True
