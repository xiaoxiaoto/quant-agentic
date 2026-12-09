"""未来数据泄漏（look-ahead bias）修复回归测试。"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest

from src.agents.fusion import FusionModelAgent
from src.agents.gold_unified import GoldUnifiedAgent
from src.clients.macro_bars import MacroBarClient
from src.contracts.domains.event import NewsEvent
from src.contracts.domains.feature import FactorSnapshot, FeatureSet
from src.contracts.domains.gold_unified import DataCoverageMatrix, GoldUnifiedTrainRequest
from src.contracts.domains.market_bar import (
    MACRO_DXY_PRODUCT,
    MACRO_US10Y_PRODUCT,
    MACRO_USDCNY_PRODUCT,
    XAUUSD_PRODUCT,
    KLineBar,
)
from src.contracts.enums.trading import HoldingPeriod
from src.repositories.market_bar import MarketBarRepository
from src.repositories.runtime_state import RuntimeStateRepository
from src.services.execution.backtest_service import BacktestService
from src.services.gold_unified.evaluator import GoldUnifiedEvaluator
from src.services.gold_unified.joint_trainer import GoldUnifiedJointTrainer
from src.services.gold_unified.snapshot_builder import GoldUnifiedSnapshotBuilder
from src.services.kronos.dataset_builder import KronosDatasetBuilder
from src.services.market.bar_collector import MarketBarCollector
from src.services.market.session_calendar import SessionCalendar
from src.services.market.xauusd_merge import XauusdBarMerge
from src.services.risk.news_risk import NewsRiskEngine


def test_macro_bar_client_enforces_publication_lag(tmp_path: Path) -> None:
    """FRED DTWEXBGS 按周延迟至下周一，DGS10 按 T+1 工作日延迟，USDCNY 保持当日可用。"""
    csv_dir = tmp_path / "macro"
    csv_dir.mkdir()
    # 2026-11-13 为周五，下周一为 2026-11-16
    (csv_dir / "dxy.csv").write_text("date,close\n2026-11-10,104.5\n2026-11-13,105.0\n", encoding="utf-8")
    (csv_dir / "us10y.csv").write_text("date,close\n2026-11-10,4.25\n2026-11-13,4.30\n", encoding="utf-8")
    (csv_dir / "usdcny.csv").write_text("date,close\n2026-11-13,7.22\n", encoding="utf-8")

    with httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(404))) as http:
        client = MacroBarClient(http, csv_dir=csv_dir)
        dxy = list(client.fetch_product(MACRO_DXY_PRODUCT, date(2026, 11, 10), date(2026, 11, 15)))
        us10y = list(client.fetch_product(MACRO_US10Y_PRODUCT, date(2026, 11, 10), date(2026, 11, 15)))
        fx = list(client.fetch_product(MACRO_USDCNY_PRODUCT, date(2026, 11, 10), date(2026, 11, 15)))

    assert dxy[0].end == datetime(2026, 11, 16, 22, 0, tzinfo=UTC)
    assert dxy[1].end == datetime(2026, 11, 16, 22, 0, tzinfo=UTC)
    assert us10y[0].end == datetime(2026, 11, 11, 22, 0, tzinfo=UTC)
    assert us10y[1].end == datetime(2026, 11, 16, 22, 0, tzinfo=UTC)
    assert fx[0].end == datetime(2026, 11, 13, 22, 0, tzinfo=UTC)


def test_query_klines_as_of_defaults_strict_pit_and_month_guard(tmp_path: Path) -> None:
    """query_klines_as_of 默认关闭窗口内延迟柱透传，且月线不得在月初提前可见。"""
    repo = MarketBarRepository(tmp_path / "bars.sqlite3")
    d1 = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    d2 = datetime(2026, 2, 2, 0, 0, tzinfo=UTC)
    cutoff = datetime(2026, 2, 2, 10, 0, tzinfo=UTC)
    repo.save_klines(
        [
            KLineBar(
                product_code="SGE-Au99.99",
                interval="day",
                source="sge_daily",
                bar_time=d1,
                trade_date="2026-02-01",
                open_price=600.0,
                high_price=605.0,
                low_price=599.0,
                close_price=604.0,
                collected_at=d2,
                available_at=datetime(2026, 2, 1, 7, 30, tzinfo=UTC),
            ),
            KLineBar(
                product_code="SGE-Au99.99",
                interval="day",
                source="sge_daily",
                bar_time=d2,
                trade_date="2026-02-02",
                open_price=604.0,
                high_price=610.0,
                low_price=603.0,
                close_price=609.0,
                collected_at=datetime(2026, 2, 2, 16, 0, tzinfo=UTC),
                available_at=datetime(2026, 2, 2, 15, 30, tzinfo=UTC),
            ),
            KLineBar(
                product_code="SGE-Au99.99",
                interval="month",
                source="jd_public_kline",
                bar_time=d1,
                trade_date="2026-02-01",
                open_price=600.0,
                high_price=650.0,
                low_price=595.0,
                close_price=640.0,
                collected_at=datetime(2026, 3, 1, 0, 0, tzinfo=UTC),
                available_at=None,
            ),
        ]
    )

    daily = repo.query_klines_as_of("SGE-Au99.99", "day", as_of_cutoff=cutoff, limit=10)
    assert [b.bar_time for b in daily] == [d1]

    monthly = repo.query_klines_as_of(
        "SGE-Au99.99",
        "month",
        as_of_cutoff=datetime(2026, 2, 5, 0, 0, tzinfo=UTC),
        limit=10,
    )
    assert monthly == []


def test_xauusd_merge_query_respects_as_of_cutoff(tmp_path: Path) -> None:
    """XauusdBarMerge.query 传入历史 as_of 时不得返回当日尚未在美东 17:00 收盘的日线。"""
    repo = MarketBarRepository(tmp_path / "xau.sqlite3")
    # 2025-05-05 交易日美东 17:00 收盘对应 UTC 21:00
    d1 = datetime(2025, 5, 2, 0, 0, tzinfo=UTC)
    d2 = datetime(2025, 5, 5, 0, 0, tzinfo=UTC)
    repo.save_klines(
        [
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="day",
                source="jd_public_kline",
                bar_time=d1,
                trade_date="2025-05-02",
                open_price=3200.0,
                high_price=3250.0,
                low_price=3190.0,
                close_price=3240.0,
                collected_at=datetime(2025, 5, 3, 0, 0, tzinfo=UTC),
            ),
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="day",
                source="jd_public_kline",
                bar_time=d2,
                trade_date="2025-05-05",
                open_price=3240.0,
                high_price=3300.0,
                low_price=3230.0,
                close_price=3295.0,
                collected_at=datetime(2025, 5, 6, 0, 0, tzinfo=UTC),
            ),
        ]
    )
    merger = XauusdBarMerge(repo)
    # 2025-05-05 北京时间 10:00（UTC 02:00）尚早于美盘 21:00 UTC 收盘
    morning = datetime(2025, 5, 5, 2, 0, tzinfo=UTC)
    bars = merger.query("day", end_time=morning, as_of=morning, limit=10)
    assert [b.trade_date for b in bars] == ["2025-05-02"]


def test_bar_collector_sets_available_at_on_parsed_klines() -> None:
    """京东公开 K 线解析器应显式填充收盘后 available_at，避免下游放行未收盘柱。"""
    collected_at = datetime(2026, 2, 2, 10, 0, tzinfo=UTC)
    bars = MarketBarCollector._parse_public_kline(
        {
            "kLineDtoList": [
                {"date": "2026-02-02", "open": 3000.0, "high": 3050.0, "low": 2990.0, "close": 3040.0},
            ]
        },
        product_code=XAUUSD_PRODUCT,
        interval="day",
        collected_at=collected_at,
    )
    assert len(bars) == 1
    assert bars[0].available_at == datetime(2026, 2, 2, 22, 0, tzinfo=UTC)


def test_kronos_load_klines_excludes_unclosed_bar_when_available_at_missing(tmp_path: Path) -> None:
    """KronosDatasetBuilder.load_klines 在 available_at 为空时必须按收盘时刻过滤未收盘柱。"""
    repo = MarketBarRepository(tmp_path / "kronos.sqlite3")
    d1 = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    d2 = datetime(2026, 2, 2, 0, 0, tzinfo=UTC)
    repo.save_klines(
        [
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="day",
                source="jd_public_kline",
                bar_time=d1,
                trade_date="2026-02-01",
                open_price=3000.0,
                high_price=3010.0,
                low_price=2990.0,
                close_price=3005.0,
                collected_at=d2,
                available_at=None,
            ),
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="day",
                source="jd_public_kline",
                bar_time=d2,
                trade_date="2026-02-02",
                open_price=3005.0,
                high_price=3050.0,
                low_price=3000.0,
                close_price=3045.0,
                collected_at=datetime(2026, 2, 3, 0, 0, tzinfo=UTC),
                available_at=None,
            ),
        ]
    )
    builder = KronosDatasetBuilder(repo, SessionCalendar())
    visible = builder.load_klines(XAUUSD_PRODUCT, "day", as_of=datetime(2026, 2, 2, 12, 0, tzinfo=UTC))
    assert [b.bar_time for b in visible] == [d1]


def test_gold_unified_calibration_gate_and_backtest_detection(tmp_path: Path) -> None:
    """GoldUnifiedAgent 应暴露 calibrated_until 并拦截早于校准截止时刻的推理与评估。"""
    base = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    bars = [
        KLineBar(
            product_code=XAUUSD_PRODUCT,
            interval="day",
            source="dukascopy_bid",
            bar_time=base + timedelta(days=i),
            trade_date=(base + timedelta(days=i)).strftime("%Y-%m-%d"),
            open_price=2500.0 + i * 1.5,
            high_price=2505.0 + i * 1.5,
            low_price=2495.0 + i * 1.5,
            close_price=2502.0 + i * 1.5 + (2.0 if i % 3 == 0 else -1.0),
            collected_at=base + timedelta(days=i + 1),
            available_at=base + timedelta(days=i + 1),
        )
        for i in range(90)
    ]
    snaps, labels = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bars,
        horizons=(HoldingPeriod.D1,),
    )
    req = GoldUnifiedTrainRequest(
        snapshot_id="snap_leak_gate",
        horizons=[HoldingPeriod.D1],
        num_boost_round=8,
    )
    coverage = DataCoverageMatrix(
        snapshot_id="snap_leak_gate",
        created_at=base + timedelta(days=90),
        as_of_cutoff=base + timedelta(days=90),
    )
    manifest, model_dir = GoldUnifiedJointTrainer.train_and_publish(
        request=req,
        features=snaps,
        labels=labels,
        coverage=coverage,
        version_root_dir=tmp_path / "models",
        version_id="gu_leak_gate_v1",
    )
    agent = GoldUnifiedAgent(model_dir)
    info = agent.get_model_info()
    assert info["calibrated_until"] == manifest.split_config["cal_cutoff_utc"]

    # BacktestService 应能正确识别 gold_unified 的 calibrated_until
    fake_predictor = MagicMock()
    fake_predictor.get_model_info.return_value = info
    detected = BacktestService._model_calibrated_until(fake_predictor)
    assert detected is not None
    assert detected == datetime.fromisoformat(str(manifest.split_config["cal_cutoff_utc"])).astimezone(UTC)

    # 样本内决策时刻应被 predict_unified 拦截
    with pytest.raises(ValueError, match="禁止样本内预测"):
        agent.predict_unified(snaps[0])

    # predict 默认应透传 strict_calibration_gate=True 拦截样本内推理，显式关闭时放行
    in_sample_feat = FeatureSet(
        quote_id="q_in_sample",
        as_of=snaps[0].decision_at,
        return_1d=0.002,
        realized_volatility=0.01,
        spread_pct=0.001,
    )
    with pytest.raises(ValueError, match="禁止样本内预测"):
        agent.predict(in_sample_feat, HoldingPeriod.D1)
    bypassed_pred = agent.predict(in_sample_feat, HoldingPeriod.D1, strict_calibration_gate=False)
    assert bypassed_pred.horizon == HoldingPeriod.D1

    # 评估器应拦截早于 cal_cutoff_utc 的 holdout_start_at
    with pytest.raises(ValueError, match="禁止样本内评估"):
        GoldUnifiedEvaluator.evaluate_release_candidate(
            agent=agent,
            snapshot_id="snap_leak_gate",
            features=snaps,
            labels=labels,
            holdout_start_at=snaps[0].decision_at,
        )

    # 非法 cal_cutoff_utc 格式应显式报错，不得静默绕过样本外门禁
    original_cutoff = agent.manifest.split_config["cal_cutoff_utc"]
    try:
        agent.manifest.split_config["cal_cutoff_utc"] = "not-a-valid-timestamp"
        with pytest.raises(ValueError, match="校准截止时间格式无效"):
            agent.predict_unified(snaps[0])
        agent.manifest.split_config["cal_cutoff_utc"] = 20260101
        with pytest.raises(ValueError, match="校准截止时间格式无效"):
            agent.predict_unified(snaps[0])
    finally:
        agent.manifest.split_config["cal_cutoff_utc"] = original_cutoff


def test_fusion_predict_snapshot_enforces_calibration_gate(tmp_path: Path) -> None:
    """FusionModelAgent.predict_snapshot 应透传 snapshot.as_of 并拦截样本内推理。"""
    rng = np.random.default_rng(7)
    n = 60
    x = rng.normal(size=(n, 2))
    y = 0.01 * x[:, 0] + rng.normal(scale=0.005, size=n)
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    as_ofs = [base + timedelta(days=i) for i in range(n)]
    matures = [base + timedelta(days=i + 1) for i in range(n)]

    model_dir = tmp_path / "fusion"
    FusionModelAgent.train_and_export(
        output_dir=model_dir,
        instrument_id="XAUUSD",
        feature_names=["f1", "f2"],
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        sample_timestamps_by_horizon={HoldingPeriod.D1: (as_ofs, matures)},
        num_boost_round=5,
        seed=7,
    )
    agent = FusionModelAgent(model_dir)
    in_sample_snap = FactorSnapshot(
        instrument_id="XAUUSD",
        bar_freq="day",
        horizon=HoldingPeriod.D1,
        as_of=as_ofs[0],
        available_at=as_ofs[0],
        factors={"f1": 0.1, "f2": -0.2},
    )
    with pytest.raises(ValueError, match="推理时间必须晚于模型校准标签结束时间"):
        agent.predict_snapshot(in_sample_snap)


def test_news_stored_overview_excludes_future_events(tmp_path: Path) -> None:
    """NewsRiskEngine.stored_overview 必须按 now 截断，不得返回未来新闻。"""
    store = RuntimeStateRepository(tmp_path / "state.sqlite3")
    t_past = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
    t_now = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)
    t_future = datetime(2026, 2, 1, 15, 0, tzinfo=UTC)
    store.upsert_news_event(
        NewsEvent(
            event_id="past_1",
            title="历史新闻",
            content="历史新闻正文",
            published_at=t_past,
            available_at=t_past,
            severity=0.9,
            source="wire",
        )
    )
    store.upsert_news_event(
        NewsEvent(
            event_id="future_1",
            title="未来新闻",
            content="未来新闻正文",
            published_at=t_future,
            available_at=t_future,
            severity=0.9,
            source="wire",
        )
    )
    engine = NewsRiskEngine(state_store=store)
    _, _, _, latest, _ = engine.stored_overview(t_now, limit=10)
    assert [e.event_id for e in latest] == ["past_1"]
