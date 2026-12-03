"""Au99.99 Qlib 全链路单元测试：PIT 宏观导出、16 因子预设、滚动训练、择时回测与盘前信号。"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.agents.qlib import QlibAgent
from src.contracts.domains.market_bar import (
    MACRO_DXY_PRODUCT,
    MACRO_US10Y_PRODUCT,
    MACRO_USDCNY_PRODUCT,
    SGE_AU9999_PRODUCT,
    XAUUSD_MERGED_SOURCE,
    XAUUSD_PRODUCT,
    KLineBar,
)
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import DecisionAction, HoldingPeriod
from src.contracts.schemas.qlib import (
    QlibBacktestRequest,
    QlibExportRequest,
    QlibModelHyperparams,
    QlibSignalRequest,
    QlibTrainRequest,
)
from src.repositories.market_bar import MarketBarRepository
from src.repositories.qlib_experiment import QlibExperimentRepository
from src.repositories.quote import QuoteRepository
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.market.session_calendar import SessionCalendar
from src.services.qlib.backtest_engine import QlibBacktestEngine
from src.services.qlib.dataset_builder import QlibDatasetBuilder
from src.services.qlib.factor_library import QlibFactorLibrary
from src.services.qlib.pipeline_service import QlibPipelineService
from src.services.qlib.runtime_bridge import QlibRuntimeBridge
from src.services.qlib.signal_service import QlibSignalService
from src.services.risk.alert_service import AlertService

_SHANGHAI = ZoneInfo("Asia/Shanghai")


class _DummyBarCollector:
    """轻量测试替身，直接委托 MarketBarRepository 查询 K 线。"""

    def __init__(self, repo: MarketBarRepository) -> None:
        self._repo = repo

    def query_klines(
        self,
        product_code: str,
        interval: str,
        *,
        source: Any = None,
        limit: int | None = 500,
    ) -> list[KLineBar]:
        return self._repo.query_klines(product_code, interval, source=source, limit=limit)


def _read_qlib_bin(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<f")
    return raw[1:]


def test_au9999_factor_preset_and_label_modes() -> None:
    """验证 au9999_timing 预设包含 16 个精选因子且不含成交量噪音，并支持毛/净收益标签。"""
    specs = QlibFactorLibrary.get_factors("au9999_timing", freq="day")
    assert len(specs) == 16
    names = {spec.name for spec in specs}
    assert {"roc_5", "roc_20", "ma_5", "ma_20", "beta_10", "rsqr_10", "beta_20", "rsqr_20"} <= names
    assert {"std_10", "std_20", "klen", "rsv_20", "xau_ret", "usdcny_ret", "dxy_ret", "us10y_diff"} <= names
    for spec in specs:
        assert "$volume" not in spec.expression

    gross_expr = QlibFactorLibrary.build_net_return_label_expression(
        horizon=HoldingPeriod.D1,
        freq="day",
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        source_type="local_sqlite",
        label_mode="gross",
    )
    assert gross_expr == "(Ref($close, -1) / $close - 1)"


def test_exporter_au9999_macro_pit_alignment_prevents_lookahead(tmp_path: Path) -> None:
    """验证 SGE-Au99.99 日频导出按北京时间 08:30 严格 PIT 对齐外盘与宏观特征，杜绝当日美盘前视泄漏。"""
    db_path = tmp_path / "pit.sqlite3"
    bar_repo = MarketBarRepository(db_path)
    now_utc = datetime.now(UTC)

    days = [date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)]
    sge_bars: list[KLineBar] = []
    xau_bars: list[KLineBar] = []
    fx_bars: list[KLineBar] = []
    dxy_bars: list[KLineBar] = []
    us10y_bars: list[KLineBar] = []

    # 故意在第 3 天美盘（2026-11-04 22:00 UTC，晚于 2026-11-04 08:30 CST）制造极端跳变
    xau_closes = [2600.0, 2652.0, 5000.0]
    fx_closes = [7.10, 7.171, 9.50]
    dxy_closes = [100.0, 102.0, 150.0]
    us10y_vals = [4.00, 4.15, 8.00]

    for idx, day in enumerate(days):
        sge_start = datetime.combine(day, time.min, _SHANGHAI).astimezone(UTC)
        sge_end = datetime.combine(day, time(15, 30), _SHANGHAI).astimezone(UTC)
        sge_bars.append(
            KLineBar(
                product_code=SGE_AU9999_PRODUCT,
                interval="day",
                source="sge_daily",
                bar_time=sge_start,
                trade_date=day.isoformat(),
                open_price=620.0 + idx,
                high_price=625.0 + idx,
                low_price=618.0 + idx,
                close_price=622.0 + idx,
                collected_at=now_utc,
                available_at=sge_end,
            )
        )
        macro_start = datetime.combine(day, time.min, UTC)
        macro_end = datetime.combine(day, time(22, 0), UTC)
        xau_bars.append(
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="day",
                source=XAUUSD_MERGED_SOURCE,
                bar_time=macro_start,
                trade_date=day.isoformat(),
                open_price=xau_closes[idx],
                high_price=xau_closes[idx],
                low_price=xau_closes[idx],
                close_price=xau_closes[idx],
                collected_at=now_utc,
                available_at=macro_end,
            )
        )
        for prod, vals, bucket in (
            (MACRO_USDCNY_PRODUCT, fx_closes, fx_bars),
            (MACRO_DXY_PRODUCT, dxy_closes, dxy_bars),
            (MACRO_US10Y_PRODUCT, us10y_vals, us10y_bars),
        ):
            bucket.append(
                KLineBar(
                    product_code=prod,
                    interval="day",
                    source="macro_daily",
                    bar_time=macro_start,
                    trade_date=day.isoformat(),
                    open_price=vals[idx],
                    high_price=vals[idx],
                    low_price=vals[idx],
                    close_price=vals[idx],
                    collected_at=now_utc,
                    available_at=macro_end,
                )
            )

    bar_repo.save_klines_with_counts({"day": sge_bars + xau_bars + fx_bars + dxy_bars + us10y_bars})

    exporter = QlibDatasetBuilder(
        quotes=QuoteRepository(storage_dir=tmp_path, database_path=db_path),
        calendar=SessionCalendar(),
        market_bars=_DummyBarCollector(bar_repo),  # type: ignore[arg-type]
    )
    out_dir = tmp_path / "qlib_au9999_day"
    report = exporter.export_local_dataset(
        QlibExportRequest(
            source_mode="kline",
            instruments=[SGE_AU9999_PRODUCT],
            freq="day",
            kline_interval="day",
            kline_source="sge_daily",
            include_macro_features=True,
        ),
        target_dir=out_dir,
    )
    assert {"factor", "xau_ret", "usdcny_ret", "dxy_ret", "us10y_diff"} <= set(report.manifest.fields)

    inst_dir = out_dir / "features" / SGE_AU9999_PRODUCT.lower()
    factors = _read_qlib_bin(inst_dir / "factor.day.bin")
    xau_rets = _read_qlib_bin(inst_dir / "xau_ret.day.bin")
    dxy_rets = _read_qlib_bin(inst_dir / "dxy_ret.day.bin")
    us10y_diffs = _read_qlib_bin(inst_dir / "us10y_diff.day.bin")

    assert np.allclose(factors, 1.0)
    # 前两天缺少两条早于盘前 08:30 的观测，应为 NaN
    assert math.isnan(float(xau_rets[0]))
    assert math.isnan(float(xau_rets[1]))
    # 第 3 天（2026-11-04）盘前 08:30 仅能看到 11-02 与 11-03 的收盘，绝不可看到 11-04 晚间的极端跳变
    assert math.isclose(float(xau_rets[2]), 2652.0 / 2600.0 - 1.0, rel_tol=1e-4)
    assert math.isclose(float(dxy_rets[2]), 102.0 / 100.0 - 1.0, rel_tol=1e-4)
    assert math.isclose(float(us10y_diffs[2]), 0.15, abs_tol=1e-4)


def test_rolling_train_robust_zscore_backtest_and_signal(tmp_path: Path) -> None:
    """验证滚动训练 + 折内 RobustZScoreNorm + 单标的择时回测 + 盘前信号与提醒发布。"""
    rng = np.random.default_rng(7)
    n_days = 160
    start_dt = datetime(2025, 1, 2, tzinfo=UTC)
    dates = [start_dt + timedelta(days=i) for i in range(n_days)]
    specs = QlibFactorLibrary.get_factors("au9999_timing", freq="day")
    n_feats = len(specs)

    x_mat = rng.normal(0.0, 1.0, size=(n_days, n_feats))
    # 注入极端离群值验证 RobustZScoreNorm 不会导致数值异常
    x_mat[10, 0] = 500.0
    signal_driver = 0.008 * x_mat[:, 0] + 0.006 * x_mat[:, 12] + rng.normal(0.0, 0.004, size=n_days)
    closes = 600.0 * np.cumprod(1.0 + np.clip(signal_driver * 0.5, -0.03, 0.03))
    labels = signal_driver

    class _FakeBridge(QlibRuntimeBridge):
        def fetch_calendar(self, **_kwargs: Any) -> list[datetime]:
            return dates

        def fetch_features(
            self,
            *,
            provider_uri: Path,
            instruments: list[str],
            expressions: list[str],
            freq: str,
            start_time: str | None = None,
            end_time: str | None = None,
            experiment_dir: Path | None = None,
        ) -> Any:
            idx = pd.MultiIndex.from_tuples([(instruments[0], dt) for dt in dates])
            if len(expressions) == n_feats + 1 and expressions[-1] == "$close":
                # 盘前信号查询：额外附加一条晚于校准截止时间的最新观测
                latest_dt = dates[-1] + timedelta(days=2)
                latest_idx = pd.MultiIndex.from_tuples([(instruments[0], latest_dt)])
                latest_row = np.concatenate([[3.0] * n_feats, [float(closes[-1] * 1.01)]])
                return pd.DataFrame([latest_row], index=latest_idx)
            if len(expressions) == n_feats + 5:
                opens = closes * 0.998
                highs = closes * 1.005
                lows = closes * 0.995
                data = np.column_stack([x_mat, labels, opens, highs, lows, closes])
            elif len(expressions) == n_feats + 2:
                data = np.column_stack([x_mat, labels, closes])
            else:
                data = np.column_stack([x_mat, labels])
            return pd.DataFrame(data, index=idx)

        def log_recorder_metrics(self, **kwargs: Any) -> str | None:
            return None

    provider_dir = tmp_path / "qlib_au9999_day"
    provider_dir.mkdir()
    exp_dir = tmp_path / "qlib_experiments"
    exporter = QlibDatasetBuilder(
        quotes=QuoteRepository(storage_dir=tmp_path, database_path=tmp_path / "q.sqlite3"),
        calendar=SessionCalendar(),
    )
    research = QlibPipelineService(
        exporter=exporter,
        bridge=_FakeBridge(),
        provider_uri=provider_dir,
        experiment_dir=exp_dir,
        experiment_repo=QlibExperimentRepository(exp_dir),
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.0003),
    )

    model_dir = tmp_path / "models" / "au9999_v1"
    train_report = research.train_and_record(
        QlibTrainRequest(
            experiment_name="au9999_rolling_test",
            instruments=[SGE_AU9999_PRODUCT],
            freq="day",
            model_type="lgb",
            factor_preset="au9999_timing",
            label_mode="gross",
            horizons=[HoldingPeriod.D1],
            window_mode="rolling",
            train_window_bars=90,
            step_bars=25,
            use_robust_zscore=True,
            num_boost_round=25,
            lgb_max_depth=3,
            lgb_num_leaves=8,
            output_model_dir=str(model_dir),
        )
    )
    assert len(train_report.walk_forward_folds["1d"]) >= 2
    assert (model_dir / "manifest.json").exists()

    # 验证单标的阈值择时回测
    bt_service = QlibBacktestEngine(research)
    bt_report = bt_service.run_backtest(
        QlibBacktestRequest(
            instrument=SGE_AU9999_PRODUCT,
            freq="day",
            factor_preset="au9999_timing",
            label_mode="gross",
            horizon=HoldingPeriod.D1,
            window_mode="rolling",
            train_window_bars=90,
            step_bars=25,
            use_robust_zscore=True,
            num_boost_round=25,
            buy_thresh=0.0005,
            sell_thresh=-0.0005,
            trade_unit_grams=10.0,
            open_cost=0.0003,
            close_cost=0.0003,
        )
    )
    assert bt_report.summary.bars_evaluated > 0
    assert len(bt_report.equity_curve) == bt_report.summary.bars_evaluated
    assert len(bt_report.kline_bars) == bt_report.summary.bars_evaluated
    for tr in bt_report.trades:
        assert tr.grams % 10.0 == 0.0

    # 验证盘前信号生成与 AlertService 人工复核队列推送
    agent = QlibAgent(model_dir, allow_non_serving=True)
    assert agent.get_model_info()["factor_preset"] == "au9999_timing"

    alerts = AlertService(fee_rule=FeeRule())
    ledger = ShadowLedger(initial_cash=100000.0, fee_rule=FeeRule())
    sig_service = QlibSignalService(
        research,
        alerts=alerts,
        ledger=ledger,
        default_model_dir=str(model_dir),
        max_signal_age=None,
    )
    sig_resp = sig_service.generate_signal(
        QlibSignalRequest(
            instrument=SGE_AU9999_PRODUCT,
            freq="day",
            horizon=HoldingPeriod.D1,
            buy_thresh=-1.0,  # 强制触发 BUY 验证提醒发布链路
            sell_thresh=-2.0,
            publish_alert=True,
            trade_grams=10.0,
        )
    )
    assert sig_resp.signal.action == DecisionAction.BUY
    assert sig_resp.signal.alert_id is not None
    assert len(sig_resp.signal.feature_snapshot) == 16

    # 空仓状态下即使触发 SELL 信号，也不应生成无效卖出复核提醒
    sell_resp = sig_service.generate_signal(
        QlibSignalRequest(
            instrument=SGE_AU9999_PRODUCT,
            freq="day",
            horizon=HoldingPeriod.D1,
            buy_thresh=2.0,
            sell_thresh=1.0,  # 强制触发 SELL
            publish_alert=True,
            trade_grams=10.0,
        )
    )
    assert sell_resp.signal.action == DecisionAction.SELL
    assert sell_resp.signal.alert_id is None

    # 陈旧数据在启用新鲜度门禁时不应发布复核提醒
    strict_sig_service = QlibSignalService(
        research,
        alerts=alerts,
        ledger=ledger,
        default_model_dir=str(model_dir),
        max_signal_age=timedelta(days=5),
    )
    stale_resp = strict_sig_service.generate_signal(
        QlibSignalRequest(
            instrument=SGE_AU9999_PRODUCT,
            freq="day",
            horizon=HoldingPeriod.D1,
            buy_thresh=-1.0,
            sell_thresh=-2.0,
            publish_alert=True,
            trade_grams=10.0,
        )
    )
    assert stale_resp.signal.action == DecisionAction.BUY
    assert stale_resp.signal.alert_id is None

    # 现金不足（为 0）时 BUY 不应发布复核提醒
    empty_cash_ledger = ShadowLedger(initial_cash=0.0, fee_rule=FeeRule())
    cash_guard_service = QlibSignalService(
        research,
        alerts=alerts,
        ledger=empty_cash_ledger,
        default_model_dir=str(model_dir),
        max_signal_age=None,
    )
    no_cash_resp = cash_guard_service.generate_signal(
        QlibSignalRequest(
            instrument=SGE_AU9999_PRODUCT,
            freq="day",
            horizon=HoldingPeriod.D1,
            buy_thresh=-1.0,
            sell_thresh=-2.0,
            publish_alert=True,
            trade_grams=10.0,
        )
    )
    assert no_cash_resp.signal.action == DecisionAction.BUY
    assert no_cash_resp.signal.alert_id is None


def test_simulate_timing_limit_threshold_and_lot_rounding() -> None:
    """验证涨跌停门禁拦截、10 克/手取整与完整回合胜率统计。"""
    t0 = datetime(2026, 11, 1, tzinfo=UTC)
    oos = [
        (t0, 0.01, 0.7, 0.005, 0.01),
        (t0 + timedelta(days=1), -0.02, 0.2, -0.01, -0.10),
        (t0 + timedelta(days=2), -0.02, 0.2, -0.01, 0.05),
    ]
    closes = {
        t0: 610.0,
        t0 + timedelta(days=1): 600.0,
        t0 + timedelta(days=2): 540.0,
        t0 + timedelta(days=3): 630.0,
    }
    req = QlibBacktestRequest(
        buy_thresh=0.001,
        sell_thresh=-0.0005,
        initial_cash=100000.0,
        cash_utilization=0.98,
        trade_unit_grams=10.0,
        open_cost=0.0003,
        close_cost=0.0003,
        limit_threshold=0.08,
    )
    summary, trades, _curve = QlibBacktestEngine.simulate_timing(
        oos_predictions=oos,
        closes_by_dt=closes,
        request=req,
    )
    assert summary.trade_count == 2
    assert trades[0].action == "BUY"
    assert trades[0].grams == 160.0
    assert trades[1].action == "SELL"
    assert trades[0].signal_at == t0
    assert trades[0].timestamp == t0 + timedelta(days=1)
    assert trades[1].timestamp == t0 + timedelta(days=3)
    assert summary.round_trip_count == 1
    assert summary.win_rate == 1.0
    assert summary.total_return > 0.0


def test_qlib_threshold_order_and_kline_source_priority(tmp_path: Path) -> None:
    """验证倒挂阈值校验与多来源 K 线导出优先级去重（jd_public_kline 优先于 jd_sim_kline）。"""
    import pytest
    from pydantic import ValidationError

    from src.configs.model import ModelSettings
    from src.contracts.domains.market_bar import KLineBar

    with pytest.raises(ValidationError):
        QlibBacktestRequest(buy_thresh=-0.002, sell_thresh=0.001)
    with pytest.raises(ValidationError):
        QlibSignalRequest(buy_thresh=-0.002, sell_thresh=0.001)
    with pytest.raises(ValidationError):
        ModelSettings(qlib_au9999_buy_thresh=-0.002, qlib_au9999_sell_thresh=0.001)

    exporter = QlibDatasetBuilder(
        quotes=QuoteRepository(storage_dir=tmp_path, database_path=tmp_path / "prio.sqlite3"),
        calendar=SessionCalendar(),
    )
    day_ts = datetime(2026, 10, 10, 0, 0, tzinfo=UTC)
    public_bar = KLineBar(
        product_code=SGE_AU9999_PRODUCT,
        interval="day",
        source="jd_public_kline",
        bar_time=day_ts,
        trade_date="2026-10-10",
        open_price=600.0,
        high_price=605.0,
        low_price=598.0,
        close_price=602.0,
        collected_at=datetime(2026, 10, 10, 8, 0, tzinfo=UTC),
        available_at=datetime(2026, 10, 10, 7, 30, tzinfo=UTC),
    )
    sim_bar = KLineBar(
        product_code=SGE_AU9999_PRODUCT,
        interval="day",
        source="jd_sim_kline",
        bar_time=day_ts + timedelta(hours=1),
        trade_date="2026-10-10",
        open_price=500.0,
        high_price=505.0,
        low_price=498.0,
        close_price=501.0,
        collected_at=datetime(2026, 10, 10, 9, 0, tzinfo=UTC),
        available_at=datetime(2026, 10, 10, 8, 30, tzinfo=UTC),
    )
    rows = exporter._aggregate_klines(
        [public_bar, sim_bar],
        freq="day",
        spread_pct=0.002,
        basis_times=[],
        basis_prices=[],
    )
    assert rows["2026-10-10"]["close"] == 602.0


def test_simulate_timing_does_not_misclassify_gap_as_limit_move() -> None:
    """跨折空洞导致相邻预测跨越多日时，不得将累计涨跌幅误判为单日涨跌停。"""
    t0 = datetime(2026, 10, 1, tzinfo=UTC)
    t_gap = t0 + timedelta(days=30)
    # 30 天内累计上涨 +15%，但若按单日涨跌停 8% 判定则会错误拦截买入
    oos = [(t0, 0.02, 0.8, 0.01, 0.01)]
    closes = {t0: 600.0, t_gap: 690.0}
    req = QlibBacktestRequest(
        instrument=SGE_AU9999_PRODUCT,
        buy_thresh=0.001,
        sell_thresh=-0.001,
        limit_threshold=0.08,
    )
    _, trades, _ = QlibBacktestEngine.simulate_timing(oos_predictions=oos, closes_by_dt=closes, request=req)
    assert len(trades) == 1
    assert trades[0].action == "BUY"


def test_timesfm_backtest_request_and_repo_limit_bounds(tmp_path: Path) -> None:
    """验证 TimesFMBacktestRequest 时间顺序校验与仓储负值 limit 防护。"""
    import pytest

    from src.contracts.schemas.timesfm_multifactor import TimesFMBacktestRequest
    from src.repositories.reference_quote import ReferenceQuoteRepository

    with pytest.raises(ValueError, match="回测起始时间不得晚于结束时间"):
        TimesFMBacktestRequest(
            start_time=datetime(2026, 11, 10, tzinfo=UTC),
            end_time=datetime(2026, 11, 1, tzinfo=UTC),
        )

    bar_repo = MarketBarRepository(tmp_path / "bounds.sqlite3")
    with pytest.raises(ValueError, match="limit"):
        bar_repo.query_klines(SGE_AU9999_PRODUCT, "day", limit=-1)
    assert bar_repo.query_klines(SGE_AU9999_PRODUCT, "day", limit=0) == []

    ref_repo = ReferenceQuoteRepository(
        storage_dir=tmp_path,
        database_path=tmp_path / "bounds.sqlite3",
        import_jsonl_on_read=False,
    )
    with pytest.raises(ValueError, match="limit"):
        ref_repo.query_series(SGE_AU9999_PRODUCT, limit=-1)
    assert ref_repo.query_series(SGE_AU9999_PRODUCT, limit=0) == []


def test_qlib_uses_actual_label_end_and_excludes_labels_after_cutoff(tmp_path: Path) -> None:
    pytest.importorskip("qlib")
    provider = tmp_path / "provider"
    for relative in ("calendars", "instruments", "features/test"):
        (provider / relative).mkdir(parents=True)
    days = ["2026-10-29", "2026-10-30", "2026-11-02", "2026-11-03"]
    (provider / "calendars/day.txt").write_text("\n".join(days) + "\n", encoding="utf-8")
    (provider / "instruments/all.txt").write_text(f"TEST\t{days[0]}\t{days[-1]}\n", encoding="utf-8")
    QlibDatasetBuilder._write_qlib_bin(provider / "features/test/close.day.bin", 0, [100, 101, 110, 111])
    research = QlibPipelineService(
        exporter=QlibDatasetBuilder(quotes=QuoteRepository(storage_dir=tmp_path), calendar=SessionCalendar()),
        bridge=QlibRuntimeBridge(),
        provider_uri=provider,
        experiment_dir=tmp_path / "experiments",
        experiment_repo=QlibExperimentRepository(tmp_path / "experiments"),
        fee_rule=FeeRule(),
    )
    kwargs = {
        "provider_uri": provider,
        "instruments": ["TEST"],
        "expressions": ["$close", "Ref($close, -1) / $close - 1"],
        "horizon": HoldingPeriod.D1,
        "start_time": None,
    }
    frame, ends = research._fetch_labeled_features(**kwargs, freq="day", end_time=days[1])
    assert float(frame.iloc[-1, -1]) == pytest.approx(110 / 101 - 1)
    rows = research._extract_matrix_rows(frame, feature_count=1, label_end_by_entry=ends)
    assert len(rows) == 1

    frame, ends = research._fetch_labeled_features(**kwargs, freq="day", end_time=days[2])
    rows = research._extract_matrix_rows(frame, feature_count=1, label_end_by_entry=ends)
    assert rows[-1][:2] == (datetime(2026, 10, 30, tzinfo=UTC), datetime(2026, 11, 2, tzinfo=UTC))


def test_qlib_fetch_labeled_features_accepts_tz_aware_and_intraday_bounds(tmp_path: Path) -> None:
    """真实 pyqlib 下应支持带时区 ISO 起止时间与 1h/5min 日末扩展，不触发时区比较异常。"""
    pytest.importorskip("qlib")
    provider = tmp_path / "provider"
    for relative in ("calendars", "instruments", "features/test"):
        (provider / relative).mkdir(parents=True)

    days = ["2026-10-29", "2026-10-30", "2026-11-02", "2026-11-03"]
    (provider / "calendars/day.txt").write_text("\n".join(days) + "\n", encoding="utf-8")
    QlibDatasetBuilder._write_qlib_bin(provider / "features/test/close.day.bin", 0, [100, 101, 102, 103])

    h_start = datetime(2026, 10, 31, 22, 0, tzinfo=UTC)
    hours = [(h_start + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S") for i in range(30)]
    (provider / "calendars/60min.txt").write_text("\n".join(hours) + "\n", encoding="utf-8")
    QlibDatasetBuilder._write_qlib_bin(
        provider / "features/test/close.60min.bin",
        0,
        [200.0 + i for i in range(len(hours))],
    )

    m_start = datetime(2026, 10, 31, 23, 50, tzinfo=UTC)
    mins = [(m_start + timedelta(minutes=i * 5)).strftime("%Y-%m-%d %H:%M:%S") for i in range(300)]
    (provider / "calendars/5min.txt").write_text("\n".join(mins) + "\n", encoding="utf-8")
    QlibDatasetBuilder._write_qlib_bin(
        provider / "features/test/close.5min.bin",
        0,
        [300.0 + i for i in range(len(mins))],
    )
    (provider / "instruments/all.txt").write_text(f"TEST\t{days[0]}\t{days[-1]}\n", encoding="utf-8")

    research = QlibPipelineService(
        exporter=QlibDatasetBuilder(quotes=QuoteRepository(storage_dir=tmp_path), calendar=SessionCalendar()),
        bridge=QlibRuntimeBridge(),
        provider_uri=provider,
        experiment_dir=tmp_path / "experiments",
        experiment_repo=QlibExperimentRepository(tmp_path / "experiments"),
        fee_rule=FeeRule(),
    )
    common = {
        "provider_uri": provider,
        "instruments": ["TEST"],
        "expressions": ["$close", "Ref($close, -1) / $close - 1"],
        "horizon": HoldingPeriod.H1,
    }

    # 1. day 周期传入带时区起止时间
    day_frame, _ = research._fetch_labeled_features(
        **common,
        freq="day",
        start_time="2026-10-30T08:00:00+08:00",
        end_time="2026-11-02T08:00:00+08:00",
    )
    assert [research._coerce_utc_datetime(k[1]) for k in day_frame.index] == [
        datetime(2026, 10, 30, tzinfo=UTC),
        datetime(2026, 11, 2, tzinfo=UTC),
    ]

    # 2. 1h 周期传入 date-only end_time 应覆盖自然日末最后一根小时线（23:00 UTC）
    hour_day_frame, _ = research._fetch_labeled_features(
        **common,
        freq="1h",
        start_time="2026-11-01T08:00:00+08:00",
        end_time="2026-11-01",
    )
    hour_day_stamps = [research._coerce_utc_datetime(k[1]) for k in hour_day_frame.index]
    assert len(hour_day_stamps) == 24
    assert hour_day_stamps[0] == datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    assert hour_day_stamps[-1] == datetime(2026, 11, 1, 23, 0, tzinfo=UTC)

    # 3. 1h 周期传入带时区起止时间应按 60 分钟截断至最近已收盘小时线
    hour_tz_frame, _ = research._fetch_labeled_features(
        **common,
        freq="1h",
        start_time="2026-11-01T09:00:00+08:00",
        end_time="2026-11-01T12:00:00+08:00",
    )
    assert [research._coerce_utc_datetime(k[1]) for k in hour_tz_frame.index] == [
        datetime(2026, 11, 1, 1, 0, tzinfo=UTC),
        datetime(2026, 11, 1, 2, 0, tzinfo=UTC),
        datetime(2026, 11, 1, 3, 0, tzinfo=UTC),
    ]

    # 4. 5min 周期传入带时区 start_time 与 date-only end_time 应精确到 23:55 UTC
    min_frame, _ = research._fetch_labeled_features(
        **common,
        freq="5min",
        start_time="2026-11-01T08:00:00+08:00",
        end_time="2026-11-01",
    )
    min_stamps = [research._coerce_utc_datetime(k[1]) for k in min_frame.index]
    assert min_stamps[0] == datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    assert min_stamps[-1] == datetime(2026, 11, 1, 23, 55, tzinfo=UTC)


def test_minute_reference_spot_uses_next_close_costs_and_expires_across_gaps() -> None:
    t0 = datetime(2026, 11, 2, 10, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=1)
    t2 = t1 + timedelta(minutes=1)
    t3 = t2 + timedelta(minutes=5)
    req = QlibBacktestRequest(instrument=XAUUSD_PRODUCT, freq="1min", open_cost=0.001, close_cost=0.001)
    summary, trades, curve = QlibBacktestEngine.simulate_timing(
        oos_predictions=[
            (t0, 0.02, 0.8, 0.01, 0.01),
            (t1, -0.02, 0.2, -0.03, -0.01),
            (t2, 0.02, 0.8, 0.01, 0.01),
            (t3, 0.02, 0.8, 0.01, 0.01),
        ],
        closes_by_dt={t0: 2500.0, t1: 2510.0, t2: 2520.0, t3: 2530.0},
        request=req,
    )
    assert req.horizon == HoldingPeriod.D1
    assert QlibBacktestEngine._resolve_execution_profile(req) == "reference_spot"
    assert [trade.action for trade in trades] == ["BUY", "SELL"]
    assert [trade.timestamp for trade in trades] == [t2, t2 + timedelta(minutes=1)]
    assert [trade.signal_at for trade in trades] == [t1, t2]
    assert trades[0].price == pytest.approx(2510.0 * 1.001)
    assert trades[1].price == pytest.approx(2520.0 * 0.999)
    assert summary.total_fees > 0
    assert curve[0].position_grams == 0


def test_qlib_runs_short_term_experiment_with_native_minute_data(tmp_path: Path) -> None:
    pytest.importorskip("qlib")
    provider = tmp_path / "provider"
    for relative in ("calendars", "instruments", "features/wg-xauusd"):
        (provider / relative).mkdir(parents=True)
    start = datetime(2026, 11, 2, 8, tzinfo=UTC)
    dates = [(start + timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S") for i in range(6100)]
    closes = [2500 + math.sin(i / 13) * 40 for i in range(len(dates))]
    (provider / "calendars/1min.txt").write_text("\n".join(dates) + "\n", encoding="utf-8")
    (provider / "instruments/all.txt").write_text(f"{XAUUSD_PRODUCT}\t{dates[0]}\t{dates[-1]}\n", encoding="utf-8")
    for field in ("open", "high", "low", "close"):
        QlibDatasetBuilder._write_qlib_bin(provider / f"features/wg-xauusd/{field}.1min.bin", 0, closes)
    research = QlibPipelineService(
        exporter=QlibDatasetBuilder(quotes=QuoteRepository(storage_dir=tmp_path), calendar=SessionCalendar()),
        bridge=QlibRuntimeBridge(),
        provider_uri=provider,
        experiment_dir=tmp_path / "experiments",
        experiment_repo=QlibExperimentRepository(tmp_path / "experiments"),
        fee_rule=FeeRule(),
    )
    result = QlibBacktestEngine(research).run_backtest(
        QlibBacktestRequest(
            instrument=XAUUSD_PRODUCT,
            freq="1min",
            model_type="linear",
            factor_preset="alpha158_lite",
            buy_thresh=-0.5,
            sell_thresh=-1.0,
            close_cost=0.0003,
            end_time=dates[-1],
        ),
        provider_uri_override=provider,
    )
    assert result.horizon == HoldingPeriod.D1
    assert result.currency == "USD"
    assert result.quantity_unit == "oz"
    assert result.walk_forward_folds
    assert result.trades
    assert result.trades[0].signal_at is not None
    assert result.trades[0].timestamp - result.trades[0].signal_at == timedelta(minutes=1)
    assert result.kline_bars[-1].bar_time == datetime.fromisoformat(dates[-1]).replace(tzinfo=UTC)


def test_qlib_backtest_minute_freq_resets_default_step_bars_and_preserves_explicit() -> None:
    """分钟频未显式传参时应将 train_window_bars 与 step_bars 置空，显式传参及日频则原样保留。"""
    from unittest.mock import MagicMock

    from src.apps.clis.qlib_research import QlibResearchCommand

    cli_args = QlibResearchCommand.build_parser().parse_args(["backtest", "--freq", "1min"])
    assert cli_args.train_window_bars is None
    assert cli_args.step_bars is None

    captured: list[tuple[int | None, int | None]] = []
    t0 = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=1)
    t2 = t1 + timedelta(minutes=1)

    def _fake_rolling(
        request: QlibBacktestRequest, **kwargs: Any
    ) -> tuple[Any, list[Any], list[Any], dict[datetime, float], dict[datetime, Any]]:
        captured.append((request.train_window_bars, request.step_bars))
        return (
            Path("data/qlib_test"),
            [],
            [(t0, 0.01, 0.7, 0.005, 0.01), (t1, -0.01, 0.3, -0.005, -0.01)],
            {t0: 2500.0, t1: 2505.0, t2: 2502.0},
            {t0: (2500.0, 2500.0, 2500.0, 2500.0)},
        )

    research = MagicMock()
    research.run_rolling_predictions.side_effect = _fake_rolling
    service = QlibBacktestEngine(research)

    # 1. 分钟频省略窗口与步长时，不沿用日频默认 (240, 20)
    service.run_backtest(QlibBacktestRequest(instrument=XAUUSD_PRODUCT, freq="1min"))
    # 2. 分钟频显式指定步长时，应保留显式值，未传的窗口仍置空
    service.run_backtest(QlibBacktestRequest(instrument=XAUUSD_PRODUCT, freq="1min", step_bars=480))
    # 3. 日频默认应原样透传 (240, 20)
    service.run_backtest(QlibBacktestRequest(instrument=SGE_AU9999_PRODUCT, freq="day"))

    assert captured == [(None, None), (None, 480), (240, 20)]


def test_walk_forward_rolling_backward_window_and_minute_fold_budget(tmp_path: Path) -> None:
    """滚动模式应增量推进成熟游标、反向截取最近 win_size 样本并在默认步长下控制折数。"""
    research = QlibPipelineService(
        exporter=QlibDatasetBuilder(quotes=QuoteRepository(storage_dir=tmp_path), calendar=SessionCalendar()),
        bridge=QlibRuntimeBridge(),
        provider_uri=tmp_path,
        experiment_dir=tmp_path / "experiments",
        experiment_repo=QlibExperimentRepository(tmp_path / "experiments"),
        fee_rule=FeeRule(),
    )
    rng = np.random.default_rng(7)
    start = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)

    # 场景 A：win_size < horizon_steps + 80 时应通过最小堆推进游标，并反向精确截取最近 win_size 条训练样本
    horizon_a = 40
    win_a = 115
    rows_a: list[tuple[datetime, datetime, np.ndarray, float]] = []
    for i in range(600):
        entry_dt = start + timedelta(minutes=i)
        label_end = start + timedelta(minutes=i + horizon_a)
        feats = rng.normal(0.0, 1.0, size=3)
        y = float(0.5 * feats[0] - 0.2 * feats[1] + rng.normal(0.0, 0.1))
        rows_a.append((entry_dt, label_end, feats, y))

    recorded_trains: list[list[tuple[datetime, datetime, np.ndarray, float]]] = []
    orig_fit = research.trainer.fit_and_calibrate_with_boosters

    def _spy_fit(train_rows: list[tuple[datetime, datetime, np.ndarray, float]], **kwargs: Any) -> Any:
        recorded_trains.append(train_rows)
        return orig_fit(train_rows, **kwargs)

    research.trainer.fit_and_calibrate_with_boosters = _spy_fit  # type: ignore[method-assign]
    folds_a, _summary_a, oos_a = research.trainer.walk_forward_horizon(
        rows_a,
        feature_names=["f0", "f1", "f2"],
        model_type="linear",
        n_splits=3,
        window_mode="rolling",
        train_window_bars=win_a,
        step_bars=120,
        hyperparams=QlibModelHyperparams(num_boost_round=20, confidence_level=0.9),
    )
    assert len(folds_a) == 3
    assert len(recorded_trains) == 4
    assert oos_a
    for ts, train_rows in zip((120, 240, 360, 480), recorded_trains, strict=True):
        cutoff = rows_a[ts][0]
        expected = [row for row in rows_a[:ts] if row[1] < cutoff][-win_a:]
        assert [row[0] for row in train_rows] == [row[0] for row in expected]
        assert len(train_rows) <= win_a
        assert all(row[1] < cutoff for row in train_rows)

    # 场景 B：1min D1 量级（15180 条）且 step_bars=None 时折数应控制在 n_splits 附近而非数百折
    research.trainer.fit_and_calibrate_with_boosters = orig_fit  # type: ignore[method-assign]
    horizon_b = 1380
    total_b = 15180
    rows_b = [
        (
            start + timedelta(minutes=i),
            start + timedelta(minutes=i + horizon_b),
            rng.normal(0.0, 1.0, size=2),
            float(rng.normal(0.0, 0.01)),
        )
        for i in range(total_b)
    ]
    folds_b, _summary_b, oos_b = research.trainer.walk_forward_horizon(
        rows_b,
        feature_names=["f0", "f1"],
        model_type="linear",
        n_splits=3,
        window_mode="rolling",
        train_window_bars=3000,
        step_bars=None,
        hyperparams=QlibModelHyperparams(num_boost_round=20, confidence_level=0.9),
    )
    # 第 0 折（3000 处）成熟样本仅 1620 条，75% 切分后低于前瞻步长 1380 会被校准门禁跳过；
    # 其余折均通过，总折数远低于数百折
    assert 2 <= len(folds_b) <= 4
    assert len(oos_b) == 8120


def test_qlib_backtest_request_execution_profile_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """校验 WG-XAUUSD 仅在服务层缺省 execution_profile 时切换为 reference_spot，显式传 gold_accumulation 应报错。"""
    from unittest.mock import MagicMock

    from src.apps.clis.qlib_research import QlibResearchCommand
    from src.configs.settings import Settings

    default_req = QlibBacktestRequest()
    assert QlibBacktestEngine._resolve_execution_profile(default_req) == "gold_accumulation"

    auto_xauusd = QlibBacktestRequest(instrument=XAUUSD_PRODUCT)
    assert "execution_profile" not in auto_xauusd.model_fields_set
    assert QlibBacktestEngine._resolve_execution_profile(auto_xauusd) == "reference_spot"

    validated_xauusd = QlibBacktestRequest.model_validate({"instrument": XAUUSD_PRODUCT})
    assert "execution_profile" not in validated_xauusd.model_fields_set
    assert QlibBacktestEngine._resolve_execution_profile(validated_xauusd) == "reference_spot"

    explicit_spot = QlibBacktestRequest(instrument=XAUUSD_PRODUCT, execution_profile="reference_spot")
    assert QlibBacktestEngine._resolve_execution_profile(explicit_spot) == "reference_spot"

    explicit_au = QlibBacktestRequest(instrument=SGE_AU9999_PRODUCT, execution_profile="gold_accumulation")
    assert QlibBacktestEngine._resolve_execution_profile(explicit_au) == "gold_accumulation"

    conflict_req = QlibBacktestRequest(instrument=XAUUSD_PRODUCT, execution_profile="gold_accumulation")
    with pytest.raises(ValueError, match="gold_accumulation"):
        QlibBacktestEngine._resolve_execution_profile(conflict_req)

    conflict_validated = QlibBacktestRequest.model_validate(
        {"instrument": XAUUSD_PRODUCT, "execution_profile": "gold_accumulation"}
    )
    with pytest.raises(ValueError, match="gold_accumulation"):
        QlibBacktestEngine(MagicMock()).run_backtest(conflict_validated)

    # CLI 缺省未传 --execution-profile 时不得伪造显式入参，显式传入冲突口径时应由服务层拒绝
    cli_args = QlibResearchCommand.build_parser().parse_args(["backtest", "--instrument", XAUUSD_PRODUCT])
    assert cli_args.execution_profile is None

    captured_profiles: list[str] = []

    class _FakeRuntime:
        def __init__(self, _settings: Settings) -> None:
            self.qlib_backtest = MagicMock()
            self.qlib_backtest.run_backtest.side_effect = self._capture

        def _capture(self, request: QlibBacktestRequest) -> MagicMock:
            profile = QlibBacktestEngine._resolve_execution_profile(request)
            captured_profiles.append(profile)
            result = MagicMock()
            result.model_dump.return_value = {"execution_profile": profile}
            return result

        async def close(self) -> None:
            return None

    monkeypatch.setattr("src.runtime.dependencies.RuntimeDependencies", _FakeRuntime)
    settings = Settings(data_dir=str(tmp_path), timesfm_enabled=False, news_enabled=False, live_quotes_enabled=False)

    exit_ok = QlibResearchCommand.run(["backtest", "--instrument", XAUUSD_PRODUCT], settings=settings)
    assert exit_ok == 0
    assert captured_profiles == ["reference_spot"]

    exit_conflict = QlibResearchCommand.run(
        ["backtest", "--instrument", XAUUSD_PRODUCT, "--execution-profile", "gold_accumulation"],
        settings=settings,
    )
    assert exit_conflict == 2
    assert captured_profiles == ["reference_spot"]
