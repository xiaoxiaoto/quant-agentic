"""国际黄金盘段窗口、夏令时、跨午夜、休市维护、上金所与银行时段对齐单元测试。"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from src.contracts.domains.product import SessionConfig
from src.contracts.domains.session import SessionWindowSpec
from src.contracts.enums.trading import SessionMode, TradingSession
from src.services.market.session_windows import MarketSessionEngine


def test_frozen_specs_and_winter_dst_windows() -> None:
    """冬令时下亚盘、欧盘、美盘与欧美重叠窗口应严格按冻结本地时间换算为 UTC。"""
    engine = MarketSessionEngine()
    assert engine.spec_version() == "v1_20261206"
    specs = engine.frozen_specs()
    assert set(specs.keys()) == {TradingSession.ASIA, TradingSession.EUROPE, TradingSession.US}

    # 2025-01-06（周一，冬令时）：
    # 亚盘 08:00-16:00 CST -> 00:00-08:00 UTC
    # 欧盘 08:00-16:30 GMT -> 08:00-16:30 UTC
    # 美盘 08:00-17:00 EST -> 13:00-22:00 UTC
    # 欧美重叠：13:00-16:30 UTC
    asia_info = engine.classify(datetime(2025, 1, 6, 3, 0, tzinfo=UTC))
    assert asia_info.is_asia is True
    assert asia_info.is_europe is False
    assert asia_info.is_us is False
    assert asia_info.is_eu_us_overlap is False

    eu_only = engine.classify(datetime(2025, 1, 6, 10, 0, tzinfo=UTC))
    assert eu_only.is_asia is False
    assert eu_only.is_europe is True
    assert eu_only.is_us is False
    assert eu_only.is_eu_us_overlap is False

    overlap = engine.classify(datetime(2025, 1, 6, 14, 0, tzinfo=UTC))
    assert overlap.is_europe is True
    assert overlap.is_us is True
    assert overlap.is_eu_us_overlap is True
    assert overlap.active_sessions == (TradingSession.EUROPE, TradingSession.US)

    us_only = engine.classify(datetime(2025, 1, 6, 18, 0, tzinfo=UTC))
    assert us_only.is_europe is False
    assert us_only.is_us is True
    assert us_only.is_eu_us_overlap is False


def test_summer_dst_and_transatlantic_dst_mismatch_windows() -> None:
    """夏令时以及欧美夏令时切换错位周内，UTC 对齐与重叠时段应自动准确平移。"""
    engine = MarketSessionEngine()

    # 2025-07-07（周一，英美均为夏令时）：
    # 欧盘 08:00-16:30 BST -> 07:00-15:30 UTC（与亚盘 00:00-08:00 UTC 在 07:00-08:00 有衔接）
    # 美盘 08:00-17:00 EDT -> 12:00-21:00 UTC
    # 欧美重叠：12:00-15:30 UTC
    summer_eu_start = engine.classify(datetime(2025, 7, 7, 7, 15, tzinfo=UTC))
    assert summer_eu_start.is_asia is True
    assert summer_eu_start.is_europe is True
    assert summer_eu_start.is_eu_us_overlap is False

    summer_overlap = engine.classify(datetime(2025, 7, 7, 12, 30, tzinfo=UTC))
    assert summer_overlap.is_europe is True
    assert summer_overlap.is_us is True
    assert summer_overlap.is_eu_us_overlap is True

    summer_post_eu = engine.classify(datetime(2025, 7, 7, 15, 45, tzinfo=UTC))
    assert summer_post_eu.is_europe is False
    assert summer_post_eu.is_us is True
    assert summer_post_eu.is_eu_us_overlap is False

    # 2025-03-17（周一，美国已进入 EDT UTC-4，英国仍为 GMT UTC+0）：
    # 欧盘 08:00-16:30 UTC，美盘 12:00-21:00 UTC -> 欧美重叠扩大至 12:00-16:30 UTC
    spring_mismatch = engine.classify(datetime(2025, 3, 17, 16, 0, tzinfo=UTC))
    assert spring_mismatch.is_europe is True
    assert spring_mismatch.is_us is True
    assert spring_mismatch.is_eu_us_overlap is True

    # 2025-10-27（周一，英国已回退 GMT UTC+0，美国仍为 EDT UTC-4）：
    # 欧盘 08:00-16:30 UTC，美盘 12:00-21:00 UTC -> 12:15 UTC 与 16:15 UTC 均属重叠
    fall_mismatch = engine.classify(datetime(2025, 10, 27, 16, 15, tzinfo=UTC))
    assert fall_mismatch.is_europe is True
    assert fall_mismatch.is_us is True
    assert fall_mismatch.is_eu_us_overlap is True


def test_midnight_crossing_session_window_resolution() -> None:
    """跨本地午夜的盘段窗口应正确归属起始本地交易日并在跨日后按 UTC 半开区间闭合。"""
    custom_specs = {
        TradingSession.ASIA: SessionWindowSpec(
            session=TradingSession.ASIA,
            timezone="Asia/Shanghai",
            start_hour=21,
            start_minute=0,
            end_hour=3,
            end_minute=0,
        ),
        TradingSession.EUROPE: SessionWindowSpec(
            session=TradingSession.EUROPE,
            timezone="Europe/London",
            start_hour=8,
            start_minute=0,
            end_hour=16,
            end_minute=30,
        ),
        TradingSession.US: SessionWindowSpec(
            session=TradingSession.US,
            timezone="America/New_York",
            start_hour=8,
            start_minute=0,
            end_hour=17,
            end_minute=0,
        ),
    }
    engine = MarketSessionEngine(specs=custom_specs)

    # 上海 2025-01-07 01:30 CST = 2025-01-06 17:30 UTC -> 应命中 2025-01-06 21:00 至 2025-01-07 03:00 CST 窗口
    win = engine.current_session_window(TradingSession.ASIA, datetime(2025, 1, 6, 17, 30, tzinfo=UTC))
    assert win is not None
    assert win.session_date == date(2025, 1, 6)
    assert win.start_utc == datetime(2025, 1, 6, 13, 0, tzinfo=UTC)
    assert win.end_utc == datetime(2025, 1, 6, 19, 0, tzinfo=UTC)

    # 窗口在 19:00 UTC 闭合，19:00 UTC 时刻应可立即查询为最近已完结窗口
    done = engine.latest_completed_session_window(TradingSession.ASIA, datetime(2025, 1, 6, 19, 0, tzinfo=UTC))
    assert done == win


def test_market_maintenance_weekend_and_holiday_closures() -> None:
    """国际盘每日维护切日（纽约 17:00-18:00）、周末闭市与节假日应禁止全部四种盘型入场。"""
    holiday = date(2025, 1, 1)
    engine = MarketSessionEngine(market_holidays=[holiday])

    # 冬令时纽约 17:30 EST = 22:30 UTC（周一维护切日）
    maint_ts = datetime(2025, 1, 6, 22, 30, tzinfo=UTC)
    assert engine.is_maintenance_or_closed(maint_ts) is True
    for mode in SessionMode:
        assert engine.is_entry_allowed(maint_ts, mode) is False

    # 夏令时纽约 17:30 EDT = 21:30 UTC（周一维护切日）
    summer_maint = datetime(2025, 7, 7, 21, 30, tzinfo=UTC)
    assert engine.is_maintenance_or_closed(summer_maint) is True

    # 周五纽约 17:00 EST（22:00 UTC）起进入周末休市，周六全天休市，周日纽约 18:00 EST（23:00 UTC）开市
    assert engine.is_maintenance_or_closed(datetime(2025, 1, 10, 22, 0, tzinfo=UTC)) is True
    assert engine.is_maintenance_or_closed(datetime(2025, 1, 11, 12, 0, tzinfo=UTC)) is True
    assert engine.is_maintenance_or_closed(datetime(2025, 1, 12, 22, 59, tzinfo=UTC)) is True
    assert engine.is_maintenance_or_closed(datetime(2025, 1, 12, 23, 0, tzinfo=UTC)) is False

    # 国际盘节假日全天休市
    assert engine.is_maintenance_or_closed(datetime(2025, 1, 1, 14, 0, tzinfo=UTC)) is True
    assert engine.is_entry_allowed(datetime(2025, 1, 1, 14, 0, tzinfo=UTC), SessionMode.FUSED) is False


def test_sge_au9999_day_night_and_holiday_eve_alignment() -> None:
    """上金所 Au99.99 应准确划分日盘早午盘、午间休市、跨午夜夜盘及节假日前夜停开规则。"""
    # 假设 2025-05-01（周四）为上金所法定节假日，则 2025-04-30（周三）晚间不开夜盘
    engine = MarketSessionEngine(sge_holidays=[date(2025, 5, 1)])

    # 周一早盘 09:30 CST = 01:30 UTC
    morning = engine.classify_sge_session(datetime(2025, 1, 6, 1, 30, tzinfo=UTC))
    assert morning.session_type == "day_morning"
    assert morning.is_tradable is True
    assert morning.trade_date == date(2025, 1, 6)

    # 周一午休 12:00 CST = 04:00 UTC
    lunch = engine.classify_sge_session(datetime(2025, 1, 6, 4, 0, tzinfo=UTC))
    assert lunch.session_type == "closed"
    assert lunch.is_tradable is False
    assert lunch.trade_date == date(2025, 1, 6)

    # 周一午盘 14:00 CST = 06:00 UTC
    afternoon = engine.classify_sge_session(datetime(2025, 1, 6, 6, 0, tzinfo=UTC))
    assert afternoon.session_type == "day_afternoon"
    assert afternoon.is_tradable is True
    assert afternoon.trade_date == date(2025, 1, 6)

    # 周一夜盘前半段 21:00 CST = 13:00 UTC -> 归属周二交易日
    night_pre = engine.classify_sge_session(datetime(2025, 1, 6, 13, 0, tzinfo=UTC))
    assert night_pre.session_type == "night"
    assert night_pre.is_tradable is True
    assert night_pre.trade_date == date(2025, 1, 7)

    # 周六凌晨 01:00 CST（周五夜盘后半段）= 周五 17:00 UTC -> 归属下周一 2025-01-13 交易日
    fri_night_post = engine.classify_sge_session(datetime(2025, 1, 10, 17, 0, tzinfo=UTC))
    assert fri_night_post.session_type == "night"
    assert fri_night_post.is_tradable is True
    assert fri_night_post.trade_date == date(2025, 1, 13)

    # 节假日前夜 2025-04-30 21:00 CST = 13:00 UTC -> 次日为节假日，不开夜盘
    eve_night = engine.classify_sge_session(datetime(2025, 4, 30, 13, 0, tzinfo=UTC))
    assert eve_night.session_type == "closed"
    assert eve_night.is_tradable is False


def test_bank_tradable_window_and_overlap_timestamp_deduplication() -> None:
    """银行积存金可交易时段门禁与欧盘/美盘重叠决策时点 UTC 去重应严格生效。"""
    bank_holiday = date(2025, 1, 7)
    engine = MarketSessionEngine(
        bank_session_config=SessionConfig(),
        bank_holidays=[bank_holiday],
    )

    # 2025-01-06 10:00 CST = 02:00 UTC（周一亚盘且银行可交易）
    mon_open = datetime(2025, 1, 6, 2, 0, tzinfo=UTC)
    assert engine.is_bank_tradable(mon_open) is True
    assert engine.is_entry_allowed(mon_open, SessionMode.ASIA, require_bank_tradable=True) is True
    assert engine.is_entry_allowed(mon_open, SessionMode.EUROPE, require_bank_tradable=True) is False
    assert engine.is_entry_allowed(mon_open, SessionMode.FUSED, require_bank_tradable=True) is True

    # 银行节假日 2025-01-07 10:00 CST = 02:00 UTC -> 国际亚盘开市，但要求银行可交易时必须拦截
    tue_bank_hol = datetime(2025, 1, 7, 2, 0, tzinfo=UTC)
    assert engine.is_entry_allowed(tue_bank_hol, SessionMode.ASIA, require_bank_tradable=False) is True
    assert engine.is_entry_allowed(tue_bank_hol, SessionMode.ASIA, require_bank_tradable=True) is False

    # 欧盘/美盘重叠时点（同一 UTC 时刻以不同时区偏移表示）应精确去重并保持首次出现顺序
    t_asia = datetime(2025, 1, 6, 3, 0, tzinfo=UTC)
    t_overlap_utc = datetime(2025, 1, 6, 14, 0, tzinfo=UTC)
    t_overlap_est = datetime(2025, 1, 6, 9, 0, tzinfo=timezone(timedelta(hours=-5)))
    t_overlap_cst = datetime(2025, 1, 6, 22, 0, tzinfo=timezone(timedelta(hours=8)))
    t_us = datetime(2025, 1, 6, 19, 0, tzinfo=UTC)

    deduped = engine.deduplicate_decision_timestamps([t_asia, t_overlap_utc, t_overlap_est, t_overlap_cst, t_us])
    assert deduped == [t_asia, t_overlap_utc, t_us]


@pytest.mark.parametrize(
    ("mode", "ts", "expected"),
    [
        (SessionMode.ASIA, datetime(2025, 1, 6, 2, 0, tzinfo=UTC), True),
        (SessionMode.ASIA, datetime(2025, 1, 6, 14, 0, tzinfo=UTC), False),
        (SessionMode.EUROPE, datetime(2025, 1, 6, 14, 0, tzinfo=UTC), True),
        (SessionMode.US, datetime(2025, 1, 6, 14, 0, tzinfo=UTC), True),
        (SessionMode.US, datetime(2025, 1, 6, 10, 0, tzinfo=UTC), False),
        (SessionMode.FUSED, datetime(2025, 1, 6, 2, 0, tzinfo=UTC), True),
        (SessionMode.FUSED, datetime(2025, 1, 6, 14, 0, tzinfo=UTC), True),
        (SessionMode.FUSED, datetime(2025, 1, 6, 19, 0, tzinfo=UTC), True),
    ],
)
def test_is_entry_allowed_matrix_across_four_modes(mode: SessionMode, ts: datetime, expected: bool) -> None:
    """四种盘型模式在亚盘、纯欧盘、欧美重叠与纯美盘时点的入场权限矩阵应严格符合定义。"""
    engine = MarketSessionEngine()
    assert engine.is_entry_allowed(ts, mode) is expected
