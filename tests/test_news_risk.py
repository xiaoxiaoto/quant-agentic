"""事件日历与新闻风控单元测试。"""

from datetime import UTC, datetime, timedelta

from src.contracts.domains.event import MacroCalendarEvent, NewsEvent
from src.services.risk.news_risk import NewsRiskEngine


def test_macro_calendar_lock() -> None:
    engine = NewsRiskEngine()
    scheduled_t = datetime(2026, 3, 10, 20, 30, tzinfo=UTC)

    event = MacroCalendarEvent(
        event_id="cpi_01",
        event_name="US_CPI",
        scheduled_at=scheduled_t,
        lock_window_hours_before=2.0,
        lock_window_hours_after=1.0,
    )
    engine.register_macro_event(event)

    # 1. 公布前 3 小时：未进入锁定
    t_safe = scheduled_t - timedelta(hours=3)
    locked, _ = engine.is_event_locked(t_safe)
    assert not locked

    # 2. 公布前 1 小时：进入锁定
    t_locked = scheduled_t - timedelta(hours=1)
    locked, reason = engine.is_event_locked(t_locked)
    assert locked
    assert reason is not None
    assert "US_CPI" in reason

    # 3. 公布后 30 分钟：仍处于冷却锁定
    t_after_locked = scheduled_t + timedelta(minutes=30)
    locked, _ = engine.is_event_locked(t_after_locked)
    assert locked

    # 4. 公布后 2 小时：锁定解除
    t_after_free = scheduled_t + timedelta(hours=2)
    locked, _ = engine.is_event_locked(t_after_free)
    assert not locked


def test_news_event_ingestion_and_flags() -> None:
    engine = NewsRiskEngine(severity_threshold=0.7, confidence_threshold=0.6)
    base_t = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)

    # 低危新闻：不触发高危标志
    news_low = NewsEvent(
        event_id="n_01",
        title="市场常规波动简讯",
        content="内容",
        source="FEED",
        published_at=base_t,
        severity=0.3,
        confidence=0.8,
    )
    flags_low = engine.ingest_news(news_low)
    assert len(flags_low) == 0

    # 高危高置信新闻：触发风险标志
    news_high = NewsEvent(
        event_id="n_02",
        title="突发重大宏观利率调整",
        content="内容",
        source="FEED",
        published_at=base_t,
        event_type="MONETARY",
        severity=0.85,
        confidence=0.9,
    )
    flags_high = engine.ingest_news(news_high)
    assert len(flags_high) == 1
    assert "NEWS_RISK_MONETARY_n_02" in flags_high

    active = engine.get_active_risk_flags(base_t + timedelta(hours=2))
    assert "NEWS_RISK_MONETARY_n_02" in active


def test_stored_overview_in_memory_filters_pit_before_limit() -> None:
    """无持久化仓储分支应先按 now 做 PIT 过滤再截断 limit，避免被未来新闻挤掉历史记录。"""
    engine = NewsRiskEngine()
    now = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)

    events = [
        NewsEvent(
            event_id="past_old",
            title="较早历史新闻",
            content="正文1",
            source="FEED",
            published_at=now - timedelta(hours=5),
            available_at=now - timedelta(hours=5),
        ),
        NewsEvent(
            event_id="past_mid",
            title="中间历史新闻",
            content="正文2",
            source="FEED",
            published_at=now - timedelta(hours=3),
            available_at=None,
        ),
        NewsEvent(
            event_id="past_latest",
            title="最新历史新闻",
            content="正文3",
            source="FEED",
            published_at=now - timedelta(hours=1),
            available_at=now - timedelta(minutes=30),
        ),
        NewsEvent(
            event_id="past_delayed",
            title="尚未可用的延迟新闻",
            content="正文4",
            source="FEED",
            published_at=now - timedelta(minutes=20),
            available_at=now + timedelta(minutes=10),
        ),
        NewsEvent(
            event_id="future_1",
            title="未来新闻1",
            content="正文5",
            source="FEED",
            published_at=now + timedelta(hours=1),
            available_at=now + timedelta(hours=1),
        ),
        NewsEvent(
            event_id="future_2",
            title="未来新闻2",
            content="正文6",
            source="FEED",
            published_at=now + timedelta(hours=2),
            available_at=now + timedelta(hours=2),
        ),
    ]
    for event in events:
        engine.ingest_news(event)

    _, _, _, visible_news, _ = engine.stored_overview(now, limit=2)
    assert [item.event_id for item in visible_news] == ["past_latest", "past_mid"]

    # 返回对象应为深拷贝，外部修改不影响引擎内部状态
    visible_news[0].title = "外部篡改"
    _, _, _, visible_again, _ = engine.stored_overview(now, limit=2)
    assert visible_again[0].title == "最新历史新闻"
