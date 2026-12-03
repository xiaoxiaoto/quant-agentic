"""阶段 1（P0）实盘提醒安全边界隔离单元测试。"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.configs.settings import Settings
from src.contracts.domains.account import AccountSnapshot
from src.contracts.domains.alert import AlertPayload
from src.contracts.domains.decision import Decision
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.reference_quote import ReferenceQuote
from src.contracts.enums.trading import (
    AlertCategory,
    AlertState,
    DataQualityState,
    DecisionAction,
    HoldingPeriod,
)
from src.repositories.reference_quote import ReferenceQuoteRepository
from src.runtime.dependencies import RuntimeDependencies
from src.services.risk.alert_service import AlertService


def _make_runtime(
    tmp_path: Path,
    *,
    live_reference_assist_enabled: bool = False,
) -> RuntimeDependencies:
    settings = Settings(
        data_dir=str(tmp_path),
        predictor_backend="heuristic",
        timesfm_enabled=False,
        news_enabled=False,
        live_reference_assist_enabled=live_reference_assist_enabled,
        live_reference_spread_pct=0.002,
    )
    return RuntimeDependencies(settings)


def _sample_decision(now: datetime) -> Decision:
    return Decision(
        decision_id=f"dec_{int(now.timestamp())}",
        decision_at=now,
        action=DecisionAction.BUY,
        delta_g=2.0,
        target_inventory_g=2.0,
        horizon_primary=HoldingPeriod.W1,
        expected_net_return=0.015,
        net_return_lcb=0.008,
        win_probability=0.65,
        expected_cost=0.002,
        uncertainty=0.004,
        expires_at=now + timedelta(minutes=30),
    )


def test_alert_service_rejects_live_executable_for_non_tradable_or_synthetic_quote() -> None:
    """非真实可成交正常双边报价请求生成实盘可执行提醒时必须被拒绝，默认降级为仅研究参考。"""
    now = datetime.now(UTC)
    service = AlertService()
    dec = _sample_decision(now)
    snap = AccountSnapshot(cash_available=50000.0, as_of=now)

    synthetic_quote = QuoteRaw(
        quote_id="syn_1",
        source_id="SYN",
        bid_price=799.0,
        ask_price=801.0,
        quote_at=now,
        received_at=now,
        available_at=now,
        is_tradable=True,
        is_synthetic=True,
        quality_state=DataQualityState.NORMAL,
    )
    with pytest.raises(ValueError, match="禁止生成实盘可执行提醒"):
        service.create_alert(dec, synthetic_quote, snap, category=AlertCategory.LIVE_EXECUTABLE)

    research_alert = service.create_alert(dec, synthetic_quote, snap)
    assert research_alert is not None
    assert research_alert.category == AlertCategory.RESEARCH_ONLY
    assert research_alert.is_reference_estimated is True
    assert "RESEARCH_ONLY_SIGNAL" in research_alert.risk_flags

    with pytest.raises(ValueError, match="禁止进入实盘确认"):
        service.confirm_alert(research_alert.alert_id)
    with pytest.raises(ValueError, match="禁止进入实盘成交登记"):
        service.mark_executed(research_alert.alert_id)

    # 研究提醒允许被忽略/拒绝关闭
    declined = service.decline_alert(research_alert.alert_id)
    assert declined.state == AlertState.USER_DECLINED


def test_legacy_reference_estimated_alert_auto_downgrades_to_research_only() -> None:
    """历史反序列化的参考估算提醒即使未携带 category 字段也必须自动降级为仅研究参考。"""
    now = datetime.now(UTC)
    payload = AlertPayload(
        alert_id="alt_legacy",
        decision_id="dec_legacy",
        created_at=now,
        expires_at=now + timedelta(minutes=15),
        action=DecisionAction.BUY,
        suggested_grams=1.0,
        current_bid_price=799.0,
        current_ask_price=801.0,
        spread=2.0,
        break_even_price=803.0,
        net_exit_loss_cny=4.0,
        horizon_primary=HoldingPeriod.W1,
        is_reference_estimated=True,
    )
    assert payload.category == AlertCategory.RESEARCH_ONLY


def test_live_reference_assist_blocks_gap_quote_and_isolates_normal_assist_alert(tmp_path: Path) -> None:
    """开启辅助估算时，GAP 参考价不得触发评估，NORMAL 参考价生成的提醒不得进入确认或账本登记。"""
    now = datetime.now(UTC)
    runtime = _make_runtime(tmp_path, live_reference_assist_enabled=True)
    ref_repo = ReferenceQuoteRepository(tmp_path / "references", database_path=runtime.settings.database_path)

    # 1. GAP 参考价（缺失源时间）不得进入辅助评估
    ref_repo.save(
        ReferenceQuote(
            quote_id="cmbc_gap",
            product_code="CMBC-JCJ",
            price=810.0,
            quote_at=None,
            received_at=now,
            available_at=None,
            quality_state=DataQualityState.GAP,
            payload_hash="1" * 64,
        )
    )
    gap_res = runtime.live.evaluate_once(
        product_code="GOLD_ACCUMULATION",
        reference_product_code="CMBC-JCJ",
        as_of=now + timedelta(seconds=1),
    )
    assert gap_res.alert is None
    assert gap_res.is_reference_estimated is False

    # 2. 写入 NORMAL 上涨历史与最新参考价
    for idx, hours_ago in enumerate((200, 96, 30, 6)):
        ts = now - timedelta(hours=hours_ago)
        ref_repo.save(
            ReferenceQuote(
                quote_id=f"cmbc_hist_{idx}",
                product_code="CMBC-JCJ",
                price=720.0 + idx * 20.0,
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                quality_state=DataQualityState.NORMAL,
                payload_hash=f"{idx + 2:064x}",
            )
        )
    ref_repo.save(
        ReferenceQuote(
            quote_id="cmbc_norm_now",
            product_code="CMBC-JCJ",
            price=820.0,
            quote_at=now,
            received_at=now,
            available_at=now,
            quality_state=DataQualityState.NORMAL,
            payload_hash="9" * 64,
        )
    )
    res = runtime.live.evaluate_once(
        product_code="GOLD_ACCUMULATION",
        reference_product_code="CMBC-JCJ",
        as_of=now + timedelta(seconds=1),
    )
    assert res.is_reference_estimated is True
    if res.alert is not None:
        assert res.alert.category == AlertCategory.RESEARCH_ONLY
        with pytest.raises(ValueError, match="禁止"):
            runtime.live.confirm_alert(res.alert.alert_id)
        with pytest.raises(ValueError, match="禁止"):
            runtime.live.mark_executed(
                res.alert.alert_id,
                filled_grams=1.0,
                filled_price=820.0,
            )
        # 确认影子账本未被写入任何持仓
        snap = runtime.ledger.take_snapshot(now + timedelta(seconds=2))
        assert snap.gold_total_g == 0.0


def test_real_bilateral_normal_quote_can_confirm_and_book_shadow_ledger(tmp_path: Path) -> None:
    """真实可成交正常双边报价生成的实盘提醒可正常确认并登记影子账本。"""
    now = datetime.now(UTC)
    runtime = _make_runtime(tmp_path, live_reference_assist_enabled=False)
    real_quote = QuoteRaw(
        quote_id="real_1",
        source_id="CMBC_BILATERAL",
        bid_price=799.0,
        ask_price=801.0,
        quote_at=now,
        received_at=now,
        available_at=now,
        is_tradable=True,
        is_synthetic=False,
        quality_state=DataQualityState.NORMAL,
    )
    alert = runtime.alerts.create_alert(
        _sample_decision(now),
        real_quote,
        runtime.ledger.take_snapshot(now),
        category=AlertCategory.LIVE_EXECUTABLE,
    )
    assert alert is not None
    assert alert.category == AlertCategory.LIVE_EXECUTABLE

    confirmed = runtime.live.confirm_alert(alert.alert_id)
    assert confirmed.state == AlertState.USER_CONFIRMED

    executed = runtime.live.mark_executed(
        alert.alert_id,
        filled_grams=2.0,
        filled_price=801.0,
    )
    assert executed.state == AlertState.USER_EXECUTED
    snap = runtime.ledger.take_snapshot(now + timedelta(seconds=1))
    assert snap.gold_total_g == pytest.approx(2.0)
