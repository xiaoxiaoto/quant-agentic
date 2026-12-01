from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from src.configs.settings import Settings
from src.contracts.domains.account import BankStatementItem
from src.contracts.domains.decision import Decision
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import AlertState, DecisionAction, HoldingPeriod, TradeDirection
from src.contracts.schemas.kronos import (
    KronosBacktestRequest,
    KronosExportRequest,
    KronosLiveFillRequest,
    KronosLiveReconcileRequest,
    KronosPrepareRequest,
    KronosTrainRequest,
)
from src.repositories.market_bar import MarketBarRepository
from src.runtime.dependencies import RuntimeDependencies
from src.runtime.kronos_pipeline import KronosPipelineCommand
from src.services.kronos.market import KronosMarket


class FixtureAgent:
    def forecast(self, values, history, future, seed):
        return [values[-1][3] + 0.8, values[-1][3] + 1.6]

    def finetune(self, train, validation, *, output, epochs, seed):
        assert max(stamps[-1] for _, stamps in train) < max(stamps[-1] for _, stamps in validation)
        output.mkdir()
        (output / "weights").write_text("fixture", encoding="utf-8")


def make_runtime(tmp_path: Path) -> RuntimeDependencies:
    return RuntimeDependencies(
        Settings(
            data_dir=str(tmp_path),
            news_enabled=False,
            timesfm_enabled=False,
            live_quotes_enabled=False,
            market_bars_enabled=False,
        )
    )


def test_kronos_four_nodes_and_version_checks(tmp_path, monkeypatch):
    pytest.importorskip("exchange_calendars")
    runtime = make_runtime(tmp_path)
    pipeline = runtime.kronos_pipeline
    market = pipeline.market
    days = market.sessions(date(2024, 1, 1), date(2024, 12, 31))
    prices = [600 + index * 0.75 for index in range(len(days))]
    MarketBarRepository(runtime.settings.database_path).save_klines(
        [
            KLineBar(
                product_code=market.INPUT,
                source="sge_daily",
                interval="day",
                trade_date=day.isoformat(),
                bar_time=market.at(day).replace(hour=0, minute=0),
                open_price=price,
                high_price=price + 1,
                low_price=price - 1,
                close_price=price + 0.5,
                collected_at=market.at(day) if index else market.at(day) + timedelta(days=2),
            )
            for index, (day, price) in enumerate(zip(days, prices, strict=True))
        ]
    )
    pretrained = tmp_path / "base"
    pretrained.mkdir()
    (pretrained / "weight").write_text("fixture", encoding="utf-8")
    pipeline.state.put(
        "assets",
        "active",
        {
            "model": str(pretrained),
            "tokenizer": str(pretrained),
            "model_revision": "fixture",
            "tokenizer_revision": "fixture",
        },
    )
    monkeypatch.setattr(pipeline, "_agent", lambda *_args, **_kwargs: FixtureAgent())
    prepared = pipeline.prepare_dataset(KronosPrepareRequest()).manifest
    assert prepared.coverage == {"proxy": 1, "observed": len(days) - 1}
    dataset = prepared.dataset_dir
    trained = pipeline.train_and_record(
        KronosTrainRequest(
            dataset_dir=dataset,
            lookback=16,
            holdout_days=21,
            train_mode="backbone_finetune",
        )
    )
    run_id = trained.experiment.run_id
    assert len(trained.walk_forward_folds) == 3
    assert not trained.experiment.eligible_candidate
    assert all(fold.calibration_until < fold.eval_start for fold in trained.walk_forward_folds)
    request = KronosBacktestRequest(run_id=run_id, dataset_dir=dataset)
    replay = pipeline.run_backtest(request)
    assert replay.validation_level == "V0"
    assert replay.prediction.samples > 10
    assert replay.trading.coverage == 1
    assert replay == pipeline.run_backtest(request)
    with pytest.raises(ValueError, match="校准结束"):
        pipeline.run_backtest(request.model_copy(update={"start_date": days[30]}))
    exported = pipeline.export_model(KronosExportRequest(run_id=run_id))
    model_dir = Path(exported.output_model_dir)
    after_export = pipeline.run_backtest(request.model_copy(update={"model_dir": str(model_dir)}))
    assert replay.prediction == after_export.prediction
    (model_dir / "checkpoint" / "weights").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="校验失败"):
        pipeline.load_manifest(model_dir, exported=True)


def test_missing_future_labels_do_not_remove_a_replay_signal(tmp_path):
    pytest.importorskip("exchange_calendars")
    market = make_runtime(tmp_path).kronos_pipeline.market
    pipeline = make_runtime(tmp_path).kronos_pipeline
    days = market.sessions(date(2024, 1, 2), date(2024, 1, 10))
    keys = [day.isoformat() for day in days]
    versions = {
        key: [{"day": key, "observed_at": market.at(day).isoformat(), "values": [600] * 6}]
        for day, key in zip(days[:-2], keys[:-2], strict=True)
    }
    data = {"manifest": {"days": keys}, "versions": versions}
    assert pipeline.builder.build_samples(data, 3, proxy=False)[-1]["day"] < keys[-3]
    samples = pipeline.builder.build_samples(data, 3, proxy=False, require_labels=False)
    assert samples[-1]["day"] == keys[-3]
    assert samples[-1]["labels"] == []


def test_kronos_cli_parser_and_status(tmp_path, capsys):
    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        timesfm_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
    )
    assert KronosPipelineCommand.run(["status"], settings=settings) == 0
    output = capsys.readouterr().out
    assert '"model_product": "SGE-Au99.99"' in output
    parsed = KronosPipelineCommand.build_parser().parse_args(
        ["train", "--train-mode", "backbone_finetune", "--lookback", "32", "--holdout-days", "30"]
    )
    assert parsed.train_mode == "backbone_finetune"
    assert parsed.lookback == 32
    assert parsed.holdout_days == 30


def test_quote_window_uses_visible_time_and_live_freshness(tmp_path):
    runtime = make_runtime(tmp_path)
    market = runtime.kronos_pipeline.market
    day = date(2024, 6, 3)
    start = market.at(day, "execution_start")
    for index, seconds in enumerate((1, 60)):
        source = start + timedelta(seconds=seconds)
        runtime.quotes.save_quote(
            QuoteRaw(
                quote_id=f"quote-{index}",
                source_id=KronosMarket.BANK,
                product_code=KronosMarket.BANK,
                quote_at=source,
                received_at=source,
                available_at=source,
                is_tradable=True,
                bid_price=600,
                ask_price=601,
            )
        )
    assert market.quote(day, as_of=start, synthetic=False) is None
    now = start + timedelta(seconds=65)
    first = market.quote(day, as_of=now, synthetic=False)
    latest = market.quote(day, as_of=now, synthetic=False, fresh_at=now)
    assert first
    assert first.quote_id == "quote-0"
    assert latest
    assert latest.quote_id == "quote-1"


def test_shadow_recovers_fill_and_reconciles_after_restart(tmp_path):
    runtime = make_runtime(tmp_path)
    trading = runtime.kronos_trading
    pipeline = runtime.kronos_pipeline
    market = pipeline.market
    day = date(2024, 6, 3)
    key = f"kronos-shadow-{day}-BUY"
    fill = {
        "order_id": key,
        "day": day.isoformat(),
        "direction": TradeDirection.BUY.value,
        "grams": 2,
        "price": 600.25,
        "fee": 0,
        "quote_id": "fixture",
        "executed_at": market.at(day, "execution_start").astimezone(UTC).isoformat(),
    }
    pipeline.state.put("shadow_fill", key, fill)
    ledger = trading._ledger("shadow")
    assert ledger.get_order_count() == 0
    trading._recover(ledger)
    restarted = make_runtime(tmp_path).kronos_trading
    restored = restarted._ledger("shadow")
    restarted._recover(restored)
    assert restored.get_order_count() == 1
    assert restarted._reconcile_shadow(restored, day, "run")["matched"]
    assert restarted._reconcile_shadow(restored, day, "run")["cash"] == 98_799.5
    restored.record_buy("unreported", 2, 600, timestamp=datetime(2024, 6, 4, 2, 0, tzinfo=UTC))
    assert not restarted._reconcile_shadow(restored, date(2024, 6, 4), "run")["matched"]
    assert restarted.reports(5)["shadow_risk_state"] == "HALT_RECONCILE"


def test_shadow_step_executes_buy_exit_and_daily_reconciliation(tmp_path, monkeypatch):
    pytest.importorskip("exchange_calendars")
    runtime = RuntimeDependencies(
        Settings(
            data_dir=str(tmp_path),
            news_enabled=False,
            timesfm_enabled=False,
            kronos_shadow_enabled=True,
        )
    )
    market = runtime.kronos_pipeline.market
    repo = market.state
    trading = runtime.kronos_trading
    model = {"run_id": "verified-fixture"}
    monkeypatch.setattr(trading, "_model", lambda: model)
    monkeypatch.setattr(trading, "_signal", lambda *_args: {})
    entry = date(2024, 6, 3)
    exit_day = date(2024, 6, 4)
    repo.put(
        "signal",
        "shadow:2024-05-31",
        {
            "scope": "shadow",
            "run_id": model["run_id"],
            "targets": [entry.isoformat(), exit_day.isoformat()],
            "forecast": {"net_return_lcb": 0.02},
        },
    )
    for day, price in ((entry, 600), (exit_day, 610)):
        stamp = market.at(day, "execution_start") + timedelta(seconds=1)
        runtime.quotes.save_quote(
            QuoteRaw(
                quote_id=day.isoformat(),
                source_id=market.BANK,
                product_code=market.BANK,
                quote_at=stamp,
                received_at=stamp,
                available_at=stamp,
                is_tradable=True,
                bid_price=price,
                ask_price=price + 0.5,
            )
        )
        first = trading.step(stamp)
        assert first["shadow"]["status"] == "FILLED"
        assert trading.step(stamp)["shadow"] == first["shadow"]
        daily = trading.step(market.at(day))["reconciliation"]
        assert daily["matched"]
    assert trading._ledger("shadow").get_order_count() == 2
    assert daily["gold_g"] == 0
    assert daily["cash"] > 100_000


def test_manual_fill_reconciles_only_with_complete_official_fields(tmp_path, monkeypatch):
    runtime = RuntimeDependencies(
        Settings(
            data_dir=str(tmp_path),
            news_enabled=False,
            timesfm_enabled=False,
            kronos_live_enabled=True,
            kronos_live_account="verified-account",
        )
    )
    trading = runtime.kronos_trading
    now = datetime(2024, 6, 3, 2, tzinfo=UTC)
    monkeypatch.setattr(runtime.alerts, "_now", lambda: now)
    quote = QuoteRaw(
        quote_id="bank",
        source_id="CMBC-JCJ",
        bid_price=600,
        ask_price=601,
        quote_at=now,
        received_at=now,
        available_at=now,
        is_tradable=True,
    )
    decision = Decision(
        decision_id="kronos-live-2024-06-03-BUY",
        action=DecisionAction.BUY,
        decision_at=now,
        delta_g=1,
        target_inventory_g=1,
        horizon_primary=HoldingPeriod.D1,
    )
    alert = runtime.alerts.create_alert(decision, quote, trading._ledger("live").take_snapshot(now))
    assert alert is not None
    runtime.alerts.check_and_expire_alerts(current_time=now + timedelta(hours=1))
    filled_at = now + timedelta(seconds=2)
    request = KronosLiveFillRequest(
        alert_id=alert.alert_id,
        bank_order_id="official-01",
        grams=1,
        price=601,
        fee=0,
        executed_at=filled_at,
    )
    assert trading.record_live_fill(request)["status"] == "PENDING_RECONCILIATION"
    assert trading.record_live_fill(request)["status"] == "PENDING_RECONCILIATION"
    stored = runtime.alerts.get_alert(alert.alert_id)
    assert stored is not None
    assert stored.state == AlertState.USER_EXECUTED
    assert trading._ledger("live").get_order_count() == 1
    statement = BankStatementItem(
        bank_order_id="official-01",
        direction=TradeDirection.BUY,
        grams=1,
        price=601,
        executed_at=filled_at,
    )
    official = KronosLiveReconcileRequest(
        account_id="verified-account",
        as_of=now + timedelta(hours=6),
        statements=[statement],
        cash=99_399,
        gold_g=1,
    )
    assert trading.reconcile_live(official)["status"] == "PENDING"
    assert trading.reconcile_live(official.model_copy(update={"cost_basis": 601}))["status"] == "V3"
    wrong = statement.model_copy(update={"executed_at": filled_at + timedelta(seconds=1)})
    report = trading.reconcile_live(official.model_copy(update={"cost_basis": 601, "statements": [wrong]}))
    assert report["status"] == "DISCREPANCY"
    assert trading.reports(1)["live_risk_state"] == "HALT_RECONCILE"
