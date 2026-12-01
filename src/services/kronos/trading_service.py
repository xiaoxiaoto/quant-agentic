"""持久化日频影子成交、日终对账和人工实盘提醒。"""

from __future__ import annotations

import operator
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from src.contracts.domains.account import BankStatementItem
from src.contracts.domains.decision import Decision
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import AlertState, RiskState, TradeDirection
from src.contracts.schemas.kronos import KronosLiveFillRequest, KronosLiveReconcileRequest
from src.repositories.runtime_state import RuntimeStateRepository
from src.services.execution.reconciliation import ReconciliationService
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.kronos.pipeline_service import KronosPipelineService
from src.services.risk.alert_service import AlertService


class KronosTradingService:
    """通过独立日频账本和数据库幂等键运行日频策略。"""

    def __init__(
        self,
        pipeline: KronosPipelineService,
        ledger_store: RuntimeStateRepository,
        reconciliation: ReconciliationService,
        alerts: AlertService,
        *,
        model_dir: Path | None,
        shadow_enabled: bool,
        live_enabled: bool,
        synthetic: bool,
        live_account: str | None,
        live_grams: float,
        kill_switch: Any,
    ) -> None:
        self._pipeline = pipeline
        self._market = pipeline.market
        self._state = pipeline.state
        self._execution = pipeline.execution
        self._ledger_store = ledger_store
        self._recon = reconciliation
        self._alerts = alerts
        self._model_dir = model_dir
        self._shadow_enabled = shadow_enabled
        self._live_enabled = live_enabled
        self._synthetic = synthetic
        self._live_account = live_account
        self._live_grams = live_grams
        self._kill_switch = kill_switch
        self._agent_cache: tuple[str, Any] | None = None
        self._manifest_cache: dict[str, Any] | None = None

    def _ledger(self, scope: str) -> ShadowLedger:
        return ShadowLedger(
            self._execution.initial_cash,
            self._execution.fee,
            self._ledger_store,
            scope=f"kronos-{scope}",
        )

    def _risk(self, scope: str) -> RiskState:
        risk = self._state.get("risk", scope)
        return RiskState(risk["state"]) if risk else RiskState.NORMAL

    def _put_risk(self, scope: str, risk: RiskState) -> None:
        self._state.put("risk", scope, {"state": risk.value}, replace=True)

    def _signal(self, day: date, model: dict[str, Any], scope: str) -> dict[str, Any]:
        key = f"{scope}:{day}"
        existing = self._state.get("signal", key)
        if existing is not None:
            return existing
        config = model["config"]
        cutoff = self._market.at(day)
        history = self._market.sessions(day - timedelta(days=config["lookback"] * 3 + 30), day)[-config["lookback"] :]
        versions = self._market.versions()
        rows = [self._market.input_as_of(versions, value, cutoff, proxy=False) for value in history]
        targets = self._market.next_days(day)
        result: dict[str, Any] = {
            "day": day.isoformat(),
            "scope": scope,
            "run_id": model["run_id"],
            "cutoff": cutoff.isoformat(),
            "targets": [target.isoformat() for target in targets],
            "forecast": None,
        }
        if len(history) != config["lookback"] or len(targets) != 2 or any(row is None for row in rows):
            result["reason"] = "MISSING_OR_LATE_DAILY_BAR"
        else:
            valid = [row for row in rows if row is not None]
            if self._agent_cache is None or self._agent_cache[0] != model["run_id"]:
                if self._model_dir is None:
                    raise ValueError("未配置 Kronos 模型目录")
                self._agent_cache = (model["run_id"], self._pipeline.model_agent(self._model_dir, model))
            fit = model["bank_calibration"]
            if scope == "shadow" and not fit.get("eligible"):
                fit = model["proxy_calibration"]
            prices = self._agent_cache[1].forecast(
                [row["values"] for row in valid],
                [date_.isoformat() for date_ in history],
                result["targets"],
                config["seed"],
            )
            calibrated = self._pipeline.calibrated(prices, fit, model["run_id"])
            result.update(
                {
                    "input_hash": self._market.digest(valid),
                    "close_forecast": prices,
                    "forecast": calibrated.to_signal_payload() if calibrated is not None else None,
                }
            )
            if result["forecast"] is None:
                result["reason"] = "UNCALIBRATED"
        self._state.put("signal", key, result)
        return result

    def _reconcile_shadow(
        self,
        ledger: ShadowLedger,
        day: date,
        run_id: str,
        *,
        retry: bool = False,
    ) -> dict[str, Any]:
        existing = self._state.get("shadow_report", day.isoformat())
        if existing and not retry:
            return existing
        cut = self._market.at(day)
        reports = self._state.list("shadow_report")
        previous = next((row for row in reports if row["day"] < day.isoformat() and row["matched"]), None)
        prior_day = previous["day"] if previous else ""
        cash = Decimal(str(previous["cash"] if previous else self._execution.initial_cash))
        gold = Decimal(str(previous["gold_g"] if previous else 0))
        cost = Decimal(str(previous["cost"] if previous and previous["cost"] is not None else 0))
        fills = sorted(
            (row for row in self._state.list("shadow_fill") if prior_day < row["day"] <= day.isoformat()),
            key=operator.itemgetter("executed_at"),
        )
        statements = []
        for fill in fills:
            grams, price, fee = (Decimal(str(fill[item])) for item in ("grams", "price", "fee"))
            amount = (grams * price).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if fill["direction"] == TradeDirection.BUY:
                cost = (cost * gold + amount + fee) / (gold + grams)
                cash -= amount + fee
                gold += grams
            else:
                cash += amount - fee
                gold -= grams
                if not gold:
                    cost = Decimal(0)
            statements.append(
                BankStatementItem(
                    bank_order_id=fill["order_id"],
                    client_order_id=fill["order_id"],
                    direction=TradeDirection(fill["direction"]),
                    grams=float(grams),
                    price=float(price),
                    fee=float(fee),
                    executed_at=datetime.fromisoformat(fill["executed_at"]),
                )
            )
        orders = [
            order
            for order in ledger.get_order_history()
            if order.bank_event_at is not None
            and prior_day < order.bank_event_at.astimezone(self._market.TZ).date().isoformat() <= day.isoformat()
        ]
        order_report, _ = self._recon.reconcile_orders(orders, statements, as_of=cut)
        snapshot = ledger.take_snapshot(cut)
        snap_report, _ = self._recon.reconcile_snapshot(
            snapshot, float(cash), float(gold), float(cost) if gold else None, cut
        )
        matched = order_report.matched and snap_report.matched
        payload = {
            "day": day.isoformat(),
            "run_id": run_id,
            "matched": matched,
            "cash": float(cash),
            "gold_g": float(gold),
            "cost": float(cost) if gold else None,
            "orders": order_report.model_dump(mode="json"),
            "snapshot": snap_report.model_dump(mode="json"),
        }
        signal = self._state.get("signal", f"shadow:{day}")
        execution = self._state.get("execution", f"shadow:{day}")
        attempt = self._state.get("window", f"shadow:{day}")
        payload["signal"] = signal
        payload["execution"] = execution or attempt or {"status": "WINDOW_NOT_RUN"}
        if not matched:
            self._put_risk("shadow", RiskState.HALT_RECONCILE)
        if existing is not None:
            self._state.put("shadow_report_history", existing["orders"]["report_id"], existing)
        self._state.put("shadow_report", day.isoformat(), payload, replace=existing is not None)
        return payload

    def _execute(self, scope: str, now: datetime, model: dict[str, Any], ledger: ShadowLedger) -> dict[str, Any]:
        day = now.date()
        start, end = (self._market.at(day, name) for name in ("execution_start", "execution_end"))
        key = f"{scope}:{day}"
        if not start <= now <= end:
            return {"status": "OUTSIDE_EXECUTION_WINDOW"}
        if self._kill_switch() or self._risk(scope) == RiskState.HALT_RECONCILE:
            return {"status": "HALTED"}
        previous = self._state.get("execution", key)
        if previous:
            return previous
        rows = self._state.list("signal")
        signal = next(
            (
                row
                for row in rows
                if row.get("scope") == scope
                and row["run_id"] == model["run_id"]
                and row["targets"]
                and row["targets"][0] == day.isoformat()
            ),
            None,
        )
        account = ledger.take_snapshot(now)
        history = ledger.get_order_history()
        exit_day = self._state.get("exit_day", scope)
        if account.gold_total_g > 0:
            if not history or not exit_day or day.isoformat() < exit_day["day"]:
                return {"status": "HOLDING"}
            direction = TradeDirection.SELL
        elif signal and signal["forecast"] and signal["forecast"]["net_return_lcb"] > 0:
            if scope == "live":
                reports = self._state.list("live_report", limit=1)
                if not reports or not reports[0].get("account_verified"):
                    return {"status": "ACCOUNT_NOT_VERIFIED"}
                verified_at = datetime.fromisoformat(reports[0]["as_of"])
                if verified_at.astimezone(self._market.TZ).date() != day:
                    return {"status": "ACCOUNT_CHECK_STALE"}
            direction = TradeDirection.BUY
        else:
            return {"status": "NO_ENTRY_SIGNAL"}
        quote = self._market.quote(
            day,
            as_of=now,
            synthetic=self._synthetic and scope == "shadow",
            bank_only=scope == "live",
            fresh_at=now if scope == "live" else None,
        )
        if quote is None:
            return {"status": "NO_ELIGIBLE_QUOTE"}
        order_id = f"kronos-{scope}-{day}-{direction.value}"
        decision, risk, violations = self._execution.authorize(
            ledger,
            quote,
            direction,
            order_id,
            end,
            self._risk(scope),
            grams=self._live_grams if scope == "live" else None,
        )
        self._put_risk(scope, risk)
        if violations:
            result = {"status": "RISK_REJECTED", "reasons": violations}
        else:
            if direction == TradeDirection.BUY and signal is not None:
                self._state.put("exit_day", scope, {"day": signal["targets"][1]}, replace=True)
            if scope == "live":
                alert = self._alerts.create_alert(decision, quote, account)
                result = {
                    "status": "ALERT",
                    "alert_id": alert.alert_id if alert else None,
                    "run_id": model["run_id"],
                    "quote_id": quote.quote_id,
                    "decision": decision.model_dump(mode="json"),
                }
            else:
                intent = self._state.get("shadow_order", order_id)
                if intent is None:
                    self._state.put(
                        "shadow_order",
                        order_id,
                        {
                            "run_id": model["run_id"],
                            "decision": decision.model_dump(mode="json"),
                            "quote": quote.model_dump(mode="json"),
                        },
                    )
                else:
                    decision = Decision.model_validate(intent["decision"])
                    quote = QuoteRaw.model_validate(intent["quote"])
                fill = self._execution.simulate(decision, quote)
                if fill is None:
                    result = {"status": "RFQ_REJECTED"}
                elif not self._execution.affordable(ledger, fill):
                    result = {"status": "FILL_AMOUNT_EXCEEDS_BALANCE"}
                else:
                    fill = {**fill, "day": day.isoformat(), "run_id": model["run_id"]}
                    self._state.put("shadow_fill", order_id, fill)
                    self._execution.book(ledger, fill)
                    result = {"status": "FILLED", "fill": fill}
        self._state.put("execution", key, result)
        return result

    def _recover(self, ledger: ShadowLedger) -> None:
        booked = {order.client_order_id for order in ledger.get_order_history()}
        for fill in reversed(self._state.list("shadow_fill")):
            if fill["order_id"] not in booked:
                self._execution.book(ledger, fill)
            key = f"shadow:{fill['day']}"
            outcome = {"status": "FILLED", "fill": fill}
            if self._state.get("execution", key) != outcome:
                self._state.put("execution", key, outcome)

    def _v2_passed(self, run_id: str) -> bool:
        reports = [row for row in self._state.list("shadow_report") if row["run_id"] == run_id]
        if len(reports) < 20:
            return False
        window = sorted(reports, key=operator.itemgetter("day"))[-20:]
        days = self._market.sessions(date.fromisoformat(window[0]["day"]), date.fromisoformat(window[-1]["day"]))
        return [day.isoformat() for day in days] == [row["day"] for row in window] and all(
            row["matched"] and row.get("execution", {}).get("status") not in (None, "WINDOW_NOT_RUN", "HALTED")
            for row in window
        )

    def _model(self) -> dict[str, Any]:
        if self._model_dir is None:
            raise ValueError("未配置 KRONOS_MODEL_DIR")
        if self._manifest_cache is None:
            model = self._pipeline.load_manifest(self._model_dir, exported=True)
            record = self._state.get("experiment", model["run_id"])
            directories = record.get("exported_model_dirs", [record.get("exported_model_dir")]) if record else []
            if self._model_dir.resolve() not in {Path(value).resolve() for value in directories if value}:
                raise ValueError("Kronos 运行目录必须指向对应实验的已导出版本")
            self._manifest_cache = model
        model = self._manifest_cache
        v0 = self._state.get("backtest", f"{model['run_id']}:proxy")
        if not model["eligible_candidate"] or not v0 or not v0["passed"]:
            raise ValueError("Kronos 产物尚未通过代理回测候选门槛")
        return model

    def step(self, now: datetime) -> dict[str, Any]:
        """执行一次调度检查，手动与后台入口使用相同逻辑。"""
        if not (self._shadow_enabled or self._live_enabled):
            return {"status": "DISABLED"}
        with self._state.locked("trading"):
            model = self._model()
            day = now.astimezone(self._market.TZ).date()
            now = now.astimezone(self._market.TZ)
            if not self._market.sessions(day, day):
                return {"status": "NON_TRADING_DAY"}
            result: dict[str, Any] = {"day": day.isoformat()}
            v1 = self._state.get("backtest", f"{model['run_id']}:bank")
            live = bool(
                self._live_enabled and self._live_account and v1 and v1["passed"] and self._v2_passed(model["run_id"])
            )
            for scope, enabled in (("shadow", self._shadow_enabled), ("live", live)):
                if not enabled:
                    continue
                ledger = self._ledger(scope)
                if scope == "shadow":
                    try:
                        self._recover(ledger)
                    except ValueError:
                        self._put_risk(scope, RiskState.HALT_RECONCILE)
                        raise
                outcome = self._execute(scope, now, model, ledger)
                result[scope] = outcome
                if outcome["status"] != "OUTSIDE_EXECUTION_WINDOW":
                    key = f"{scope}:{day}"
                    if self._state.get("window", key) != outcome:
                        self._state.put("window", key, outcome, replace=True)
                if now >= self._market.at(day):
                    if self._state.get("signal", f"{scope}:{day}") is None:
                        self._market.capture(end=day)
                        self._signal(day, model, scope)
                    if scope == "shadow":
                        result["reconciliation"] = self._reconcile_shadow(ledger, day, model["run_id"])
            result["live_ready"] = live
            return result

    def retry_shadow_reconciliation(self, now: datetime) -> dict[str, Any]:
        """重新核对当天账务并保留上一次报告。"""
        with self._state.locked("trading"):
            model = self._model()
            local = now.astimezone(self._market.TZ)
            day = local.date()
            if not self._market.sessions(day, day) or local < self._market.at(day):
                raise ValueError("影子日终重对账须在交易日冻结时间之后执行")
            ledger = self._ledger("shadow")
            self._recover(ledger)
            return self._reconcile_shadow(ledger, day, model["run_id"], retry=True)

    def reports(self, limit: int) -> dict[str, Any]:
        """返回影子和真实账户的对账证据及风控状态。"""
        return {
            "shadow": self._state.list("shadow_report", limit=limit),
            "live": self._state.list("live_report", limit=limit),
            "shadow_risk_state": self._risk("shadow"),
            "live_risk_state": self._risk("live"),
        }

    def record_live_fill(self, request: KronosLiveFillRequest) -> dict[str, Any]:
        """把官方渠道的已发生交易登记到 Kronos 专用真实账本。"""
        with self._state.locked("trading"):
            if not self._live_enabled or not self._live_account:
                raise ValueError("Kronos 人工实盘尚未启用")
            alert = self._alerts.get_alert(request.alert_id)
            if alert is None or not alert.decision_id.startswith("kronos-live-"):
                raise ValueError("Kronos 实盘提醒不存在")
            if (
                not alert.created_at <= request.executed_at < alert.expires_at
                or request.executed_at > datetime.now(UTC)
                or request.grams > alert.suggested_grams
                or round(request.grams, 4) != request.grams
            ):
                raise ValueError("成交时间、克重或精度超出提醒范围")
            if alert.state not in (
                AlertState.ALERT_SENT,
                AlertState.USER_CONFIRMED,
                AlertState.EXPIRED,
                AlertState.USER_EXECUTED,
            ):
                raise ValueError("当前提醒状态不可回填成交")
            ledger = self._ledger("live")
            receipts = self._state.list("live_fill")
            for receipt in receipts:
                if receipt["order_id"] == alert.decision_id and receipt["bank_order_id"] != request.bank_order_id:
                    raise ValueError("同一提醒已有银行流水，首期每个提醒只对应一笔成交")
            if (
                alert.action == TradeDirection.SELL
                and not any(receipt["order_id"] == alert.decision_id for receipt in receipts)
                and request.grams > ledger.take_snapshot().gold_available_g
            ):
                raise ValueError("回填克重超过可用持仓")
            fill = {
                "order_id": alert.decision_id,
                "bank_order_id": request.bank_order_id,
                "direction": alert.action.value,
                "grams": request.grams,
                "price": request.price,
                "fee": request.fee,
                "executed_at": request.executed_at.astimezone(UTC).isoformat(),
            }
            self._state.put("live_fill", request.bank_order_id, fill)
            try:
                self._execution.book(ledger, fill)
                self._alerts.mark_executed(
                    request.alert_id,
                    current_time=request.executed_at,
                    allow_historical_fill=True,
                )
            except Exception:
                self._put_risk("live", RiskState.HALT_RECONCILE)
                raise
            return {"status": "PENDING_RECONCILIATION", "fill": fill}

    def reconcile_live(self, request: KronosLiveReconcileRequest) -> dict[str, Any]:
        """先核对真实订单，再核对同一账户的账务快照。"""
        with self._state.locked("trading"):
            if not self._live_account or request.account_id != self._live_account:
                raise ValueError("账户与 Kronos 配置不一致")
            if request.as_of > datetime.now(UTC):
                raise ValueError("账户快照时间不得晚于当前时间")
            if any(item.executed_at.tzinfo is None or item.executed_at > request.as_of for item in request.statements):
                raise ValueError("银行流水成交时间必须含时区且不晚于快照")
            ledger = self._ledger("live")
            orders = ledger.get_order_history()
            if any(order.bank_event_at and order.bank_event_at > request.as_of for order in orders):
                raise ValueError("账户快照早于本地已记录的成交")
            statement_report, _ = self._recon.reconcile_orders(orders, request.statements, request.as_of)
            pending = (
                request.cash is None or request.gold_g is None or (request.gold_g > 0 and request.cost_basis is None)
            )
            snapshot = None
            if request.cash is not None and request.gold_g is not None:
                snapshot, _ = self._recon.reconcile_snapshot(
                    ledger.take_snapshot(request.as_of),
                    request.cash,
                    request.gold_g,
                    request.cost_basis,
                    request.as_of,
                )
            timestamps = {item.bank_order_id: item.executed_at for item in request.statements}
            time_discrepancies = [
                order.bank_order_id
                for order in orders
                if order.bank_order_id in timestamps and order.bank_event_at != timestamps[order.bank_order_id]
            ]
            discrepancy = (
                bool(time_discrepancies)
                or not statement_report.matched
                or (snapshot is not None and not snapshot.matched)
            )
            status = "DISCREPANCY" if discrepancy else "PENDING" if pending or not orders else "V3"
            result = {
                "status": status,
                "as_of": request.as_of.isoformat(),
                "account_verified": not discrepancy and not pending,
                "timestamp_discrepancies": time_discrepancies,
                "orders": statement_report.model_dump(mode="json"),
                "snapshot": snapshot.model_dump(mode="json") if snapshot else None,
            }
            if discrepancy:
                self._put_risk("live", RiskState.HALT_RECONCILE)
            self._state.put("live_report", statement_report.report_id, result)
            return result

    def resume(self, scope: str) -> None:
        """在人工核实并取得新的匹配报告后清除对账熔断。"""
        with self._state.locked("trading"):
            reports = self._state.list(f"{scope}_report", limit=1)
            if not reports or not (reports[0].get("matched") or reports[0].get("status") == "V3"):
                raise ValueError("恢复前需要最新对账报告核对一致")
            self._put_risk(scope, RiskState.NORMAL)
