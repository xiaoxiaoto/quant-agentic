"""京东远程模拟盘全自动定时守护交易循环。"""

import asyncio
from contextlib import suppress
from datetime import UTC, datetime

from src.clients.jd_gold import JDGoldError, JDGoldLoginRequiredError
from src.commons.logging import LogManager
from src.contracts.domains.execution import PaperStepResult
from src.contracts.enums.trading import DecisionAction
from src.services.execution.paper_trading import PaperTradingService
from src.services.risk.news_risk import NewsRiskEngine

logger = LogManager.get_logger(__name__)


@LogManager.trace_class(exclude=("_poll",))
class JDSimAutoTrader:
    """按配置周期驱动 PaperTradingService.step_jd 执行全自动京东远程模拟盘交易。"""

    def __init__(
        self,
        paper: PaperTradingService,
        *,
        enabled: bool,
        interval_seconds: float,
        product_code: str,
        trade_grams: float,
        bank: str = "CZB",
        news_risk: NewsRiskEngine | None = None,
    ) -> None:
        self._paper = paper
        self._news_risk = news_risk
        self._enabled = enabled
        self._interval = interval_seconds
        self._product_code = product_code
        self._trade_grams = trade_grams
        self._bank = bank
        self._task: asyncio.Task[None] | None = None
        self._run_count: int = 0
        self._trade_count: int = 0
        self._last_run_at: datetime | None = None
        self._last_status: str = "idle"
        self._last_message: str | None = None
        self._last_error: str | None = None
        self._last_result: PaperStepResult | None = None

    def _build_quant_summary(self) -> dict[str, object] | None:
        """从最近一次评估结果提取详细量化指标与最终交易结论。"""
        result = self._last_result
        if result is None:
            return None
        pred = result.prediction
        raw_dec = result.raw_decision
        app_dec = result.approved_decision
        action_labels = {
            DecisionAction.BUY: "买入",
            DecisionAction.SELL: "卖出",
            DecisionAction.HOLD: "观望持有",
            DecisionAction.ABSTAIN: "弃权不操作",
        }

        pre_block_codes = [
            code for code in result.risk_violations if code in ("KILL_SWITCH_ACTIVE", "JD_AUTH_REQUIRED")
        ]
        if pre_block_codes:
            conclusion = f"最终结论：前置阻断（{', '.join(pre_block_codes)}），未进入交易"
        elif app_dec is not None:
            action_cn = action_labels.get(app_dec.action, app_dec.action.value)
            if app_dec.action in (DecisionAction.BUY, DecisionAction.SELL):
                exec_tag = "已自动下单" if self._last_status == "traded" else "未触发自动下单"
                conclusion = f"最终结论：{action_cn} {abs(app_dec.delta_g):.4g}g（{app_dec.action.value}），{exec_tag}"
            elif result.risk_violations:
                conclusion = f"最终结论：{action_cn}（{app_dec.action.value}），受风控拦截未下单"
            else:
                conclusion = f"最终结论：{action_cn}（{app_dec.action.value}），暂不下单"
        elif result.risk_violations:
            conclusion = f"最终结论：前置阻断（{', '.join(result.risk_violations)}），未进入交易"
        else:
            conclusion = f"最终结论：{result.message or '暂无可执行交易信号'}"

        risk_flags = list(app_dec.risk_flags) if app_dec is not None else []
        risk_flag_details = (
            self._news_risk.describe_risk_flags(risk_flags, current_time=result.as_of)
            if self._news_risk is not None and risk_flags
            else []
        )

        return {
            "conclusion": conclusion,
            "raw_action": raw_dec.action.value if raw_dec is not None else None,
            "approved_action": app_dec.action.value if app_dec is not None else None,
            "delta_g": app_dec.delta_g if app_dec is not None else 0.0,
            "horizon": (
                pred.horizon.value
                if pred is not None
                else (app_dec.horizon_primary.value if app_dec is not None else None)
            ),
            "expected_net_return": (
                pred.expected_net_return
                if pred is not None
                else (app_dec.expected_net_return if app_dec is not None else None)
            ),
            "net_return_lcb": (
                pred.net_return_lcb if pred is not None else (app_dec.net_return_lcb if app_dec is not None else None)
            ),
            "win_probability": (
                pred.win_probability if pred is not None else (app_dec.win_probability if app_dec is not None else None)
            ),
            "expected_cost": app_dec.expected_cost if app_dec is not None else None,
            "uncertainty": (
                pred.uncertainty if pred is not None else (app_dec.uncertainty if app_dec is not None else None)
            ),
            "reason_codes": list(app_dec.reason_codes) if app_dec is not None else [],
            "risk_flags": risk_flags,
            "risk_flag_details": risk_flag_details,
            "risk_violations": list(result.risk_violations),
            "quote_id": result.quote_id,
        }

    async def _poll(self) -> None:
        """后台常驻循环：按固定间隔执行单步评估并在异常时降级重试。"""
        while True:
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_run_at = datetime.now(UTC)
                self._last_status = "error"
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("京东模拟盘自动交易守护轮询异常：%s", self._last_error)
            await asyncio.sleep(self._interval)

    async def run_once(self) -> PaperStepResult | None:
        """执行单次京东远程模拟盘自动评估与下单。"""
        self._run_count += 1
        self._last_run_at = datetime.now(UTC)
        try:
            result = await self._paper.step_jd(
                product_code=self._product_code,
                trade_grams=self._trade_grams,
                bank=self._bank,
                auto_execute=True,
            )
        except JDGoldLoginRequiredError:
            self._last_status = "auth_required"
            self._last_error = "京东账户尚未授权或登录态已过期"
            self._last_message = self._last_error
            logger.info("京东模拟盘自动交易等待授权完成")
            return None
        except JDGoldError as exc:
            self._last_status = "jd_error"
            self._last_error = f"京东模拟盘接口异常（{exc.code}）"
            self._last_message = self._last_error
            logger.warning("京东模拟盘自动交易调用失败：%s", self._last_error)
            return None

        self._last_error = None
        self._last_result = result
        self._last_message = result.message
        if "JD_AUTH_REQUIRED" in result.risk_violations:
            self._last_status = "auth_required"
        elif "KILL_SWITCH_ACTIVE" in result.risk_violations:
            self._last_status = "halted"
        elif result.approved_decision is not None and result.approved_decision.action in (
            DecisionAction.BUY,
            DecisionAction.SELL,
        ):
            self._last_status = "traded" if "自动下单成功" in result.message else "evaluated"
            if self._last_status == "traded":
                self._trade_count += 1
        else:
            self._last_status = "evaluated"
        return result

    def status(self) -> dict[str, object]:
        """返回京东模拟盘自动交易守护循环的实时运行状态。"""
        return {
            "enabled": self._enabled,
            "running": self._task is not None and not self._task.done(),
            "interval_seconds": self._interval,
            "product_code": self._product_code,
            "trade_grams": self._trade_grams,
            "bank": self._bank,
            "run_count": self._run_count,
            "trade_count": self._trade_count,
            "last_run_at": self._last_run_at.isoformat() if self._last_run_at is not None else None,
            "last_status": self._last_status,
            "last_message": self._last_message,
            "last_error": self._last_error,
            "last_quant_summary": self._build_quant_summary(),
        }

    async def start(self) -> None:
        """随应用生命周期启动京东模拟盘自动交易守护任务。"""
        if self._enabled and (self._task is None or self._task.done()):
            self._task = asyncio.create_task(self._poll())
            logger.info(
                "京东模拟盘自动交易守护循环已启动 product=%s bank=%s grams=%.4f interval=%.1fs",
                self._product_code,
                self._bank,
                self._trade_grams,
                self._interval,
            )

    async def stop(self) -> None:
        """在应用关闭时取消并等待自动交易守护任务退出。"""
        if self._task is None:
            return
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        logger.info("京东模拟盘自动交易守护循环已停止")
