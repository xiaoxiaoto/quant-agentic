"""双引擎模拟交易编排服务。

支持两套模拟盘执行路径：
- 本地影子模拟盘（PaperEngine.LOCAL）：串联 PIT 行情、特征、预测、决策、风控、ExecutionAdapter 与 RFQ 成交仿真。
- 京东黄金远程模拟盘（PaperEngine.JD）：转发 JDGoldTradeService.execute_sim_*，并强制急停与显式确认门禁。
"""

import hashlib
import math
import operator
import re
import uuid
from collections import deque
from datetime import UTC, date, datetime, timedelta
from threading import RLock
from zoneinfo import ZoneInfo

from pydantic import JsonValue, ValidationError

from src.clients.jd_gold import JDGoldError
from src.commons.logging import LogManager
from src.contracts.domains.account import AccountSnapshot, OrderEvent
from src.contracts.domains.decision import Decision
from src.contracts.domains.execution import (
    JDSimDailyTradesResponse,
    JDSimTradeRecord,
    PaperStepResult,
    RFQFillResult,
    RFQRequest,
)
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.reference_quote import ReferenceQuote
from src.contracts.enums.jd_gold import Bank, HoldingBank, SimAccountType, SimTradeUnit
from src.contracts.enums.trading import (
    DataQualityState,
    DecisionAction,
    OrderState,
    RiskState,
    TradeDirection,
)
from src.repositories.market_bar import MarketBarRepository
from src.repositories.quote import QuoteRepository
from src.repositories.runtime_state import RuntimeStateRepository
from src.services.decision.decision_engine import DecisionEngine
from src.services.decision.strategy_evaluation import StrategyEvaluationService
from src.services.execution.execution_adapter import ExecutionAdapter
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.jd_gold.gateway import JDGoldGateway
from src.services.market.live_quotes import LiveQuoteCollector
from src.services.prediction.feature_engine import FeatureEngine
from src.services.prediction.predictor import ModelPredictor
from src.services.risk.risk_engine import RiskEngine

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class PaperTradingService:
    """本地影子模拟盘与京东远程模拟盘统一编排服务。"""

    _SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
    _JD_TRADES_DEFAULT_PAGE_SIZE = 50
    _JD_TRADES_MAX_PAGES = 20
    _JD_CONFIRMED_STATUSES: frozenset[str] = frozenset(
        {
            "SUCCESS",
            "SUCCEED",
            "SUCCEEDED",
            "FILLED",
            "COMPLETE",
            "COMPLETED",
            "DONE",
            "CONFIRMED",
            "DEAL",
            "TRADED",
            "REDEEM_SUCC",
            "BUY_SUCC",
            "SELL_SUCC",
            "已成交",
            "成交",
            "交易成功",
            "买入成功",
            "卖出成功",
            "成功",
        }
    )
    _JD_NON_CONFIRMED_STATUSES: frozenset[str] = frozenset(
        {
            "SUBMITTED",
            "PENDING",
            "PROCESSING",
            "INIT",
            "NEW",
            "CREATED",
            "WAIT",
            "WAITING",
            "CANCEL",
            "CANCELED",
            "CANCELLED",
            "FAIL",
            "FAILED",
            "REJECT",
            "REJECTED",
            "EXPIRED",
            "HOLD",
            "ADVICE",
            "SUGGESTED",
            "BLOCKED",
            "RISK_BLOCKED",
            "AUTH_FAILED",
            "已提交",
            "处理中",
            "委托中",
            "待成交",
            "已撤销",
            "已取消",
            "失败",
            "交易失败",
            "已拒绝",
            "已过期",
            "观望",
            "风控拦截",
            "建议",
            "授权失败",
        }
    )
    _JD_BUY_TOKENS: frozenset[str] = frozenset({"BUY", "BUY_GOLD", "SIM_BUY", "买入", "模拟买入", "买", "申购"})
    _JD_SELL_TOKENS: frozenset[str] = frozenset({"SELL", "SELL_GOLD", "SIM_SELL", "卖出", "模拟卖出", "卖", "赎回"})
    _JD_IGNORED_DIRECTION_TOKENS: frozenset[str] = frozenset({"HOLD", "ABSTAIN", "ADVICE", "观望", "建议", "无操作"})
    _JD_BANK_NAME_MAP: dict[str, str] = {item.value: item.description for item in HoldingBank}
    _JD_BANK_CODE_BY_NAME: dict[str, str] = {item.description: item.value for item in HoldingBank}
    _JD_TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?$")
    _JD_DATE_ONLY_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$")
    _JD_DATETIME_WITH_HM_RE = re.compile(
        r"^(?P<year>\d{4})-(?P<month>\d{1,2})-(?P<day>\d{1,2})[T ]"
        r"(?P<hour>\d{1,2}):(?P<minute>\d{2})(?P<sec>:\d{2}(?:\.\d+)?)?(?P<tz>Z|[+-]\d{2}:?\d{2})?$"
    )
    _JD_BASIC_DATETIME_WITH_HM_RE = re.compile(r"^\d{8}[T ]\d{4}(?:\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?$")
    _JD_GRAMS_RE = re.compile(r"^\+?(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*(?:克|g|G)?$")
    _JD_CNY_PRICE_RE = re.compile(
        r"^(?:(?P<sym>[¥￥])\s*)?\+?(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
        r"(?:\s*(?P<unit>元/克|元|/克|CNY/g|RMB/g))?$",
        re.IGNORECASE,
    )
    _JD_NON_CNY_PRICE_SUFFIX_RE = re.compile(
        r"^\+?(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*"
        r"(?:金叶子(?:/克)?|美元/盎司|美元|US\$|\$(?:/oz|/g)?|"
        r"(?:USD|EUR|GBP|HKD|HK\$)(?:/oz|/g)?)$",
        re.IGNORECASE,
    )
    _JD_NON_CNY_PRICE_PREFIX_RE = re.compile(
        r"^(?:US\$|\$|USD|EUR|GBP|HK\$|HKD|美元)\s*"
        r"\+?(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
        r"(?:\s*(?:/oz|/g|/克|美元/盎司|USD/oz|盎司))?$",
        re.IGNORECASE,
    )

    def __init__(
        self,
        quotes: QuoteRepository,
        ledger: ShadowLedger,
        feature_engine: FeatureEngine,
        predictor: ModelPredictor,
        decision_engine: DecisionEngine,
        risk_engine: RiskEngine,
        rfq_engine: RFQExecutionEngine,
        execution_adapter: ExecutionAdapter,
        jd_gold: JDGoldGateway,
        *,
        live_quotes: LiveQuoteCollector | None = None,
        synthetic_quote_enabled: bool = False,
        synthetic_reference_product: str = "CMBC-JCJ",
        synthetic_spread_pct: float = 0.002,
        basis_reference_product: str = "SGE-Au99.99",
        timesfm_enabled: bool = False,
        timesfm_context_length: int = 512,
        portfolio_max_gold_exposure_pct: float = 0.60,
        state_store: RuntimeStateRepository | None = None,
        strategy_eval: StrategyEvaluationService | None = None,
        market_bars: MarketBarRepository | None = None,
        quote_max_age_seconds: float | None = None,
        execution_delay_seconds: float = 0.0,
    ) -> None:
        self._quotes = quotes
        self._ledger = ledger
        self._features = feature_engine
        self._predictor = predictor
        self._decision = decision_engine
        self._risk = risk_engine
        self._rfq = rfq_engine
        self._execution = execution_adapter
        self._jd_gold = jd_gold
        self._live_quotes = live_quotes
        self._synthetic_quote_enabled = synthetic_quote_enabled
        self._synthetic_reference_product = synthetic_reference_product
        self._synthetic_spread_pct = synthetic_spread_pct
        self._basis_reference_product = basis_reference_product
        self._timesfm_enabled = timesfm_enabled
        self._timesfm_context_length = timesfm_context_length
        self._portfolio_max_gold_exposure_pct = portfolio_max_gold_exposure_pct
        self._state_store = state_store
        self._market_bars = market_bars
        self._quote_max_age_seconds = quote_max_age_seconds
        self._execution_delay_seconds = max(0.0, execution_delay_seconds)
        self._paper_scope = "paper"
        self._jd_paper_scope = "paper_jd"
        self._step_lock = RLock()
        self._last_signal_at: datetime | None = (
            self._state_store.load_last_signal_at(scope=self._paper_scope) if self._state_store is not None else None
        )
        self._risk_state: RiskState = (
            self._state_store.load_control_state(scope=self._paper_scope)[0]
            if self._state_store is not None
            else RiskState.NORMAL
        )
        self._jd_last_signal_at: datetime | None = (
            self._state_store.load_last_signal_at(scope=self._jd_paper_scope) if self._state_store is not None else None
        )
        self._jd_risk_state: RiskState = (
            self._state_store.load_control_state(scope=self._jd_paper_scope)[0]
            if self._state_store is not None
            else RiskState.NORMAL
        )
        # 京东远程模拟盘权益打点序列（UTC 时间, 权益），用于核算日/周亏损熔断所需的区间盈亏
        self._jd_equity_marks: list[tuple[datetime, float]] = []
        self._strategy_eval = strategy_eval or StrategyEvaluationService(
            feature_engine=feature_engine,
            predictor=predictor,
            decision_engine=decision_engine,
            risk_engine=risk_engine,
            portfolio_max_gold_exposure_pct=portfolio_max_gold_exposure_pct,
        )

    @staticmethod
    def _build_strategy_order_key(
        *,
        scope: str,
        product_code: str,
        source_id: str,
        quote_id: str,
        signal_at: datetime,
        direction: TradeDirection,
    ) -> str:
        """按账本、标的、来源、报价、信号时刻与方向生成稳定幂等委托键。"""
        ts = signal_at.astimezone(UTC) if signal_at.tzinfo else signal_at.replace(tzinfo=UTC)
        raw = f"{scope}|{product_code}|{source_id}|{quote_id}|{ts.isoformat()}|{direction.value}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"paper_strat_{digest}"

    def _now(self) -> datetime:
        return datetime.now(UTC)

    def _compute_jd_period_pnl(self, snap: AccountSnapshot, mark_price: float, as_of: datetime) -> tuple[float, float]:
        """记录京东远程模拟盘当前权益打点，并按权益差核算当日（北京时间）与近 7 日区间盈亏。

        基准取区间起点前最后一个打点；区间起点前无打点（如进程刚启动）时退化为区间内最早打点。
        """
        equity = snap.cash_available + snap.cash_frozen + snap.gold_total_g * mark_price
        as_of_utc = as_of.astimezone(UTC) if as_of.tzinfo is not None else as_of.replace(tzinfo=UTC)
        if not math.isfinite(equity):
            return 0.0, 0.0
        self._jd_equity_marks.append((as_of_utc, equity))
        self._jd_equity_marks.sort(key=operator.itemgetter(0))
        retain_after = as_of_utc - timedelta(days=8)
        self._jd_equity_marks = [m for m in self._jd_equity_marks if m[0] >= retain_after]
        visible = [m for m in self._jd_equity_marks if m[0] <= as_of_utc]

        def _baseline(start: datetime) -> float:
            before = [value for ts, value in visible if ts <= start]
            if before:
                return before[-1]
            return next(value for ts, value in visible if ts >= start)

        day_start = (
            as_of_utc.astimezone(self._SHANGHAI_TZ).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(UTC)
        )
        week_start = as_of_utc - timedelta(days=7)
        return round(equity - _baseline(day_start), 2), round(equity - _baseline(week_start), 2)

    @staticmethod
    def _visible_at(quote: QuoteRaw) -> datetime:
        return max(quote.quote_at, quote.received_at, quote.available_at or quote.received_at)

    def _resolve_local_quote(self, *, product_code: str, as_of: datetime) -> QuoteRaw | None:
        """优先读取真实双边报价；开启合成桥接开关时与实时参考价比较新旧，谁更新使用谁。"""
        real_quote = self._quotes.get_latest_as_of(
            as_of=as_of,
            product_code=product_code,
            exclude_synthetic=True,
            max_age_seconds=self._quote_max_age_seconds,
        )
        if not self._synthetic_quote_enabled:
            return real_quote

        synthetic_quote = self._quotes.get_latest_as_of(
            as_of=as_of,
            product_code=product_code,
            exclude_synthetic=False,
            max_age_seconds=self._quote_max_age_seconds,
        )
        if synthetic_quote is not None and not synthetic_quote.is_synthetic:
            synthetic_quote = None

        if self._live_quotes is not None:
            ref = self._live_quotes.latest(self._synthetic_reference_product)
            # 仅允许质量正常且具备源时间的参考价合成双边报价，陈旧、缺口与异常参考价一律排除
            if (
                ref is not None
                and ref.unit == "CNY/g"
                and ref.price > 0
                and ref.quality_state == DataQualityState.NORMAL
                and ref.quote_at is not None
            ):
                ref_visible = ref.available_at or ref.received_at
                ref_visible_utc = ref_visible.astimezone(UTC) if ref_visible.tzinfo else ref_visible.replace(tzinfo=UTC)
                ref_quote_utc = (
                    ref.quote_at.astimezone(UTC) if ref.quote_at.tzinfo else ref.quote_at.replace(tzinfo=UTC)
                )
                as_of_utc = as_of.astimezone(UTC) if as_of.tzinfo else as_of.replace(tzinfo=UTC)
                within_age = (
                    self._quote_max_age_seconds is None
                    or (as_of_utc - ref_quote_utc).total_seconds() <= self._quote_max_age_seconds
                )
                if ref_visible_utc <= as_of_utc and within_age:
                    candidate = self.build_synthetic_quote(
                        ref,
                        product_code=product_code,
                        spread_pct=self._synthetic_spread_pct,
                    )
                    if synthetic_quote is None or self._visible_at(candidate) > self._visible_at(synthetic_quote):
                        self._quotes.save_quote(candidate)
                        synthetic_quote = candidate

        if real_quote is None:
            return synthetic_quote
        if synthetic_quote is None:
            return real_quote
        if self._visible_at(synthetic_quote) > self._visible_at(real_quote):
            return synthetic_quote
        return real_quote

    def _quote_age_seconds(self, quote: QuoteRaw, as_of: datetime) -> float:
        """计算决策时点相对报价源时间的时效（秒）。"""
        quote_utc = quote.quote_at.astimezone(UTC) if quote.quote_at.tzinfo else quote.quote_at.replace(tzinfo=UTC)
        as_of_utc = as_of.astimezone(UTC) if as_of.tzinfo else as_of.replace(tzinfo=UTC)
        return (as_of_utc - quote_utc).total_seconds()

    def _is_quote_stale(self, quote: QuoteRaw, as_of: datetime) -> bool:
        """判断报价是否超过决策时效上限（行情断流后的陈旧报价不得进入决策与成交）。"""
        if self._quote_max_age_seconds is None:
            return False
        return self._quote_age_seconds(quote, as_of) > self._quote_max_age_seconds

    @staticmethod
    def _estimate_latency_drift_pct(history: list[QuoteRaw], delay_seconds: float) -> float:
        """按近期中间价对数收益估计单位秒方差，折算执行延迟窗口内一倍标准差的不利漂移比例。"""
        if delay_seconds <= 0.0:
            return 0.0
        points: list[tuple[datetime, float]] = []
        for item in history[-121:]:
            mid = (item.bid_price + item.ask_price) / 2.0
            if not math.isfinite(mid) or mid <= 0.0:
                continue
            ts = item.quote_at.astimezone(UTC) if item.quote_at.tzinfo else item.quote_at.replace(tzinfo=UTC)
            points.append((ts, mid))
        points.sort(key=operator.itemgetter(0))
        squared_sum = 0.0
        elapsed_sum = 0.0
        for (prev_ts, prev_mid), (cur_ts, cur_mid) in zip(points, points[1:], strict=False):
            elapsed = (cur_ts - prev_ts).total_seconds()
            if elapsed <= 0.0:
                continue
            squared_sum += math.log(cur_mid / prev_mid) ** 2
            elapsed_sum += elapsed
        if elapsed_sum <= 0.0:
            return 0.0
        return round(math.sqrt(squared_sum / elapsed_sum * delay_seconds), 8)

    def _select_execution_quotes(
        self,
        target_quote: QuoteRaw,
        *,
        history: list[QuoteRaw],
        eligible_at: datetime,
    ) -> tuple[list[QuoteRaw], bool, float]:
        """优先选择延迟后到达的新报价（allow_prior_quote=False）；无后续报价时回退至决策报价并计入波动漂移。"""
        if self._execution_delay_seconds > 0.0:
            window_s = self._quote_max_age_seconds if self._quote_max_age_seconds is not None else 60.0
            window_end = eligible_at + timedelta(seconds=window_s)
            candidates = self._quotes.query_pit_series(
                start_time=target_quote.quote_at,
                end_time=window_end,
                as_of=window_end,
                product_code=target_quote.product_code,
                exclude_synthetic=not target_quote.is_synthetic,
            )
            eligible_utc = eligible_at.astimezone(UTC) if eligible_at.tzinfo else eligible_at.replace(tzinfo=UTC)
            future_quotes = [
                q
                for q in candidates
                if q.source_id == target_quote.source_id
                and q.quote_id != target_quote.quote_id
                and self._visible_at(q) >= eligible_utc
            ]
            if future_quotes:
                return future_quotes, False, 0.0
        drift_pct = self._estimate_latency_drift_pct(history, self._execution_delay_seconds)
        return [target_quote], True, drift_pct

    def _resolve_basis_ref_cny(self, as_of: datetime) -> float | None:
        """读取最新 CNY/g 基准参考价（默认上金所 Au99.99）以计算内外盘基差特征。"""
        if self._live_quotes is None:
            return None
        try:
            ref = self._live_quotes.latest(self._basis_reference_product)
        except ValueError:
            return None
        if ref is None or ref.unit != "CNY/g" or ref.price <= 0:
            return None
        if ref.quality_state == DataQualityState.ANOMALY:
            return None
        visible_at = ref.available_at or ref.received_at
        visible_utc = visible_at.astimezone(UTC) if visible_at.tzinfo else visible_at.replace(tzinfo=UTC)
        as_of_utc = as_of.astimezone(UTC) if as_of.tzinfo else as_of.replace(tzinfo=UTC)
        if visible_utc > as_of_utc:
            return None
        return ref.price

    def _load_history_for_quote(self, quote: QuoteRaw, as_of: datetime) -> list[QuoteRaw]:
        """按来源、产品与 PIT 约束加载用于特征提取的历史序列。"""
        lookback_hours = max(720, self._timesfm_context_length + 1)
        history = self._quotes.query_pit_series(
            start_time=quote.quote_at - timedelta(hours=lookback_hours),
            end_time=quote.quote_at,
            as_of=as_of,
            product_code=quote.product_code,
            exclude_synthetic=not quote.is_synthetic,
        )
        filtered = [q for q in history if q.source_id == quote.source_id and q.quote_id != quote.quote_id]
        filtered.append(quote)
        return filtered

    def _resolve_regime_drawdown_state(
        self,
        quote: QuoteRaw,
        *,
        as_of: datetime,
    ) -> tuple[float | None, bool]:
        """按严格因果方式计算当前滚动回撤比例与回滞锁定状态，与全链路评估器口径对齐。"""
        gate_pct = self._decision.regime_drawdown_gate_pct
        if gate_pct <= 0.0:
            return None, False

        lookback_days = self._decision.regime_drawdown_lookback_days
        as_of_utc = as_of.astimezone(UTC) if as_of.tzinfo is not None else as_of.replace(tzinfo=UTC)
        # 向前多取缓冲窗口用于预热回滞锁状态，重启后无需额外持久化表即可保持严格一致。
        warmup_start = as_of_utc - timedelta(days=max(lookback_days * 3, 90))
        points: list[tuple[datetime, float]] = []

        if self._market_bars is not None:
            for ref_product in (self._synthetic_reference_product, self._basis_reference_product):
                if not ref_product:
                    continue
                bars = self._market_bars.query_klines_as_of(
                    ref_product,
                    "day",
                    as_of_cutoff=as_of_utc,
                    start_time=warmup_start,
                    limit=500,
                )
                if bars:
                    for bar in bars:
                        ts = bar.bar_time
                        ts_utc = ts.astimezone(UTC) if ts.tzinfo is not None else ts.replace(tzinfo=UTC)
                        if bar.close_price > 0.0:
                            points.append((ts_utc, float(bar.close_price)))
                    break

        quote_mid = (quote.ask_price + quote.bid_price) / 2.0
        if math.isfinite(quote_mid) and quote_mid > 0.0:
            quote_ts = quote.quote_at
            quote_ts_utc = quote_ts.astimezone(UTC) if quote_ts.tzinfo is not None else quote_ts.replace(tzinfo=UTC)
            points.append((max(quote_ts_utc, as_of_utc), quote_mid))

        if not points:
            return None, False

        points.sort(key=operator.itemgetter(0))
        window = timedelta(days=max(1, lookback_days))
        dq: deque[tuple[datetime, float]] = deque()
        reentry_threshold = gate_pct * self._decision.regime_drawdown_reentry_ratio
        force_exit = self._decision.regime_drawdown_force_exit
        in_lock = False
        curr_dd = 0.0

        for ts_utc, price in points:
            cutoff = ts_utc - window
            while dq and dq[0][0] < cutoff:
                dq.popleft()
            while dq and dq[-1][1] <= price:
                dq.pop()
            dq.append((ts_utc, price))
            peak = dq[0][1]
            curr_dd = max(0.0, (peak - price) / peak) if peak > 0.0 else 0.0
            if force_exit:
                if curr_dd >= gate_pct:
                    in_lock = True
                elif curr_dd <= reentry_threshold:
                    in_lock = False
            else:
                in_lock = curr_dd >= gate_pct

        return round(curr_dd, 6), in_lock

    def _evaluate_jd_readonly(
        self,
        *,
        product_code: str,
        trade_grams: float,
        quote: QuoteRaw | None,
        as_of: datetime,
        snapshot: AccountSnapshot,
        block_reason: str,
    ) -> tuple[str | None, ModelPrediction | None, Decision | None, Decision | None]:
        """在急停或未授权等前置阻断场景下执行无副作用只读量化评估，供摘要面板展示指标。"""
        target_quote = quote or self._resolve_local_quote(product_code=product_code, as_of=as_of)
        if target_quote is None or self._is_quote_stale(target_quote, as_of):
            return (target_quote.quote_id if target_quote is not None else None), None, None, None

        try:
            with self._step_lock:
                history = self._load_history_for_quote(target_quote, as_of=as_of)
                basis_ref_cny = self._resolve_basis_ref_cny(as_of)
                model_info = self._predictor.get_model_info() or {}
                uses_bar_fusion = (
                    model_info.get("backend") == "fusion" and model_info.get("bar_feature_source") is not None
                )
                features_by_horizon = self._strategy_eval.extract_features_for_horizons(
                    quote=target_quote,
                    history=history,
                    as_of=as_of,
                    basis_ref_cny=basis_ref_cny,
                    skip_timesfm=uses_bar_fusion,
                )
                if (
                    self._timesfm_enabled
                    and not uses_bar_fusion
                    and any(fs.timesfm_forecast_return is None for fs in features_by_horizon.values())
                ):
                    return target_quote.quote_id, None, None, None

                rolling_dd, dd_locked = self._resolve_regime_drawdown_state(target_quote, as_of=as_of)
                eval_res = self._strategy_eval.evaluate_from_features(
                    quote=target_quote,
                    features_by_horizon=features_by_horizon,
                    account=snapshot,
                    target_buy_grams=trade_grams,
                    as_of=as_of,
                    last_signal_at=self._jd_last_signal_at,
                    risk_state=self._jd_risk_state,
                    daily_pnl=0.0,
                    weekly_pnl=0.0,
                    apply_portfolio_exposure_gate=True,
                    rolling_drawdown_pct=rolling_dd,
                    drawdown_locked=dd_locked,
                )
        except Exception as exc:
            logger.warning("前置阻断只读量化评估降级跳过 reason=%s err=%s", block_reason, exc)
            return target_quote.quote_id, None, None, None

        reason_codes = list(eval_res.approved_decision.reason_codes)
        if block_reason not in reason_codes:
            reason_codes.append(block_reason)
        blocked_decision = eval_res.approved_decision.model_copy(
            update={
                "action": DecisionAction.ABSTAIN,
                "delta_g": 0.0,
                "target_inventory_g": snapshot.gold_total_g,
                "reason_codes": reason_codes,
            }
        )
        return target_quote.quote_id, eval_res.primary_prediction, eval_res.raw_decision, blocked_decision

    @staticmethod
    def _unwrap_jd_payload(payload: JsonValue) -> dict[str, JsonValue]:
        """逐层拆包京东接口响应体，提取核心业务字典。"""
        body: JsonValue = payload
        for key in ("resultData", "datas", "data"):
            if isinstance(body, dict) and key in body:
                body = body[key]
        return body if isinstance(body, dict) else {}

    @staticmethod
    def _parse_jd_float(mapping: dict[str, JsonValue], keys: tuple[str, ...]) -> float | None:
        """按候选字段名依次解析京东接口中的数值字段。"""
        for key in keys:
            raw = mapping.get(key)
            if raw is None or isinstance(raw, bool):
                continue
            if isinstance(raw, (int, float)):
                return float(raw)
            if isinstance(raw, str):
                cleaned = raw.strip().replace(",", "")
                if not cleaned:
                    continue
                try:
                    return float(cleaned)
                except ValueError:
                    continue
        return None

    def _extract_jd_account_snapshot(
        self,
        *,
        account_payload: JsonValue,
        overview_payload: JsonValue,
        bank: HoldingBank | Bank | str,
        mark_price: float,
        as_of: datetime,
    ) -> AccountSnapshot:
        """将京东远程模拟盘账户与概览载荷映射为统一风控决策快照。"""
        account_body = self._unwrap_jd_payload(account_payload)
        overview_body = self._unwrap_jd_payload(overview_payload)
        merged: dict[str, JsonValue] = {**overview_body, **account_body}

        cash_available = self._parse_jd_float(
            merged,
            (
                "availableAmount",
                "usableAmount",
                "cashAvailable",
                "availableBalance",
                "balance",
                "cashBalance",
                "remainAmount",
                "leftAmount",
                "virtualBalance",
            ),
        )
        if cash_available is None:
            cash_available = 0.0

        if isinstance(bank, Bank):
            bank_code = bank.bank_code
        elif isinstance(bank, HoldingBank):
            bank_code = bank.value
        else:
            bank_code = str(bank).split("-")[0]
        gold_total = None
        cost_basis = None

        for list_key in ("holdingList", "positionList", "bankHoldings", "goldHoldingList"):
            items = merged.get(list_key)
            if isinstance(items, list):
                matched_grams = 0.0
                matched_cost_sum = 0.0
                found_bank = False
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    item_bank = str(item.get("bankCode") or item.get("busId") or item.get("bank") or "")
                    if item_bank and item_bank.split("-")[0] != bank_code:
                        continue
                    grams = self._parse_jd_float(
                        item,
                        ("totalGram", "holdGram", "availableGram", "usableGram", "goldGram", "gram", "positionGram"),
                    )
                    if grams is not None:
                        found_bank = True
                        matched_grams += max(0.0, grams)
                        avg_cost = self._parse_jd_float(item, ("avgCostPrice", "costPrice", "avgPrice"))
                        if avg_cost is not None and avg_cost > 0:
                            matched_cost_sum += max(0.0, grams) * avg_cost
                if found_bank:
                    gold_total = matched_grams
                    if matched_grams > 0 and matched_cost_sum > 0:
                        cost_basis = matched_cost_sum / matched_grams
                    break

        if gold_total is None:
            gold_total = self._parse_jd_float(
                merged,
                (
                    "currentHoldingGram",
                    "totalGramAll",
                    "totalGram",
                    "holdGram",
                    "availableGram",
                    "usableGram",
                    "goldGram",
                    "positionGram",
                    "gram",
                ),
            )
            if gold_total is None:
                gold_total = 0.0

        if cost_basis is None:
            cost_basis = self._parse_jd_float(merged, ("costAvgPerGram", "avgCostPrice", "costPrice", "avgPrice"))
            if cost_basis is None and gold_total > 0:
                cost_basis = mark_price

        realized_pnl = (
            self._parse_jd_float(merged, ("totalProfit", "realizedPnl", "totalIncome", "accumulatedIncome", "profit"))
            or 0.0
        )
        remote_unrealized = self._parse_jd_float(merged, ("holdingProfit", "unrealizedPnl"))
        unrealized_pnl = (
            remote_unrealized
            if remote_unrealized is not None
            else (mark_price - cost_basis) * gold_total
            if cost_basis is not None and gold_total > 0
            else 0.0
        )
        return AccountSnapshot(
            cash_available=max(0.0, cash_available),
            gold_total_g=max(0.0, gold_total),
            gold_available_g=max(0.0, gold_total),
            cost_basis_per_g=cost_basis if cost_basis is not None and cost_basis > 0 else None,
            realized_pnl=realized_pnl,
            unrealized_pnl=unrealized_pnl,
            as_of=as_of,
        )

    @classmethod
    def _parse_jd_trade_grams_value(cls, raw: JsonValue) -> tuple[str, float | None]:
        """解析克重字段，仅接受有限正数或带克/g 单位的正数字符串。"""
        if raw is None:
            return "missing", None
        if isinstance(raw, bool):
            return "invalid", None
        if isinstance(raw, (int, float)):
            value = float(raw)
            return ("ok", value) if math.isfinite(value) and value > 0 else ("invalid", None)
        if isinstance(raw, str):
            stripped = raw.strip()
            if stripped in ("", "--", "—", "-"):
                return "missing", None
            matched = cls._JD_GRAMS_RE.fullmatch(stripped)
            if matched is None:
                return "invalid", None
            try:
                value = float(matched.group("num").replace(",", ""))
            except ValueError:
                return "invalid", None
            return ("ok", value) if math.isfinite(value) and value > 0 else ("invalid", None)
        return "invalid", None

    @classmethod
    def _parse_jd_trade_price_value(cls, raw: JsonValue) -> tuple[str, float | None]:
        """解析人民币元/克单价字段；无人民币换算依据的计价单位返回 unconvertible。"""
        if raw is None:
            return "missing", None
        if isinstance(raw, bool):
            return "invalid", None
        if isinstance(raw, (int, float)):
            value = float(raw)
            return ("ok", value) if math.isfinite(value) and value > 0 else ("invalid", None)
        if isinstance(raw, str):
            stripped = raw.strip()
            if stripped in ("", "--", "—", "-"):
                return "missing", None
            cny_match = cls._JD_CNY_PRICE_RE.fullmatch(stripped)
            if cny_match is not None:
                # 无人民币货币符号时，不允许仅带 “/克” 而不标明币种的字符串
                if cny_match.group("unit") == "/克" and not cny_match.group("sym"):
                    return "unconvertible", None
                try:
                    value = float(cny_match.group("num").replace(",", ""))
                except ValueError:
                    return "invalid", None
                return ("ok", value) if math.isfinite(value) and value > 0 else ("invalid", None)
            non_cny_match = cls._JD_NON_CNY_PRICE_SUFFIX_RE.fullmatch(
                stripped
            ) or cls._JD_NON_CNY_PRICE_PREFIX_RE.fullmatch(stripped)
            if non_cny_match is not None:
                try:
                    value = float(non_cny_match.group("num").replace(",", ""))
                except ValueError:
                    return "invalid", None
                return ("unconvertible", None) if math.isfinite(value) and value > 0 else ("invalid", None)
            return "invalid", None
        return "invalid", None

    @classmethod
    def _extract_jd_trade_grams(cls, record: dict[str, JsonValue]) -> tuple[str, float | None]:
        """提取并校验成交克重，若描述字段含非克重单位则拒绝该记录。"""
        if "tradeGramDesc" in record:
            desc_state, _ = cls._parse_jd_trade_grams_value(record["tradeGramDesc"])
            if desc_state == "invalid":
                return "invalid", None
        for key in ("tradeGram", "filledGrams", "grams", "goldGram", "gram", "tradeGramDesc"):
            if key not in record:
                continue
            state, value = cls._parse_jd_trade_grams_value(record[key])
            if state != "missing":
                return state, value
        return "missing", None

    @classmethod
    def _extract_jd_trade_price(cls, record: dict[str, JsonValue]) -> tuple[str, float | None]:
        """提取人民币元/克成交价；若描述字段为非人民币计价单位则置空价格。"""
        if "tradePriceDesc" in record:
            desc_state, _ = cls._parse_jd_trade_price_value(record["tradePriceDesc"])
            if desc_state == "unconvertible":
                return "unconvertible", None
            if desc_state == "invalid":
                return "invalid", None
        for key in ("tradePrice", "dealPrice", "executionPrice", "price", "goldPrice", "tradePriceDesc"):
            if key not in record:
                continue
            state, value = cls._parse_jd_trade_price_value(record[key])
            if state != "missing":
                return state, value
        return "missing", None

    @classmethod
    def _parse_jd_trade_time(cls, record: dict[str, JsonValue]) -> datetime | None:
        """将京东模拟流水中的时间字段统一解析为带北京时区的 datetime。"""
        raw_date = record.get("tradeDate")
        date_prefix: str | None = None
        if isinstance(raw_date, str):
            cleaned_date = raw_date.strip().replace("/", "-")
            if cls._JD_DATE_ONLY_RE.fullmatch(cleaned_date):
                parts = cleaned_date.split("-")
                date_prefix = f"{int(parts[0]):04d}-{int(parts[1]):02d}-{int(parts[2]):02d}"

        for key in ("executedAt", "tradeDateTime", "dealTime", "finishTime", "tradeTime"):
            raw = record.get(key)
            if raw is None or isinstance(raw, bool):
                continue
            if isinstance(raw, (int, float)):
                if not math.isfinite(float(raw)):
                    continue
                digits = str(int(raw))
                if len(digits) in (10, 13):
                    try:
                        return datetime.fromtimestamp(
                            int(digits) / (1000 if len(digits) == 13 else 1),
                            UTC,
                        ).astimezone(cls._SHANGHAI_TZ)
                    except (ValueError, OverflowError, OSError):
                        continue
                continue
            if not isinstance(raw, str):
                continue
            text = raw.strip()
            if not text or text in ("--", "—"):
                continue
            if text.isdigit() and len(text) in (10, 13):
                try:
                    return datetime.fromtimestamp(
                        int(text) / (1000 if len(text) == 13 else 1),
                        UTC,
                    ).astimezone(cls._SHANGHAI_TZ)
                except (ValueError, OverflowError, OSError):
                    continue
            if cls._JD_TIME_ONLY_RE.fullmatch(text):
                if date_prefix is None:
                    continue
                time_parts = text.split(":")
                normalized_time = ":".join(
                    [f"{int(time_parts[0]):02d}", time_parts[1], *(time_parts[2:] if len(time_parts) > 2 else ["00"])]
                )
                try:
                    parsed = datetime.fromisoformat(f"{date_prefix}T{normalized_time}")
                except ValueError:
                    continue
                return parsed.replace(tzinfo=cls._SHANGHAI_TZ)
            normalized = text.replace("/", "-")
            dt_match = cls._JD_DATETIME_WITH_HM_RE.fullmatch(normalized)
            if dt_match is not None:
                iso_candidate = (
                    f"{dt_match.group('year')}-{int(dt_match.group('month')):02d}-{int(dt_match.group('day')):02d}"
                    f"T{int(dt_match.group('hour')):02d}:{dt_match.group('minute')}"
                    f"{dt_match.group('sec') or ''}{dt_match.group('tz') or ''}"
                )
            elif cls._JD_BASIC_DATETIME_WITH_HM_RE.fullmatch(normalized) is not None:
                iso_candidate = normalized.replace(" ", "T", 1)
            else:
                # 仅接受显式包含时与分的扩展或基本 ISO 8601 日期时间，拒绝无时刻的紧凑日期
                continue
            try:
                parsed = datetime.fromisoformat(iso_candidate)
            except ValueError:
                continue
            return (
                parsed.replace(tzinfo=cls._SHANGHAI_TZ)
                if parsed.tzinfo is None
                else parsed.astimezone(cls._SHANGHAI_TZ)
            )
        return None

    @classmethod
    def _classify_jd_trade_status(cls, record: dict[str, JsonValue]) -> str:
        """判定京东模拟流水记录的成交状态：confirmed / ignored / unrecognized。"""
        values: list[str] = []
        for key in ("tradeStatus", "orderStatus", "status", "tradeStatusDesc", "statusDesc"):
            raw = record.get(key)
            if raw is None:
                continue
            if isinstance(raw, bool):
                return "unrecognized"
            text = str(raw).strip()
            if text and text not in ("--", "—"):
                values.append(text)
        if not values:
            # 缺少可验证成交状态字段时不得推断为已成交，交由不完整状态提示前端
            return "unrecognized"
        upper_values = [v.upper() for v in values]
        if any(
            v in cls._JD_NON_CONFIRMED_STATUSES or u in cls._JD_NON_CONFIRMED_STATUSES
            for v, u in zip(values, upper_values, strict=True)
        ):
            return "ignored"
        if any(
            v in cls._JD_CONFIRMED_STATUSES or u in cls._JD_CONFIRMED_STATUSES
            for v, u in zip(values, upper_values, strict=True)
        ):
            return "confirmed"
        return "unrecognized"

    @classmethod
    def _parse_jd_trade_direction(cls, record: dict[str, JsonValue]) -> tuple[str, TradeDirection | None]:
        """解析京东模拟流水交易方向，过滤观望等非成交动作。"""
        for key in ("tradeTypeCode", "direction", "side", "tradeTypeDesc", "tradeType"):
            raw = record.get(key)
            if raw is None or isinstance(raw, bool):
                continue
            if not isinstance(raw, str):
                continue
            text = raw.strip()
            if not text or text in ("--", "—"):
                continue
            upper = text.upper()
            if upper in cls._JD_IGNORED_DIRECTION_TOKENS or text in cls._JD_IGNORED_DIRECTION_TOKENS:
                return "ignored", None
            if upper in cls._JD_BUY_TOKENS or text in cls._JD_BUY_TOKENS:
                return "ok", TradeDirection.BUY
            if upper in cls._JD_SELL_TOKENS or text in cls._JD_SELL_TOKENS:
                return "ok", TradeDirection.SELL
            if "买" in text and "卖" not in text:
                return "ok", TradeDirection.BUY
            if "卖" in text and "买" not in text:
                return "ok", TradeDirection.SELL
        return "unrecognized", None

    @classmethod
    def _parse_jd_trade_bank(cls, record: dict[str, JsonValue]) -> tuple[str | None, str]:
        """提取流水中的银行简短代码与展示名称。"""
        bank_code: str | None = None
        for key in ("bankCode", "busId", "bank", "bankId"):
            raw = record.get(key)
            if isinstance(raw, str) and raw.strip():
                bank_code = raw.strip().split("-")[0].upper()
                break

        bank_name: str | None = None
        for key in ("bankName", "bankDesc"):
            raw = record.get(key)
            if isinstance(raw, str) and raw.strip():
                bank_name = raw.strip()
                break

        if bank_code and not bank_name:
            bank_name = cls._JD_BANK_NAME_MAP.get(bank_code, bank_code)
        elif bank_name and not bank_code:
            bank_code = cls._JD_BANK_CODE_BY_NAME.get(bank_name)
        return bank_code, bank_name or "未提供"

    @staticmethod
    def _parse_jd_trade_source(record: dict[str, JsonValue]) -> str:
        """提取成交来源标注；上游缺失时统一标注为“京东模拟成交”。"""
        for key in ("sourceLabel", "sourceDesc", "orderSourceDesc", "tradeSource"):
            raw = record.get(key)
            if not isinstance(raw, str) or not raw.strip():
                continue
            text = raw.strip()
            upper = text.upper()
            if upper == "AUTO":
                return "自动模拟成交"
            if upper == "MANUAL":
                return "手动模拟成交"
            return text
        return "京东模拟成交"

    @classmethod
    def _parse_jd_trade_record(
        cls,
        raw_item: JsonValue,
    ) -> tuple[str, JDSimTradeRecord | None, datetime | None]:
        """解析单条京东模拟流水，返回 (状态分类, 成交模型, 可靠成交时间)。"""
        if not isinstance(raw_item, dict):
            return "unrecognized", None, None

        executed_at = cls._parse_jd_trade_time(raw_item)
        dir_state, direction = cls._parse_jd_trade_direction(raw_item)
        if dir_state == "ignored":
            return "ignored", None, executed_at

        status_kind = cls._classify_jd_trade_status(raw_item)
        if status_kind == "ignored":
            return "ignored", None, executed_at
        if status_kind != "confirmed":
            return "unrecognized", None, executed_at

        if dir_state != "ok" or direction is None:
            return "unrecognized", None, executed_at

        trade_id: str | None = None
        for key in ("tradeNo", "recordId", "orderId", "orderNo", "id"):
            raw_id = raw_item.get(key)
            if raw_id is None or isinstance(raw_id, bool):
                continue
            candidate = str(raw_id).strip()
            if candidate:
                trade_id = candidate
                break

        grams_state, grams = cls._extract_jd_trade_grams(raw_item)
        price_state, price = cls._extract_jd_trade_price(raw_item)
        if trade_id is None or executed_at is None or grams_state != "ok" or grams is None or price_state == "invalid":
            return "unrecognized", None, executed_at

        bank_code, bank_name = cls._parse_jd_trade_bank(raw_item)
        source_label = cls._parse_jd_trade_source(raw_item)
        try:
            record = JDSimTradeRecord(
                trade_id=trade_id,
                direction=direction,
                bank_code=bank_code,
                bank_name=bank_name,
                executed_at=executed_at,
                grams=grams,
                price=price if price_state == "ok" else None,
                source_label=source_label,
            )
        except ValidationError:
            return "unrecognized", None, executed_at
        return "confirmed", record, executed_at

    @staticmethod
    def _unwrap_jd_records_page(payload: JsonValue) -> dict[str, JsonValue] | None:
        """拆包京东模拟流水响应页，验证为字典结构。"""
        body: JsonValue = payload
        for key in ("resultData", "datas", "data"):
            if isinstance(body, dict) and key in body:
                body = body[key]
        return body if isinstance(body, dict) else None

    @staticmethod
    def build_synthetic_quote(
        reference: ReferenceQuote,
        *,
        product_code: str = "GOLD_ACCUMULATION",
        spread_pct: float = 0.002,
        as_of: datetime | None = None,
    ) -> QuoteRaw:
        """将 CNY/g 单边参考价按配置点差合成为仅限模拟盘使用的双边报价。

        合成报价继承参考价的数据质量状态，仅当参考价为 NORMAL 且具备源时间时才标记为可成交，
        避免陈旧（STALE）或缺口（GAP）参考价被“洗白”为正常可成交报价。
        """
        if reference.unit != "CNY/g":
            raise ValueError(f"仅支持 CNY/g 单位的参考行情合成双边报价，当前单位：{reference.unit}")
        half = spread_pct / 2.0
        bid_price = round(reference.price * (1.0 - half), 4)
        ask_price = round(reference.price * (1.0 + half), 4)
        source_time = reference.quote_at or reference.received_at
        effective_received = reference.received_at
        if as_of is not None:
            source_utc = source_time.astimezone(UTC) if source_time.tzinfo else source_time.replace(tzinfo=UTC)
            received_utc = (
                effective_received.astimezone(UTC)
                if effective_received.tzinfo
                else effective_received.replace(tzinfo=UTC)
            )
            as_of_utc = as_of.astimezone(UTC) if as_of.tzinfo else as_of.replace(tzinfo=UTC)
            if source_utc > as_of_utc or received_utc > as_of_utc:
                raise ValueError("参考行情时间晚于回放时间点，禁止构造前视合成报价")
        quality_state = reference.quality_state
        if reference.quote_at is None and quality_state == DataQualityState.NORMAL:
            quality_state = DataQualityState.GAP
        return QuoteRaw(
            quote_id=f"syn_{reference.product_code}_{reference.quote_id}",
            source_id=f"SYNTHETIC_{reference.product_code}",
            product_code=product_code,
            bid_price=bid_price,
            ask_price=ask_price,
            quote_at=source_time,
            received_at=effective_received,
            available_at=effective_received,
            is_tradable=quality_state == DataQualityState.NORMAL,
            is_synthetic=True,
            payload_hash=reference.payload_hash,
            quality_state=quality_state,
        )

    def step_local(
        self,
        *,
        product_code: str = "GOLD_ACCUMULATION",
        trade_grams: float = 2.0,
        quote: QuoteRaw | None = None,
        as_of: datetime | None = None,
    ) -> PaperStepResult:
        """执行单步本地影子模拟交易评估、风控核验与 RFQ 撮合。"""
        with self._step_lock:
            now = as_of or self._now()
            if self._execution.is_kill_switch_active():
                return PaperStepResult(
                    as_of=now,
                    product_code=product_code,
                    risk_violations=["KILL_SWITCH_ACTIVE"],
                    snapshot=self._ledger.take_snapshot(now),
                    message="人工急停开关已激活，已阻断本地模拟交易执行",
                )

            target_quote = quote or self._resolve_local_quote(product_code=product_code, as_of=now)
            if target_quote is None:
                return PaperStepResult(
                    as_of=now,
                    product_code=product_code,
                    snapshot=self._ledger.take_snapshot(now),
                    message=f"未找到标的 {product_code} 在当前时点可用的 PIT 报价，跳过本次模拟步骤",
                )
            if self._is_quote_stale(target_quote, now):
                return PaperStepResult(
                    as_of=now,
                    product_code=target_quote.product_code,
                    quote_id=target_quote.quote_id,
                    risk_violations=["STALE_DECISION_QUOTE"],
                    snapshot=self._ledger.take_snapshot(now),
                    message=(
                        f"报价 {target_quote.quote_id} 距决策时点 {self._quote_age_seconds(target_quote, now):.0f}s，"
                        f"超过 {self._quote_max_age_seconds:.0f}s 时效上限（疑似行情断流），跳过本次模拟步骤"
                    ),
                )

            history = self._load_history_for_quote(target_quote, as_of=now)
            basis_ref_cny = self._resolve_basis_ref_cny(now)
            features_by_horizon = self._strategy_eval.extract_features_for_horizons(
                quote=target_quote,
                history=history,
                as_of=now,
                basis_ref_cny=basis_ref_cny,
            )
            if self._timesfm_enabled and any(fs.timesfm_forecast_return is None for fs in features_by_horizon.values()):
                raise RuntimeError("TimesFM 未生成有效特征，请检查模型状态与连续小时行情")

            if self._state_store is not None:
                self._risk_state, _ = self._state_store.load_control_state(scope=self._paper_scope)
                stored_sig = self._state_store.load_last_signal_at(scope=self._paper_scope)
                if stored_sig is not None:
                    self._last_signal_at = stored_sig

            snap = self._ledger.take_snapshot(now)
            daily_pnl, weekly_pnl = self._ledger.compute_period_pnl(now, target_quote.bid_price)
            rolling_dd, dd_locked = self._resolve_regime_drawdown_state(target_quote, as_of=now)
            eval_res = self._strategy_eval.evaluate_from_features(
                quote=target_quote,
                features_by_horizon=features_by_horizon,
                account=snap,
                target_buy_grams=trade_grams,
                as_of=now,
                last_signal_at=self._last_signal_at,
                risk_state=self._risk_state,
                daily_pnl=daily_pnl,
                weekly_pnl=weekly_pnl,
                apply_portfolio_exposure_gate=True,
                rolling_drawdown_pct=rolling_dd,
                drawdown_locked=dd_locked,
            )
            pred = eval_res.primary_prediction
            raw_dec = eval_res.raw_decision
            approved_dec = eval_res.approved_decision
            violations = list(eval_res.risk_violations)
            prev_risk_state = self._risk_state
            self._risk_state = eval_res.next_risk_state

            order: OrderEvent | None = None
            fill: RFQFillResult | None = None
            message = f"评估完成，决策动作：{approved_dec.action.value}"

            if approved_dec.action in (DecisionAction.BUY, DecisionAction.SELL):
                direction = TradeDirection.BUY if approved_dec.action == DecisionAction.BUY else TradeDirection.SELL
                client_order_id = self._build_strategy_order_key(
                    scope=self._paper_scope,
                    product_code=target_quote.product_code,
                    source_id=target_quote.source_id,
                    quote_id=target_quote.quote_id,
                    signal_at=now,
                    direction=direction,
                )
                existing_order = self._execution.query_order(client_order_id)
                if existing_order is not None and existing_order.state in (
                    OrderState.FILLED,
                    OrderState.PARTIALLY_FILLED,
                ):
                    order = existing_order
                    fill = RFQFillResult(
                        fill_id=f"fill_idem_{existing_order.client_order_id}",
                        request_id=existing_order.client_order_id,
                        is_filled=True,
                        filled_grams=float(existing_order.filled_grams or 0.0),
                        filled_price=float(existing_order.execution_price or 0.0),
                        fee_cny=float(existing_order.fee or 0.0),
                        filled_at=existing_order.bank_event_at or existing_order.received_at,
                        slippage_cny=0.0,
                    )
                    message = (
                        f"本地模拟幂等复用：{direction.value} {fill.filled_grams}g @ {fill.filled_price}，"
                        f"手续费 {fill.fee_cny} 元"
                    )
                elif existing_order is not None and existing_order.state in (
                    OrderState.REJECTED,
                    OrderState.CANCELED,
                ):
                    order = existing_order
                    fill = RFQFillResult(
                        fill_id=f"fill_idem_rej_{existing_order.client_order_id}",
                        request_id=existing_order.client_order_id,
                        is_filled=False,
                        rejection_reason=f"IDEMPOTENT_{existing_order.state.value}",
                    )
                    message = f"本地模拟幂等复用终态拒单：{existing_order.state.value}"
                else:
                    if self._execution.is_kill_switch_active():
                        if self._state_store is not None and self._risk_state != prev_risk_state:
                            self._state_store.save_control_state(
                                self._risk_state,
                                True,
                                last_signal_at=self._last_signal_at,
                                scope=self._paper_scope,
                            )
                        return PaperStepResult(
                            as_of=now,
                            product_code=target_quote.product_code,
                            quote_id=target_quote.quote_id,
                            prediction=pred,
                            raw_decision=raw_dec,
                            approved_decision=approved_dec,
                            risk_violations=[*violations, "KILL_SWITCH_ACTIVE"],
                            snapshot=self._ledger.take_snapshot(now),
                            message="执行前复核触发人工急停开关，已阻断本地模拟交易执行",
                        )
                    self._last_signal_at = now
                    if existing_order is None:
                        order = self._execution.submit_order(
                            client_order_id=client_order_id,
                            direction=direction,
                            grams=abs(approved_dec.delta_g),
                        )
                    eligible_at = now + timedelta(seconds=self._execution_delay_seconds)
                    exec_quotes, use_prior_quote, latency_drift_pct = self._select_execution_quotes(
                        target_quote,
                        history=history,
                        eligible_at=eligible_at,
                    )
                    rfq_req = RFQRequest(
                        request_id=client_order_id,
                        direction=direction,
                        grams=abs(approved_dec.delta_g),
                        decision_time=now,
                        eligible_at=eligible_at,
                        is_programmatic=True,
                        latency_drift_pct=latency_drift_pct,
                    )
                    fill = self._rfq.simulate_execution(
                        rfq_req,
                        candidate_quotes=exec_quotes,
                        allow_prior_quote=use_prior_quote,
                    )
                    try:
                        order = self._execution.process_fill(client_order_id=client_order_id, fill_result=fill)
                    except ValueError as exc:
                        fill = RFQFillResult(
                            fill_id=f"fill_rej_{client_order_id}",
                            request_id=client_order_id,
                            is_filled=False,
                            rejection_reason=str(exc),
                        )
                        order = self._execution.process_fill(client_order_id=client_order_id, fill_result=fill)
                    if fill.is_filled:
                        self._ledger.mark_to_market(target_quote.bid_price)
                        partial_tag = (
                            f"（部分成交 {fill.filled_grams}/{rfq_req.grams}g，剩余撤销）"
                            if fill.filled_grams < rfq_req.grams
                            else ""
                        )
                        message = (
                            f"本地模拟成交：{direction.value} {fill.filled_grams}g @ {fill.filled_price}，"
                            f"手续费 {fill.fee_cny} 元{partial_tag}"
                        )
                    else:
                        message = f"本地模拟未成交：{fill.rejection_reason or 'UNKNOWN'}"

            if self._state_store is not None and (
                approved_dec.action in (DecisionAction.BUY, DecisionAction.SELL) or self._risk_state != prev_risk_state
            ):
                self._state_store.save_control_state(
                    self._risk_state,
                    self._execution.is_kill_switch_active(),
                    last_signal_at=self._last_signal_at,
                    scope=self._paper_scope,
                )

            return PaperStepResult(
                as_of=now,
                product_code=target_quote.product_code,
                quote_id=target_quote.quote_id,
                prediction=pred,
                raw_decision=raw_dec,
                approved_decision=approved_dec,
                risk_violations=violations,
                order=order,
                fill=fill,
                snapshot=self._ledger.take_snapshot(now),
                message=message,
            )

    def submit_local_order(
        self,
        *,
        direction: TradeDirection,
        grams: float,
        limit_price: float | None = None,
        product_code: str = "GOLD_ACCUMULATION",
        quote: QuoteRaw | None = None,
        as_of: datetime | None = None,
        client_order_id: str | None = None,
    ) -> tuple[OrderEvent, RFQFillResult]:
        """手动提交一笔本地影子模拟盘委托并按当前 PIT 报价撮合；支持限价与调用方请求级幂等键。"""
        now = as_of or self._now()
        if client_order_id is not None:
            normalized_id = (
                client_order_id if client_order_id.startswith("paper_") else f"paper_manual_{client_order_id}"
            )
            for existing in self._ledger.get_order_history():
                if existing.client_order_id == normalized_id:
                    return existing, RFQFillResult(
                        fill_id=f"fill_idem_{existing.client_order_id}",
                        request_id=existing.client_order_id,
                        is_filled=True,
                        filled_grams=float(existing.filled_grams or 0.0),
                        filled_price=float(existing.execution_price or 0.0),
                        fee_cny=float(existing.fee or 0.0),
                        filled_at=existing.received_at or existing.bank_event_at or now,
                        slippage_cny=0.0,
                    )
        else:
            normalized_id = f"paper_manual_{uuid.uuid4().hex[:10]}"

        target_quote = quote or self._resolve_local_quote(product_code=product_code, as_of=now)
        if target_quote is None:
            raise ValueError(f"未找到标的 {product_code} 的可用 PIT 报价，无法完成本地模拟撮合")
        if self._is_quote_stale(target_quote, now):
            raise ValueError(
                f"报价 {target_quote.quote_id} 距当前时点 {self._quote_age_seconds(target_quote, now):.0f}s，"
                f"超过 {self._quote_max_age_seconds:.0f}s 时效上限（疑似行情断流），无法完成本地模拟撮合"
            )

        logger.info(
            "提交本地影子模拟盘手动委托 order_id=%s product=%s direction=%s grams=%.4f limit_price=%s",
            normalized_id,
            product_code,
            direction.value,
            grams,
            limit_price,
        )
        self._execution.submit_order(
            client_order_id=normalized_id,
            direction=direction,
            grams=grams,
            limit_price=limit_price,
        )
        history = self._load_history_for_quote(target_quote, as_of=now)
        eligible_at = now + timedelta(seconds=self._execution_delay_seconds)
        exec_quotes, use_prior_quote, latency_drift_pct = self._select_execution_quotes(
            target_quote,
            history=history,
            eligible_at=eligible_at,
        )
        # 按模拟执行延迟推进可执行时点：优先使用延迟后新报价，无后续报价时沿用决策报价并计入波动漂移
        rfq_req = RFQRequest(
            request_id=normalized_id,
            direction=direction,
            grams=grams,
            decision_time=now,
            eligible_at=eligible_at,
            is_programmatic=False,
            limit_price=limit_price,
            latency_drift_pct=latency_drift_pct,
        )
        fill = self._rfq.simulate_execution(rfq_req, candidate_quotes=exec_quotes, allow_prior_quote=use_prior_quote)
        order = self._execution.process_fill(client_order_id=normalized_id, fill_result=fill)
        if fill.is_filled:
            self._ledger.mark_to_market(target_quote.bid_price)
        return order, fill

    def get_local_status(self) -> dict[str, object]:
        """查看本地影子模拟盘账户快照、订单数量与急停状态。"""
        snapshot = self._ledger.take_snapshot()
        orders = self._ledger.get_order_history()
        return {
            "engine": "local",
            "kill_switch_active": self._execution.is_kill_switch_active(),
            "order_count": len(orders),
            "snapshot": snapshot.model_dump(mode="json"),
        }

    async def get_jd_status(
        self,
        *,
        account_type: SimAccountType | int = SimAccountType.DEFAULT,
        page_size: int = 8,
    ) -> dict[str, JsonValue]:
        """查询京东黄金远程模拟盘账户、概览与最近交易流水。"""
        account = await self._jd_gold.trade.get_or_init_sim_account(account_type=account_type)
        overview = await self._jd_gold.trade.get_sim_trade_overview(account_type=account_type)
        records = await self._jd_gold.trade.list_sim_trade_records(page_size=page_size, account_type=account_type)
        return {
            "engine": "jd",
            "kill_switch_active": self._execution.is_kill_switch_active(),
            "account": account,
            "overview": overview,
            "records": records,
        }

    async def list_jd_daily_trades(
        self,
        *,
        trade_date: date,
        account_type: SimAccountType | int = SimAccountType.DEFAULT,
        page_size: int = _JD_TRADES_DEFAULT_PAGE_SIZE,
        max_pages: int = _JD_TRADES_MAX_PAGES,
    ) -> JDSimDailyTradesResponse:
        """按北京时间自然日只读分页查询默认京东模拟账户的已确认成交记录。"""
        if page_size <= 0 or max_pages <= 0:
            raise ValueError("分页大小与最大页数必须为正整数")

        auth_state = await self._jd_gold.auth.auth_state_async()
        if not auth_state.is_authorized():
            raise JDGoldError("AUTH_REQUIRED", "京东账户尚未授权或登录态已过期")

        day_start = datetime(trade_date.year, trade_date.month, trade_date.day, 0, 0, 0, tzinfo=self._SHANGHAI_TZ)
        day_end = day_start + timedelta(days=1)

        by_trade_id: dict[str, JDSimTradeRecord] = {}
        incomplete_reasons: list[str] = []
        pages_fetched = 0
        skipped_unrecognized = 0
        cursor: str | None = None
        seen_cursors: set[str] = set()

        while pages_fetched < max_pages:
            raw_payload = await self._jd_gold.trade.list_sim_trade_records(
                last_id=cursor,
                page_size=page_size,
                account_type=account_type,
            )
            pages_fetched += 1
            page = self._unwrap_jd_records_page(raw_payload)
            if page is None:
                if "INVALID_PAGE_PAYLOAD" not in incomplete_reasons:
                    incomplete_reasons.append("INVALID_PAGE_PAYLOAD")
                break

            raw_items_obj: JsonValue | None = None
            has_list_key = False
            for list_key in ("records", "items", "list"):
                if list_key in page:
                    has_list_key = True
                    raw_items_obj = page[list_key]
                    break
            if not has_list_key or not isinstance(raw_items_obj, list):
                if "INVALID_RECORDS_FIELD" not in incomplete_reasons:
                    incomplete_reasons.append("INVALID_RECORDS_FIELD")
                break
            raw_items = raw_items_obj

            for raw_item in raw_items:
                kind, parsed_record, parsed_time = self._parse_jd_trade_record(raw_item)
                if kind == "confirmed" and parsed_record is not None:
                    if day_start <= parsed_record.executed_at < day_end:
                        by_trade_id.setdefault(parsed_record.trade_id, parsed_record)
                elif kind == "unrecognized":
                    # 明确属于其他日期的异常记录不污染目标日完整性；目标日或时间不明的异常继续标记不完整
                    if parsed_time is None or (day_start <= parsed_time < day_end):
                        skipped_unrecognized += 1
                        if "UNRECOGNIZED_RECORDS" not in incomplete_reasons:
                            incomplete_reasons.append("UNRECOGNIZED_RECORDS")

            next_cursor: str | None = None
            for cursor_key in ("lastId", "nextLastId", "cursor"):
                raw_cursor = page.get(cursor_key)
                if raw_cursor is None or isinstance(raw_cursor, bool):
                    continue
                candidate = str(raw_cursor).strip()
                if candidate:
                    next_cursor = candidate
                    break

            raw_has_more = page["hasMore"] if "hasMore" in page else page.get("hasNext")
            has_more: bool | None
            if isinstance(raw_has_more, bool):
                has_more = raw_has_more
            elif raw_has_more in (1, "1", "true", "True"):
                has_more = True
            elif raw_has_more in (0, "0", "false", "False"):
                has_more = False
            else:
                has_more = None

            if has_more is False:
                break
            # 未知终页标识但存在有效新游标时继续读取，无有效游标则标记未知终页或缺失游标
            if next_cursor is None:
                reason = "UNKNOWN_PAGINATION_END" if has_more is None else "MISSING_NEXT_CURSOR"
                if reason not in incomplete_reasons:
                    incomplete_reasons.append(reason)
                break
            if next_cursor == cursor or next_cursor in seen_cursors:
                if "DUPLICATE_CURSOR" not in incomplete_reasons:
                    incomplete_reasons.append("DUPLICATE_CURSOR")
                break
            if pages_fetched >= max_pages:
                if "PAGE_BUDGET_EXCEEDED" not in incomplete_reasons:
                    incomplete_reasons.append("PAGE_BUDGET_EXCEEDED")
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor

        sorted_trades = sorted(
            by_trade_id.values(),
            key=lambda item: (item.executed_at.astimezone(UTC), item.trade_id),
        )
        return JDSimDailyTradesResponse(
            trade_date=trade_date.isoformat(),
            trades=sorted_trades,
            is_complete=len(incomplete_reasons) == 0,
            incomplete_reasons=incomplete_reasons,
            pages_fetched=pages_fetched,
            skipped_unrecognized=skipped_unrecognized,
        )

    async def execute_jd_order(
        self,
        *,
        direction: TradeDirection,
        bank: HoldingBank | Bank | str = HoldingBank.CZB,
        grams: float | None = None,
        amount: float | None = None,
        ratio: float | None = None,
        account_type: SimAccountType | int = SimAccountType.DEFAULT,
        confirm: bool = False,
    ) -> JsonValue:
        """执行京东黄金远程模拟盘买入或卖出，强制要求显式确认并受急停保护。"""
        if not confirm:
            raise ValueError("执行京东黄金远程模拟盘下单必须显式确认（请传入 --confirm）")
        if self._execution.is_kill_switch_active():
            raise RuntimeError("系统处于人工急停状态，严禁提交京东模拟盘委托")

        if direction == TradeDirection.BUY:
            if grams is not None and amount is not None:
                raise ValueError("买入仅允许指定克重或金额之一")
            if grams is not None:
                return await self._jd_gold.trade.execute_sim_buy(
                    SimTradeUnit.GRAM,
                    bus_id=bank,
                    trade_gram=grams,
                    account_type=account_type,
                )
            if amount is not None:
                return await self._jd_gold.trade.execute_sim_buy(
                    SimTradeUnit.AMOUNT,
                    bus_id=bank,
                    trade_amount=amount,
                    account_type=account_type,
                )
            raise ValueError("京东模拟买入必须指定 --grams 或 --amount")

        if grams is not None and ratio is not None:
            raise ValueError("卖出仅允许指定克重或比例之一")
        if grams is not None:
            return await self._jd_gold.trade.execute_sim_sell(
                SimTradeUnit.GRAM,
                bus_id=bank,
                trade_gram=grams,
                account_type=account_type,
            )
        if ratio is not None:
            return await self._jd_gold.trade.execute_sim_sell(
                SimTradeUnit.RATIO,
                bus_id=bank,
                trade_ratio=ratio,
                account_type=account_type,
            )
        raise ValueError("京东模拟卖出必须指定 --grams 或 --ratio")

    async def step_jd(
        self,
        *,
        product_code: str = "GOLD_ACCUMULATION",
        trade_grams: float = 2.0,
        bank: HoldingBank | Bank | str = HoldingBank.CZB,
        account_type: SimAccountType | int = SimAccountType.DEFAULT,
        quote: QuoteRaw | None = None,
        as_of: datetime | None = None,
        auto_execute: bool = False,
    ) -> PaperStepResult:
        """执行单步京东远程模拟盘评估，并在开启 auto_execute 时自动提交京东模拟盘委托。"""
        now = as_of or self._now()
        empty_snap = AccountSnapshot(as_of=now)

        if self._execution.is_kill_switch_active():
            quote_id, pred, raw_dec, blocked_dec = self._evaluate_jd_readonly(
                product_code=product_code,
                trade_grams=trade_grams,
                quote=quote,
                as_of=now,
                snapshot=empty_snap,
                block_reason="KILL_SWITCH_ACTIVE",
            )
            return PaperStepResult(
                as_of=now,
                product_code=product_code,
                quote_id=quote_id,
                prediction=pred,
                raw_decision=raw_dec,
                approved_decision=blocked_dec,
                risk_violations=["KILL_SWITCH_ACTIVE"],
                snapshot=empty_snap,
                message=(
                    "人工急停开关已激活，已阻断京东远程模拟盘下单（已完成只读量化评估）"
                    if pred is not None
                    else "人工急停开关已激活，已阻断京东远程模拟盘评估与下单"
                ),
            )

        auth_state = await self._jd_gold.auth.auth_state_async()
        if not auth_state.is_authorized():
            quote_id, pred, raw_dec, blocked_dec = self._evaluate_jd_readonly(
                product_code=product_code,
                trade_grams=trade_grams,
                quote=quote,
                as_of=now,
                snapshot=empty_snap,
                block_reason="JD_AUTH_REQUIRED",
            )
            return PaperStepResult(
                as_of=now,
                product_code=product_code,
                quote_id=quote_id,
                prediction=pred,
                raw_decision=raw_dec,
                approved_decision=blocked_dec,
                risk_violations=["JD_AUTH_REQUIRED"],
                snapshot=empty_snap,
                message=(
                    "京东账户尚未授权或登录态已过期，仅完成只读量化评估，未执行远程下单"
                    if pred is not None
                    else "京东账户尚未授权或登录态已过期，跳过本次京东模拟盘步骤"
                ),
            )

        target_quote = quote or self._resolve_local_quote(product_code=product_code, as_of=now)
        if target_quote is None:
            return PaperStepResult(
                as_of=now,
                product_code=product_code,
                snapshot=empty_snap,
                message=f"未找到标的 {product_code} 在当前时点可用的 PIT 报价，跳过本次京东模拟盘步骤",
            )
        if self._is_quote_stale(target_quote, now):
            return PaperStepResult(
                as_of=now,
                product_code=target_quote.product_code,
                quote_id=target_quote.quote_id,
                risk_violations=["STALE_DECISION_QUOTE"],
                snapshot=empty_snap,
                message=(
                    f"报价 {target_quote.quote_id} 距决策时点 {self._quote_age_seconds(target_quote, now):.0f}s，"
                    f"超过 {self._quote_max_age_seconds:.0f}s 时效上限（疑似行情断流），跳过本次京东模拟盘步骤"
                ),
            )

        account_payload = await self._jd_gold.trade.get_or_init_sim_account(account_type=account_type)
        overview_payload = await self._jd_gold.trade.get_sim_trade_overview(account_type=account_type)
        snap = self._extract_jd_account_snapshot(
            account_payload=account_payload,
            overview_payload=overview_payload,
            bank=bank,
            mark_price=target_quote.bid_price,
            as_of=now,
        )

        with self._step_lock:
            history = self._load_history_for_quote(target_quote, as_of=now)
            basis_ref_cny = self._resolve_basis_ref_cny(now)
            model_info = self._predictor.get_model_info() or {}
            uses_bar_fusion = model_info.get("backend") == "fusion" and model_info.get("bar_feature_source") is not None
            features_by_horizon = self._strategy_eval.extract_features_for_horizons(
                quote=target_quote,
                history=history,
                as_of=now,
                basis_ref_cny=basis_ref_cny,
                skip_timesfm=uses_bar_fusion,
            )
            if (
                self._timesfm_enabled
                and not uses_bar_fusion
                and any(fs.timesfm_forecast_return is None for fs in features_by_horizon.values())
            ):
                raise RuntimeError("TimesFM 未生成有效特征，请检查模型状态与连续小时行情")

            if self._state_store is not None:
                self._jd_risk_state, _ = self._state_store.load_control_state(scope=self._jd_paper_scope)
                stored_sig = self._state_store.load_last_signal_at(scope=self._jd_paper_scope)
                if stored_sig is not None:
                    self._jd_last_signal_at = stored_sig

            jd_daily_pnl, jd_weekly_pnl = self._compute_jd_period_pnl(snap, target_quote.bid_price, now)
            rolling_dd, dd_locked = self._resolve_regime_drawdown_state(target_quote, as_of=now)
            eval_res = self._strategy_eval.evaluate_from_features(
                quote=target_quote,
                features_by_horizon=features_by_horizon,
                account=snap,
                target_buy_grams=trade_grams,
                as_of=now,
                last_signal_at=self._jd_last_signal_at,
                risk_state=self._jd_risk_state,
                daily_pnl=jd_daily_pnl,
                weekly_pnl=jd_weekly_pnl,
                apply_portfolio_exposure_gate=True,
                rolling_drawdown_pct=rolling_dd,
                drawdown_locked=dd_locked,
            )
            pred = eval_res.primary_prediction
            raw_dec = eval_res.raw_decision
            approved_dec = eval_res.approved_decision
            violations = list(eval_res.risk_violations)
            prev_risk_state = self._jd_risk_state
            self._jd_risk_state = eval_res.next_risk_state

        message = f"京东模拟盘评估完成，决策动作：{approved_dec.action.value}"
        executed = False
        if approved_dec.action in (DecisionAction.BUY, DecisionAction.SELL):
            direction = TradeDirection.BUY if approved_dec.action == DecisionAction.BUY else TradeDirection.SELL
            order_grams = round(abs(approved_dec.delta_g), 4)
            if direction == TradeDirection.SELL:
                order_grams = round(min(order_grams, snap.gold_available_g), 4)
            if not auto_execute:
                message = f"京东模拟盘建议 {direction.value} {order_grams}g（未开启自动下单，已跳过提交）"
            elif order_grams <= 0:
                message = f"京东模拟盘建议 {direction.value}，但可执行克重为 0，已跳过提交"
            elif self._execution.is_kill_switch_active():
                violations.append("KILL_SWITCH_ACTIVE")
                message = "执行前复核触发人工急停开关，已阻断京东远程模拟盘下单"
            else:
                await self.execute_jd_order(
                    direction=direction,
                    bank=bank,
                    grams=order_grams,
                    account_type=account_type,
                    confirm=True,
                )
                executed = True
                self._jd_last_signal_at = now
                message = f"京东模拟盘自动下单成功：{direction.value} {order_grams}g（银行 {bank}）"
                logger.info(
                    "京东远程模拟盘自动下单成功 direction=%s grams=%.4f bank=%s product=%s quote_id=%s",
                    direction.value,
                    order_grams,
                    bank,
                    target_quote.product_code,
                    target_quote.quote_id,
                )

        if self._state_store is not None and (executed or self._jd_risk_state != prev_risk_state):
            self._state_store.save_control_state(
                self._jd_risk_state,
                self._execution.is_kill_switch_active(),
                last_signal_at=self._jd_last_signal_at,
                scope=self._jd_paper_scope,
            )

        return PaperStepResult(
            as_of=now,
            product_code=target_quote.product_code,
            quote_id=target_quote.quote_id,
            prediction=pred,
            raw_decision=raw_dec,
            approved_decision=approved_dec,
            risk_violations=violations,
            snapshot=snap,
            message=message,
        )
