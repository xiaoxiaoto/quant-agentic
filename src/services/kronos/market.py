"""Kronos 日线时钟、数据质量及银行报价选择规则。"""

import hashlib
import json
import operator
from datetime import date, datetime, time, timedelta
from functools import cached_property
from math import isfinite
from typing import Any
from zoneinfo import ZoneInfo

from src.contracts.domains.kronos import KronosClock
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState
from src.repositories.kronos import KronosRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.quote import QuoteRepository
from src.repositories.reference_quote import ReferenceQuoteRepository
from src.services.execution.paper_trading import PaperTradingService
from src.services.market.session_calendar import SessionCalendar


class KronosMarket:
    """统一研究、回放与影子盘使用的日频输入和时钟。"""

    TZ = ZoneInfo("Asia/Shanghai")
    INPUT = "SGE-Au99.99"
    BANK = "CMBC-JCJ"
    ACCOUNT_PRODUCT = "GOLD_ACCUMULATION"

    def __init__(
        self,
        state: KronosRepository,
        bars: MarketBarRepository,
        quotes: QuoteRepository,
        references: ReferenceQuoteRepository,
        bank_calendar: SessionCalendar,
        clock: KronosClock,
        *,
        max_age: float,
        spread: float,
        max_spread: float,
    ) -> None:
        self.state = state
        self._bars = bars
        self._quotes = quotes
        self._references = references
        self._bank_calendar = bank_calendar
        self._clock = clock
        self._max_age = max_age
        self._spread = spread
        self._max_spread = max_spread

    @cached_property
    def _exchange(self) -> Any:
        import exchange_calendars

        return exchange_calendars.get_calendar("XSHG", start="2010-01-01")

    @staticmethod
    def digest(value: object) -> str:
        """在快照和交易凭证中统一使用规范化内容哈希。"""
        return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def at(self, day: date, kind: str = "freeze") -> datetime:
        """返回指定交易日的北京时间切点。"""
        return datetime.combine(day, getattr(self._clock, kind), self.TZ)

    def sessions(self, start: date, end: date) -> list[date]:
        """生成交易所交易日，现货报价仍需核验银行时段。"""
        return [stamp.date() for stamp in self._exchange.sessions_in_range(start.isoformat(), end.isoformat())]

    def next_days(self, day: date, count: int = 2) -> list[date]:
        """生成未来两个实际交易日。"""
        end = min(day + timedelta(days=35), self._exchange.last_session.date())
        start = day + timedelta(days=1)
        return self.sessions(start, end)[:count] if start <= end else []

    def capture(self, *, start: date | None = None, end: date | None = None) -> None:
        """保存上金所日棒内容版本，仓库采集时间限制历史可见性。"""
        bars = self._bars.query_klines(
            self.INPUT,
            "day",
            source="sge_daily",
            limit=None,
            start_time=self.at(start, "execution_start").replace(hour=0, minute=0) if start else None,
            end_time=datetime.combine(end, time.max, self.TZ) if end else None,
        )
        for bar in bars:
            if not (
                bar.low_price
                <= min(bar.open_price, bar.close_price)
                <= max(bar.open_price, bar.close_price)
                <= bar.high_price
            ):
                continue
            if any(value is not None and value < 0 for value in (bar.volume, bar.turnover)):
                continue
            day = date.fromisoformat(bar.trade_date)
            close = datetime.combine(day, time(15, 30), self.TZ)
            if bar.collected_at < close:
                continue
            values = [
                bar.open_price,
                bar.high_price,
                bar.low_price,
                bar.close_price,
                bar.volume or 0,
                bar.turnover or 0,
            ]
            observed = max(bar.collected_at, close, bar.available_at or close).astimezone(self.TZ)
            payload = {
                "day": day.isoformat(),
                "source": bar.source,
                "values": values,
                "missing_volume": bar.volume is None,
                "missing_amount": bar.turnover is None,
                "observed_at": observed.isoformat(),
            }
            self.state.put("bar", self.digest(payload), payload)

    def versions(self) -> dict[str, list[dict[str, Any]]]:
        """按交易日与观测时间返回不可变版本。"""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in self.state.list("bar"):
            grouped.setdefault(row["day"], []).append(row)
        for rows in grouped.values():
            rows.sort(key=operator.itemgetter("observed_at"))
        return grouped

    def input_as_of(
        self,
        versions: dict[str, list[dict[str, Any]]],
        day: date,
        as_of: datetime,
        *,
        proxy: bool,
    ) -> dict[str, Any] | None:
        """在给定时点选择可见日棒并标识研究假设。"""
        rows = versions.get(day.isoformat(), [])
        visible = [row for row in rows if datetime.fromisoformat(row["observed_at"]) <= as_of]
        if visible:
            return {**visible[-1], "available_at": visible[-1]["observed_at"], "availability": "observed"}
        if rows and proxy and self.at(day) <= as_of:
            return {**rows[0], "available_at": self.at(day).isoformat(), "availability": "proxy"}
        return None

    def quote(
        self,
        day: date,
        *,
        as_of: datetime,
        synthetic: bool,
        bank_only: bool = False,
        fresh_at: datetime | None = None,
    ) -> QuoteRaw | None:
        """按首次可见时间选择窗口内通过门禁的双边报价。"""
        start, end = self.at(day, "execution_start"), min(as_of, self.at(day, "execution_end"))
        if end < start:
            return None
        rows = [
            *self._quotes.query_pit_series(start, end, end, self.BANK, exclude_synthetic=True),
            *self._quotes.query_pit_series(start, end, end, self.ACCOUNT_PRODUCT, exclude_synthetic=not synthetic),
        ]
        candidates = [
            row
            for row in rows
            if row.product_code == self.BANK
            or row.is_synthetic
            and row.source_id == f"SYNTHETIC_{self.BANK}"
            or row.source_id == self.BANK
        ]
        if synthetic and not bank_only:
            for ref in self._references.query_series(
                self.BANK, start_time=start, end_time=end, limit=None, valid_only=True
            ):
                if ref.quote_at is not None and ref.available_at is not None and ref.unit == "CNY/g":
                    candidates.append(
                        PaperTradingService.build_synthetic_quote(
                            ref,
                            product_code=self.ACCOUNT_PRODUCT,
                            spread_pct=self._spread,
                        ).model_copy(update={"available_at": ref.available_at})
                    )
        return next(
            (
                row
                for row in sorted(candidates, key=self.visible)
                if (not bank_only or not row.is_synthetic)
                and row.available_at is not None
                and (fresh_at is None or 0 <= (fresh_at - row.quote_at).total_seconds() <= self._max_age)
                and start <= self.visible(row) <= end
                and self._bank_calendar.is_trading_time(self.visible(row))
                and row.is_tradable
                and row.quality_state == DataQualityState.NORMAL
                and 0 <= (self.visible(row) - row.quote_at).total_seconds() <= self._max_age
                and all(isfinite(value) for value in (row.bid_price, row.ask_price))
                and 0 < row.bid_price <= row.ask_price
                and (row.ask_price - row.bid_price) / ((row.bid_price + row.ask_price) / 2) <= self._max_spread
            ),
            None,
        )

    @staticmethod
    def visible(quote: QuoteRaw) -> datetime:
        """返回报价事件、接收和可用时间中的最晚时点。"""
        return max(quote.quote_at, quote.received_at, quote.available_at or quote.received_at)
