"""国际黄金冻结盘段窗口与多市场交易日历对齐引擎。

按上海（Asia/Shanghai）、伦敦（Europe/London）、纽约（America/New_York）本地时间
定义冻结的研究盘段窗口，并统一换算至 UTC 对齐；自动处理夏令时（DST）、跨午夜、
国际盘每日维护切日与周末休市、显式欧盘/美盘重叠标记、上金所 Au99.99 交易日与日夜盘对齐，
以及银行积存金可交易时段对齐。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import ClassVar
from zoneinfo import ZoneInfo

from src.commons.logging import LogManager
from src.contracts.domains.product import SessionConfig
from src.contracts.domains.session import (
    SessionBarClassification,
    SessionWindowInstance,
    SessionWindowSpec,
    SgeSessionWindow,
)
from src.contracts.enums.trading import SessionMode, TradingSession
from src.services.market.session_calendar import SessionCalendar

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class MarketSessionEngine:
    """多盘段 UTC 对齐与跨市场交易时段分类引擎。"""

    _SHANGHAI_TZ: ClassVar[ZoneInfo] = ZoneInfo("Asia/Shanghai")
    _NEW_YORK_TZ: ClassVar[ZoneInfo] = ZoneInfo("America/New_York")
    _DEFAULT_SPECS: ClassVar[tuple[SessionWindowSpec, ...]] = (
        SessionWindowSpec(
            session=TradingSession.ASIA,
            timezone="Asia/Shanghai",
            start_hour=8,
            start_minute=0,
            end_hour=16,
            end_minute=0,
            version="v1_20261206",
        ),
        SessionWindowSpec(
            session=TradingSession.EUROPE,
            timezone="Europe/London",
            start_hour=8,
            start_minute=0,
            end_hour=16,
            end_minute=30,
            version="v1_20261206",
        ),
        SessionWindowSpec(
            session=TradingSession.US,
            timezone="America/New_York",
            start_hour=8,
            start_minute=0,
            end_hour=17,
            end_minute=0,
            version="v1_20261206",
        ),
    )
    _SGE_MORNING_START: ClassVar[time] = time(9, 0)
    _SGE_MORNING_END: ClassVar[time] = time(11, 30)
    _SGE_AFTERNOON_START: ClassVar[time] = time(13, 30)
    _SGE_AFTERNOON_END: ClassVar[time] = time(15, 30)
    _SGE_NIGHT_START: ClassVar[time] = time(20, 0)
    _SGE_NIGHT_END: ClassVar[time] = time(2, 30)
    _FX_ROLLOVER_START: ClassVar[time] = time(17, 0)
    _FX_ROLLOVER_END: ClassVar[time] = time(18, 0)

    FROZEN_SPEC_VERSION: ClassVar[str] = "v1_20261206"

    def __init__(
        self,
        *,
        specs: Mapping[TradingSession, SessionWindowSpec] | None = None,
        market_holidays: Sequence[date] | None = None,
        sge_holidays: Sequence[date] | None = None,
        bank_session_config: SessionConfig | None = None,
        bank_holidays: Sequence[date] | None = None,
    ) -> None:
        if specs is not None:
            self._specs: dict[TradingSession, SessionWindowSpec] = dict(specs)
        else:
            self._specs = {spec.session: spec for spec in self._DEFAULT_SPECS}
        self._tz_cache: dict[str, ZoneInfo] = {spec.timezone: ZoneInfo(spec.timezone) for spec in self._specs.values()}
        self._market_holidays: set[date] = set(market_holidays or ())
        self._sge_holidays: set[date] = set(sge_holidays or ())
        self._bank_calendar = SessionCalendar(
            config=bank_session_config,
            holidays=list(bank_holidays) if bank_holidays is not None else None,
        )

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """将时间规范化为带时区的 UTC 时间，无时区时间默认按 UTC 解释。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    def _get_tz(self, tz_name: str) -> ZoneInfo:
        """按时区名称获取缓存的 ZoneInfo 实例。"""
        tz = self._tz_cache.get(tz_name)
        if tz is None:
            tz = ZoneInfo(tz_name)
            self._tz_cache[tz_name] = tz
        return tz

    def _is_weekday_open(self, local_date: date) -> bool:
        """判断本地日期是否为非休市工作日（周一至周五且不在国际盘节假日中）。"""
        return local_date.weekday() < 5 and local_date not in self._market_holidays

    def _resolve_local_window_utc(
        self,
        spec: SessionWindowSpec,
        session_date: date,
    ) -> SessionWindowInstance:
        """将指定本地日期的盘段窗口转换为 UTC 半开区间，自动支持夏令时与跨午夜。"""
        tz = self._get_tz(spec.timezone)
        start_local = datetime(
            session_date.year,
            session_date.month,
            session_date.day,
            spec.start_hour,
            spec.start_minute,
            tzinfo=tz,
        )
        crosses_midnight = (spec.end_hour, spec.end_minute) <= (spec.start_hour, spec.start_minute)
        end_date = session_date + timedelta(days=1) if crosses_midnight else session_date
        end_local = datetime(
            end_date.year,
            end_date.month,
            end_date.day,
            spec.end_hour,
            spec.end_minute,
            tzinfo=tz,
        )
        return SessionWindowInstance(
            session=spec.session,
            session_date=session_date,
            start_utc=start_local.astimezone(UTC),
            end_utc=end_local.astimezone(UTC),
            timezone=spec.timezone,
        )

    def _is_sge_business_day(self, day: date) -> bool:
        """判断日期是否为上海黄金交易所工作日。"""
        return day.weekday() < 5 and day not in self._sge_holidays

    def _next_sge_trade_date(self, after_day: date) -> date:
        """返回给定日期之后的下一个上金所交易日。"""
        candidate = after_day + timedelta(days=1)
        while not self._is_sge_business_day(candidate):
            candidate += timedelta(days=1)
        return candidate

    def _sge_night_session_active_for_evening(self, evening_date: date) -> bool:
        """判断指定自然日当晚 20:00 是否开启上金所夜盘。

        上金所规则：工作日 20:00 开启夜盘（周五夜盘延至周六 02:30 并归属下周一交易日）；
        若当晚或下一自然工作日为法定节假日，则当晚不开夜盘。
        """
        if not self._is_sge_business_day(evening_date):
            return False
        next_weekday = evening_date + timedelta(days=1)
        while next_weekday.weekday() >= 5:
            next_weekday += timedelta(days=1)
        return next_weekday not in self._sge_holidays

    def frozen_specs(self) -> dict[TradingSession, SessionWindowSpec]:
        """返回当前冻结盘段窗口规范副本。"""
        return dict(self._specs)

    def spec_version(self) -> str:
        """返回冻结盘段窗口规范版本号。"""
        return self.FROZEN_SPEC_VERSION

    def is_maintenance_or_closed(self, dt: datetime) -> bool:
        """判断 UTC 时刻是否处于国际黄金休市、周末闭市或每日维护切日时段。

        按纽约时间（America/New_York）日历对齐国际现货黄金市场：
        - 每日维护切日：周一至周四 17:00–18:00（纽约时间）
        - 周末休市：周五 17:00 至周日 18:00（纽约时间）
        - 登记的国际盘节假日全天休市
        """
        ts_utc = self._to_utc(dt)
        ny_local = ts_utc.astimezone(self._NEW_YORK_TZ)
        if ny_local.date() in self._market_holidays:
            return True
        wd = ny_local.weekday()
        t = ny_local.time()
        if wd == 5:  # 周六全天休市
            return True
        if wd == 6:  # 周日 18:00 之前休市
            return t < self._FX_ROLLOVER_END
        if wd == 4 and t >= self._FX_ROLLOVER_START:  # 周五 17:00 起进入周末休市
            return True
        # 周一至周四 17:00–18:00 纽约时间每日维护切日窗口
        return self._FX_ROLLOVER_START <= t < self._FX_ROLLOVER_END

    def is_bank_tradable(self, dt: datetime) -> bool:
        """判断指定时刻是否处于银行积存金可交易时段。"""
        return self._bank_calendar.is_trading_time(dt)

    def classify_sge_session(self, dt: datetime) -> SgeSessionWindow:
        """按上海黄金交易所 Au99.99 日历返回交易日归属与日/夜盘时段。"""
        ts_utc = self._to_utc(dt)
        sh_local = ts_utc.astimezone(self._SHANGHAI_TZ)
        local_day = sh_local.date()
        local_t = sh_local.time()

        # 1. 凌晨 00:00–02:30 属于前一日晚间开启的夜盘后半段
        if local_t < self._SGE_NIGHT_END:
            prev_day = local_day - timedelta(days=1)
            if self._sge_night_session_active_for_evening(prev_day):
                start_utc = datetime.combine(prev_day, self._SGE_NIGHT_START, tzinfo=self._SHANGHAI_TZ).astimezone(UTC)
                end_utc = datetime.combine(local_day, self._SGE_NIGHT_END, tzinfo=self._SHANGHAI_TZ).astimezone(UTC)
                return SgeSessionWindow(
                    trade_date=self._next_sge_trade_date(prev_day),
                    session_type="night",
                    is_tradable=True,
                    window_start_utc=start_utc,
                    window_end_utc=end_utc,
                )

        # 2. 日盘早盘 09:00–11:30 与日盘午盘 13:30–15:30
        if self._is_sge_business_day(local_day):
            if self._SGE_MORNING_START <= local_t < self._SGE_MORNING_END:
                start_utc = datetime.combine(local_day, self._SGE_MORNING_START, tzinfo=self._SHANGHAI_TZ).astimezone(
                    UTC
                )
                end_utc = datetime.combine(local_day, self._SGE_MORNING_END, tzinfo=self._SHANGHAI_TZ).astimezone(UTC)
                return SgeSessionWindow(
                    trade_date=local_day,
                    session_type="day_morning",
                    is_tradable=True,
                    window_start_utc=start_utc,
                    window_end_utc=end_utc,
                )
            if self._SGE_AFTERNOON_START <= local_t < self._SGE_AFTERNOON_END:
                start_utc = datetime.combine(local_day, self._SGE_AFTERNOON_START, tzinfo=self._SHANGHAI_TZ).astimezone(
                    UTC
                )
                end_utc = datetime.combine(local_day, self._SGE_AFTERNOON_END, tzinfo=self._SHANGHAI_TZ).astimezone(UTC)
                return SgeSessionWindow(
                    trade_date=local_day,
                    session_type="day_afternoon",
                    is_tradable=True,
                    window_start_utc=start_utc,
                    window_end_utc=end_utc,
                )

        # 3. 晚间 20:00–24:00 夜盘前半段（归属下一上金所交易日）
        if local_t >= self._SGE_NIGHT_START and self._sge_night_session_active_for_evening(local_day):
            start_utc = datetime.combine(local_day, self._SGE_NIGHT_START, tzinfo=self._SHANGHAI_TZ).astimezone(UTC)
            end_utc = datetime.combine(
                local_day + timedelta(days=1),
                self._SGE_NIGHT_END,
                tzinfo=self._SHANGHAI_TZ,
            ).astimezone(UTC)
            return SgeSessionWindow(
                trade_date=self._next_sge_trade_date(local_day),
                session_type="night",
                is_tradable=True,
                window_start_utc=start_utc,
                window_end_utc=end_utc,
            )

        # 4. 休市时段：归属当日（若当日为交易日且未过 15:30）或下一交易日
        if self._is_sge_business_day(local_day) and local_t < self._SGE_AFTERNOON_END:
            ref_trade_date = local_day
        else:
            ref_trade_date = self._next_sge_trade_date(local_day)
        return SgeSessionWindow(
            trade_date=ref_trade_date,
            session_type="closed",
            is_tradable=False,
            window_start_utc=None,
            window_end_utc=None,
        )

    def current_session_window(
        self,
        session: TradingSession,
        as_of: datetime,
    ) -> SessionWindowInstance | None:
        """若 as_of 处于指定盘段窗口内则返回该窗口 UTC 实例，否则返回 None。"""
        ts_utc = self._to_utc(as_of)
        if self.is_maintenance_or_closed(ts_utc):
            return None
        spec = self._specs[session]
        tz = self._get_tz(spec.timezone)
        local_date = ts_utc.astimezone(tz).date()
        # 同时检查当日与前一日，兼容跨午夜及夏令时切换边界
        for candidate_date in (local_date - timedelta(days=1), local_date):
            if not self._is_weekday_open(candidate_date):
                continue
            window = self._resolve_local_window_utc(spec, candidate_date)
            if window.start_utc <= ts_utc < window.end_utc:
                return window
        return None

    def latest_completed_session_window(
        self,
        session: TradingSession,
        as_of: datetime,
    ) -> SessionWindowInstance:
        """返回在 as_of 时点之前已完全结束（end_utc <= as_of）的最近一次盘段窗口。"""
        ts_utc = self._to_utc(as_of)
        spec = self._specs[session]
        tz = self._get_tz(spec.timezone)
        probe_date = ts_utc.astimezone(tz).date() + timedelta(days=1)
        for _ in range(30):
            if self._is_weekday_open(probe_date):
                window = self._resolve_local_window_utc(spec, probe_date)
                if window.end_utc <= ts_utc:
                    return window
            probe_date -= timedelta(days=1)
        raise RuntimeError(f"无法在 30 天内定位已完结的 {session.value} 盘段窗口")

    def classify(self, dt: datetime) -> SessionBarClassification:
        """对指定时刻进行国际盘段、欧盘/美盘重叠、休市维护、上金所与银行可交易性综合分类。"""
        ts_utc = self._to_utc(dt)
        maintenance_or_closed = self.is_maintenance_or_closed(ts_utc)
        active: list[TradingSession] = []
        windows: dict[TradingSession, SessionWindowInstance] = {}

        if not maintenance_or_closed:
            for session in (TradingSession.ASIA, TradingSession.EUROPE, TradingSession.US):
                window = self.current_session_window(session, ts_utc)
                if window is not None:
                    active.append(session)
                    windows[session] = window

        is_asia = TradingSession.ASIA in windows
        is_europe = TradingSession.EUROPE in windows
        is_us = TradingSession.US in windows
        is_overlap = is_europe and is_us
        primary: TradingSession | None = active[0] if active else None

        return SessionBarClassification(
            timestamp_utc=ts_utc,
            active_sessions=tuple(active),
            primary_session=primary,
            is_asia=is_asia,
            is_europe=is_europe,
            is_us=is_us,
            is_eu_us_overlap=is_overlap,
            is_maintenance_or_closed=maintenance_or_closed,
            is_bank_tradable=self.is_bank_tradable(ts_utc),
            sge_session=self.classify_sge_session(ts_utc),
            session_windows=windows,
        )

    def is_entry_allowed(
        self,
        dt: datetime,
        mode: SessionMode,
        *,
        require_bank_tradable: bool = False,
    ) -> bool:
        """判断给定决策时点在指定盘型模式下是否允许产生入场信号。"""
        info = self.classify(dt)
        if info.is_maintenance_or_closed:
            return False
        if require_bank_tradable and not info.is_bank_tradable:
            return False
        if mode == SessionMode.ASIA:
            return info.is_asia
        if mode == SessionMode.EUROPE:
            return info.is_europe
        if mode == SessionMode.US:
            return info.is_us
        # 融合模式取三盘窗口并集
        return info.is_asia or info.is_europe or info.is_us

    def deduplicate_decision_timestamps(self, timestamps: Sequence[datetime]) -> list[datetime]:
        """按 UTC 时间戳去重并保持首次出现顺序，确保欧盘/美盘重叠时点仅处理一次。"""
        seen: set[datetime] = set()
        deduped: list[datetime] = []
        for ts in timestamps:
            ts_utc = self._to_utc(ts)
            if ts_utc not in seen:
                seen.add(ts_utc)
                deduped.append(ts_utc)
        return deduped
