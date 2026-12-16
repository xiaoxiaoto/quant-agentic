"""多周期 K 线与分时行情后台定时采集服务。"""

import asyncio
from contextlib import suppress
from datetime import UTC, datetime, time, timedelta
from math import isfinite
from time import monotonic
from typing import ClassVar
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from src.clients.external_bars import ExternalBarClient
from src.clients.jd_gold import JDGoldError
from src.clients.macro_bars import MacroBarClient
from src.commons.logging import LogManager
from src.contracts.domains.market_bar import (
    MACRO_DAILY_PRODUCTS,
    SGE_AU9999_PRODUCT,
    SGE_MERGED_SOURCE,
    XAUUSD_MERGED_SOURCE,
    XAUUSD_PRODUCT,
    KLineBar,
    MarketBarCollectorStatus,
    TimeSharingPoint,
)
from src.contracts.domains.reference_quote import ReferenceProductCatalog
from src.contracts.enums.jd_gold import IndexSymbol, KLineType, TimeSharingType
from src.contracts.exceptions import StorageError
from src.repositories.database import SQLiteDatabase
from src.repositories.market_bar import MarketBarRepository
from src.services.jd_gold.gateway import JDGoldGateway
from src.services.market.external_bars import ExternalBarSync
from src.services.market.sge_merge import SgeAu9999BarMerge
from src.services.market.xauusd_merge import XauusdBarMerge

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class MarketBarCollector:
    """定时采集公开多品种日/周/月 K 线与授权多周期 K 线、分时走势。"""

    _PUBLIC_KLINE_INTERVALS: ClassVar[frozenset[str]] = frozenset(
        {
            KLineType.DAY.value,
            KLineType.WEEK.value,
            KLineType.MONTH.value,
        }
    )
    _SLOW_INTERVAL_REFRESH_SECONDS: ClassVar[dict[str, float]] = {
        KLineType.DAY.value: 600.0,
        KLineType.WEEK.value: 1800.0,
        KLineType.MONTH.value: 1800.0,
        KLineType.YEAR.value: 1800.0,
    }
    _SGE_EASTMONEY_REFRESH_SECONDS: ClassVar[dict[str, float]] = {
        KLineType.M1.value: 60.0,
        KLineType.M5.value: 300.0,
        KLineType.M15.value: 900.0,
        KLineType.M30.value: 1800.0,
        KLineType.M60.value: 3600.0,
    }
    _CROSS_MARKET_DAILY_REFRESH_SECONDS: ClassVar[float] = 3600.0
    _CROSS_MARKET_FX678_PRODUCTS: ClassVar[tuple[str, ...]] = (
        "WG-XAUUSD",
        "COMEX-GC",
        "SHFE-AU0",
        "SGE-Au(T+D)",
    )
    _SIM_PRODUCT_CODE: ClassVar[str] = IndexSymbol.JDAU.value
    _SHANGHAI_TZ: ClassVar[ZoneInfo] = ZoneInfo("Asia/Shanghai")
    _NEW_YORK_TZ: ClassVar[ZoneInfo] = ZoneInfo("America/New_York")
    _INTERVAL_DELTAS: ClassVar[dict[str, timedelta]] = {
        KLineType.M1.value: timedelta(minutes=1),
        KLineType.M5.value: timedelta(minutes=5),
        KLineType.M15.value: timedelta(minutes=15),
        KLineType.M30.value: timedelta(minutes=30),
        KLineType.M60.value: timedelta(hours=1),
        KLineType.DAY.value: timedelta(days=1),
        KLineType.WEEK.value: timedelta(days=7),
        KLineType.MONTH.value: timedelta(days=31),
        KLineType.YEAR.value: timedelta(days=366),
    }

    def __init__(
        self,
        gateway: JDGoldGateway,
        repository: MarketBarRepository,
        *,
        enabled: bool,
        interval_seconds: float,
        kline_products: tuple[str, ...],
        kline_intervals: tuple[str, ...],
        timesharing_intervals: tuple[str, ...],
        external_bar_client: ExternalBarClient | None = None,
        macro_bar_client: MacroBarClient | None = None,
        sync_cross_market_daily: bool = False,
    ) -> None:
        if not kline_products or len(set(kline_products)) != len(kline_products):
            raise ValueError("K 线采集品种列表不能为空或重复")
        for code in kline_products:
            ReferenceProductCatalog.get(code)
        if not kline_intervals or len(set(kline_intervals)) != len(kline_intervals):
            raise ValueError("K 线采集周期列表不能为空或重复")
        valid_klines = {item.value for item in KLineType}
        for interval in kline_intervals:
            if interval not in valid_klines:
                raise ValueError(f"不支持的 K 线周期：{interval}")
        if not timesharing_intervals or len(set(timesharing_intervals)) != len(timesharing_intervals):
            raise ValueError("分时采集颗粒度列表不能为空或重复")
        valid_ts = {item.value for item in TimeSharingType}
        for gran in timesharing_intervals:
            if gran not in valid_ts:
                raise ValueError(f"不支持的分时颗粒度：{gran}")

        self._gateway = gateway
        self._repository = repository
        self._external_bar_client = external_bar_client
        self._macro_bar_client = macro_bar_client
        self._sync_cross_market_daily = sync_cross_market_daily
        self._enabled = enabled
        self._interval = interval_seconds
        self._kline_products = kline_products
        self._kline_intervals = kline_intervals
        self._timesharing_intervals = timesharing_intervals
        self._semaphore = asyncio.Semaphore(3)
        self._collect_lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._last_task_success: dict[tuple[str, str, str], float] = {}
        self._state = MarketBarCollectorStatus(
            enabled=enabled,
            running=False,
            interval_seconds=interval_seconds,
            kline_bars_saved=0,
            timesharing_points_saved=0,
            failures=0,
            last_attempt_at=None,
            last_success_at=None,
            last_error=None,
            auth_available=False,
        )

    @staticmethod
    def _to_float(value: object) -> float | None:
        if value is None or isinstance(value, bool) or value in ("", "--"):
            return None
        if isinstance(value, (int, float)):
            parsed = float(value)
        elif isinstance(value, str):
            try:
                parsed = float(value)
            except ValueError:
                return None
        else:
            return None
        return parsed if isfinite(parsed) else None

    @classmethod
    def _parse_datetime(cls, value: object) -> datetime | None:
        if value is None or isinstance(value, bool) or value in ("", "--"):
            return None
        if isinstance(value, (int, str)):
            digits = str(value).strip()
            if digits.isdigit() and len(digits) in (10, 13):
                try:
                    return datetime.fromtimestamp(int(digits) / (1000 if len(digits) == 13 else 1), UTC)
                except (ValueError, OverflowError, OSError):
                    return None
        if isinstance(value, str):
            text = value.strip()
            try:
                parsed = datetime.fromisoformat(text)
            except ValueError:
                return None
            return parsed.replace(tzinfo=cls._SHANGHAI_TZ) if parsed.tzinfo is None else parsed
        return None

    @classmethod
    def _infer_available_at(cls, product_code: str, interval: str, bar_time: datetime) -> datetime:
        """根据品种与周期推算 K 线收盘后的 PIT 可用时刻，避免盘中未收盘柱提前可见。"""
        if interval == KLineType.DAY.value and product_code == XAUUSD_PRODUCT:
            local_date = bar_time.astimezone(cls._SHANGHAI_TZ).date()
            return datetime.combine(local_date, time(17, 0), cls._NEW_YORK_TZ).astimezone(UTC)
        if interval == KLineType.MONTH.value:
            local = bar_time.astimezone(cls._SHANGHAI_TZ)
            next_year = local.year + (1 if local.month == 12 else 0)
            next_month = 1 if local.month == 12 else local.month + 1
            return datetime(next_year, next_month, 1, 0, 0, tzinfo=cls._SHANGHAI_TZ).astimezone(UTC)
        if interval == KLineType.YEAR.value:
            local = bar_time.astimezone(cls._SHANGHAI_TZ)
            return datetime(local.year + 1, 1, 1, 0, 0, tzinfo=cls._SHANGHAI_TZ).astimezone(UTC)
        bar_utc = bar_time.astimezone(UTC) if bar_time.tzinfo is not None else bar_time.replace(tzinfo=UTC)
        return bar_utc + cls._INTERVAL_DELTAS.get(interval, timedelta(days=1))

    @classmethod
    def _parse_public_kline(
        cls,
        payload: object,
        *,
        product_code: str,
        interval: str,
        collected_at: datetime,
    ) -> list[KLineBar]:
        if not isinstance(payload, dict):
            raise ValueError("公开 K 线响应结构无效")
        raw_list = payload.get("kLineDtoList")
        if raw_list is None:
            return []
        if not isinstance(raw_list, list):
            raise ValueError("公开 K 线列表字段无效")
        bars: list[KLineBar] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            raw_date = item.get("date")
            bar_time = cls._parse_datetime(raw_date)
            open_p = cls._to_float(item.get("open"))
            high_p = cls._to_float(item.get("high"))
            low_p = cls._to_float(item.get("low"))
            close_p = cls._to_float(item.get("close"))
            if bar_time is None or open_p is None or high_p is None or low_p is None or close_p is None:
                continue
            raw_date_str = str(raw_date).strip() if isinstance(raw_date, str) else ""
            if len(raw_date_str) >= 10 and raw_date_str[4:5] == "-" and raw_date_str[7:8] == "-":
                trade_date = raw_date_str[:10]
            else:
                trade_date = bar_time.astimezone(cls._SHANGHAI_TZ).strftime("%Y-%m-%d")
            try:
                bars.append(
                    KLineBar(
                        product_code=product_code,
                        interval=interval,
                        source="jd_public_kline",
                        bar_time=bar_time,
                        trade_date=trade_date,
                        open_price=open_p,
                        high_price=high_p,
                        low_price=low_p,
                        close_price=close_p,
                        volume=cls._to_float(item.get("volume")),
                        collected_at=collected_at,
                        available_at=cls._infer_available_at(product_code, interval, bar_time),
                    )
                )
            except ValidationError:
                continue
        return bars

    @classmethod
    def _parse_sim_kline(
        cls,
        payload: object,
        *,
        product_code: str,
        interval: str,
        collected_at: datetime,
    ) -> list[KLineBar]:
        if not isinstance(payload, dict):
            raise ValueError("模拟 K 线响应结构无效")
        raw_list = payload.get("items")
        if raw_list is None:
            return []
        if not isinstance(raw_list, list):
            raise ValueError("模拟 K 线列表字段无效")
        bars: list[KLineBar] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            bar_time = cls._parse_datetime(item.get("tradeTime") or item.get("tradeDate"))
            open_p = cls._to_float(item.get("openPrice"))
            high_p = cls._to_float(item.get("highPrice"))
            low_p = cls._to_float(item.get("lowPrice"))
            close_p = cls._to_float(item.get("closePrice"))
            if bar_time is None or open_p is None or high_p is None or low_p is None or close_p is None:
                continue
            raw_trade_date = item.get("tradeDate")
            trade_date = (
                str(raw_trade_date).strip()[:10]
                if isinstance(raw_trade_date, str) and raw_trade_date.strip()
                else bar_time.astimezone(cls._SHANGHAI_TZ).strftime("%Y-%m-%d")
            )
            try:
                bars.append(
                    KLineBar(
                        product_code=product_code,
                        interval=interval,
                        source="jd_sim_kline",
                        bar_time=bar_time,
                        trade_date=trade_date,
                        open_price=open_p,
                        high_price=high_p,
                        low_price=low_p,
                        close_price=close_p,
                        pre_close=cls._to_float(item.get("preClose")),
                        volume=cls._to_float(item.get("volume")),
                        turnover=cls._to_float(item.get("turnover")),
                        collected_at=collected_at,
                        available_at=cls._infer_available_at(product_code, interval, bar_time),
                    )
                )
            except ValidationError:
                continue
        return bars

    @classmethod
    def _parse_sim_time_sharing(
        cls,
        payload: object,
        *,
        product_code: str,
        granularity: str,
        collected_at: datetime,
    ) -> list[TimeSharingPoint]:
        if not isinstance(payload, dict):
            raise ValueError("分时走势响应结构无效")
        raw_list = payload.get("items")
        if raw_list is None:
            return []
        if not isinstance(raw_list, list):
            raise ValueError("分时走势列表字段无效")
        points: list[TimeSharingPoint] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            trade_time = cls._parse_datetime(item.get("tradeTime"))
            last_price = cls._to_float(item.get("lastPrice"))
            if trade_time is None or last_price is None:
                continue
            raw_show = item.get("showTime")
            show_time = (
                raw_show.strip()
                if isinstance(raw_show, str) and raw_show.strip()
                else trade_time.astimezone(cls._SHANGHAI_TZ).strftime("%H:%M")
            )
            try:
                points.append(
                    TimeSharingPoint(
                        product_code=product_code,
                        granularity=granularity,
                        source="jd_sim_time_sharing",
                        trade_time=trade_time,
                        show_time=show_time,
                        last_price=last_price,
                        pre_close=cls._to_float(item.get("preClose")),
                        change_percent=cls._to_float(item.get("changePercent")),
                        trade_volume=cls._to_float(item.get("tradeVolume")),
                        total_volume=cls._to_float(item.get("totalVolume")),
                        turnover=cls._to_float(item.get("turnover")),
                        collected_at=collected_at,
                    )
                )
            except ValidationError:
                continue
        return points

    async def _save_klines_async(self, bars: list[KLineBar]) -> int:
        if not bars:
            return 0
        return await SQLiteDatabase.run_shielded_write(self._repository.save_klines, bars)

    async def _save_time_sharing_async(self, points: list[TimeSharingPoint]) -> int:
        if not points:
            return 0
        return await SQLiteDatabase.run_shielded_write(self._repository.save_time_sharing, points)

    def _is_due(self, task_key: tuple[str, str, str], interval: str, *, force: bool, now_mono: float) -> bool:
        """判断指定采集任务是否到达刷新周期；慢变周期及外部源按各自节奏分频采集。"""
        if force:
            return True
        if task_key[0] in ("sge_eastmoney", "sge_fx678"):
            min_refresh = self._SGE_EASTMONEY_REFRESH_SECONDS.get(interval, 60.0)
        elif task_key[0] in ("fx678_gold", "macro_daily"):
            min_refresh = self._CROSS_MARKET_DAILY_REFRESH_SECONDS
        else:
            min_refresh = self._SLOW_INTERVAL_REFRESH_SECONDS.get(interval, 0.0)
        if min_refresh <= 0:
            return True
        last_ok = self._last_task_success.get(task_key)
        return last_ok is None or (now_mono - last_ok) >= min_refresh

    async def _collect_public_kline(
        self, product_code: str, interval: str
    ) -> tuple[tuple[str, str, str], int, str | None]:
        task_key = ("jd_public_kline", product_code, interval)
        try:
            async with self._semaphore:
                payload = await self._gateway.market.get_stock_kline(product_code, k_type=interval)
            bars = self._parse_public_kline(
                payload,
                product_code=product_code,
                interval=interval,
                collected_at=datetime.now(UTC),
            )
            return task_key, await self._save_klines_async(bars), None
        except (JDGoldError, ValueError, OSError, StorageError) as exc:
            err = (
                str(exc)
                if isinstance(exc, JDGoldError)
                else ("公开 K 线字段校验失败" if isinstance(exc, ValueError) else "K 线存储失败")
            )
            return task_key, 0, f"{product_code}/{interval}: {err}"

    async def _collect_sim_kline(self, interval: str) -> tuple[tuple[str, str, str], int, str | None]:
        task_key = ("jd_sim_kline", self._SIM_PRODUCT_CODE, interval)
        try:
            async with self._semaphore:
                payload = await self._gateway.trade.get_sim_kline(self._SIM_PRODUCT_CODE, k_type=interval)
            bars = self._parse_sim_kline(
                payload,
                product_code=self._SIM_PRODUCT_CODE,
                interval=interval,
                collected_at=datetime.now(UTC),
            )
            return task_key, await self._save_klines_async(bars), None
        except (JDGoldError, ValueError, OSError, StorageError) as exc:
            err = (
                str(exc)
                if isinstance(exc, JDGoldError)
                else ("模拟 K 线字段校验失败" if isinstance(exc, ValueError) else "K 线存储失败")
            )
            return task_key, 0, f"{self._SIM_PRODUCT_CODE}/sim-{interval}: {err}"

    async def _collect_sim_time_sharing(self, granularity: str) -> tuple[tuple[str, str, str], int, str | None]:
        task_key = ("jd_sim_time_sharing", self._SIM_PRODUCT_CODE, granularity)
        try:
            async with self._semaphore:
                payload = await self._gateway.trade.get_sim_time_sharing(self._SIM_PRODUCT_CODE, type_=granularity)
            points = self._parse_sim_time_sharing(
                payload,
                product_code=self._SIM_PRODUCT_CODE,
                granularity=granularity,
                collected_at=datetime.now(UTC),
            )
            return task_key, await self._save_time_sharing_async(points), None
        except (JDGoldError, ValueError, OSError, StorageError) as exc:
            err = (
                str(exc)
                if isinstance(exc, JDGoldError)
                else ("分时走势字段校验失败" if isinstance(exc, ValueError) else "分时存储失败")
            )
            return task_key, 0, f"{self._SIM_PRODUCT_CODE}/ts-{granularity}: {err}"

    async def _collect_sge_eastmoney(self, intervals: list[str]) -> list[tuple[tuple[str, str, str], int, str | None]]:
        """在受保护线程中串行增量同步东方财富 Au99.99 分钟线，避免并发突刺触发限流。"""
        if self._external_bar_client is None or not intervals:
            return []
        sync = ExternalBarSync(self._repository, self._external_bar_client)
        reports = await SQLiteDatabase.run_shielded_write(sync.sync_sge_eastmoney, intervals)
        results: list[tuple[tuple[str, str, str], int, str | None]] = []
        for interval in intervals:
            task_key = ("sge_eastmoney", SGE_AU9999_PRODUCT, interval)
            report = reports.get(f"sge_eastmoney/{interval}")
            if report is None:
                results.append((task_key, 0, f"{SGE_AU9999_PRODUCT}/sge_eastmoney-{interval}: 同步结果缺失"))
            elif report.error is not None:
                results.append((task_key, 0, f"{SGE_AU9999_PRODUCT}/sge_eastmoney-{interval}: {report.error}"))
            else:
                results.append((task_key, sum(report.written.values()), None))
        return results

    async def _collect_sge_fx678(self, intervals: list[str]) -> list[tuple[tuple[str, str, str], int, str | None]]:
        """在受保护线程中串行增量同步汇通财经 Au99.99 分钟线。"""
        if self._external_bar_client is None or not intervals:
            return []
        sync = ExternalBarSync(self._repository, self._external_bar_client)
        reports = await SQLiteDatabase.run_shielded_write(sync.sync_sge_fx678, intervals)
        results: list[tuple[tuple[str, str, str], int, str | None]] = []
        for interval in intervals:
            task_key = ("sge_fx678", SGE_AU9999_PRODUCT, interval)
            report = reports.get(f"sge_fx678/{interval}")
            if report is None:
                results.append((task_key, 0, f"{SGE_AU9999_PRODUCT}/sge_fx678-{interval}: 同步结果缺失"))
            elif report.error is not None:
                results.append((task_key, 0, f"{SGE_AU9999_PRODUCT}/sge_fx678-{interval}: {report.error}"))
            else:
                results.append((task_key, sum(report.written.values()), None))
        return results

    async def _collect_cross_market_fx678_daily(self) -> list[tuple[tuple[str, str, str], int, str | None]]:
        """在受保护线程中增量同步跨市场波段因子所需的 4 条汇通财经黄金日线。"""
        if self._external_bar_client is None:
            return []
        sync = ExternalBarSync(self._repository, self._external_bar_client)
        reports = await SQLiteDatabase.run_shielded_write(
            sync.sync_fx678_gold,
            self._CROSS_MARKET_FX678_PRODUCTS,
            (KLineType.DAY.value,),
        )
        results: list[tuple[tuple[str, str, str], int, str | None]] = []
        for product in self._CROSS_MARKET_FX678_PRODUCTS:
            task_key = ("fx678_gold", product, KLineType.DAY.value)
            report = reports.get(f"fx678_gold/{product}/{KLineType.DAY.value}")
            if report is None:
                results.append((task_key, 0, f"{product}/fx678_gold-day: 同步结果缺失"))
            elif report.error is not None:
                results.append((task_key, 0, f"{product}/fx678_gold-day: {report.error}"))
            else:
                results.append((task_key, sum(report.written.values()), None))
        return results

    async def _collect_macro_daily(self) -> list[tuple[tuple[str, str, str], int, str | None]]:
        """在受保护线程中增量同步跨市场波段因子所需的 3 条宏观日线。"""
        if self._external_bar_client is None or self._macro_bar_client is None:
            return []
        sync = ExternalBarSync(self._repository, self._external_bar_client, macro_client=self._macro_bar_client)
        reports = await SQLiteDatabase.run_shielded_write(sync.run, ("macro_daily",))
        results: list[tuple[tuple[str, str, str], int, str | None]] = []
        for key, report in reports.items():
            parts = key.split("/")
            product = parts[1] if len(parts) >= 2 else key
            task_key = ("macro_daily", product, KLineType.DAY.value)
            if report.error is not None:
                results.append((task_key, 0, f"{product}/macro_daily-day: {report.error}"))
            else:
                results.append((task_key, sum(report.written.values()), None))
        return results

    async def _poll(self) -> None:
        while True:
            try:
                status = await self.collect_once(force=False)
                if status.last_error:
                    logger.warning("多周期 K 线/分时采集存在失败：%s", status.last_error)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("多周期 K 线/分时轮询发生未预期异常")
            await asyncio.sleep(self._interval)

    async def collect_once(self, *, force: bool = True) -> MarketBarCollectorStatus:
        """执行一轮多周期 K 线与分时数据采集，单任务失败不阻断其余任务。"""
        if not self._enabled:
            raise RuntimeError("多周期 K 线与分时采集未启用")
        async with self._collect_lock:
            self._state.last_attempt_at = datetime.now(UTC)
            now_mono = monotonic()
            auth_state = await self._gateway.auth.auth_state_async()
            auth_ok = auth_state.is_authorized()
            self._state.auth_available = auth_ok

            public_intervals = [iv for iv in self._kline_intervals if iv in self._PUBLIC_KLINE_INTERVALS]
            kline_tasks = [
                self._collect_public_kline(code, interval)
                for code in self._kline_products
                for interval in public_intervals
                if self._is_due(("jd_public_kline", code, interval), interval, force=force, now_mono=now_mono)
            ]
            if auth_ok:
                kline_tasks.extend(
                    self._collect_sim_kline(interval)
                    for interval in self._kline_intervals
                    if self._is_due(
                        ("jd_sim_kline", self._SIM_PRODUCT_CODE, interval), interval, force=force, now_mono=now_mono
                    )
                )
            kline_results = await asyncio.gather(*kline_tasks) if kline_tasks else []
            if self._external_bar_client is not None and SGE_AU9999_PRODUCT in self._kline_products:
                sge_intervals = [
                    iv
                    for iv in self._kline_intervals
                    if iv in self._external_bar_client.EASTMONEY_MINUTE_INTERVALS
                    and self._is_due(
                        ("sge_eastmoney", SGE_AU9999_PRODUCT, iv),
                        iv,
                        force=force,
                        now_mono=now_mono,
                    )
                ]
                if sge_intervals:
                    kline_results.extend(await self._collect_sge_eastmoney(sge_intervals))
                fx678_intervals = [
                    iv
                    for iv in self._kline_intervals
                    if iv in self._external_bar_client.FX678_MINUTE_INTERVALS
                    and self._is_due(
                        ("sge_fx678", SGE_AU9999_PRODUCT, iv),
                        iv,
                        force=force,
                        now_mono=now_mono,
                    )
                ]
                if fx678_intervals:
                    kline_results.extend(await self._collect_sge_fx678(fx678_intervals))
            if self._sync_cross_market_daily and self._external_bar_client is not None:
                if any(
                    self._is_due(
                        ("fx678_gold", prod, KLineType.DAY.value), KLineType.DAY.value, force=force, now_mono=now_mono
                    )
                    for prod in self._CROSS_MARKET_FX678_PRODUCTS
                ):
                    kline_results.extend(await self._collect_cross_market_fx678_daily())
                if self._macro_bar_client is not None and any(
                    self._is_due(
                        ("macro_daily", prod, KLineType.DAY.value), KLineType.DAY.value, force=force, now_mono=now_mono
                    )
                    for prod in MACRO_DAILY_PRODUCTS
                ):
                    kline_results.extend(await self._collect_macro_daily())
            ts_tasks = [self._collect_sim_time_sharing(gran) for gran in self._timesharing_intervals] if auth_ok else []
            ts_results = await asyncio.gather(*ts_tasks) if ts_tasks else []

            errors: list[str] = []
            kline_saved = 0
            ts_saved = 0
            succeeded = 0
            done_mono = monotonic()
            for task_key, count, err in kline_results:
                if err is not None:
                    errors.append(err)
                else:
                    self._last_task_success[task_key] = done_mono
                    kline_saved += count
                    succeeded += 1
            for task_key, count, err in ts_results:
                if err is not None:
                    errors.append(err)
                else:
                    self._last_task_success[task_key] = done_mono
                    ts_saved += count
                    succeeded += 1

            self._state.kline_bars_saved += kline_saved
            self._state.timesharing_points_saved += ts_saved
            if errors:
                self._state.failures += len(errors)
                self._state.last_error = "; ".join(errors[:3])
            else:
                self._state.last_error = None
            if succeeded > 0:
                self._state.last_success_at = datetime.now(UTC)
            return self.status()

    def query_klines(
        self,
        product_code: str,
        interval: str,
        *,
        source: str | tuple[str, ...] | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int | None = 500,
    ) -> list[KLineBar]:
        """查询多周期 K 线，WG-XAUUSD 全周期及 SGE-Au99.99 分钟周期默认返回合并序列。"""
        ReferenceProductCatalog.get(product_code)
        if source == XAUUSD_MERGED_SOURCE or (source is None and product_code == XAUUSD_PRODUCT):
            if product_code != XAUUSD_PRODUCT:
                raise ValueError("合并行情仅支持 WG-XAUUSD")
            return XauusdBarMerge(self._repository).query(
                interval, start_time=start_time, end_time=end_time, limit=limit
            )
        if source == SGE_MERGED_SOURCE or (
            source is None and product_code == SGE_AU9999_PRODUCT and interval in SgeAu9999BarMerge.MINUTE_INTERVALS
        ):
            if product_code != SGE_AU9999_PRODUCT:
                raise ValueError("上金所合并行情仅支持 SGE-Au99.99")
            return SgeAu9999BarMerge(self._repository).query(
                interval, start_time=start_time, end_time=end_time, limit=limit
            )
        return self._repository.query_klines(
            product_code,
            interval,
            source=source,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
        )

    def query_time_sharing(
        self,
        product_code: str = "WG-JDAU",
        granularity: str = "m1",
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 1500,
    ) -> list[TimeSharingPoint]:
        """查询已持久化的分时走势序列。"""
        ReferenceProductCatalog.get(product_code)
        return self._repository.query_time_sharing(
            product_code,
            granularity,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
        )

    def status(self) -> MarketBarCollectorStatus:
        """返回多周期 K 线与分时采集器的当前运行状态。"""
        return self._state.model_copy(update={"running": self._task is not None and not self._task.done()})

    async def start(self) -> None:
        """启用时随应用启动轮询，重复启动不创建额外任务。"""
        if self._enabled and (self._task is None or self._task.done()):
            self._task = asyncio.create_task(self._poll())

    async def stop(self) -> None:
        """取消轮询并等待退出。"""
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
