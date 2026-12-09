"""外部黄金行情历史接口及原始格式转换。"""

import csv
import io
import json
import lzma
import re
import struct
import time as time_module
import urllib.request
from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta, timezone
from typing import Any, ClassVar, Literal
from zipfile import BadZipFile, ZipFile
from zoneinfo import ZoneInfo

import httpx

from src.commons.logging import LogManager
from src.contracts.domains.market_bar import ExternalCandle

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class ExternalBarClient:
    """通过已建立的 HTTP 会话获取各来源的历史 K 线。"""

    _DUKASCOPY_ARCHIVE: ClassVar[str] = "https://raw.githubusercontent.com/3650326613-png/dukascopy_xauusd_1m_data/main"
    _DUKASCOPY_LATER_ARCHIVE: ClassVar[str] = "https://raw.githubusercontent.com/kevingtlin/Market-Data-Lab/main"
    _DUKASCOPY_LATER_START: ClassVar[datetime] = datetime(2026, 8, 1, tzinfo=UTC)
    _DUKASCOPY_FREESERV_URL: ClassVar[str] = "https://freeserv.dukascopy.com/2.0/index.php"
    _DUKASCOPY_FREESERV_HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": "https://freeserv.dukascopy.com/",
    }
    _DUKASCOPY_FREESERV_LIMIT: ClassVar[int] = 5000
    _SHANGHAI: ClassVar[ZoneInfo] = ZoneInfo("Asia/Shanghai")
    _MINUTE: ClassVar[timedelta] = timedelta(minutes=1)
    _DEFAULT_TIMEOUT_SECONDS: ClassVar[float] = 15.0
    _DEFAULT_RETRIES: ClassVar[int] = 1
    _DEFAULT_HEADERS: ClassVar[dict[str, str]] = {"User-Agent": "Mozilla/5.0"}
    _EASTMONEY_HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": "https://quote.eastmoney.com/globalfuture/AU9999.html",
        "Accept": "*/*",
    }
    _EASTMONEY_HOSTS: ClassVar[tuple[str, ...]] = (
        "https://push2his.eastmoney.com",
        "https://82.push2his.eastmoney.com",
        "https://33.push2his.eastmoney.com",
        "https://19.push2his.eastmoney.com",
        "http://push2his.eastmoney.com",
    )
    _EASTMONEY_RETRY_DELAYS: ClassVar[tuple[float, ...]] = (0.5, 1.0, 2.0, 3.0)
    _EASTMONEY_SECID: ClassVar[str] = "118.AU9999"
    _EASTMONEY_MINUTE_KLT: ClassVar[dict[str, tuple[str, int]]] = {
        "m1": ("1", 1),
        "m5": ("5", 5),
        "m15": ("15", 15),
        "m30": ("30", 30),
        "m60": ("60", 60),
    }
    _FX678_HISTORIES_URL: ClassVar[str] = "https://api-q.fx678img.com/histories.php"
    _FX678_HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": "https://quote.fx678.com/",
        "Origin": "https://quote.fx678.com",
    }
    _FX678_SYMBOL: ClassVar[str] = "AU9999"
    _FX678_CODE_TYPE: ClassVar[str] = "5900"
    _FX678_XAU_SYMBOL: ClassVar[str] = "XAU"
    _FX678_XAU_CODE_TYPE: ClassVar[str] = "5c00"
    _FX678_LIMIT: ClassVar[str] = "100000"
    _FX678_MINUTE_RESOLUTION: ClassVar[dict[str, tuple[str, int]]] = {
        "m1": ("1", 1),
        "m5": ("5", 5),
        "m15": ("15", 15),
        "m30": ("30", 30),
        "m60": ("60", 60),
    }
    DUKASCOPY_CUTOFF: ClassVar[datetime] = datetime(2026, 10, 19, 14, tzinfo=UTC)
    HISTDATA_TZ: ClassVar[timezone] = timezone(timedelta(hours=-5))
    EASTMONEY_MINUTE_INTERVALS: ClassVar[tuple[str, ...]] = ("m1", "m5", "m15", "m30", "m60")
    FX678_MINUTE_INTERVALS: ClassVar[tuple[str, ...]] = ("m1", "m5", "m15", "m30", "m60")
    FX678_GOLD_INTERVALS: ClassVar[tuple[str, ...]] = ("day", "m60", "m30", "m15", "m5", "m1")
    FX678_GOLD_CATALOG: ClassVar[dict[str, tuple[str, str, bool]]] = {
        "WG-XAUUSD": ("XAU", "5c00", False),
        "WG-XAGUSD": ("XAG", "5c00", False),
        "WG-XPTUSD": ("XAP", "5c00", False),
        "WG-XPDUSD": ("XPD", "5c00", False),
        "COMEX-GC": ("GLNC", "5500", False),
        "SHFE-AU0": ("AU0001", "4200", True),
        "SGE-Au99.99": ("AU9999", "5900", True),
        "SGE-Au(T+D)": ("AUT+D", "5900", True),
        "SGE-mAu(T+D)": ("MAUT+D", "5900", True),
        "SGE-Au99.95": ("AU9995", "5900", True),
        "SGE-Au100g": ("AU100G", "5900", True),
        "SGE-Ag(T+D)": ("AGT+D", "5900", True),
        "SGE-Ag99.99": ("AG9999", "5900", True),
        "SGE-Pt99.95": ("PT9995", "5900", True),
    }

    def __init__(self, http: httpx.Client) -> None:
        self._http = http

    @classmethod
    def _dukascopy_csv(cls, text: str) -> Iterable[ExternalCandle]:
        for row in csv.DictReader(io.StringIO(text)):
            stamp = datetime.fromtimestamp(int(row["timestamp"]) / 1000, UTC)
            yield ExternalCandle(
                stamp,
                stamp + cls._MINUTE,
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
            )

    @classmethod
    def _dukascopy_binary(cls, payload: bytes, day: date) -> Iterable[ExternalCandle]:
        midnight = datetime.combine(day, time.min, UTC)
        for seconds, opened, closed, low, high, volume in struct.iter_unpack(">IIIIIf", lzma.decompress(payload)):
            stamp = midnight + timedelta(seconds=seconds)
            yield ExternalCandle(
                stamp, stamp + cls._MINUTE, opened / 1000, high / 1000, low / 1000, closed / 1000, volume
            )

    @classmethod
    def _dukascopy_freeserv_jsonp(cls, text: str) -> list[ExternalCandle]:
        """解析 Dukascopy freeserv chart/json3 返回的 JSONP 1 分钟 K 线数组。"""
        stripped = text.strip()
        left = stripped.find("(")
        right = stripped.rfind(")")
        if left < 0 or right <= left:
            raise ValueError("Dukascopy freeserv 返回非 JSONP 载荷")
        payload = json.loads(stripped[left + 1 : right])
        if not isinstance(payload, list):
            raise ValueError("Dukascopy freeserv JSONP 载荷非列表")
        candles: list[ExternalCandle] = []
        for row in payload:
            if not isinstance(row, list) or len(row) < 5:
                continue
            stamp = datetime.fromtimestamp(int(row[0]) / 1000, UTC)
            volume = float(row[5]) if len(row) >= 6 and row[5] is not None else None
            candles.append(
                ExternalCandle(
                    stamp,
                    stamp + cls._MINUTE,
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    volume,
                )
            )
        return candles

    def _dukascopy_freeserv(
        self, side: Literal["bid", "ask"], start: datetime, end: datetime
    ) -> Iterable[ExternalCandle]:
        """通过 Dukascopy 官方 freeserv 图表接口分页拉取 1 分钟 K 线，作为 datafeed 不可用时的降级通道。"""
        offer_side = "B" if side == "bid" else "A"
        cursor_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        while cursor_ms < end_ms:
            response = self._http.get(
                self._DUKASCOPY_FREESERV_URL,
                params={
                    "path": "chart/json3",
                    "splits": "true",
                    "stocks": "true",
                    "time_direction": "N",
                    "jsonp": "_cb",
                    "last_update": str(cursor_ms),
                    "offer_side": offer_side,
                    "instrument": "XAU/USD",
                    "interval": "1MIN",
                    "limit": str(self._DUKASCOPY_FREESERV_LIMIT),
                },
                headers=self._DUKASCOPY_FREESERV_HEADERS,
            ).raise_for_status()
            batch = self._dukascopy_freeserv_jsonp(response.text)
            if not batch:
                break
            last_ms = cursor_ms
            for candle in batch:
                candle_ms = int(candle.time.timestamp() * 1000)
                if candle_ms > last_ms:
                    last_ms = candle_ms
                if candle.time >= end:
                    return
                if candle.time >= start:
                    yield candle
            next_cursor_ms = last_ms + 60_000
            if next_cursor_ms <= cursor_ms:
                break
            cursor_ms = next_cursor_ms

    @classmethod
    def _histdata_csv(cls, stream: Iterable[str]) -> Iterable[ExternalCandle]:
        for row in csv.reader(stream, delimiter=";"):
            if not row:
                continue
            if len(row) < 5:
                raise ValueError("HistData CSV 行列数不足")
            stamp = datetime.strptime(row[0], "%Y%m%d %H%M%S").replace(tzinfo=cls.HISTDATA_TZ)
            stamp = stamp.astimezone(UTC)
            yield ExternalCandle(stamp, stamp + cls._MINUTE, float(row[1]), float(row[2]), float(row[3]), float(row[4]))

    @classmethod
    def _histdata_rows(cls, payload: bytes) -> Iterable[ExternalCandle]:
        with ZipFile(io.BytesIO(payload)) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(names) != 1:
                raise ValueError("HistData 压缩包应包含一个 CSV")
            with archive.open(names[0]) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as stream:
                yield from cls._histdata_csv(stream)

    @classmethod
    def _sge_day(cls, day: date) -> tuple[datetime, datetime]:
        return datetime.combine(day, time.min, cls._SHANGHAI), datetime.combine(day, time(15, 30), cls._SHANGHAI)

    @classmethod
    def _parse_eastmoney_rows(
        cls,
        rows: Iterable[str],
        minutes: int,
        *,
        repair_zero_open: bool = False,
    ) -> Iterable[ExternalCandle]:
        """解析东方财富分钟线文本行，时间戳按北京时间收盘结束时刻对齐。"""
        delta = timedelta(minutes=minutes)
        for raw in rows:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 7:
                raise ValueError("东方财富分钟线行列数不足")
            end_dt = datetime.strptime(parts[0].strip(), "%Y-%m-%d %H:%M").replace(tzinfo=cls._SHANGHAI)
            opened = float(parts[1])
            closed = float(parts[2])
            high = float(parts[3])
            low = float(parts[4])
            if repair_zero_open and opened <= 0.0 and closed > 0.0:
                opened = closed
            volume = float(parts[5]) if parts[5] not in ("", "-") else None
            turnover = float(parts[6]) if parts[6] not in ("", "-") else None
            yield ExternalCandle(end_dt - delta, end_dt, opened, high, low, closed, volume, turnover)

    @classmethod
    def _parse_fx678_payload(cls, payload: object, minutes: int) -> Iterable[ExternalCandle]:
        """解析汇通财经 histories.php 返回的列式 JSON，时间戳为 K 线收盘结束时刻。"""
        if not isinstance(payload, dict):
            raise ValueError("汇通财经返回非 JSON 对象")
        timestamps = payload.get("t")
        opens = payload.get("o")
        highs = payload.get("h")
        lows = payload.get("l")
        closes = payload.get("c")
        if not timestamps:
            return
        if not (
            isinstance(timestamps, list)
            and isinstance(opens, list)
            and isinstance(highs, list)
            and isinstance(lows, list)
            and isinstance(closes, list)
            and len(timestamps) == len(opens) == len(highs) == len(lows) == len(closes)
        ):
            raise ValueError("汇通财经分钟线字段缺失或长度不一致")
        volumes = payload.get("v")
        volume_list = volumes if isinstance(volumes, list) and len(volumes) == len(timestamps) else None
        delta = timedelta(minutes=minutes)
        for index, raw_ts in enumerate(timestamps):
            end_dt = datetime.fromtimestamp(int(raw_ts), UTC)
            raw_vol = volume_list[index] if volume_list is not None else None
            volume = float(raw_vol) if raw_vol not in (None, "") else None
            yield ExternalCandle(
                end_dt - delta,
                end_dt,
                float(opens[index]),
                float(highs[index]),
                float(lows[index]),
                float(closes[index]),
                volume,
            )

    @classmethod
    def _parse_fx678_daily_payload(cls, payload: object, *, use_sge_day: bool = False) -> Iterable[ExternalCandle]:
        """解析汇通财经日线列式 JSON，按北京时间映射交易日并输出完整 OHLCV。"""
        if not isinstance(payload, dict):
            raise ValueError("汇通财经日线返回非 JSON 对象")
        timestamps = payload.get("t")
        opens = payload.get("o")
        highs = payload.get("h")
        lows = payload.get("l")
        closes = payload.get("c")
        if not timestamps:
            return
        if not (
            isinstance(timestamps, list)
            and isinstance(opens, list)
            and isinstance(highs, list)
            and isinstance(lows, list)
            and isinstance(closes, list)
            and len(timestamps) == len(opens) == len(highs) == len(lows) == len(closes)
        ):
            raise ValueError("汇通财经日线字段缺失或长度不一致")
        volumes = payload.get("v")
        volume_list = volumes if isinstance(volumes, list) and len(volumes) == len(timestamps) else None
        for index, raw_ts in enumerate(timestamps):
            day = datetime.fromtimestamp(int(raw_ts), cls._SHANGHAI).date()
            if use_sge_day:
                stamp, end = cls._sge_day(day)
            else:
                stamp = datetime.combine(day, time.min, UTC)
                end = datetime.combine(day, time(22, 0), UTC)
            raw_vol = volume_list[index] if volume_list is not None else None
            volume = float(raw_vol) if raw_vol not in (None, "") else None
            yield ExternalCandle(
                stamp,
                end,
                float(opens[index]),
                float(highs[index]),
                float(lows[index]),
                float(closes[index]),
                volume,
            )

    def _fx678_fetch_payload(self, symbol: str, code_type: str, resolution: str) -> object:
        """请求汇通财经 histories.php 公共接口并返回 JSON 对象。"""
        response = self._http.get(
            self._FX678_HISTORIES_URL,
            params={
                "symbol": symbol,
                "limit": self._FX678_LIMIT,
                "resolution": resolution,
                "codeType": code_type,
            },
            headers=self._FX678_HEADERS,
        ).raise_for_status()
        return response.json()

    def _eastmoney_get_json(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        """按多节点顺序与退避重试请求东方财富公开行情接口，规避限流或偶发断连。"""
        last_error: httpx.HTTPError | None = None
        for index, host in enumerate(self._EASTMONEY_HOSTS):
            url = f"{host}/api/qt/stock/{path}"
            try:
                response = self._http.get(url, params=params, headers=self._EASTMONEY_HEADERS).raise_for_status()
                payload = response.json()
                if isinstance(payload, dict):
                    return payload
                raise ValueError("东方财富返回非 JSON 对象")
            except httpx.HTTPError as exc:
                last_error = exc
                logger.warning("东方财富行情节点请求失败，切换备用节点：host=%s error=%s", host, exc)
                if index < len(self._EASTMONEY_RETRY_DELAYS):
                    time_module.sleep(self._EASTMONEY_RETRY_DELAYS[index])
        assert last_error is not None
        raise last_error

    @classmethod
    def create_http_client(cls, *, timeout: float | None = None) -> httpx.Client:
        """创建带默认超时、重试与请求头的外部行情 HTTP 会话，同时保留系统与环境代理配置。"""
        resolved_timeout = cls._DEFAULT_TIMEOUT_SECONDS if timeout is None else timeout
        headers = dict(cls._DEFAULT_HEADERS)
        if urllib.request.getproxies():
            return httpx.Client(timeout=resolved_timeout, headers=headers)
        return httpx.Client(
            timeout=resolved_timeout,
            transport=httpx.HTTPTransport(retries=cls._DEFAULT_RETRIES),
            headers=headers,
        )

    @classmethod
    def histdata_tz(cls) -> timezone:
        """返回 HistData 归档划分使用的固定时区。"""
        return cls.HISTDATA_TZ

    @classmethod
    def histdata_upper_bound(cls, now: datetime) -> datetime:
        """返回 HistData 当月归档之前的最新完整可用截止时刻。"""
        local = now.astimezone(cls.HISTDATA_TZ)
        return local.replace(day=1, hour=0, minute=0, second=0, microsecond=0).astimezone(UTC)

    @classmethod
    def dukascopy_segments(cls, start: datetime, end: datetime) -> tuple[tuple[datetime, datetime], ...]:
        """按存档截止日拆分拉取区间，便于上层分段提交并在源站异常后断点续补。"""
        if start < cls.DUKASCOPY_CUTOFF < end:
            return ((start, cls.DUKASCOPY_CUTOFF), (cls.DUKASCOPY_CUTOFF, end))
        return ((start, end),)

    def sge(self) -> Iterable[ExternalCandle]:
        """获取 Au99.99 官方日线，主站异常时自动降级至汇通财经合并增量。"""
        logger.info("开始拉取上金所 Au99.99 官方日线")
        try:
            response = self._http.post(
                "https://www.sge.com.cn/graph/Dailyhq",
                headers={"Referer": "https://www.sge.com.cn/sjzx/mrhq", "X-Requested-With": "XMLHttpRequest"},
                data={"instid": "Au99.99"},
            ).raise_for_status()
            rows = response.json()["time"]
            if rows:
                for label, opened, closed, low, high in rows:
                    stamp, end = self._sge_day(date.fromisoformat(label))
                    yield ExternalCandle(stamp, end, float(opened), float(high), float(low), float(closed))
                return
            logger.warning("上金所官方日线返回空列表，降级使用汇通财经 AU9999 日线")
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            logger.warning("上金所官方日线请求失败，降级使用汇通财经 AU9999 日线：error=%s", exc)
        payload = self._fx678_fetch_payload(self._FX678_SYMBOL, self._FX678_CODE_TYPE, "D")
        yield from self._parse_fx678_daily_payload(payload, use_sge_day=True)

    def sge_eastmoney(self, interval: str) -> Iterable[ExternalCandle]:
        """通过东方财富公开接口获取上金所 Au99.99 分钟级 K 线，不可用时降级汇通财经。"""
        spec = self._EASTMONEY_MINUTE_KLT.get(interval)
        if spec is None:
            raise ValueError(f"东方财富 Au99.99 分钟线不支持周期：{interval}")
        klt, minutes = spec
        logger.info("开始拉取东方财富 Au99.99 分钟线：interval=%s", interval)
        try:
            collected: list[ExternalCandle] = []
            if interval == "m1":
                trends_payload = self._eastmoney_get_json(
                    "trends2/get",
                    {
                        "secid": self._EASTMONEY_SECID,
                        "ndays": "5",
                        "iscr": "0",
                        "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
                        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                    },
                )
                trends_data = trends_payload.get("data") or {}
                collected.extend(
                    self._parse_eastmoney_rows(trends_data.get("trends") or (), minutes, repair_zero_open=True)
                )
            kline_payload = self._eastmoney_get_json(
                "kline/get",
                {
                    "secid": self._EASTMONEY_SECID,
                    "klt": klt,
                    "fqt": "0",
                    "lmt": "100000",
                    "end": "20500101",
                    "fields1": "f1,f2,f3,f4,f5,f6",
                    "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                },
            )
            kline_data = kline_payload.get("data") or {}
            collected.extend(self._parse_eastmoney_rows(kline_data.get("klines") or (), minutes))
            if collected:
                yield from collected
                return
            logger.warning("东方财富 Au99.99 分钟线返回空数据，降级使用汇通财经：interval=%s", interval)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("东方财富 Au99.99 分钟线请求失败，降级使用汇通财经：interval=%s error=%s", interval, exc)
        yield from self.sge_fx678(interval)

    def sge_fx678(self, interval: str) -> Iterable[ExternalCandle]:
        """通过汇通财经公开接口直连获取上金所 Au99.99 分钟级 K 线（m1/m5/m15/m30/m60）。"""
        spec = self._FX678_MINUTE_RESOLUTION.get(interval)
        if spec is None:
            raise ValueError(f"汇通财经 Au99.99 分钟线不支持周期：{interval}")
        resolution, minutes = spec
        logger.info("开始拉取汇通财经 Au99.99 分钟线：interval=%s", interval)
        payload = self._fx678_fetch_payload(self._FX678_SYMBOL, self._FX678_CODE_TYPE, resolution)
        yield from self._parse_fx678_payload(payload, minutes)

    def xauusd_fx678(self, interval: str = "m1") -> Iterable[ExternalCandle]:
        """通过汇通财经公开接口获取国际现货黄金（XAU）分钟或日线 K 线，用于降级合并增量。"""
        yield from self.fx678_gold("WG-XAUUSD", interval)

    def fx678_gold(self, product_code: str, interval: str) -> Iterable[ExternalCandle]:
        """通过汇通财经公开接口获取指定黄金及关联贵金属品种的多周期 K 线。"""
        entry = self.FX678_GOLD_CATALOG.get(product_code)
        if entry is None:
            raise ValueError(f"汇通财经黄金目录不支持品种：{product_code}")
        symbol, code_type, use_sge_day = entry
        if interval == "day":
            payload = self._fx678_fetch_payload(symbol, code_type, "D")
            yield from self._parse_fx678_daily_payload(payload, use_sge_day=use_sge_day)
            return
        spec = self._FX678_MINUTE_RESOLUTION.get(interval)
        if spec is None:
            raise ValueError(f"汇通财经黄金行情不支持周期：{interval}")
        resolution, minutes = spec
        logger.info("开始拉取汇通财经黄金关联行情：product=%s symbol=%s interval=%s", product_code, symbol, interval)
        payload = self._fx678_fetch_payload(symbol, code_type, resolution)
        yield from self._parse_fx678_payload(payload, minutes)

    def dukascopy(self, side: Literal["bid", "ask"], start: datetime, end: datetime) -> Iterable[ExternalCandle]:
        """按 UTC 月读取历史存档，存档末尾之后从源站按日补齐。"""
        if side not in ("bid", "ask"):
            raise ValueError(f"dukascopy 方向仅支持 bid 或 ask，收到：{side}")
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("dukascopy 起始与结束时间必须包含时区信息")
        start = start.astimezone(UTC)
        end = end.astimezone(UTC)
        if start >= end:
            return
        cutoff = self.DUKASCOPY_CUTOFF
        if start < cutoff:
            archive_end = min(end, cutoff)
            cursor = datetime(start.year, start.month, 1, tzinfo=UTC)
            while cursor < archive_end:
                month = cursor.strftime("%Y_%m")
                archive = (
                    self._DUKASCOPY_LATER_ARCHIVE if cursor >= self._DUKASCOPY_LATER_START else self._DUKASCOPY_ARCHIVE
                )
                url = f"{archive}/xauusd/{side}/m1/xauusd_{side}_m1_{month}.csv"
                response = self._http.get(url).raise_for_status()
                yield from self._dukascopy_csv(response.text)
                next_year = cursor.year + (cursor.month == 12)
                cursor = datetime(next_year, cursor.month % 12 + 1, 1, tzinfo=UTC)
        if end <= cutoff:
            return

        live_start = max(start, cutoff)
        day = live_start.date()
        while datetime.combine(day, time.min, UTC) < end:
            if day.weekday() != 5:
                url = (
                    f"https://datafeed.dukascopy.com/datafeed/XAUUSD/{day.year}/{day.month - 1:02d}"
                    f"/{day.day:02d}/{side.upper()}_candles_min_1.bi5"
                )
                try:
                    payload = self._http.get(url).raise_for_status().content
                except httpx.HTTPError as exc:
                    fallback_start = max(live_start, datetime.combine(day, time.min, UTC))
                    logger.warning(
                        "Dukascopy datafeed 请求失败，切换官方 freeserv 通道继续拉取：side=%s start=%s error=%s",
                        side,
                        fallback_start.isoformat(),
                        exc,
                    )
                    try:
                        yield from self._dukascopy_freeserv(side, fallback_start, end)
                        return
                    except (httpx.HTTPError, ValueError) as freeserv_exc:
                        logger.warning(
                            "Dukascopy freeserv 通道也不可用，降级使用汇通财经 XAU 合并增量：side=%s error=%s",
                            side,
                            freeserv_exc,
                        )
                        for candle in self.xauusd_fx678("m1"):
                            if fallback_start <= candle.time < end:
                                yield candle
                        return
                if payload:
                    yield from self._dukascopy_binary(payload, day)
            day += timedelta(days=1)

    def histdata(self, year: int, month: int | None) -> Iterable[ExternalCandle]:
        """从 HistData 获取年度或月度买价分钟线，允许使用同源公开备份。"""
        if month is not None and not 1 <= month <= 12:
            raise ValueError(f"HistData 月份必须在 1 到 12 之间，收到：{month}")
        base = "https://www.histdata.com"
        period = f"{year}/{month}" if month is not None else str(year)
        archive_id = f"{year}{month:02d}" if month is not None else str(year)
        url = f"{base}/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/XAUUSD/{period}"
        yielded = False
        try:
            page = self._http.get(url).raise_for_status()
            token = re.search(r'name="tk"[^>]*value="([a-fA-F0-9]{32})"', page.text)
            if token is None:
                raise ValueError(f"HistData 未提供 {period} 下载表单")
            response = self._http.post(
                f"{base}/get.php",
                headers={"Referer": url},
                data={
                    "tk": token[1],
                    "date": str(year),
                    "datemonth": archive_id,
                    "platform": "ASCII",
                    "timeframe": "M1",
                    "fxpair": "XAUUSD",
                },
            ).raise_for_status()
            for candle in self._histdata_rows(response.content):
                yielded = True
                yield candle
        except (httpx.HTTPError, ValueError, BadZipFile) as exc:
            if yielded or not (2009 <= year <= 2025 and month is None or (year == 2026 and month in (1, 2))):
                raise
            url = f"https://raw.githubusercontent.com/nousx/xauusd-data/main/DAT_ASCII_XAUUSD_M1_{archive_id}.csv"
            with self._http.stream("GET", url) as backup:
                try:
                    backup.raise_for_status()
                    yield from self._histdata_csv(backup.iter_lines())
                except httpx.HTTPError:
                    raise exc from None
