"""宏观与汇率历史日线公开接口及本地 CSV 容灾读取客户端。"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import ClassVar
from zoneinfo import ZoneInfo

import httpx

from src.commons.logging import LogManager
from src.contracts.domains.market_bar import (
    MACRO_BREAKEVEN10Y_PRODUCT,
    MACRO_COT_GOLD_MM_PRODUCT,
    MACRO_DXY_PRODUCT,
    MACRO_US10Y_PRODUCT,
    MACRO_US10Y_REAL_PRODUCT,
    MACRO_USDCNY_PRODUCT,
    ExternalCandle,
)

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class MacroBarClient:
    """拉取 USD/CNY、美元指数（DXY）与 10 年期美债收益率日线，支持本地 CSV 兜底。"""

    _FRANKFURTER_BASE: ClassVar[str] = "https://api.frankfurter.dev/v1"
    _FRED_CSV_BASE: ClassVar[str] = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    _FX678_HISTORIES_URL: ClassVar[str] = "https://api-q.fx678img.com/histories.php"
    _FX678_HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": "https://quote.fx678.com/",
        "Origin": "https://quote.fx678.com",
    }
    _FX678_LIMIT: ClassVar[str] = "2000"
    _SHANGHAI: ClassVar[ZoneInfo] = ZoneInfo("Asia/Shanghai")
    _CSV_FILE_MAP: ClassVar[dict[str, str]] = {
        MACRO_USDCNY_PRODUCT: "usdcny.csv",
        MACRO_DXY_PRODUCT: "dxy.csv",
        MACRO_US10Y_PRODUCT: "us10y.csv",
        MACRO_US10Y_REAL_PRODUCT: "us10y_real.csv",
        MACRO_BREAKEVEN10Y_PRODUCT: "t10yie.csv",
        MACRO_COT_GOLD_MM_PRODUCT: "cot_gold_mm.csv",
    }
    _AVAILABLE_HOUR_UTC: ClassVar[int] = 22
    FRED_SERIES_MAP: ClassVar[dict[str, str]] = {
        MACRO_DXY_PRODUCT: "DTWEXBGS",
        MACRO_US10Y_PRODUCT: "DGS10",
        MACRO_US10Y_REAL_PRODUCT: "DFII10",
        MACRO_BREAKEVEN10Y_PRODUCT: "T10YIE",
    }
    FX678_SERIES_MAP: ClassVar[dict[str, tuple[str, str]]] = {
        MACRO_USDCNY_PRODUCT: ("USDCNY", "8100"),
        MACRO_DXY_PRODUCT: ("USD", "8100"),
        MACRO_US10Y_PRODUCT: ("USG10Y", "5d07"),
    }

    def __init__(self, http: httpx.Client, *, csv_dir: Path | None = None) -> None:
        self._http = http
        self._csv_dir = csv_dir

    @staticmethod
    def _parse_positive_float(raw: object) -> float | None:
        if raw is None or isinstance(raw, bool):
            return None
        text = str(raw).strip()
        if not text or text == ".":
            return None
        try:
            value = float(text)
        except ValueError:
            return None
        if not math.isfinite(value) or value <= 0.0:
            return None
        return value

    @classmethod
    def _available_date(cls, day: date, product_code: str | None) -> date:
        """按上游宏观数据源真实发布节奏推算 PIT 可用日期，消除发布延迟前视泄漏。"""
        if product_code == MACRO_DXY_PRODUCT:
            # FRED DTWEXBGS 按周发布（通常于次周一美东收盘后更新上周每日观测值）
            return day + timedelta(days=7 - day.weekday())
        if product_code in (MACRO_US10Y_PRODUCT, MACRO_US10Y_REAL_PRODUCT, MACRO_BREAKEVEN10Y_PRODUCT):
            # FRED DGS10 / DFII10 / T10YIE 经 H.15 报告在 T+1 工作日发布，跨周末顺延至下周一
            next_day = day + timedelta(days=1)
            if next_day.weekday() == 5:
                return next_day + timedelta(days=2)
            if next_day.weekday() == 6:
                return next_day + timedelta(days=1)
            return next_day
        if product_code == MACRO_COT_GOLD_MM_PRODUCT:
            # CFTC 分拆持仓报告（COT）统计周二收盘头寸，固定于当周五美东 15:30（UTC 20:30）发布
            days_to_friday = (4 - day.weekday()) % 7
            if days_to_friday == 0 and day.weekday() == 4:
                return day
            return day + timedelta(days=days_to_friday if days_to_friday > 0 else 7)
        return day

    @classmethod
    def _make_candle(
        cls,
        day: date,
        value: float,
        *,
        product_code: str | None = None,
    ) -> ExternalCandle:
        """构造单日宏观 K 线，按品种发布节奏以可用日 UTC 22:00 作为 PIT 可用时刻。"""
        start = datetime.combine(day, time.min, UTC)
        avail_day = cls._available_date(day, product_code)
        end = datetime.combine(avail_day, time(cls._AVAILABLE_HOUR_UTC, 0), UTC)
        return ExternalCandle(start, end, value, value, value, value)

    def _resolve_csv_path(self, product_code: str, csv_path: Path | None = None) -> Path | None:
        if csv_path is not None:
            return csv_path
        if self._csv_dir is None:
            return None
        filename = self._CSV_FILE_MAP.get(product_code)
        if filename is None:
            return None
        return self._csv_dir / filename

    def load_local_csv(
        self,
        product_code: str,
        *,
        csv_path: Path | None = None,
        start: date | None = None,
        end: date | None = None,
    ) -> Iterable[ExternalCandle]:
        """从本地 CSV（需含 date 与 close/value 列）读取宏观日线作为离线或容灾数据源。"""
        target = self._resolve_csv_path(product_code, csv_path)
        if target is None or not target.exists():
            return
        with target.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                raw_date = (row.get("date") or row.get("DATE") or row.get("observation_date") or "").strip()
                if not raw_date:
                    continue
                try:
                    day = date.fromisoformat(raw_date[:10])
                except ValueError:
                    continue
                if start is not None and day < start:
                    continue
                if end is not None and day >= end:
                    continue
                raw_val = row.get("close") or row.get("value") or row.get("CLOSE") or row.get("VALUE")
                val = self._parse_positive_float(raw_val)
                if val is None:
                    continue
                yield self._make_candle(day, val, product_code=product_code)

    def fetch_usdcny(self, start: date, end: date) -> Iterable[ExternalCandle]:
        """从 Frankfurter 公共汇率接口拉取 USD/CNY 历史日线。"""
        if start >= end:
            return
        logger.info("开始拉取 Frankfurter USD/CNY 历史日线 start=%s end=%s", start.isoformat(), end.isoformat())
        url = f"{self._FRANKFURTER_BASE}/{start.isoformat()}..{end.isoformat()}"
        resp = self._http.get(url, params={"base": "USD", "symbols": "CNY"}).raise_for_status()
        payload = resp.json()
        rates = payload.get("rates") if isinstance(payload, dict) else None
        if not isinstance(rates, dict):
            return
        for raw_day in sorted(rates.keys()):
            try:
                day = date.fromisoformat(str(raw_day)[:10])
            except ValueError:
                continue
            if day < start or day >= end:
                continue
            entry = rates.get(raw_day)
            raw_val = entry.get("CNY") if isinstance(entry, dict) else None
            val = self._parse_positive_float(raw_val)
            if val is not None:
                yield self._make_candle(day, val, product_code=MACRO_USDCNY_PRODUCT)

    def fetch_fred_series(self, series_id: str, start: date, end: date) -> Iterable[ExternalCandle]:
        """从 FRED 公开 CSV 接口拉取指定宏观序列（如 DTWEXBGS、DGS10）。"""
        if start >= end:
            return
        resp = self._http.get(
            self._FRED_CSV_BASE,
            params={"id": series_id, "cosd": start.isoformat(), "coed": end.isoformat()},
        ).raise_for_status()
        reader = csv.reader(io.StringIO(resp.text))
        next(reader, None)
        product_code = next((code for code, sid in self.FRED_SERIES_MAP.items() if sid == series_id), None)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                day = date.fromisoformat(row[0].strip()[:10])
            except ValueError:
                continue
            if day < start or day >= end:
                continue
            val = self._parse_positive_float(row[1])
            if val is not None:
                yield self._make_candle(day, val, product_code=product_code)

    def fetch_fx678_daily(self, product_code: str, start: date, end: date) -> Iterable[ExternalCandle]:
        """从汇通财经（quote.fx678.com）拉取宏观与汇率历史日线，作为主源不可用时的降级通道。"""
        if start >= end:
            return
        spec = self.FX678_SERIES_MAP.get(product_code)
        if spec is None:
            raise ValueError(f"汇通财经不支持该宏观品种代码：{product_code}")
        symbol, code_type = spec
        logger.info("开始从汇通财经拉取宏观日线 product=%s symbol=%s codeType=%s", product_code, symbol, code_type)
        resp = self._http.get(
            self._FX678_HISTORIES_URL,
            params={
                "symbol": symbol,
                "limit": self._FX678_LIMIT,
                "resolution": "D",
                "codeType": code_type,
            },
            headers=self._FX678_HEADERS,
        ).raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            return
        timestamps = payload.get("t")
        closes = payload.get("c")
        if not isinstance(timestamps, list) or not isinstance(closes, list) or len(timestamps) != len(closes):
            return
        by_day: dict[date, float] = {}
        for raw_ts, raw_close in zip(timestamps, closes, strict=True):
            try:
                day = datetime.fromtimestamp(int(raw_ts), self._SHANGHAI).date()
            except (TypeError, ValueError, OSError):
                continue
            if day < start or day >= end:
                continue
            val = self._parse_positive_float(raw_close)
            if val is not None:
                by_day[day] = val
        for day in sorted(by_day.keys()):
            yield self._make_candle(day, by_day[day], product_code=product_code)

    def fetch_product(self, product_code: str, start: date, end: date) -> Iterable[ExternalCandle]:
        """按宏观品种编码拉取日线；优先本地 CSV，其次主远端接口，失败或无数据时降级汇通财经。"""
        local_csv = self._resolve_csv_path(product_code)
        if local_csv is not None and local_csv.exists():
            yield from self.load_local_csv(product_code, csv_path=local_csv, start=start, end=end)
            return
        if product_code != MACRO_USDCNY_PRODUCT and product_code not in self.FRED_SERIES_MAP:
            raise ValueError(f"不支持的宏观品种代码：{product_code}")
        try:
            primary = (
                list(self.fetch_usdcny(start, end))
                if product_code == MACRO_USDCNY_PRODUCT
                else list(self.fetch_fred_series(self.FRED_SERIES_MAP[product_code], start, end))
            )
            if primary:
                yield from primary
                return
            logger.warning("主宏观数据源返回空结果，切换汇通财经拉取增量：product=%s", product_code)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("主宏观数据源请求失败，切换汇通财经降级拉取：product=%s error=%s", product_code, exc)
        yield from self.fetch_fx678_daily(product_code, start, end)
