"""Kronos 日频数据集构造器：按 PIT 冻结上金所日棒版本、交易日索引与历史银行双边报价。"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from src.contracts.domains.kronos import KronosDatasetManifest
from src.contracts.schemas.kronos import KronosPrepareReport, KronosPrepareRequest
from src.services.kronos.market import KronosMarket


class KronosDatasetBuilder:
    """负责 Kronos 日频数据集冻结、校验读取与 PIT 滚动样本窗口构造。"""

    def __init__(self, market: KronosMarket) -> None:
        self._market = market
        self._state = market.state

    @staticmethod
    def _write_json(path: Path, value: object) -> None:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise ValueError(f"Kronos 产物缺失：{path.name}")
        return json.loads(path.read_text(encoding="utf-8"))

    def inspect_latest_dataset(self) -> KronosDatasetManifest | None:
        """返回最近一次登记的 Kronos 数据集清单。"""
        records = self._state.list("dataset", limit=1)
        return KronosDatasetManifest.model_validate(records[0]) if records else None

    def load_dataset(self, raw: str | None) -> dict[str, Any]:
        """加载并校验指定（或最近一次）Kronos 数据集快照。"""
        if raw is None:
            latest = self.inspect_latest_dataset()
            if latest is None:
                raise ValueError("请先准备 Kronos 数据集")
            raw = latest.dataset_dir
        payload = self._read_json(Path(raw) / "dataset.json")
        manifest = payload["manifest"]
        versions = payload["versions"]
        content: dict[str, Any] = {"days": manifest["days"], "versions": versions}
        if "quotes" in payload:
            content["quotes"] = payload["quotes"]
        if manifest["dataset_id"] != self._market.digest(content):
            raise ValueError("Kronos 数据集内容校验失败")
        manifest["dataset_dir"] = str(Path(raw).resolve())
        return payload

    def build_samples(
        self,
        data: dict[str, Any],
        lookback: int,
        *,
        proxy: bool,
        require_labels: bool = True,
    ) -> list[dict[str, Any]]:
        """按交易日切点构造严格 PIT 滚动输入窗口与未来两日标签。"""
        days = [date.fromisoformat(raw) for raw in data["manifest"]["days"]]
        versions = data["versions"]
        samples: list[dict[str, Any]] = []
        for index in range(lookback - 1, len(days) - 2):
            day = days[index]
            cutoff = self._market.at(day)
            history = days[index - lookback + 1 : index + 1]
            target = days[index + 1 : index + 3]
            rows = [self._market.input_as_of(versions, d, cutoff, proxy=proxy) for d in history]
            labels = [self._market.input_as_of(versions, d, self._market.at(d), proxy=proxy) for d in target]
            if any(row is None for row in rows) or (require_labels and any(row is None for row in labels)):
                continue
            inputs = [row for row in rows if row is not None]
            outputs = [row for row in labels if row is not None]
            samples.append(
                {
                    "day": day.isoformat(),
                    "target": [d.isoformat() for d in target],
                    "history": [d.isoformat() for d in history],
                    "inputs": [row["values"] for row in inputs],
                    "labels": [row["values"] for row in outputs] if len(outputs) == len(target) else [],
                    "cutoff": cutoff.isoformat(),
                }
            )
        return samples

    def prepare_dataset(self, request: KronosPrepareRequest, *, target_dir: Path) -> KronosPrepareReport:
        """冻结日棒版本、交易日索引与历史银行双边报价快照。"""
        if request.start_date and request.end_date and request.start_date > request.end_date:
            raise ValueError("开始日期不得晚于结束日期")
        self._market.capture(start=request.start_date, end=request.end_date)
        versions = self._market.versions()
        if request.start_date:
            versions = {day: rows for day, rows in versions.items() if day >= request.start_date.isoformat()}
        if request.end_date:
            versions = {day: rows for day, rows in versions.items() if day <= request.end_date.isoformat()}
        if not versions:
            raise ValueError("所选区间没有有效上金所日线")
        days = self._market.sessions(date.fromisoformat(min(versions)), date.fromisoformat(max(versions)))
        days = sorted(set(days) | {date.fromisoformat(raw) for raw in versions})
        date_keys = [day.isoformat() for day in days]
        quotes: dict[str, Any] = {}
        for day in days:
            until = self._market.at(day, "execution_end")
            bank = self._market.quote(day, as_of=until, synthetic=False, bank_only=True)
            paper = bank or self._market.quote(day, as_of=until, synthetic=True)
            if bank or paper:
                quotes[day.isoformat()] = {
                    "bank": bank.model_dump(mode="json") if bank else None,
                    "proxy": paper.model_dump(mode="json") if paper else None,
                }
        manifest: dict[str, Any] = {
            "dataset_dir": str(target_dir),
            "freq": request.freq,
            "days": date_keys,
            "start_date": min(date_keys),
            "end_date": max(date_keys),
            "dataset_id": self._market.digest({"days": date_keys, "versions": versions, "quotes": quotes}),
            "model_product": self._market.INPUT,
            "execution_product": self._market.BANK,
        }
        rows = [self._market.input_as_of(versions, day, self._market.at(day), proxy=True) for day in days]
        counts = Counter(row["availability"] if row else "missing" for row in rows)
        manifest["coverage"] = dict(counts)
        manifest["missing_volume"] = sum(bool(row and row["missing_volume"]) for row in rows)
        manifest["missing_amount"] = sum(bool(row and row["missing_amount"]) for row in rows)
        target_dir.mkdir(parents=True, exist_ok=False)
        with (target_dir / "bars.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamps", "open", "high", "low", "close", "volume", "amount"])
            writer.writerows([row["day"], *row["values"]] for row in rows if row is not None)
        self._write_json(target_dir / "dataset.json", {"manifest": manifest, "versions": versions, "quotes": quotes})
        self._state.put("dataset", str(target_dir), manifest)
        return KronosPrepareReport(manifest=KronosDatasetManifest.model_validate(manifest))
