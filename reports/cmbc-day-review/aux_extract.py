"""从静态 SQLite 副本提取民生行情辅助证据，仅输出明确列出的字段。"""

import argparse
import json
import sqlite3
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

DAY = "2026-12-10"
PRODUCT = "CMBC-JCJ"


class AuxExtractor:
    """民生行情辅助证据提取器。"""

    @staticmethod
    def extract(connection: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
        """提取按本地日期命中或在当日采集的行情，以及当天涉及的持仓状态。"""

        def rows(query: str, args: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
            return [dict(row) for row in connection.execute(query, args)]

        evidence: dict[str, list[dict[str, Any]]] = {}
        for table, stamp, fields in (
            ("market_time_sharing", "trade_time_utc", "granularity, last_price"),
            ("market_kline_bars", "bar_time_utc", "interval, close_price, available_at_utc"),
            (
                "market_kline_bar_revisions",
                "bar_time_utc",
                "interval, close_price, available_at_utc, effective_available_at_utc",
            ),
        ):
            evidence[table] = rows(
                f"""
                SELECT id, product_code, source, {stamp}, {fields}, collected_at_utc
                  FROM {table}
                 WHERE product_code=? AND (
                       date({stamp}, '+8 hours')=? OR date(collected_at_utc, '+8 hours')=?)
                 ORDER BY id
            """,
                (PRODUCT, DAY, DAY),
            )

        previous: dict[str, Decimal] = {}
        observations: list[dict[str, Any]] = []
        for row in connection.execute(
            """
            SELECT id, scope, raw_json, collected_at, checked_at FROM jd_collection_snapshots
            WHERE scope LIKE 'holdings:%' AND date(collected_at, '+8 hours')<=?
            ORDER BY julianday(collected_at), id
        """,
            (DAY,),
        ):
            record = json.loads(row["raw_json"], parse_float=Decimal)
            matching = [v for v in record["holdingList"] if v["bankCode"].upper() == "CMBC" or "民生" in v["bankName"]]
            current = sum((Decimal(v["totalGram"]) for v in matching), Decimal(0))
            prior = previous.get(row["scope"])
            previous[row["scope"]] = current
            if (
                datetime.fromisoformat(row["checked_at"]).timestamp()
                < datetime.fromisoformat(DAY + "T00:00:00+08:00").timestamp()
            ):
                continue
            observations.append(
                {
                    "id": row["id"],
                    "collected_at": row["collected_at"],
                    "checked_at": row["checked_at"],
                    "cmbc_item_count": len(matching),
                    "cmbc_grams_changed_since_previous_snapshot": None if prior is None else prior != current,
                }
            )
        evidence["holdings_observations"] = observations
        return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="已冻结且已合并 WAL 的 SQLite 文件")
    options = parser.parse_args()
    with sqlite3.connect(options.database.resolve().as_uri() + "?immutable=1", uri=True) as db:
        db.row_factory = sqlite3.Row
        print(json.dumps(AuxExtractor.extract(db), indent=2, ensure_ascii=False))
