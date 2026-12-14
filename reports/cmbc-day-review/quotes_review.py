"""提取冻结行情证据，逐笔复算点差、可见起点和缺价区间。"""

import argparse
import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
LOCAL = timezone(timedelta(hours=8))
REF = "CMBC-JCJ"
SYN = "SYNTHETIC_CMBC-JCJ"
START = datetime(2026, 12, 10, tzinfo=LOCAL)
END = START + timedelta(days=1)
AGE = timedelta(seconds=60)


class QuoteReview:
    @staticmethod
    def _stamp(dt: datetime) -> str:
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    @staticmethod
    def _save(path: Path, rows: Iterable[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)

    @staticmethod
    def extract(database: Path, output: Path) -> None:
        con = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        con.execute("BEGIN")
        days = con.execute(
            """
            SELECT date(received_at_utc, '+8 hours') local_day, count(*) records
            FROM reference_quotes WHERE product_code=? AND received_at_utc<?
            AND (strftime('%w',received_at_utc,'+8 hours') IN ('2','3','4','5')
              OR (strftime('%w',received_at_utc,'+8 hours')='1' AND time(received_at_utc,'+8 hours') >= '09:00:00')
              OR (strftime('%w',received_at_utc,'+8 hours')='6' AND time(received_at_utc,'+8 hours') < '02:30:00'))
            GROUP BY local_day ORDER BY local_day DESC
        """,
            (REF, QuoteReview._stamp(END)),
        ).fetchall()
        if not days or days[0]["local_day"] != START.date().isoformat():
            raise ValueError("所给数据按固定规则未选中封存日期")
        QuoteReview._save(output / "selection.jsonl", map(dict, days))
        for table, where, args in [
            ("reference_quotes", "product_code=?", (REF,)),
            ("quotes", "(source_id=? OR product_code=? OR product_code='GOLD_ACCUMULATION')", (SYN, REF)),
        ]:
            fields = [r["name"] for r in con.execute(f"pragma table_info({table})") if r["name"] != "raw_json"]
            rows = con.execute(
                f"SELECT {','.join(fields)} FROM {table} WHERE {where} AND received_at_utc>=? "
                "AND received_at_utc<? ORDER BY received_at_utc,id",
                (*args, QuoteReview._stamp(START - AGE), QuoteReview._stamp(END)),
            )
            QuoteReview._save(output / (table + ".jsonl"), map(dict, rows))
        con.close()

    @staticmethod
    def run(inputs: Path, output: Path) -> None:
        def load(name: str) -> list[dict[str, Any]]:
            return [json.loads(line) for line in (inputs / name).read_text().splitlines()]

        refs = load("reference_quotes.jsonl")
        quotes = load("quotes.jsonl")
        by_id = {r["quote_id"]: r for r in refs}
        paired = set()
        pairs, issues, windows = [], [], []
        for q in quotes:
            if q["source_id"] != SYN:
                issues.append({"quote_id": q["quote_id"], "差异": "另行核对双边来源与品种归属"})
                continue
            r = by_id.get(q["quote_id"].removeprefix("syn_CMBC-JCJ_"))
            if r is None:
                issues.append({"quote_id": q["quote_id"], "差异": "缺关联单边价"})
                continue
            paired.add(r["id"])
            bid = round(Decimal(str(r["price"])) * Decimal(".999"), 4)
            ask = round(Decimal(str(r["price"])) * Decimal("1.001"), 4)
            deltas = [Decimal(str(q[k])) - expected for k, expected in [("bid_price", bid), ("ask_price", ask)]]
            clocks = [r.get(k) for k in ("quote_at_utc", "received_at_utc", "available_at_utc")]
            clocks += [q.get(k) for k in ("quote_at_utc", "received_at_utc", "available_at_utc", "pit_cutoff_utc")]
            visible = (
                max(datetime.fromisoformat(clock) for clock in clocks if isinstance(clock, str))
                if all(isinstance(clock, str) and clock for clock in clocks)
                else None
            )
            expiry = datetime.fromisoformat(q["quote_at_utc"]) + AGE
            checks = {
                "项目浮点公式": (q["bid_price"], q["ask_price"])
                == (round(r["price"] * 0.999, 4), round(r["price"] * 1.001, 4)),
                "来源时间和载荷摘要": all(
                    q[k] == r[k] for k in ("quote_at_utc", "received_at_utc", "available_at_utc", "payload_hash")
                ),
                "价格方向和单位": r["unit"] == "CNY/g" and r["price_side"] == "reference" and not r["is_tradable"],
                "模拟资格": q["product_code"] == "GOLD_ACCUMULATION"
                and q["is_synthetic"] == 1
                and q["is_tradable"] == 1
                and q["quality_state"] == r["quality_state"] == "NORMAL"
                and q["ask_price"] >= q["bid_price"] > 0,
                "登记时可见且新鲜": visible is not None
                and visible <= expiry
                and r["received_at_utc"] <= r["available_at_utc"],
            }
            if all(checks.values()) and visible is not None and expiry > START:
                windows.append((max(START, visible), min(expiry, END)))
            if datetime.fromisoformat(q["received_at_utc"]) < START:
                continue
            failed = [k for k, v in checks.items() if not v]
            if r["quote_at_utc"] > r["received_at_utc"]:
                failed.append("源时间晚于接收")
            if any(deltas):
                failed.append("十进制半偶舍入差异")
            row: dict[str, Any] = {
                "reference_id": r["id"],
                "quote_id": q["quote_id"],
                "reference": r["price"],
                "bid": q["bid_price"],
                "ask": q["ask_price"],
                "bid_diff": str(deltas[0]),
                "ask_diff": str(deltas[1]),
                "visible_at": visible.astimezone(LOCAL).isoformat() if visible else None,
                "fresh_through": expiry.astimezone(LOCAL).isoformat(),
                "failed": failed,
            }
            pairs.append(row)
            if failed:
                issues.append(row)
        for r in refs:
            if r["id"] not in paired and datetime.fromisoformat(r["received_at_utc"]) >= START:
                issues.append({"reference_id": r["id"], "差异": "缺合成报价"})
        gaps: list[dict[str, Any]] = []
        cursor = START
        for left, right in sorted(windows) + [(END, END)]:
            if left > cursor:
                gaps.append(
                    {
                        "start_local": cursor.astimezone(LOCAL).isoformat(),
                        "end_local": left.astimezone(LOCAL).isoformat(),
                        "duration_s": round((left - cursor).total_seconds(), 6),
                    }
                )
            cursor = max(cursor, right)
        for name, rows in [("quote_checks", pairs), ("quote_differences", issues), ("missing_intervals", gaps)]:
            QuoteReview._save(output / (name + ".jsonl"), rows)
        print(
            json.dumps(
                {
                    "pairs": len(pairs),
                    "issues": len(issues),
                    "gaps": len(gaps),
                    "gap_seconds": round(sum(g["duration_s"] for g in gaps), 6),
                    "reference_quality": dict(
                        Counter(
                            r["quality_state"] for r in refs if datetime.fromisoformat(r["received_at_utc"]) >= START
                        )
                    ),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.db:
        QuoteReview.extract(args.db, args.out)
    QuoteReview.run(args.out if args.db else args.inputs, args.out)
