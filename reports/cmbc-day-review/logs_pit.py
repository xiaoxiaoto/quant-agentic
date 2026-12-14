"""只使用包内投影，逐条查询民生采集失败时最后已收到且可见的报价。"""

import bisect
import csv
import json
import operator
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


class LogPitResolver:
    """失败事件时点可见报价核对器。"""

    @staticmethod
    def _load_index(path: Path) -> tuple[list[datetime], list[dict[str, Any]]]:
        """时间取接收、可用及显式 PIT 门槛三者的最晚者。"""
        rows: list[tuple[datetime, int, dict[str, Any]]] = []
        with path.open(encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                if not item["available_at_utc"] or item["quality_state"] != "NORMAL":
                    continue
                cutoff = max(
                    datetime.fromisoformat(item[key])
                    for key in ("available_at_utc", "received_at_utc", "pit_cutoff_utc")
                    if item.get(key)
                )
                rows.append((cutoff, item["id"], item))
        rows.sort(key=operator.itemgetter(slice(2)))
        return [row[0] for row in rows], [row[2] for row in rows]

    @staticmethod
    def _evidence(
        index: tuple[list[datetime], list[dict[str, Any]]],
        when: datetime,
    ) -> tuple[int | str, int | str, float | str]:
        """返回事件记录秒的起止两侧可见最新记录；发生秒内竞态时保留两个编号。"""
        stamps, quotes = index
        left = bisect.bisect_right(stamps, when) - 1
        right = bisect.bisect_left(stamps, when + timedelta(seconds=1)) - 1
        start_quote = quotes[left] if left >= 0 else None
        return (
            start_quote["id"] if start_quote else "",
            quotes[right]["id"] if right >= 0 else "",
            (when - datetime.fromisoformat(start_quote["quote_at_utc"])).total_seconds() if start_quote else "",
        )

    @classmethod
    def run(cls, root: Path, output: Path) -> None:
        """在秒级日志精度下核对每个失败事件。"""
        ref, synth = (cls._load_index(root / f) for f in ("reference_quotes.jsonl", "quotes.jsonl"))
        with (
            (root / "logs_events.csv").open(encoding="utf-8") as src,
            output.open("w", encoding="utf-8", newline="") as out,
        ):
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(
                (
                    "源行号",
                    "上海时间",
                    "秒初参考行ID",
                    "秒末参考行ID",
                    "秒初参考价龄_秒",
                    "秒初模拟行ID",
                    "秒末模拟行ID",
                    "秒初模拟价龄_秒",
                )
            )
            for event in csv.DictReader(src):
                if event["product"] == "CMBC-JCJ" and event["event"] == "参考行情采集失败":
                    when = datetime.fromisoformat(event["local_time"] + "+08:00")
                    writer.writerow(
                        (event["line"], event["local_time"], *cls._evidence(ref, when), *cls._evidence(synth, when))
                    )


if __name__ == "__main__":
    LogPitResolver.run(Path(sys.argv[1]), Path(sys.argv[2]))
