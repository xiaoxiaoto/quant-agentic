"""按上海本地日志日期提取脱敏事件和可复核摘要。"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

DAY = "2026-12-10"
SOURCES = (
    "backend.log",
    "backend.stderr.log",
    "backend.stdout.log",
    "frontend.log",
    "web.stderr.log",
    "web.stdout.log",
)
FIELDS = ("source", "line", "local_time", "product", "event", "detail", "line_sha256")
ROUTE = re.compile(r"^HTTP 请求完成 method=(GET|POST|PUT|DELETE|PATCH) path=(/[a-z0-9/-]+) status=(\d{3})\b")


class LogExtractor:
    """本地日志事件提取与摘要生成器。"""

    @staticmethod
    def _classify(logger: str, message: str) -> tuple[str, str, str] | None:
        """仅投影品种失败清单和直接相关的账户、服务事件。"""
        prefix = "京东参考行情采集失败品种："
        if logger.endswith(".live_quotes") and message.startswith(prefix):
            products = [p.strip() for p in message.removeprefix(prefix).split(",")]
            if "CMBC-JCJ" in products:
                return "CMBC-JCJ", "参考行情采集失败", "轮询失败名单包含民生；具体错误未随此行落盘"
        if logger == "src.runtime.middleware":
            match = ROUTE.match(message)
            if match:
                method, path, status = match.groups()
                if path == "/api/v1/ledger/init-from-jd" and method == "POST":
                    return "未归因", "影子账本初始化响应", f"HTTP {status}；未记金额和克重"
                if path.startswith("/api/v1/paper/") and method == "GET" and int(status) >= 400:
                    return "未归因", "模拟盘查询失败", f"{method} {path} HTTP {status}"
        if logger == "src.services.execution.jd_sim_runner":
            for action in ("已停止", "已启动"):
                if action in message:
                    return "未归因", "京东模拟交易循环" + action, "进程生命周期"
        return None

    @classmethod
    def extract(cls, source_dir: Path, destination: Path) -> None:
        """按原文件的物理行号保留证据位置，对目标日源行做摘要。"""
        destination.mkdir(exist_ok=True, parents=True)
        counts, routes, inventory = Counter(), Counter(), {}
        with (destination / "logs_events.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(FIELDS)
            for name in SOURCES:
                digest = hashlib.sha256()
                first, last, total = None, None, 0
                with (source_dir / name).open("rb") as log:
                    for line_number, raw in enumerate(log, 1):
                        if not raw.startswith((DAY + " ").encode()):
                            continue
                        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                        fields = line.split(" | ", 4)
                        if len(fields) != 5:
                            continue
                        stamp, _, _, logger, message = fields
                        digest.update(raw)
                        total += 1
                        first = stamp if first is None else min(first, stamp)
                        last = stamp if last is None else max(last, stamp)
                        if logger == "src.runtime.middleware":
                            route = ROUTE.match(message)
                            if route:
                                routes[" ".join(route.groups())] += 1
                            elif message.startswith("HTTP 请求完成"):
                                raise ValueError("有未覆盖的已完成请求格式")
                        row = cls._classify(logger, message)
                        if row:
                            counts[row[1]] += 1
                            writer.writerow((name, line_number, stamp, *row, hashlib.sha256(raw).hexdigest()))
                inventory[name] = {
                    "rows": total,
                    "first": first,
                    "last": last,
                    "dated_rows_sha256": digest.hexdigest(),
                }
        result = {
            "local_date": DAY,
            "timezone": "Asia/Shanghai",
            "files": inventory,
            "events": counts,
            "completed_http_routes": routes,
        }
        (destination / "logs_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="项目 data/logs 目录")
    parser.add_argument("output", type=Path, help="复跑输出目录")
    args = parser.parse_args()
    LogExtractor.extract(args.source, args.output)
