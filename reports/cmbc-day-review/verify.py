"""验证封存清单，离线复算行情、缺口和账本，并可对原库与原日志重新取证。"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SOURCE_SHA256 = "b3eb76c47137f2c3e2d20cf5c84a9c402d15a33c3eb852fda33a2f07911f1f30"


class ReviewVerifier:
    @staticmethod
    def _digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    @staticmethod
    def _compare(output, files):
        for name in files:
            if (ROOT / name).read_bytes() != (output / name).read_bytes():
                raise SystemExit(f"复算差异：{name}")

    @classmethod
    def run(cls, database, logs):
        for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
            digest, name = entry.split("  ", 1)
            if cls._digest(ROOT / name) != digest:
                raise SystemExit(f"封存摘要不符：{name}")
        with (ROOT / "logs_events.csv").open() as stream:
            counts = Counter(row["event"] for row in csv.DictReader(stream))
        if counts != json.loads((ROOT / "logs_summary.json").read_text())["events"]:
            raise SystemExit("日志分类计数不一致")
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)

            def execute(name, *args, **kwargs):
                subprocess.run([sys.executable, ROOT / name, *args], check=True, **kwargs)

            results = ["quote_checks.jsonl", "quote_differences.jsonl", "missing_intervals.jsonl"]
            execute("quotes_review.py", "--out", dest)
            cls._compare(dest, results)
            execute("logs_pit.py", ROOT, dest / "logs_pit.csv")
            cls._compare(dest, ["logs_pit.csv"])
            execute("ledger_review.py")
            if database:
                if cls._digest(database) != SOURCE_SHA256:
                    raise SystemExit("原库 SHA-256 与本次冻结文件不同")
                execute("quotes_review.py", "--db", database, "--out", dest)
                cls._compare(dest, results + ["selection.jsonl", "quotes.jsonl", "reference_quotes.jsonl"])
                execute("ledger_review.py", "--source", database)
                with (dest / "aux_evidence.json").open("wb") as stream:
                    execute("aux_extract.py", database, stdout=stream)
                cls._compare(dest, ["aux_evidence.json"])
            if logs:
                execute("logs_extract.py", logs, dest)
                cls._compare(dest, ["logs_events.csv", "logs_summary.json"])
        print("封存清单及所选复核项目均一致。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="冻结数据库")
    parser.add_argument("--logs", type=Path, help="含当日行的原日志目录")
    args = parser.parse_args()
    ReviewVerifier.run(args.source, args.logs)
