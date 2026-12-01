"""Kronos 实验、输入版本和影子执行记录的持久化。"""

import json
import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from typing import Any


class KronosRepository:
    """按记录类别和幂等键保存可查询的 JSON 记录。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._path = root / "state.sqlite3"

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path, timeout=15)) as connection, connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS records ("
                "kind TEXT, key TEXT, payload TEXT NOT NULL, PRIMARY KEY(kind, key))"
            )
            yield connection

    @contextmanager
    def locked(self, name: str) -> Generator[None, None, None]:
        """进程间互斥，进程退出后由操作系统释放。"""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / f"{name}.lock").open("ab") as handle:
            flock(handle, LOCK_EX | LOCK_NB)
            yield

    def put(self, kind: str, key: str, payload: dict[str, Any], *, replace: bool = False) -> None:
        """持久化事件，默认比较同键内容并保留原记录。"""
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
        with self._connect() as connection:
            if replace:
                connection.execute("INSERT OR REPLACE INTO records VALUES (?, ?, ?)", (kind, key, encoded))
            else:
                row = connection.execute(
                    "SELECT payload FROM records WHERE kind = ? AND key = ?",
                    (kind, key),
                ).fetchone()
                if row is not None and row[0] != encoded:
                    raise ValueError(f"Kronos 幂等记录冲突：{kind}/{key}")
                connection.execute("INSERT OR IGNORE INTO records VALUES (?, ?, ?)", (kind, key, encoded))

    def get(self, kind: str, key: str) -> dict[str, Any] | None:
        """按持久化幂等键读取记录。"""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM records WHERE kind = ? AND key = ?",
                (kind, key),
            ).fetchone()
            return json.loads(row[0]) if row else None

    def list(self, kind: str, *, limit: int = -1) -> list[dict[str, Any]]:
        """按写入先后倒序返回记录。"""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM records WHERE kind = ? ORDER BY rowid DESC LIMIT ?",
                (kind, limit),
            )
            return [json.loads(row[0]) for row in rows]
