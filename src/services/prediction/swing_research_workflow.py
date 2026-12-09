"""中短线波段（1d/3d/1w/2w/1m）离线研究编排服务。

提供安全冻结（freeze）、独立预检（preflight）、四盘滚动搜索与全量消融冻结（validate）、
历史已见窗口对照回放（historical-replay）、跨目录原子单次留出验收（accept）
以及基于底层明细独立复算的报告核验（verify-report）六阶段闭环，
严格隔离线上生产库、模型注册表与实盘配置。
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import sqlite3
import subprocess
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from scipy.stats import spearmanr

from src.agents.base_artifact import BaseArtifactError, BaseArtifactStore
from src.commons.logging import LogManager
from src.contracts.domains.event import MacroCalendarEvent, NewsEvent
from src.contracts.domains.execution import RFQRequest
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule, ProductConfig, SessionConfig
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.session import BasisReferenceBar
from src.contracts.enums.trading import HoldingPeriod, SessionFactorAblation, SessionMode, TradeDirection
from src.contracts.schemas.fusion import (
    FullPipelineCandidateResult,
    FullPipelineExperimentRequest,
    FullPipelineSearchRequest,
    FullPipelineSnapshotEvidence,
)
from src.repositories.fusion_pipeline_search import SwingHoldoutRegistryRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.product import ProductRepository
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.market.session_calendar import SessionCalendar
from src.services.market.session_windows import MarketSessionEngine
from src.services.prediction.base_model_factors import BaseModelSelector, BaseModelUnavailableError, SelectedBaseModels
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_search import FullPipelineSearchService
from src.services.risk.news_risk import NewsRiskEngine

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class SwingResearchWorkflowService:
    """编排中短线波段离线研究全流程：冻结、预检、验证冻结、历史对照、单次验收与报告核验。"""

    _DEFAULT_INSTRUMENT_ID: ClassVar[str] = "CZBANK_GOLD"
    _DEFAULT_KLINE_PRODUCT: ClassVar[str] = "WG-XAUUSD"
    _DEFAULT_KLINE_SOURCE: ClassVar[str] = "dukascopy_bid"
    _DEFAULT_KLINE_INTERVAL: ClassVar[str] = "m15"
    _DEFAULT_EVAL_START_UTC: ClassVar[str] = "2025-01-01T00:00:00+00:00"
    _DEFAULT_SPREAD_PCT: ClassVar[float] = 0.002
    _DEFAULT_INITIAL_CASH_CNY: ClassVar[float] = 100000.0
    _DEFAULT_SEED: ClassVar[int] = 42
    _DEFAULT_DAILY_LOSS_TRIGGER_PCT: ClassVar[float] = 0.02
    _DEFAULT_WEEKLY_LOSS_TRIGGER_PCT: ClassVar[float] = 0.05
    _DEFAULT_MAX_QUOTE_AGE_SECONDS: ClassVar[float] = 60.0
    _DEFAULT_MIN_REAL_QUOTE_COVERAGE: ClassVar[float] = 0.95
    _AUTHORIZED_QUOTE_SOURCES_BY_PRODUCT: ClassVar[dict[str, tuple[str, ...]]] = {
        "CZBANK_GOLD": ("czbank_otc", "czbank_live", "jd_czbank_rfq"),
        "SGE_AU9999": ("sge_live", "sge_rfq"),
    }
    _SWING_HORIZONS: ClassVar[tuple[HoldingPeriod, ...]] = (
        HoldingPeriod.D1,
        HoldingPeriod.D3,
        HoldingPeriod.W1,
        HoldingPeriod.W2,
        HoldingPeriod.M1,
    )
    _HORIZON_TRADING_DAYS: ClassVar[dict[str, int]] = {
        "1d": 1,
        "3d": 3,
        "1w": 5,
        "2w": 10,
        "1m": 21,
    }
    _PREVIOUS_SNAPSHOT_MANIFEST: ClassVar[Path] = Path("data/research/intraday_opt_20261207_v1/snapshot_manifest.json")
    _DEFAULT_MODE_ABLATION: ClassVar[dict[SessionMode, SessionFactorAblation]] = {
        SessionMode.ASIA: SessionFactorAblation.ASIA_FACTORS,
        SessionMode.EUROPE: SessionFactorAblation.SESSION_TAGS,
        SessionMode.US: SessionFactorAblation.US_FACTORS,
        SessionMode.FUSED: SessionFactorAblation.US_FACTORS,
    }
    _ALL_SESSION_MODES: ClassVar[tuple[SessionMode, ...]] = (
        SessionMode.ASIA,
        SessionMode.EUROPE,
        SessionMode.US,
        SessionMode.FUSED,
    )
    _STRESS_SCENARIO_NAMES: ClassVar[tuple[str, ...]] = (
        "spread_1.5x_slip_5bp_delay_120s",
        "spread_2.0x_slip_10bp_delay_300s",
    )

    @staticmethod
    def _sha256_file(path: Path) -> str:
        """流式计算文件的 SHA-256 摘要。"""
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(4 * 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _atomic_write_text(target: Path, content: str) -> None:
        """在同一目录创建临时文件并 fsync 后原子替换目标文件。"""
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
        """将结构化字典序列化并原子落盘，随后回读验证 JSON 完整性。"""
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        SwingResearchWorkflowService._atomic_write_text(target, text)
        json.loads(target.read_text(encoding="utf-8"))

    @staticmethod
    @contextmanager
    def _file_lock(lock_path: Path, *, non_blocking: bool = False) -> Generator[None, None, None]:
        """跨进程文件排他锁，支持阻塞或非阻塞独占获取。"""
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as fh:
            flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0)
            try:
                fcntl.flock(fh.fileno(), flags)
            except BlockingIOError as exc:
                raise ValueError(f"无法获取独占执行锁（已有进程正在操作）：{lock_path}") from exc
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _git_metadata() -> dict[str, Any]:
        """采集当前工作树的 Git HEAD、未提交改动计数与锁文件摘要（只读）。"""
        head = "unknown"
        dirty_count = 0
        try:
            head_res = subprocess.run(
                ["git", "--no-optional-locks", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if head_res.returncode == 0:
                head = head_res.stdout.strip()
            status_res = subprocess.run(
                ["git", "--no-optional-locks", "status", "--short"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if status_res.returncode == 0:
                dirty_count = len([line for line in status_res.stdout.splitlines() if line.strip()])
        except Exception:
            pass
        uv_lock = Path("uv.lock")
        uv_lock_sha = SwingResearchWorkflowService._sha256_file(uv_lock) if uv_lock.exists() else None
        return {"git_head": head, "dirty_file_count": dirty_count, "uv_lock_sha256": uv_lock_sha}

    @staticmethod
    def _parse_iso_utc(raw: str) -> datetime:
        """解析 ISO8601 字符串并归一化到 UTC。"""
        clean = raw.strip()
        if clean.endswith("Z"):
            clean = clean[:-1] + "+00:00"
        dt = datetime.fromisoformat(clean)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)

    @staticmethod
    def _interval_delta(interval: str) -> timedelta:
        """返回 K 线周期对应的时长增量。"""
        mapping = {
            "m1": timedelta(minutes=1),
            "m5": timedelta(minutes=5),
            "m15": timedelta(minutes=15),
            "m30": timedelta(minutes=30),
            "m60": timedelta(hours=1),
            "day": timedelta(days=1),
        }
        return mapping.get(interval, timedelta(minutes=15))

    @staticmethod
    def _paths_refer_to_same_file(path_a: Path, path_b: Path) -> bool:
        """判断两个路径是否指向同一底层文件（含符号链接、硬链接与目录别名）。"""
        try:
            if path_a.exists() and path_b.exists() and os.path.samefile(path_a, path_b):
                return True
        except OSError:
            pass
        try:
            if path_a.resolve() == path_b.resolve():
                return True
        except OSError:
            pass
        # 目标文件尚未创建时，比较父目录同一性与文件名
        try:
            if (
                path_a.parent.exists()
                and path_b.parent.exists()
                and os.path.samefile(path_a.parent, path_b.parent)
                and path_a.name == path_b.name
            ):
                return True
        except OSError:
            pass
        return False

    @classmethod
    def _resolve_shared_registry(
        cls,
        run_dir: Path,
        *,
        shared_registry_dir: Path | None = None,
        legacy_research_root: Path | None = None,
        import_default_history: bool = True,
    ) -> SwingHoldoutRegistryRepository:
        """构造跨批次共享留出消费登记仓储（默认位于研究根目录下的 _shared_holdout_registry）。"""
        reg_dir = shared_registry_dir or (run_dir.parent / "_shared_holdout_registry")
        leg_root = legacy_research_root if legacy_research_root is not None else run_dir.parent
        return SwingHoldoutRegistryRepository(
            reg_dir,
            legacy_research_root=leg_root,
            import_default_history=import_default_history,
        )

    @classmethod
    def _build_horizon_frequency_alignment(
        cls,
        *,
        eval_interval: str,
        train_intervals: Sequence[str],
        forecast_steps: int,
    ) -> dict[str, dict[str, Any]]:
        """构建并冻结五期限与训练/推理频率、重采样可见时刻及预测步长的显式对齐协议。"""
        alignment: dict[str, dict[str, Any]] = {}
        has_day = "day" in train_intervals
        has_m60 = "m60" in train_intervals
        for h in cls._SWING_HORIZONS:
            td = cls._HORIZON_TRADING_DAYS[h.value]
            if td >= 5:
                # 周度及以上期限必须由已完结日线 as-of 对齐支撑，拒绝用 24 根 m15（仅 6 小时）冒充月度预测
                aligned_train_interval = "day" if has_day else None
                effective_steps = min(forecast_steps, td) if has_day else 0
                verified = bool(has_day and forecast_steps >= td)
                policy = "as_of_completed_daily_bar" if verified else "unverified_horizon_step_mismatch"
            else:
                aligned_train_interval = "day" if has_day else ("m60" if has_m60 else None)
                effective_steps = min(forecast_steps, td if has_day else td * 24)
                verified = bool(aligned_train_interval is not None and effective_steps >= 1)
                policy = "as_of_completed_daily_or_hourly_bar" if verified else "unverified_horizon_step_mismatch"
            alignment[h.value] = {
                "horizon": h.value,
                "target_trading_days": td,
                "eval_interval": eval_interval,
                "train_intervals": list(train_intervals),
                "aligned_train_interval": aligned_train_interval,
                "forecast_steps": forecast_steps,
                "effective_horizon_steps": effective_steps,
                "resample_visibility_policy": policy,
                "verified": verified,
            }
        return alignment

    @classmethod
    def _build_derived_clock_registry(cls, snapshot_db: Path) -> dict[str, Any]:
        """只读扫描原始快照中缺失原生 available_at_utc 的行，按来源规则生成独立派生时钟台账（不改写原库）。"""
        conn = sqlite3.connect(f"file:{snapshot_db}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            series_summaries: list[dict[str, Any]] = []
            total_missing = 0
            for row in cur.execute(
                """
                SELECT product_code, source, interval, COUNT(*),
                       SUM(CASE WHEN available_at_utc IS NULL THEN 1 ELSE 0 END),
                       MIN(bar_time_utc), MAX(bar_time_utc)
                FROM market_kline_bars
                GROUP BY product_code, source, interval
                ORDER BY product_code, source, interval
                """
            ):
                prod, src, itv, total_cnt, null_cnt, min_bt, max_bt = row
                null_cnt_i = int(null_cnt or 0)
                total_missing += null_cnt_i
                rule_name = "native_available_at"
                evidence_mode = "strict_native"
                if null_cnt_i > 0:
                    if str(src).startswith("dukascopy_") or str(src).startswith("histdata_"):
                        rule_name = f"bar_close_plus_{itv}_derived_proxy"
                        evidence_mode = "derived_clock_proxy"
                    elif str(prod) == "SGE-Au99.99" and str(src) == "sge_daily" and str(itv) == "day":
                        rule_name = "sge_shanghai_1530_cst_derived_proxy"
                        evidence_mode = "derived_clock_proxy"
                    else:
                        rule_name = "missing_clock_unverified"
                        evidence_mode = "missing_clock_proxy_only"
                series_summaries.append(
                    {
                        "product_code": str(prod),
                        "source": str(src),
                        "interval": str(itv),
                        "total_rows": int(total_cnt),
                        "missing_native_clock_rows": null_cnt_i,
                        "derived_clock_rule": rule_name,
                        "pit_evidence_mode": evidence_mode,
                        "min_bar_time_utc": min_bt,
                        "max_bar_time_utc": max_bt,
                    }
                )
            digest = hashlib.sha256(
                json.dumps(series_summaries, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            return {
                "snapshot_db_mutated": False,
                "total_missing_native_clock_rows": total_missing,
                "series_clocks": series_summaries,
                "registry_digest": digest,
            }
        finally:
            conn.close()

    @classmethod
    def _collect_snapshot_inventory(
        cls,
        snapshot_db: Path,
        *,
        instrument_id: str,
        authorized_quote_sources: Sequence[str],
    ) -> dict[str, Any]:
        """只读统计原始快照库中的行情、授权银行报价、新闻、宏观与修订记录。"""
        conn = sqlite3.connect(f"file:{snapshot_db}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            integrity = cur.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise ValueError(f"隔离快照完整性校验失败：{integrity}")

            table_counts: dict[str, int] = {}
            for table in (
                "market_kline_bars",
                "market_kline_bar_revisions",
                "quotes",
                "reference_quotes",
                "news_events",
                "macro_events",
                "instruments",
                "model_registry",
            ):
                exists = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
                if exists:
                    table_counts[table] = int(cur.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])

            kline_series: list[dict[str, Any]] = []
            for row in cur.execute(
                """
                SELECT product_code, source, interval, COUNT(*),
                       MIN(bar_time_utc), MAX(bar_time_utc), MAX(available_at_utc),
                       SUM(CASE WHEN available_at_utc IS NULL THEN 1 ELSE 0 END)
                FROM market_kline_bars
                GROUP BY product_code, source, interval
                ORDER BY product_code, source, interval
                """
            ):
                kline_series.append(
                    {
                        "product_code": row[0],
                        "source": row[1],
                        "interval": row[2],
                        "row_count": int(row[3]),
                        "min_bar_time_utc": row[4],
                        "max_bar_time_utc": row[5],
                        "max_available_at_utc": row[6],
                        "null_available_at_count": int(row[7] or 0),
                    }
                )

            quote_series: list[dict[str, Any]] = []
            auth_sources_set = {s.lower() for s in authorized_quote_sources}
            target_prod_upper = instrument_id.upper()
            target_real_bank_quotes_count = 0
            for row in cur.execute(
                """
                SELECT product_code, source_id, is_synthetic, is_tradable, COUNT(*),
                       MIN(quote_at_utc), MAX(quote_at_utc), MAX(available_at_utc)
                FROM quotes
                GROUP BY product_code, source_id, is_synthetic, is_tradable
                ORDER BY product_code, source_id, is_synthetic, is_tradable
                """
            ):
                q_prod = str(row[0] or "")
                q_src = str(row[1] or "")
                is_syn = bool(row[2])
                is_trad = bool(row[3])
                cnt = int(row[4])
                is_authorized_target = (
                    (not is_syn)
                    and is_trad
                    and q_prod.upper() == target_prod_upper
                    and q_src.lower() in auth_sources_set
                )
                if is_authorized_target:
                    target_real_bank_quotes_count += cnt
                quote_series.append(
                    {
                        "product_code": q_prod,
                        "source_id": q_src,
                        "is_synthetic": is_syn,
                        "is_tradable": is_trad,
                        "authorized_for_target_product": is_authorized_target,
                        "row_count": cnt,
                        "min_quote_at_utc": row[5],
                        "max_quote_at_utc": row[6],
                        "max_available_at_utc": row[7],
                    }
                )

            has_fx = any("USDCNY" in str(item["product_code"]).upper() for item in kline_series)
            news_row = (
                cur.execute("SELECT COUNT(*), MIN(available_at), MAX(available_at) FROM news_events").fetchone()
                if "news_events" in table_counts
                else (0, None, None)
            )
            macro_row = (
                cur.execute("SELECT COUNT(*), MIN(scheduled_at), MAX(scheduled_at) FROM macro_events").fetchone()
                if "macro_events" in table_counts
                else (0, None, None)
            )
            return {
                "integrity": integrity,
                "table_row_counts": table_counts,
                "kline_series": kline_series,
                "quote_series": quote_series,
                "target_product_authorized_real_quotes": target_real_bank_quotes_count,
                "real_bank_quotes_available": target_real_bank_quotes_count > 0,
                "basis_data_ready": has_fx,
                "news_events_summary": {
                    "count": int(news_row[0] or 0),
                    "min_available_at": news_row[1],
                    "max_available_at": news_row[2],
                },
                "macro_events_summary": {
                    "count": int(macro_row[0] or 0),
                    "min_event_time": macro_row[1],
                    "max_event_time": macro_row[2],
                },
            }
        finally:
            conn.close()

    @classmethod
    def _compute_series_content_diff(
        cls,
        prev_db: Path,
        curr_db: Path,
        *,
        product_code: str,
        source: str,
        interval: str,
    ) -> dict[str, Any]:
        """流式按时间键对比新旧两库同一序列的内容摘要、末端新增、历史回填与等行数修订。"""
        p_conn = sqlite3.connect(f"file:{prev_db}?mode=ro", uri=True)
        c_conn = sqlite3.connect(f"file:{curr_db}?mode=ro", uri=True)
        try:
            sql = """
                SELECT bar_time_utc, open_price, high_price, low_price, close_price, available_at_utc
                FROM market_kline_bars
                WHERE product_code = ? AND source = ? AND interval = ?
                ORDER BY bar_time_utc ASC
            """
            prev_rows: dict[str, tuple[float, float, float, float, str | None]] = {}
            prev_max_bt: str | None = None
            for bt, op, hi, lo, cl, av in p_conn.execute(sql, (product_code, source, interval)):
                bt_s = str(bt)
                prev_rows[bt_s] = (float(op), float(hi), float(lo), float(cl), str(av) if av is not None else None)
                prev_max_bt = bt_s

            tail_added = 0
            backfilled = 0
            modified_price = 0
            modified_clock = 0
            curr_keys: set[str] = set()
            prev_overlap_hasher = hashlib.sha256()
            curr_overlap_hasher = hashlib.sha256()

            for bt, op, hi, lo, cl, av in c_conn.execute(sql, (product_code, source, interval)):
                bt_s = str(bt)
                curr_keys.add(bt_s)
                c_val = (float(op), float(hi), float(lo), float(cl), str(av) if av is not None else None)
                if bt_s not in prev_rows:
                    if prev_max_bt is None or bt_s > prev_max_bt:
                        tail_added += 1
                    else:
                        backfilled += 1
                else:
                    p_val = prev_rows[bt_s]
                    prev_overlap_hasher.update(f"{bt_s}|{p_val}\n".encode())
                    curr_overlap_hasher.update(f"{bt_s}|{c_val}\n".encode())
                    if p_val[:4] != c_val[:4]:
                        modified_price += 1
                    if p_val[4] != c_val[4]:
                        modified_clock += 1

            missing_in_curr = len(set(prev_rows.keys()) - curr_keys)
            p_digest = prev_overlap_hasher.hexdigest()
            c_digest = curr_overlap_hasher.hexdigest()
            return {
                "product_code": product_code,
                "source": source,
                "interval": interval,
                "prev_row_count": len(prev_rows),
                "curr_row_count": len(curr_keys),
                "tail_added_rows": tail_added,
                "backfilled_rows": backfilled,
                "modified_price_rows": modified_price,
                "modified_clock_rows": modified_clock,
                "missing_in_current_rows": missing_in_curr,
                "overlap_content_digest_changed": p_digest != c_digest,
                "prev_overlap_digest": p_digest[:16],
                "curr_overlap_digest": c_digest[:16],
            }
        finally:
            p_conn.close()
            c_conn.close()

    @classmethod
    def _compute_diff_vs_previous(
        cls,
        current_db: Path,
        current_inventory: dict[str, Any],
        *,
        previous_manifest_path: Path | None = None,
    ) -> dict[str, Any]:
        """对比上一轮快照清单与原始库，逐序列检出末端新增、区间回填与等行数历史修订。"""
        manifest_file = previous_manifest_path or cls._PREVIOUS_SNAPSHOT_MANIFEST
        if not manifest_file.exists():
            return {"previous_snapshot_found": False}
        prev = json.loads(manifest_file.read_text(encoding="utf-8"))
        prev_db_raw = prev.get("snapshot_db")
        prev_db = Path(prev_db_raw) if prev_db_raw else None
        if prev_db is not None and not prev_db.is_absolute():
            prev_db = (Path.cwd() / prev_db).resolve()
        prev_db_available = prev_db is not None and prev_db.is_file()

        prev_map = {(s["product_code"], s["source"], s["interval"]): s for s in prev.get("kline_series", [])}
        curr_map = {
            (s["product_code"], s["source"], s["interval"]): s for s in current_inventory.get("kline_series", [])
        }
        added_series: list[dict[str, Any]] = []
        changed_series: list[dict[str, Any]] = []
        unchanged_overlap_count = 0
        for key, c_item in sorted(curr_map.items()):
            if key not in prev_map:
                added_series.append(
                    {
                        "product_code": key[0],
                        "source": key[1],
                        "interval": key[2],
                        "row_count": c_item["row_count"],
                        "min_bar_time_utc": c_item["min_bar_time_utc"],
                        "max_bar_time_utc": c_item["max_bar_time_utc"],
                    }
                )
            else:
                p_item = prev_map[key]
                if prev_db_available and prev_db is not None:
                    detail = cls._compute_series_content_diff(
                        prev_db,
                        current_db,
                        product_code=key[0],
                        source=key[1],
                        interval=key[2],
                    )
                    prev_had_backfill = int(p_item.get("backfilled_available_at_count") or 0) > 0
                    detail["previous_snapshot_had_derived_clock_backfill"] = prev_had_backfill
                    if prev_had_backfill:
                        detail["pit_clock_comparability_note"] = (
                            "旧快照曾就地回填 available_at_utc，时钟差异不可直接视为源库修订"
                        )
                    has_any_change = (
                        detail["tail_added_rows"] > 0
                        or detail["backfilled_rows"] > 0
                        or detail["modified_price_rows"] > 0
                        or (detail["modified_clock_rows"] > 0 and not prev_had_backfill)
                        or detail["missing_in_current_rows"] > 0
                    )
                    if has_any_change:
                        changed_series.append(detail)
                    else:
                        unchanged_overlap_count += 1
                else:
                    row_delta = int(c_item["row_count"]) - int(p_item["row_count"])
                    if row_delta != 0 or c_item["max_bar_time_utc"] != p_item["max_bar_time_utc"]:
                        changed_series.append(
                            {
                                "product_code": key[0],
                                "source": key[1],
                                "interval": key[2],
                                "prev_row_count": p_item["row_count"],
                                "curr_row_count": c_item["row_count"],
                                "row_delta": row_delta,
                                "prev_max_bar_time_utc": p_item["max_bar_time_utc"],
                                "curr_max_bar_time_utc": c_item["max_bar_time_utc"],
                            }
                        )
                    else:
                        unchanged_overlap_count += 1
        prev_counts = prev.get("table_row_counts", {})
        curr_counts = current_inventory.get("table_row_counts", {})
        table_deltas = {
            k: int(curr_counts.get(k, 0)) - int(prev_counts.get(k, 0))
            for k in sorted(set(prev_counts.keys()) | set(curr_counts.keys()))
        }
        return {
            "previous_snapshot_found": True,
            "previous_snapshot_id": prev.get("snapshot_id"),
            "previous_snapshot_db": str(prev_db) if prev_db is not None else None,
            "previous_db_sha256": prev.get("db_sha256"),
            "content_level_compared": prev_db_available,
            "table_row_deltas": table_deltas,
            "added_kline_series_count": len(added_series),
            "added_kline_series": added_series,
            "changed_kline_series": changed_series,
            "unchanged_overlap_series_count": unchanged_overlap_count,
        }

    @classmethod
    def _load_eval_bars(
        cls,
        snapshot_db: Path,
        *,
        kline_product: str,
        kline_source: str,
        kline_interval: str,
        eval_start_utc: datetime,
        as_of_utc: datetime,
        strict_pit: bool = False,
    ) -> tuple[list[KLineBar], dict[str, Any]]:
        """以只读模式按版本化 PIT 语义加载评估窗口内的去重 K 线并返回版本摘要。"""
        repo = MarketBarRepository(snapshot_db, read_only=True)
        bars, version_meta = repo.query_klines_as_of_with_version(
            kline_product,
            kline_interval,
            as_of_cutoff=as_of_utc,
            source=kline_source,
            start_time=eval_start_utc,
            limit=None,
            strict_pit=strict_pit,
        )
        deduped = FullPipelineEvaluator.dedupe_bars(bars)
        filtered = [b for b in deduped if FullPipelineEvaluator.bar_available_at_utc(b) <= as_of_utc]
        return filtered, version_meta

    @classmethod
    def _build_session_calendar(cls, snapshot_db: Path, instrument_id: str) -> tuple[SessionCalendar, ProductConfig]:
        """从只读快照构造冻结产品配置与银行交易日历。"""
        products = ProductRepository(database_path=snapshot_db, read_only=True, strict_persisted=False)
        product_cfg = products.get_product_config(instrument_id) or ProductConfig(
            instrument_id=instrument_id,
            config_version="v4.2_default",
            venue="CZBANK_OTC",
            currency="CNY",
            unit="g",
            allow_short=False,
            fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
            session_config=SessionConfig(timezone="Asia/Shanghai"),
        )
        calendar = SessionCalendar(config=product_cfg.session_config)
        return calendar, product_cfg

    @classmethod
    def _build_pit_news_engine(
        cls,
        snapshot_db: Path,
        *,
        window_start_utc: datetime,
        window_end_utc: datetime,
    ) -> tuple[NewsRiskEngine, dict[str, Any]]:
        """从只读快照加载新闻与宏观事件流到内存 PIT 风险引擎，并计算窗口覆盖缺口。"""
        engine = NewsRiskEngine()
        conn = sqlite3.connect(f"file:{snapshot_db}?mode=ro", uri=True)
        news_in_window = 0
        total_news = 0
        min_news_avail: str | None = None
        max_news_avail: str | None = None
        macro_count = 0
        try:
            cur = conn.cursor()
            has_news = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='news_events'").fetchone()
            if has_news:
                for (raw_json,) in cur.execute("SELECT raw_json FROM news_events WHERE raw_json IS NOT NULL"):
                    try:
                        ev = NewsEvent.model_validate_json(str(raw_json))
                        engine.ingest_news(ev)
                        total_news += 1
                        avail_dt = (ev.available_at or ev.published_at).astimezone(UTC)
                        avail_iso = avail_dt.isoformat()
                        if min_news_avail is None or avail_iso < min_news_avail:
                            min_news_avail = avail_iso
                        if max_news_avail is None or avail_iso > max_news_avail:
                            max_news_avail = avail_iso
                        if window_start_utc <= avail_dt <= window_end_utc:
                            news_in_window += 1
                    except Exception:
                        continue
            has_macro = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='macro_events'").fetchone()
            if has_macro:
                for (raw_json,) in cur.execute("SELECT raw_json FROM macro_events WHERE raw_json IS NOT NULL"):
                    try:
                        mev = MacroCalendarEvent.model_validate_json(str(raw_json))
                        engine.register_macro_event(mev)
                        macro_count += 1
                    except Exception:
                        continue
        finally:
            conn.close()

        covered_start = min_news_avail is not None and cls._parse_iso_utc(min_news_avail) <= window_start_utc
        covered_end = max_news_avail is not None and cls._parse_iso_utc(max_news_avail) >= window_end_utc
        if total_news == 0:
            coverage_status = "missing_event_source"
        elif covered_start and covered_end:
            coverage_status = "covered_with_events" if news_in_window > 0 else "covered_no_events"
        else:
            coverage_status = "partial_or_out_of_window_gap"

        coverage = {
            "total_news_loaded": total_news,
            "macro_events_loaded": macro_count,
            "news_in_window": news_in_window,
            "window_start_utc": window_start_utc.isoformat(),
            "window_end_utc": window_end_utc.isoformat(),
            "min_available_at_utc": min_news_avail,
            "max_available_at_utc": max_news_avail,
            "coverage_status": coverage_status,
            "event_coverage_complete": coverage_status in {"covered_with_events", "covered_no_events"},
        }
        return engine, coverage

    @classmethod
    def _calendar_trading_days_in_bars(
        cls,
        bars: Sequence[KLineBar],
        *,
        calendar: SessionCalendar,
    ) -> list[date]:
        """按冻结交易日历（本地时区且排除周末及节假日）统计实际有效交易日列表。"""
        holidays_set = getattr(calendar, "_holidays", set())
        tz = calendar.timezone
        days: set[date] = set()
        for bar in bars:
            local_dt = FullPipelineEvaluator.bar_time_utc(bar).astimezone(tz)
            d = local_dt.date()
            if d.weekday() < 5 and d not in holidays_set:
                days.add(d)
        return sorted(days)

    @classmethod
    def _compute_split_metadata(
        cls,
        bars: Sequence[KLineBar],
        *,
        kline_interval: str,
        horizons: Sequence[HoldingPeriod],
        calendar: SessionCalendar,
        holdout_start_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """基于冻结交易日历与标签成熟时刻计算三折滚动与独立留出边界，并剔除跨界标签样本。"""
        total_bars = len(bars)
        purge_steps = FullPipelineEvaluator.global_purge_steps(kline_interval, horizons=horizons)
        if holdout_start_utc is not None:
            target_utc = holdout_start_utc.astimezone(UTC)
            h_test_start = next(
                (i for i, b in enumerate(bars) if FullPipelineEvaluator.bar_time_utc(b) >= target_utc),
                -1,
            )
            if h_test_start <= purge_steps or h_test_start >= total_bars:
                raise ValueError(
                    f"显式留出起点 {target_utc.isoformat()} 超出可用样本边界或无法保留 {purge_steps} 步隔离期"
                )
            h_fit_end = h_test_start - purge_steps
            h_test_end = total_bars
            # 三折滚动验证严格位于 h_fit_end 之前，确保开发段与显式留出窗保持完整隔离
            dev_total = int(round(h_fit_end / 0.7))
            fold_ranges = FullPipelineSearchService.compute_validation_fold_ranges(
                total_bars=min(total_bars, dev_total),
                kline_interval=kline_interval,
                horizons=horizons,
            )
            fold_ranges = [
                (fe, ts, min(te, h_fit_end)) for fe, ts, te in fold_ranges if fe > 0 and ts < min(te, h_fit_end)
            ]
        else:
            fold_ranges = FullPipelineSearchService.compute_validation_fold_ranges(
                total_bars=total_bars,
                kline_interval=kline_interval,
                horizons=horizons,
            )
            h_fit_end, h_test_start, h_test_end = FullPipelineEvaluator.compute_holdout_split(
                total_bars=total_bars,
                kline_interval=kline_interval,
                horizons=horizons,
            )

        def _describe_split(label: str, fit_end: int, test_start: int, test_end: int) -> dict[str, Any]:
            purge_bars = bars[fit_end:test_start]
            purge_trading_days_list = cls._calendar_trading_days_in_bars(purge_bars, calendar=calendar)
            purge_days = len(purge_trading_days_list)
            val_bars = bars[test_start:test_end]
            val_days = len(cls._calendar_trading_days_in_bars(val_bars, calendar=calendar))
            # 逐样本检查训练端标签成熟时刻是否越过验证首柱可见时刻
            val_start_avail = FullPipelineEvaluator.bar_available_at_utc(bars[test_start])
            crossed_labels = 0
            fit_end_avail = FullPipelineEvaluator.bar_available_at_utc(bars[fit_end - 1])
            for idx in range(max(0, fit_end - purge_steps), fit_end):
                tgt_idx = min(total_bars - 1, idx + purge_steps)
                if FullPipelineEvaluator.bar_available_at_utc(bars[tgt_idx]) > val_start_avail:
                    crossed_labels += 1
            return {
                "label": label,
                "fit_end": fit_end,
                "test_start": test_start,
                "test_end": test_end,
                "purge_bars": test_start - fit_end,
                "purge_trading_days": purge_days,
                "purge_ge_21_trading_days": purge_days >= 21 and crossed_labels == 0,
                "crossed_label_samples_purged": crossed_labels,
                "val_bars": test_end - test_start,
                "val_trading_days": val_days,
                "fit_end_utc": FullPipelineEvaluator.bar_time_utc(bars[fit_end - 1]).isoformat(),
                "fit_end_available_at_utc": fit_end_avail.isoformat(),
                "test_start_utc": FullPipelineEvaluator.bar_time_utc(bars[test_start]).isoformat(),
                "test_end_utc": FullPipelineEvaluator.bar_time_utc(bars[test_end - 1]).isoformat(),
                "val_bars_hash": FullPipelineEvaluator.compute_bars_hash(val_bars, include_exec_open_time=False),
            }

        folds = [
            _describe_split(f"fold_{idx + 1}", fit_end, test_start, test_end)
            for idx, (fit_end, test_start, test_end) in enumerate(fold_ranges)
        ]
        holdout = _describe_split("holdout", h_fit_end, h_test_start, h_test_end)
        return {
            "total_bars": total_bars,
            "calendar_timezone": str(calendar.timezone),
            "first_bar_utc": FullPipelineEvaluator.bar_time_utc(bars[0]).isoformat() if bars else None,
            "last_bar_utc": FullPipelineEvaluator.bar_time_utc(bars[-1]).isoformat() if bars else None,
            "eval_bars_hash": FullPipelineEvaluator.compute_bars_hash(bars, include_exec_open_time=False),
            "global_purge_steps": purge_steps,
            "folds": folds,
            "holdout": holdout,
        }

    @classmethod
    def _derive_per_fold_training_cutoffs(
        cls,
        splits: dict[str, Any],
        *,
        eval_start_utc: datetime,
    ) -> list[dict[str, str]]:
        """从冻结切分导出开发前缀锚点、三折逐折截止与留出前开发截止，驱动真实逐折重训。"""
        pre_eval = (eval_start_utc - timedelta(seconds=1)).isoformat()
        cutoffs: list[dict[str, str]] = [
            {"label": "pre_eval_anchor", "cutoff_utc": pre_eval, "role": "prefix_early_rows"},
        ]
        for fold in splits.get("folds", []):
            cutoffs.append(
                {
                    "label": str(fold["label"]),
                    "cutoff_utc": str(fold["fit_end_available_at_utc"]),
                    "role": "fold_train",
                }
            )
        holdout = splits.get("holdout") or {}
        if holdout.get("fit_end_available_at_utc"):
            cutoffs.append(
                {
                    "label": "holdout_dev_end",
                    "cutoff_utc": str(holdout["fit_end_available_at_utc"]),
                    "role": "holdout_frozen_inference",
                }
            )
        return cutoffs

    @classmethod
    def _compute_session_bar_coverage(cls, bars: Sequence[KLineBar]) -> dict[str, Any]:
        """统计评估序列上亚盘、欧盘、美盘与欧美重叠段的样本数与占比。"""
        engine = MarketSessionEngine()
        total = len(bars)
        if total == 0:
            return {"total_bars": 0, "counts": {}, "ratios": {}}
        counts = {"asia": 0, "europe": 0, "us": 0, "eu_us_overlap": 0, "off_session": 0}
        for bar in bars:
            tags = engine.classify(FullPipelineEvaluator.bar_time_utc(bar))
            if tags.is_asia:
                counts["asia"] += 1
            if tags.is_europe:
                counts["europe"] += 1
            if tags.is_us:
                counts["us"] += 1
            if tags.is_eu_us_overlap:
                counts["eu_us_overlap"] += 1
            if not (tags.is_asia or tags.is_europe or tags.is_us):
                counts["off_session"] += 1
        return {
            "total_bars": total,
            "counts": counts,
            "ratios": {k: round(v / total, 4) for k, v in counts.items()},
        }

    @classmethod
    def _build_default_evaluator(cls, snapshot_db: Path) -> FullPipelineEvaluator:
        """构造仅依赖只读隔离快照库的纯表格评估器。"""
        market_bars = MarketBarRepository(snapshot_db, read_only=True)
        products = ProductRepository(database_path=snapshot_db, read_only=True, strict_persisted=False)
        return FullPipelineEvaluator(market_bars=market_bars, products=products)

    @classmethod
    def _verify_frozen_base_assets_strict(cls, models: SelectedBaseModels) -> dict[str, Any]:
        """在验证和验收前强制校验 TimesFM 与 Kronos 权重、主干、源码及分词器摘要。"""
        try:
            tfm_resolved = BaseArtifactStore.resolve_and_verify_frozen_assets(
                models.timesfm,
                "timesfm",
                verify_checksum=True,
                require_complete=True,
            )
            kro_resolved = BaseArtifactStore.resolve_and_verify_frozen_assets(
                models.kronos,
                "kronos",
                verify_checksum=True,
                require_complete=True,
            )
        except BaseArtifactError as exc:
            raise BaseModelUnavailableError(f"冻结通用底座资产校验失败：{exc}") from exc
        return {
            "timesfm_model_id": models.timesfm.model_id,
            "timesfm_checksum_sha256": models.timesfm.checksum_sha256,
            "timesfm_backbone_digest": tfm_resolved.backbone_digest,
            "kronos_model_id": models.kronos.model_id,
            "kronos_checksum_sha256": models.kronos.checksum_sha256,
            "kronos_backbone_digest": kro_resolved.backbone_digest,
            "kronos_source_digest": kro_resolved.source_digest,
            "kronos_tokenizer_digest": kro_resolved.tokenizer_digest,
        }

    @classmethod
    def _select_dev_mode_ablation_and_basis(
        cls,
        paired_factor_ablation: dict[str, dict[str, Any]],
        *,
        default_ablation: SessionFactorAblation,
        basis_data_ready: bool,
    ) -> tuple[SessionFactorAblation, bool]:
        """仅依据开发集滚动折配对消融结果选择融合盘最优时段因子分组与境内外基差开关（严格零留出泄漏）。"""
        best_ablation = default_ablation
        best_key: tuple[float, float] | None = None
        for abl_enum in (
            SessionFactorAblation.BASELINE,
            SessionFactorAblation.SESSION_TAGS,
            SessionFactorAblation.ASIA_FACTORS,
            SessionFactorAblation.EUROPE_FACTORS,
            SessionFactorAblation.US_FACTORS,
            SessionFactorAblation.CROSS_SESSION_FACTORS,
            SessionFactorAblation.DROP_ASIA,
            SessionFactorAblation.DROP_EUROPE,
            SessionFactorAblation.DROP_US,
        ):
            row = paired_factor_ablation.get(abl_enum.value)
            if not row or not row.get("qualified"):
                continue
            pnl = row.get("cumulative_realized_net_pnl_cny")
            mdd = row.get("worst_fold_max_drawdown_pct")
            if pnl is None or mdd is None:
                continue
            cand_key = (-float(pnl), float(mdd))
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_ablation = abl_enum

        use_basis = False
        if basis_data_ready:
            basis_key = f"{best_ablation.value}_with_basis"
            basis_row = paired_factor_ablation.get(basis_key)
            base_row = paired_factor_ablation.get(best_ablation.value)
            if (
                basis_row
                and basis_row.get("qualified")
                and base_row
                and basis_row.get("cumulative_realized_net_pnl_cny") is not None
                and base_row.get("cumulative_realized_net_pnl_cny") is not None
                and float(basis_row["cumulative_realized_net_pnl_cny"])
                > float(base_row["cumulative_realized_net_pnl_cny"])
            ):
                use_basis = True
        return best_ablation, use_basis

    @classmethod
    def _evaluate_five_horizon_factors(
        cls,
        bars: Sequence[KLineBar],
        *,
        fold_ranges: Sequence[tuple[int, int, int]],
        kline_interval: str,
        fee_rule: FeeRule,
        spread_pct: float = 0.002,
        basis_data_ready: bool = False,
        basis_bars: Sequence[BasisReferenceBar] | None = None,
        sample_stride: int = 16,
    ) -> list[dict[str, Any]]:
        """从实际因子构建器登记全部预声明因子，逐折逐五期限输出 IC/RankIC、稳定性、冗余度与分组扣费净收益。"""
        from src.services.prediction.fusion_factors import FusionFactorBuilder

        dev_end = max(f[2] for f in fold_ranges) if fold_ranges else int(len(bars) * 0.70)
        dev_bars = list(bars[:dev_end])
        merged, _ = FusionFactorBuilder.build_bar_series_factors(
            dev_bars,
            spread_pct=spread_pct,
            include_swing_factors=True,
            include_session_factors=True,
            session_mode=SessionMode.FUSED,
            session_ablation=SessionFactorAblation.CROSS_SESSION_FACTORS,
            include_basis_factors=bool(basis_data_ready and basis_bars),
            basis_bars=basis_bars if basis_data_ready else None,
        )

        # 从实际产出序列收集全部因子键，避免手写名称错配遗漏
        all_keys_set: set[str] = set()
        for row in merged[max(0, len(merged) - 200) :]:
            all_keys_set.update(row.keys())
        available_keys = sorted(all_keys_set)

        closes = np.asarray([float(b.close_price) for b in dev_bars], dtype=float)
        horizons = cls._SWING_HORIZONS
        step_map = {h.value: FullPipelineEvaluator.horizon_steps(h, kline_interval) for h in horizons}
        max_step = max(step_map.values())
        sample_idxs = list(range(60, max(60, len(dev_bars) - max_step), max(1, sample_stride)))
        round_trip_cost = spread_pct + fee_rule.buy_fee_rate + fee_rule.sell_fee_rate

        # 预构建样本矩阵以便计算跨因子最大绝对相关冗余度
        factor_arrays: dict[str, np.ndarray] = {}
        for fname in available_keys:
            row_vals: list[float] = []
            for i in sample_idxs:
                raw_v = merged[i].get(fname)
                row_vals.append(float(raw_v) if raw_v is not None and math.isfinite(float(raw_v)) else float("nan"))
            factor_arrays[fname] = np.asarray(row_vals, dtype=float)

        results: list[dict[str, Any]] = []
        for fname in available_keys:
            vals = factor_arrays[fname]
            valid_mask = np.isfinite(vals)
            missing_rate = round(float(1.0 - np.mean(valid_mask)), 4) if len(vals) else 1.0

            # 计算与其余因子的最大绝对相关系数（冗余度）
            max_abs_corr = 0.0
            for other_name, other_vals in factor_arrays.items():
                if other_name == fname:
                    continue
                both = valid_mask & np.isfinite(other_vals)
                if (
                    int(np.sum(both)) >= 30
                    and float(np.std(vals[both])) > 1e-12
                    and float(np.std(other_vals[both])) > 1e-12
                ):
                    corr = abs(float(np.corrcoef(vals[both], other_vals[both])[0, 1]))
                    if math.isfinite(corr) and corr > max_abs_corr:
                        max_abs_corr = corr

            horizon_metrics: dict[str, dict[str, float | None]] = {}
            best_abs_rank_ic = 0.0
            best_group_net_ret: float | None = None
            for h_key, step in step_map.items():
                fwd = np.asarray(
                    [(closes[i + step] - closes[i]) / max(closes[i], 1e-8) for i in sample_idxs],
                    dtype=float,
                )
                m = valid_mask & np.isfinite(fwd)
                if int(np.sum(m)) >= 30 and float(np.std(vals[m])) > 1e-12 and float(np.std(fwd[m])) > 1e-12:
                    ic = float(np.corrcoef(vals[m], fwd[m])[0, 1])
                    ric_res = spearmanr(vals[m], fwd[m])
                    ric = float(ric_res.statistic)  # type: ignore[union-attr]
                    # 逐折 RankIC 稳定性
                    fold_rics: list[float] = []
                    for _f_fit, f_start, f_end in fold_ranges:
                        f_mask = (
                            np.asarray(
                                [f_start <= idx < min(f_end, len(dev_bars) - step) for idx in sample_idxs], dtype=bool
                            )
                            & m
                        )
                        if (
                            int(np.sum(f_mask)) >= 15
                            and float(np.std(vals[f_mask])) > 1e-12
                            and float(np.std(fwd[f_mask])) > 1e-12
                        ):
                            fr = float(spearmanr(vals[f_mask], fwd[f_mask]).statistic)  # type: ignore[union-attr]
                            if math.isfinite(fr):
                                fold_rics.append(fr)
                    fold_ric_std = round(float(np.std(fold_rics)), 4) if len(fold_rics) >= 2 else None
                    # 顶层 20% 扣费净收益（仅做多口径）
                    q80 = float(np.quantile(vals[m], 0.80))
                    top_mask = m & (vals >= q80)
                    top_net_ret_pct = (
                        round(float(np.mean(fwd[top_mask]) - round_trip_cost) * 100.0, 4)
                        if int(np.sum(top_mask)) >= 5
                        else None
                    )
                    if math.isfinite(ric) and abs(ric) > best_abs_rank_ic:
                        best_abs_rank_ic = abs(ric)
                    if top_net_ret_pct is not None and (
                        best_group_net_ret is None or top_net_ret_pct > best_group_net_ret
                    ):
                        best_group_net_ret = top_net_ret_pct
                    horizon_metrics[h_key] = {
                        "ic": round(ic, 4) if math.isfinite(ic) else None,
                        "rank_ic": round(ric, 4) if math.isfinite(ric) else None,
                        "fold_rank_ic_std": fold_ric_std,
                        "top_quintile_net_return_pct": top_net_ret_pct,
                    }
                else:
                    horizon_metrics[h_key] = {
                        "ic": None,
                        "rank_ic": None,
                        "fold_rank_ic_std": None,
                        "top_quintile_net_return_pct": None,
                    }

            if fname.startswith(("asia_", "europe_", "us_", "eu_us_", "session_")):
                category = "session_or_cross_session"
            elif fname.startswith("basis_"):
                category = "cross_market_basis"
            elif fname.startswith("swing_"):
                category = "swing_price_volume"
            elif fname.startswith(("timesfm_", "kronos_")):
                category = "base_model_path"
            else:
                category = "tabular_price_vol"

            keep_decision = "keep" if (missing_rate < 0.50 and best_abs_rank_ic >= 0.01) else "drop"
            reason = (
                f"开发集有效（缺失率 {missing_rate:.2%}，最高 |RankIC|={best_abs_rank_ic:.4f}）"
                if keep_decision == "keep"
                else f"信息量弱或缺失过高（缺失率 {missing_rate:.2%}，最高 |RankIC|={best_abs_rank_ic:.4f}）"
            )
            results.append(
                {
                    "factor": fname,
                    "category": category,
                    "earliest_visible_policy": "bar_close_available_at",
                    "sample_count": len(sample_idxs),
                    "missing_rate": missing_rate,
                    "max_abs_corr_redundancy": round(max_abs_corr, 4),
                    "horizons": horizon_metrics,
                    "decision": keep_decision,
                    "reason": reason,
                }
            )

        if not basis_data_ready:
            results.append(
                {
                    "factor": "cn_intl_gold_basis",
                    "category": "cross_market_basis",
                    "earliest_visible_policy": "simultaneous_sge_xau_fx_available_at",
                    "sample_count": 0,
                    "missing_rate": 1.0,
                    "max_abs_corr_redundancy": None,
                    "horizons": {},
                    "decision": "unavailable",
                    "reason": "缺少同时可见且单位一致的历史汇率（USDCNY），境内外基差因子不可估计",
                }
            )
        return results

    @classmethod
    def _reconcile_mode_execution_v1_v2(
        cls,
        *,
        snapshot_db: Path,
        instrument_id: str,
        authorized_quote_sources: Sequence[str],
        mode_key: str,
        execution_log: Sequence[dict[str, Any]],
        fee_rule: FeeRule,
        spread_pct: float,
        initial_cash_cny: float,
        max_quote_age_seconds: float,
        open_positions_at_boundary: int,
    ) -> dict[str, Any]:
        """按目标银行产品、授权来源、成交时刻与新鲜度匹配真实 RFQ，并以冻结策略全部成交驱动隔离 ShadowLedger 对账。"""
        order_intents = [item for item in execution_log if item.get("action") in {"BUY", "SELL"}]
        total_orders = len(order_intents)
        if total_orders == 0:
            return {
                "session_mode": mode_key,
                "target_product": instrument_id,
                "authorized_sources": list(authorized_quote_sources),
                "total_orders": 0,
                "real_rfq_matched_orders": 0,
                "real_rfq_coverage_ratio": 0.0,
                "rejected_orders": 0,
                "open_positions_at_boundary": open_positions_at_boundary,
                "mechanism_reconciled": False,
                "ledger_cash_diff_cny": 0.0,
                "execution_verified": False,
                "evidence_type": "no_orders_generated",
                "failure_reasons": ["留出窗口内策略未产生任何成交订单，无法完成真实执行核验"],
            }

        # 1. 从只读快照查询目标银行产品的授权非合成双边报价
        auth_sources_lower = {s.lower() for s in authorized_quote_sources}
        real_quotes: list[QuoteRaw] = []
        conn = sqlite3.connect(f"file:{snapshot_db}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            has_quotes = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='quotes'").fetchone()
            if has_quotes:
                for (raw_json,) in cur.execute(
                    """
                    SELECT raw_json FROM quotes
                    WHERE UPPER(product_code) = ? AND is_synthetic = 0 AND is_tradable = 1
                    ORDER BY available_at_utc ASC
                    """,
                    (instrument_id.upper(),),
                ):
                    try:
                        q = QuoteRaw.model_validate_json(str(raw_json))
                        if q.source_id.lower() in auth_sources_lower and not q.is_synthetic and q.is_tradable:
                            real_quotes.append(q)
                    except Exception:
                        continue
        finally:
            conn.close()

        # 2. 按每笔订单的可执行时刻与报价新鲜度匹配真实 RFQ（有真实报价则走真实流，否则走显式合成代理机制验证）
        rfq_engine = RFQExecutionEngine(fee_rule=fee_rule)
        ledger = ShadowLedger(initial_cash=initial_cash_cny, fee_rule=fee_rule)
        matched_real = 0
        rejected = 0
        expected_cash = initial_cash_cny
        expected_grams = 0.0
        using_real_quotes = len(real_quotes) > 0
        half_spread = spread_pct / 2.0

        for idx, order in enumerate(order_intents):
            exec_ts = order["exec_time"]
            if isinstance(exec_ts, str):
                exec_ts = cls._parse_iso_utc(exec_ts)
            direction = TradeDirection.BUY if order["action"] == "BUY" else TradeDirection.SELL
            grams_req = round(float(order.get("filled_grams") or 0.0), 4)
            if grams_req <= 1e-4:
                continue

            # 在真实报价流中寻找 [exec_ts - max_quote_age_seconds, exec_ts] 内最新有效报价
            candidate_quotes: list[QuoteRaw] = []
            if using_real_quotes:
                fresh_floor = exec_ts - timedelta(seconds=max_quote_age_seconds)
                for q in real_quotes:
                    q_avail = q.available_at.astimezone(UTC) if q.available_at else q.quote_at.astimezone(UTC)
                    q_time = q.quote_at.astimezone(UTC)
                    if fresh_floor <= q_time <= exec_ts and q_avail <= exec_ts:
                        candidate_quotes.append(q)
            if candidate_quotes:
                matched_real += 1
                quotes_for_rfq = [candidate_quotes[-1]]
            else:
                # 代理夹具始终保留 is_synthetic=True，绝不伪装为真实银行报价
                px = float(order.get("exec_price") or 0.0)
                if direction == TradeDirection.BUY:
                    ask_p = px
                    bid_p = max(1e-4, px * (1.0 - spread_pct))
                else:
                    bid_p = px
                    ask_p = px * (1.0 + spread_pct)
                quotes_for_rfq = [
                    QuoteRaw(
                        quote_id=f"proxy_recon_{mode_key}_{idx}",
                        source_id="proxy_fixture_v1",
                        product_code=instrument_id,
                        bid_price=round(bid_p, 4),
                        ask_price=round(ask_p, 4),
                        quote_at=exec_ts,
                        received_at=exec_ts,
                        available_at=exec_ts,
                        is_tradable=True,
                        is_synthetic=True,
                    )
                ]

            fill = rfq_engine.simulate_execution(
                RFQRequest(
                    request_id=f"swing_rfq_{mode_key}_{idx}",
                    direction=direction,
                    grams=grams_req,
                    decision_time=exec_ts,
                    eligible_at=exec_ts,
                    is_programmatic=True,
                ),
                quotes_for_rfq,
            )
            if not fill.is_filled or fill.filled_price is None or fill.filled_grams is None:
                rejected += 1
                continue

            if direction == TradeDirection.BUY:
                buy_g = round(float(fill.filled_grams), 4)
                if buy_g <= 1e-4:
                    rejected += 1
                    continue
                ledger.record_buy(
                    client_order_id=f"swing_ledger_{mode_key}_{idx}",
                    grams=buy_g,
                    price=fill.filled_price,
                    fee=fill.fee_cny,
                    timestamp=fill.filled_at or exec_ts,
                )
                expected_cash -= round(buy_g * fill.filled_price, 2) + fill.fee_cny
                expected_grams += buy_g
            else:
                sell_g = round(min(float(fill.filled_grams), ledger.take_snapshot(as_of=exec_ts).gold_total_g), 4)
                if sell_g <= 1e-4:
                    rejected += 1
                    continue
                ledger.record_sell(
                    client_order_id=f"swing_ledger_{mode_key}_{idx}",
                    grams=sell_g,
                    price=fill.filled_price,
                    fee=fill.fee_cny,
                    timestamp=fill.filled_at or exec_ts,
                )
                expected_cash += round(sell_g * fill.filled_price, 2) - fill.fee_cny
                expected_grams = max(0.0, expected_grams - sell_g)

        last_ts = order_intents[-1]["exec_time"]
        if isinstance(last_ts, str):
            last_ts = cls._parse_iso_utc(last_ts)
        snap = ledger.take_snapshot(as_of=last_ts)
        cash_diff = abs(snap.cash_available - expected_cash)
        grams_diff = abs(snap.gold_total_g - expected_grams)
        coverage_ratio = round(matched_real / total_orders, 4)
        mechanism_reconciled = cash_diff < 0.05 and grams_diff < 1e-4 and rejected == 0

        reasons: list[str] = []
        if coverage_ratio < cls._DEFAULT_MIN_REAL_QUOTE_COVERAGE:
            reasons.append(
                f"目标产品 {instrument_id} 授权真实 RFQ 覆盖率仅 "
                f"{coverage_ratio:.2%}（{matched_real}/{total_orders}），"
                f"低于要求 {cls._DEFAULT_MIN_REAL_QUOTE_COVERAGE:.0%}"
            )
        if rejected > 0:
            reasons.append(f"执行回放存在 {rejected} 笔拒单或未成交")
        if open_positions_at_boundary > 0 or snap.gold_total_g > 1e-6:
            reasons.append(
                f"期末存在未平仓余仓（open_positions_at_boundary={open_positions_at_boundary}，"
                f"ledger_grams={snap.gold_total_g:.6f}g）"
            )
        if not mechanism_reconciled:
            reasons.append(f"V1/V2 影子账本对账存在差异（cash_diff={cash_diff:.4f} 元，grams_diff={grams_diff:.6f}g）")

        execution_verified = not reasons
        return {
            "session_mode": mode_key,
            "target_product": instrument_id,
            "authorized_sources": list(authorized_quote_sources),
            "total_orders": total_orders,
            "real_rfq_matched_orders": matched_real,
            "real_rfq_coverage_ratio": coverage_ratio,
            "rejected_orders": rejected,
            "open_positions_at_boundary": open_positions_at_boundary,
            "ledger_ending_grams": round(snap.gold_total_g, 6),
            "ledger_cash_balance": round(snap.cash_available, 4),
            "ledger_cash_diff_cny": round(cash_diff, 6),
            "ledger_grams_diff": round(grams_diff, 8),
            "mechanism_reconciled": mechanism_reconciled,
            "execution_verified": execution_verified,
            "evidence_type": "real_bank_quotes" if execution_verified else "proxy_fixture_mechanism_only",
            "proxy_fixture_is_synthetic": True,
            "failure_reasons": reasons,
        }

    @classmethod
    def _compute_protocol_fingerprint(
        cls,
        *,
        manifest: dict[str, Any],
        frozen_base_models: dict[str, Any] | None,
        per_fold_base_models: dict[str, Any] | None,
        modes: dict[str, Any],
        rolling_best_mode: str | None,
        fee_rule: FeeRule,
        calendar_timezone: str,
    ) -> str:
        """基于实际读取的快照、切分、模型资产、候选、固定基线、费用、日历、风控与压力矩阵重算协议指纹。"""
        payload = {
            "db_sha256": manifest["db_sha256"],
            "instrument_id": manifest["instrument_id"],
            "kline_product": manifest["kline_product"],
            "kline_source": manifest["kline_source"],
            "kline_interval": manifest["kline_interval"],
            "spread_pct": float(manifest["spread_pct"]),
            "initial_cash_cny": float(manifest["initial_cash_cny"]),
            "seed": int(manifest["seed"]),
            "buy_fee_rate": float(fee_rule.buy_fee_rate),
            "sell_fee_rate": float(fee_rule.sell_fee_rate),
            "calendar_timezone": calendar_timezone,
            "daily_loss_trigger_pct": cls._DEFAULT_DAILY_LOSS_TRIGGER_PCT,
            "weekly_loss_trigger_pct": cls._DEFAULT_WEEKLY_LOSS_TRIGGER_PCT,
            "stress_scenarios": list(cls._STRESS_SCENARIO_NAMES),
            "splits": manifest["splits"],
            "frozen_base_models": frozen_base_models,
            "per_fold_base_models": per_fold_base_models,
            "modes": {
                k: {
                    "selected_candidate_id": v.get("selected_candidate_id"),
                    "selected_params": v.get("selected_params"),
                    "fixed_baseline_params": v.get("fixed_baseline_params"),
                }
                for k, v in sorted(modes.items())
            },
            "rolling_best_mode": rolling_best_mode,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    @classmethod
    def _render_markdown_report(
        cls,
        *,
        manifest: dict[str, Any],
        frozen: dict[str, Any],
        evaluation: dict[str, Any],
        run_dir: Path,
    ) -> str:
        """根据结构化 JSON 证据确定性渲染中文量化对比报告（供独立核验器逐行复算比对）。"""
        base_training_path = run_dir / "base_models_training.json"
        base_training = (
            json.loads(base_training_path.read_text(encoding="utf-8")) if base_training_path.exists() else None
        )
        diff = manifest.get("diff_vs_previous", {})
        splits = manifest["splits"]
        eval_mode = evaluation.get("evaluation_mode", "formal_accept")
        title_suffix = "历史已见窗口对照复评报告" if eval_mode == "historical_replay" else "波段优化与验收报告"
        lines: list[str] = [
            f"# 中短线波段（1d/3d/1w/2w/1m）{title_suffix}（{manifest['snapshot_id']}）",
            "",
            "> **离线隔离与诚实声明**：本报告全部训练、搜索与回放均基于只读原始备份快照 "
            f"`{manifest['snapshot_db']}`（SHA-256: `{manifest['db_sha256']}`）与隔离注册表执行，"
            "原始快照未经任何就地改写，未修改线上主库，未触发真实交易、未晋升 Champion、未执行提交或推送。",
            "",
            f"- **评估模式**：`{eval_mode}`；**整体状态**：`{evaluation.get('overall_status')}`"
            f"；**正式推荐盘型**：`{evaluation.get('recommended_mode')}`",
            f"- **协议指纹**：`{evaluation.get('protocol_fingerprint')}`",
            f"- **快照 SHA-256**：`{manifest['db_sha256']}`",
            "",
            "## 1. 最新快照边界与数据更新归因",
            "",
            (
                f"- **主评估序列**：`{manifest['kline_product']} / "
                f"{manifest['kline_source']} / {manifest['kline_interval']}`"
                f"（`{splits['first_bar_utc']}` 至 `{splits['last_bar_utc']}`，共 `{splits['total_bars']}` 根）"
            ),
            f"- **真实银行授权报价**：`real_bank_quotes_available={manifest['real_bank_quotes_available']}`"
            f"；**境内外基差汇率就绪**：`basis_data_ready={manifest['basis_data_ready']}`"
            f"；**全新未消费留出窗**：`new_unused_holdout_available={manifest['new_unused_holdout_available']}`",
            f"- **较上轮快照差异**：新增序列 `{diff.get('added_kline_series_count', 0)}` 条，"
            f"变化序列 `{len(diff.get('changed_kline_series', []))}` 条，"
            f"内容级比对 `{diff.get('content_level_compared', False)}`。",
            "",
            "| 切分 | fit_end | test_start | test_end | 隔离柱数 | 实际交易日隔离 | 跨界清除数 | 验证区间 UTC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for sp in [*splits["folds"], splits["holdout"]]:
            lines.append(
                f"| `{sp['label']}` | {sp['fit_end']} | {sp['test_start']} | {sp['test_end']} "
                f"| {sp['purge_bars']} | {sp['purge_trading_days']} | {sp.get('crossed_label_samples_purged', 0)} "
                f"| `{sp['test_start_utc']}` .. `{sp['test_end_utc']}` |"
            )

        lines.extend(["", "## 2. 逐折通用底座重训与同口径四组对照", ""])
        if base_training:
            lines.append(
                f"- **训练产物**：注册表 `{base_training['registry_db']}`，"
                f"批次 `{sorted(base_training.get('runs', {}).keys())}`，"
                f"预测步长 `{base_training['forecast_steps']}`，种子 `{base_training['seed']}`。"
            )
            for lbl, run_rep in sorted(base_training.get("runs", {}).items()):
                entries = {e.get("family"): e for e in run_rep.get("entries", [])}
                tfm = entries.get("timesfm") or {}
                kro = entries.get("kronos") or {}
                tfm_m = tfm.get("metrics") or {}
                kro_m = kro.get("metrics") or {}
                lines.append(
                    f"- **截止 `{lbl}`**：TimesFM=`{tfm.get('model_id')}`"
                    f"（`val_eval_passed={tfm_m.get('val_eval_passed')}`，"
                    f"`val_rel_mae={tfm_m.get('val_rel_mae')}`，"
                    f"`val_direction_accuracy={tfm_m.get('val_direction_accuracy')}`）；"
                    f"Kronos=`{kro.get('model_id')}`（`best_val_loss={kro_m.get('best_val_loss')}`）。"
                )

        lines.extend(
            [
                "",
                "## 3. 四盘型滚动冻结与验收汇总",
                "",
                f"- **滚动验证最优盘型（`rolling_best_mode`）**：`{evaluation.get('rolling_best_mode')}`",
                "",
                (
                    "| 盘型 | 冻结候选 | 底座组 | 入选周期 | 滚动累计净利(元) | 留出 E11 净利(元) / 收益率 "
                    "| 留出固定基线 E11 净利(元) | 压力场景通过 | 执行已核验 | 最终状态 |"
                ),
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m_key in ("asia", "europe", "us", "fused"):
            m_f = frozen["modes"][m_key]
            m_e = evaluation["modes"][m_key]
            rs = m_f.get("rolling_summary") or {}
            h = m_e.get("holdout") or {}
            abl = {r["experiment_code"]: r for r in h.get("candidate_ablations", [])}
            e11 = abl.get("E11") or {}
            base_e11 = h.get("baseline_e11") or {}
            stresses = h.get("stress_results") or []
            stress_pass = f"{sum(1 for s in stresses if s.get('passed'))}/{len(stresses)}" if stresses else "0/0"
            roll_pnl = rs.get("cumulative_realized_net_pnl_cny")
            h_pnl = e11.get("realized_net_pnl_cny")
            h_ret = e11.get("total_net_return_pct")
            b_pnl = base_e11.get("realized_net_pnl_cny")
            roll_s = f"{roll_pnl:+.2f}" if isinstance(roll_pnl, (int, float)) else "N/A"
            h_pnl_s = f"{h_pnl:+.2f}" if isinstance(h_pnl, (int, float)) else "N/A"
            h_ret_s = f"{h_ret:+.2f}%" if isinstance(h_ret, (int, float)) else "N/A"
            b_pnl_s = f"{b_pnl:+.2f}" if isinstance(b_pnl, (int, float)) else "N/A"
            lines.append(
                f"| `{m_key}` | `{m_f.get('selected_candidate_id')}` | `{m_f.get('selected_base_factor_group')}` "
                f"| `{','.join(rs.get('horizons', []))}` | {roll_s} | {h_pnl_s} / {h_ret_s} "
                f"| {b_pnl_s} | `{stress_pass}` | `{m_e.get('execution_verified')}` | `{m_e.get('status')}` |"
            )

        lines.extend(["", "## 4. 逐盘执行对账与压力场景明细", ""])
        for m_key in ("asia", "europe", "us", "fused"):
            m_e = evaluation["modes"][m_key]
            recon = m_e.get("execution_reconciliation") or {}
            lines.append(
                f"- **`{m_key}` 执行对账**：`execution_verified={m_e.get('execution_verified')}`，"
                f"真实 RFQ 覆盖 `{recon.get('real_rfq_matched_orders', 0)}/{recon.get('total_orders', 0)}`，"
                f"拒单 `{recon.get('rejected_orders', 0)}`，期末余仓 `{recon.get('open_positions_at_boundary', 0)}`，"
                f"账本现金差额 `{recon.get('ledger_cash_diff_cny', 0.0)}` 元。"
            )
            h = m_e.get("holdout") or {}
            for s in h.get("stress_results") or []:
                s_e11 = s.get("e11") or {}
                lines.append(
                    f"  - 压力场景 `{s.get('scenario_name')}`：`passed={s.get('passed')}`，"
                    f"E11 净利 `{s_e11.get('realized_net_pnl_cny')}` 元，回撤 `{s_e11.get('max_drawdown_pct')}%`。"
                )
        lines.append("")
        return "\n".join(lines)

    @classmethod
    def _run_holdout_evaluation_modes(
        cls,
        *,
        run_dir: Path,
        manifest: dict[str, Any],
        frozen: dict[str, Any],
        evaluator: FullPipelineEvaluator | None,
        evaluation_mode: str,
        checkpoint_modes: dict[str, dict[str, Any]] | None = None,
        on_mode_completed: Any | None = None,
    ) -> dict[str, Any]:
        """在留出窗口上执行四盘冻结策略回放（常态 + 压力 + 统一风险 + 全成交 RFQ/影子账本对账）。"""
        snapshot_db = Path(manifest["snapshot_db"])
        as_of_utc = cls._parse_iso_utc(manifest["as_of_utc"])
        eval_start_utc = cls._parse_iso_utc(manifest["eval_start_utc"])
        eval_bars, _ = cls._load_eval_bars(
            snapshot_db,
            kline_product=manifest["kline_product"],
            kline_source=manifest["kline_source"],
            kline_interval=manifest["kline_interval"],
            eval_start_utc=eval_start_utc,
            as_of_utc=as_of_utc,
            strict_pit=False,
        )
        resolved_evaluator = evaluator or cls._build_default_evaluator(snapshot_db)
        calendar, product_cfg = cls._build_session_calendar(snapshot_db, manifest["instrument_id"])
        fee_rule = product_cfg.fee_rule
        search_service = FullPipelineSearchService(evaluator=resolved_evaluator)

        h_split = manifest["splits"]["holdout"]
        h_fit_end = int(h_split["fit_end"])
        h_test_start = int(h_split["test_start"])
        h_test_end = int(h_split["test_end"])
        h_start_utc = cls._parse_iso_utc(h_split["test_start_utc"])
        h_end_utc = cls._parse_iso_utc(h_split["test_end_utc"])

        news_engine, news_coverage = cls._build_pit_news_engine(
            snapshot_db,
            window_start_utc=h_start_utc,
            window_end_utc=h_end_utc,
        )

        # 加载并严格校验留出用冻结通用底座资产
        frozen_models: SelectedBaseModels | None = None
        shared_base_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] = {}
        has_trained_bases = resolved_evaluator.has_base_model_services and frozen.get("frozen_base_models") is not None
        if has_trained_bases:
            fbm = frozen["frozen_base_models"]
            frozen_models = resolved_evaluator.resolve_frozen_base_models(
                timesfm_model_id=fbm["timesfm_model_id"],
                kronos_model_id=fbm["kronos_model_id"],
                cutoff=cls._parse_iso_utc(fbm["earliest_required_cutoff"]),
                kline_interval=manifest["kline_interval"],
                require_interval_evidence=False,
            )
            cls._verify_frozen_base_assets_strict(frozen_models)

        auth_sources = list(
            manifest.get("authorized_quote_sources")
            or cls._AUTHORIZED_QUOTE_SOURCES_BY_PRODUCT.get(manifest["instrument_id"], ("czbank_otc",))
        )
        new_unused_holdout = bool(manifest.get("new_unused_holdout_available", False))
        mode_evaluations: dict[str, dict[str, Any]] = dict(checkpoint_modes or {})

        for mode_key in ("asia", "europe", "us", "fused"):
            if mode_key in mode_evaluations:
                continue
            m_info = frozen["modes"][mode_key]
            if not m_info.get("selected_params"):
                mode_evaluations[mode_key] = {
                    "session_mode": mode_key,
                    "status": "rejected",
                    "execution_verified": False,
                    "selected_candidate_id": None,
                    "holdout": None,
                    "execution_reconciliation": None,
                    "news_coverage": news_coverage,
                    "failure_reasons": list(m_info.get("failure_reasons") or ["滚动验证无合格候选"]),
                }
                if callable(on_mode_completed):
                    on_mode_completed(mode_key, mode_evaluations)
                continue

            sel_params = FullPipelineExperimentRequest.model_validate(m_info["selected_params"])
            base_params = FullPipelineExperimentRequest.model_validate(m_info["fixed_baseline_params"])
            rs = m_info["rolling_summary"]
            sel_stub = FullPipelineCandidateResult(
                candidate_id=str(m_info["selected_candidate_id"]),
                stage="frozen",
                generation_order=0,
                params=sel_params,
                qualified=True,
                cumulative_realized_net_pnl_cny=rs["cumulative_realized_net_pnl_cny"],
                median_e11_return_pct=rs["median_e11_return_pct"],
                worst_fold_max_drawdown_pct=rs["worst_fold_max_drawdown_pct"],
                min_fold_trade_count=int(rs["min_fold_trade_count"]),
            )
            use_base = bool(sel_params.enable_base_models) and frozen_models is not None
            exec_logs: dict[str, list[dict[str, Any]]] = {"E11": []}
            holdout_res, coverage = search_service._evaluate_holdout_once(
                selected=sel_stub,
                baseline_params=base_params,
                bars=eval_bars,
                fee_rule=fee_rule,
                fit_end=h_fit_end,
                test_start=h_test_start,
                test_end=h_test_end,
                seed=int(manifest["seed"]),
                frozen_base_models=frozen_models if use_base else None,
                base_factor_cache=shared_base_cache if use_base else None,
                session_calendar=calendar,
                news_engine=news_engine,
                daily_loss_trigger_pct=cls._DEFAULT_DAILY_LOSS_TRIGGER_PCT,
                weekly_loss_trigger_pct=cls._DEFAULT_WEEKLY_LOSS_TRIGGER_PCT,
                execution_logs=exec_logs,
            )
            e11_row = next((r for r in holdout_res.candidate_ablations if r.experiment_code == "E11"), None)
            open_pos = int(e11_row.open_positions_at_boundary) if e11_row is not None else 0

            # 在盘级判定之前执行全成交 RFQ 匹配与隔离 ShadowLedger 逐笔对账
            recon = cls._reconcile_mode_execution_v1_v2(
                snapshot_db=snapshot_db,
                instrument_id=manifest["instrument_id"],
                authorized_quote_sources=auth_sources,
                mode_key=mode_key,
                execution_log=exec_logs["E11"],
                fee_rule=fee_rule,
                spread_pct=float(manifest["spread_pct"]),
                initial_cash_cny=float(manifest["initial_cash_cny"]),
                max_quote_age_seconds=cls._DEFAULT_MAX_QUOTE_AGE_SECONDS,
                open_positions_at_boundary=open_pos,
            )

            extra_failures = list(holdout_res.failure_reasons)
            extra_failures.extend(recon["failure_reasons"])
            if not news_coverage["event_coverage_complete"]:
                extra_failures.append(
                    f"新闻/宏观事件流覆盖不完整（{news_coverage['coverage_status']}），无法通过正式风控验收"
                )
            if evaluation_mode == "historical_replay":
                extra_failures.append("历史已见窗口对照复评，禁止标记正式推荐")
            elif not new_unused_holdout:
                extra_failures.append("留出窗与历史已消费窗口重叠，禁止标记正式推荐")

            exec_verified = bool(recon["execution_verified"])
            final_passed = (
                evaluation_mode == "formal_accept"
                and holdout_res.passed
                and exec_verified
                and new_unused_holdout
                and bool(news_coverage["event_coverage_complete"])
            )
            mode_evaluations[mode_key] = {
                "session_mode": mode_key,
                "status": "recommended" if final_passed else "rejected",
                "metrics_passed_before_data_gates": holdout_res.passed,
                "execution_verified": exec_verified,
                "selected_candidate_id": sel_stub.candidate_id,
                "factor_coverage": coverage,
                "news_coverage": news_coverage,
                "execution_reconciliation": recon,
                "holdout": holdout_res.model_dump(mode="json"),
                "failure_reasons": extra_failures,
            }
            if callable(on_mode_completed):
                on_mode_completed(mode_key, mode_evaluations)

        return {
            "mode_evaluations": mode_evaluations,
            "news_coverage": news_coverage,
        }

    @classmethod
    def freeze(
        cls,
        *,
        run_dir: Path,
        source_db: Path,
        instrument_id: str = _DEFAULT_INSTRUMENT_ID,
        kline_product: str = _DEFAULT_KLINE_PRODUCT,
        kline_source: str = _DEFAULT_KLINE_SOURCE,
        kline_interval: str = _DEFAULT_KLINE_INTERVAL,
        shared_registry_dir: Path | None = None,
        previous_manifest_path: Path | None = None,
        import_default_history: bool = True,
        holdout_start_utc: str | None = None,
    ) -> dict[str, Any]:
        """阶段 1（freeze）：校验源/目标身份后在独立临时目录完成原始只读备份、校验并原子发布。

        - 若源与目标指向同一文件（含符号链接/硬链接/目录别名），立即拒绝且不做任何写操作；
        - 若目标目录已存在完整冻结批次，仅只读核验 SHA-256 与参数后回读；残缺或参数冲突则拒绝；
        - 新批次在同文件系统临时目录中完成备份与完整性校验后原子发布，原始快照库绝不执行 UPDATE。
        """
        if not source_db.exists() or not source_db.is_file():
            raise ValueError(f"源数据库不存在或不是普通文件：{source_db}")
        target_snapshot_raw = run_dir / "quant-agentic.sqlite3"
        if cls._paths_refer_to_same_file(source_db, target_snapshot_raw):
            raise ValueError(f"目标快照路径与源数据库指向同一文件（{source_db}），禁止覆盖或删除源库")

        run_dir_resolved = run_dir.resolve()
        source_db_resolved = source_db.resolve()
        lock_path = run_dir_resolved.parent / f".freeze_{run_dir_resolved.name}.lock"

        with cls._file_lock(lock_path):
            # 1. 已有目录保护：完整且校验通过仅回读，残缺或参数冲突严格拒绝
            if run_dir_resolved.exists():
                manifest_path = run_dir_resolved / "snapshot_manifest.json"
                existing_db = run_dir_resolved / "quant-agentic.sqlite3"
                if not manifest_path.is_file() or not existing_db.is_file():
                    raise ValueError(f"目标冻结目录已存在但结构残缺，拒绝覆盖：{run_dir_resolved}")
                existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                actual_sha = cls._sha256_file(existing_db)
                if actual_sha != existing_manifest.get("db_sha256"):
                    raise ValueError(f"既有冻结快照 SHA-256 校验失败，拒绝复写：{existing_db}")
                conn = sqlite3.connect(f"file:{existing_db}?mode=ro", uri=True)
                try:
                    if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                        raise ValueError(f"既有冻结快照完整性检查失败：{existing_db}")
                finally:
                    conn.close()
                for key, expected in (
                    ("instrument_id", instrument_id),
                    ("kline_product", kline_product),
                    ("kline_source", kline_source),
                    ("kline_interval", kline_interval),
                ):
                    if existing_manifest.get(key) != expected:
                        raise ValueError(
                            f"既有冻结目录参数冲突：{key} 已有 {existing_manifest.get(key)!r} != 请求 {expected!r}"
                        )
                return existing_manifest

            # 2. 在同文件系统独立临时目录完成只读备份与全量核验，全部通过后原子发布
            run_dir_resolved.parent.mkdir(parents=True, exist_ok=True)
            tmp_dir = Path(
                tempfile.mkdtemp(prefix=f".{run_dir_resolved.name}.freeze_tmp_", dir=str(run_dir_resolved.parent))
            )
            try:
                tmp_snapshot_db = tmp_dir / "quant-agentic.sqlite3"
                src_conn = sqlite3.connect(f"file:{source_db_resolved}?mode=ro", uri=True)
                dst_conn = sqlite3.connect(str(tmp_snapshot_db))
                try:
                    src_conn.backup(dst_conn)
                    dst_conn.execute("PRAGMA journal_mode=DELETE")
                    dst_conn.commit()
                finally:
                    dst_conn.close()
                    src_conn.close()

                # 原始备份落盘后立即设为只读权限（0o444），从操作系统层杜绝任何后续进程误改写快照
                os.chmod(tmp_snapshot_db, 0o444)
                db_sha256 = cls._sha256_file(tmp_snapshot_db)
                auth_sources = list(cls._AUTHORIZED_QUOTE_SOURCES_BY_PRODUCT.get(instrument_id, ("czbank_otc",)))
                derived_clocks_reg = cls._build_derived_clock_registry(tmp_snapshot_db)
                inventory = cls._collect_snapshot_inventory(
                    tmp_snapshot_db,
                    instrument_id=instrument_id,
                    authorized_quote_sources=auth_sources,
                )
                diff_vs_prev = cls._compute_diff_vs_previous(
                    tmp_snapshot_db,
                    inventory,
                    previous_manifest_path=previous_manifest_path,
                )

                primary_series = next(
                    (
                        item
                        for item in inventory["kline_series"]
                        if item["product_code"] == kline_product
                        and item["source"] == kline_source
                        and item["interval"] == kline_interval
                    ),
                    None,
                )
                if primary_series is None:
                    raise ValueError(f"快照中未找到目标评估序列：{kline_product}/{kline_source}/{kline_interval}")

                as_of_utc = cls._parse_iso_utc(
                    str(primary_series["max_available_at_utc"] or primary_series["max_bar_time_utc"])
                )
                # 若原生 available_at_utc 缺失，取 max_bar_time_utc + interval 作为保守评估截止
                if primary_series["max_available_at_utc"] is None:
                    as_of_utc = as_of_utc + cls._interval_delta(kline_interval)
                eval_start_utc = cls._parse_iso_utc(cls._DEFAULT_EVAL_START_UTC)
                eval_bars, eval_version_meta = cls._load_eval_bars(
                    tmp_snapshot_db,
                    kline_product=kline_product,
                    kline_source=kline_source,
                    kline_interval=kline_interval,
                    eval_start_utc=eval_start_utc,
                    as_of_utc=as_of_utc,
                    strict_pit=False,
                )
                if len(eval_bars) < 20:
                    raise ValueError(f"目标评估序列在 {eval_start_utc.isoformat()} 后样本不足：{len(eval_bars)} 根")

                calendar, product_cfg = cls._build_session_calendar(tmp_snapshot_db, instrument_id)
                holdout_override_dt = cls._parse_iso_utc(holdout_start_utc) if holdout_start_utc else None
                splits = cls._compute_split_metadata(
                    eval_bars,
                    kline_interval=kline_interval,
                    horizons=cls._SWING_HORIZONS,
                    calendar=calendar,
                    holdout_start_utc=holdout_override_dt,
                )
                session_cov = cls._compute_session_bar_coverage(eval_bars)
                per_fold_cutoffs = cls._derive_per_fold_training_cutoffs(splits, eval_start_utc=eval_start_utc)

                # 通过跨目录共享留出登记表检查是否与任意历史已消费窗口重叠
                shared_reg = cls._resolve_shared_registry(
                    run_dir_resolved,
                    shared_registry_dir=shared_registry_dir,
                    import_default_history=import_default_history,
                )
                h_start = cls._parse_iso_utc(splits["holdout"]["test_start_utc"])
                h_end = cls._parse_iso_utc(splits["holdout"]["test_end_utc"])
                overlaps = shared_reg.find_overlaps(
                    kline_product=kline_product,
                    kline_source=kline_source,
                    holdout_start_utc=h_start,
                    holdout_end_utc=h_end,
                )

                primary_native_nulls = int(primary_series.get("null_available_at_count") or 0)
                pit_evidence_mode = "strict_native" if primary_native_nulls == 0 else "derived_clock_proxy"
                train_intervals = ["day", "m60"]
                forecast_steps = 24
                horizon_alignment = cls._build_horizon_frequency_alignment(
                    eval_interval=kline_interval,
                    train_intervals=train_intervals,
                    forecast_steps=forecast_steps,
                )

                final_snapshot_db = run_dir_resolved / "quant-agentic.sqlite3"
                cls._atomic_write_json(tmp_dir / "derived_pit_clocks.json", derived_clocks_reg)
                manifest: dict[str, Any] = {
                    "snapshot_id": run_dir_resolved.name,
                    "created_at_utc": datetime.now(UTC).isoformat(),
                    "source_db": str(source_db_resolved),
                    "snapshot_db": str(final_snapshot_db),
                    "snapshot_db_mutated": False,
                    "db_sha256": db_sha256,
                    "db_size_bytes": tmp_snapshot_db.stat().st_size,
                    "instrument_id": instrument_id,
                    "authorized_quote_sources": auth_sources,
                    "product_config_version": product_cfg.config_version,
                    "buy_fee_rate": product_cfg.fee_rule.buy_fee_rate,
                    "sell_fee_rate": product_cfg.fee_rule.sell_fee_rate,
                    "calendar_timezone": str(calendar.timezone),
                    "currency": product_cfg.currency,
                    "unit": product_cfg.unit,
                    "allow_short": product_cfg.allow_short,
                    "initial_cash_cny": cls._DEFAULT_INITIAL_CASH_CNY,
                    "spread_pct": cls._DEFAULT_SPREAD_PCT,
                    "seed": cls._DEFAULT_SEED,
                    "kline_product": kline_product,
                    "kline_source": kline_source,
                    "kline_interval": kline_interval,
                    "eval_start_utc": eval_start_utc.isoformat(),
                    "as_of_utc": as_of_utc.isoformat(),
                    "holdout_start_utc_override": holdout_override_dt.isoformat() if holdout_override_dt else None,
                    "eval_version_meta": eval_version_meta,
                    "pit_evidence_mode": pit_evidence_mode,
                    "derived_pit_clocks_file": str(run_dir_resolved / "derived_pit_clocks.json"),
                    "derived_pit_clocks_digest": derived_clocks_reg["registry_digest"],
                    "candidate_horizons": [h.value for h in cls._SWING_HORIZONS],
                    "horizon_frequency_alignment": horizon_alignment,
                    "base_training_products": ["WG-XAUUSD", "SGE-Au99.99", "CMBC-JCJ"],
                    "base_training_intervals": train_intervals,
                    "base_forecast_steps": forecast_steps,
                    "earliest_anchor_cutoff_utc": per_fold_cutoffs[0]["cutoff_utc"],
                    "base_training_cutoffs": per_fold_cutoffs,
                    "real_bank_quotes_available": inventory["real_bank_quotes_available"],
                    "target_product_authorized_real_quotes": inventory["target_product_authorized_real_quotes"],
                    "basis_data_ready": inventory["basis_data_ready"],
                    "table_row_counts": inventory["table_row_counts"],
                    "kline_series": inventory["kline_series"],
                    "quote_series": inventory["quote_series"],
                    "news_events_summary": inventory["news_events_summary"],
                    "macro_events_summary": inventory["macro_events_summary"],
                    "diff_vs_previous": diff_vs_prev,
                    "splits": splits,
                    "session_bar_coverage": session_cov,
                    "holdout_overlap_with_consumed": [rec.model_dump(mode="json") for rec in overlaps],
                    "new_unused_holdout_available": len(overlaps) == 0,
                    "code_metadata": cls._git_metadata(),
                }
                cls._atomic_write_json(tmp_dir / "snapshot_manifest.json", manifest)
                # 原子发布到最终目录（绝不覆盖已存在目标）
                if run_dir_resolved.exists():
                    raise FileExistsError(f"目标冻结目录在发布前已存在，拒绝覆盖：{run_dir_resolved}")
                os.rename(tmp_dir, run_dir_resolved)
                return manifest
            except BaseException:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

    @classmethod
    def preflight(
        cls,
        *,
        run_dir: Path,
        shared_registry_dir: Path | None = None,
        import_default_history: bool = True,
    ) -> dict[str, Any]:
        """阶段 2（preflight）：只读核验原始快照完整性，并独立从原始库与交易日历重算切分与隔离期。"""
        run_dir = run_dir.resolve()
        manifest_path = run_dir / "snapshot_manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"缺少冻结快照清单：{manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snapshot_db = Path(manifest["snapshot_db"])
        actual_sha = cls._sha256_file(snapshot_db)
        sha_ok = actual_sha == manifest["db_sha256"]

        # 独立从原始快照与交易日历重算边界和真实交易日隔离，绝不盲信清单中的布尔值
        calendar, _ = cls._build_session_calendar(snapshot_db, manifest["instrument_id"])
        eval_bars, _ = cls._load_eval_bars(
            snapshot_db,
            kline_product=manifest["kline_product"],
            kline_source=manifest["kline_source"],
            kline_interval=manifest["kline_interval"],
            eval_start_utc=cls._parse_iso_utc(manifest["eval_start_utc"]),
            as_of_utc=cls._parse_iso_utc(manifest["as_of_utc"]),
            strict_pit=False,
        )
        holdout_override_raw = manifest.get("holdout_start_utc_override")
        holdout_override_dt = cls._parse_iso_utc(str(holdout_override_raw)) if holdout_override_raw else None
        recomputed_splits = cls._compute_split_metadata(
            eval_bars,
            kline_interval=manifest["kline_interval"],
            horizons=cls._SWING_HORIZONS,
            calendar=calendar,
            holdout_start_utc=holdout_override_dt,
        )
        manifest_splits = manifest["splits"]
        split_consistency_errors: list[str] = []
        purge_checks: list[dict[str, Any]] = []
        manifest_items = {item["label"]: item for item in [*manifest_splits["folds"], manifest_splits["holdout"]]}
        for rec_item in [*recomputed_splits["folds"], recomputed_splits["holdout"]]:
            lbl = rec_item["label"]
            m_item = manifest_items.get(lbl) or {}
            if m_item.get("purge_trading_days") != rec_item["purge_trading_days"]:
                split_consistency_errors.append(
                    f"切分 {lbl} 清单声明隔离交易日 {m_item.get('purge_trading_days')} "
                    f"!= 独立重算 {rec_item['purge_trading_days']}"
                )
            if m_item.get("fit_end") != rec_item["fit_end"] or m_item.get("test_start") != rec_item["test_start"]:
                split_consistency_errors.append(f"切分 {lbl} 索引边界与独立重算不一致")
            purge_checks.append(
                {
                    "label": lbl,
                    "purge_bars": rec_item["purge_bars"],
                    "purge_trading_days": rec_item["purge_trading_days"],
                    "crossed_label_samples_purged": rec_item["crossed_label_samples_purged"],
                    "passed": bool(rec_item["purge_ge_21_trading_days"]),
                }
            )

        all_purge_ok = all(item["passed"] for item in purge_checks) and not split_consistency_errors

        # 独立核验共享留出登记与新闻事件流覆盖
        shared_reg = cls._resolve_shared_registry(
            run_dir,
            shared_registry_dir=shared_registry_dir,
            import_default_history=import_default_history,
        )
        h_start = cls._parse_iso_utc(recomputed_splits["holdout"]["test_start_utc"])
        h_end = cls._parse_iso_utc(recomputed_splits["holdout"]["test_end_utc"])
        overlaps = shared_reg.find_overlaps(
            kline_product=manifest["kline_product"],
            kline_source=manifest["kline_source"],
            holdout_start_utc=h_start,
            holdout_end_utc=h_end,
        )
        new_unused_holdout = len(overlaps) == 0
        _, news_coverage = cls._build_pit_news_engine(snapshot_db, window_start_utc=h_start, window_end_utc=h_end)

        gaps: list[str] = list(split_consistency_errors)
        if not sha_ok:
            gaps.append("快照文件 SHA-256 与冻结清单不一致")
        if not all_purge_ok:
            gaps.append("存在折或留出集的实际交易日隔离期不足 21 个交易日或存在跨界标签")
        if manifest.get("pit_evidence_mode") != "strict_native":
            gaps.append(
                f"主评估序列缺失原生发布时间（pit_evidence_mode={manifest.get('pit_evidence_mode')}），"
                "严格 PIT 未就绪，仅可作为代理研究证据"
            )
        if not manifest.get("real_bank_quotes_available", False):
            gaps.append("缺少目标银行产品授权真实双边报价，真实执行验收将标记 execution_verified=False")
        if not manifest.get("basis_data_ready", False):
            gaps.append("缺少历史汇率，境内外基差因子不可估计（保持禁用）")
        if not news_coverage["event_coverage_complete"]:
            gaps.append(f"新闻/宏观事件流未完整覆盖留出窗（{news_coverage['coverage_status']}）")
        if not new_unused_holdout:
            gaps.append("拟用留出窗与跨目录共享登记中的已消费历史窗口重叠，正式 accept 将返回 pending_data")

        report = {
            "snapshot_id": manifest["snapshot_id"],
            "snapshot_sha256_verified": sha_ok,
            "all_purge_ge_21_trading_days": all_purge_ok,
            "split_consistency_errors": split_consistency_errors,
            "purge_checks": purge_checks,
            "pit_evidence_mode": manifest.get("pit_evidence_mode"),
            "session_bar_coverage": manifest["session_bar_coverage"],
            "real_bank_quotes_available": manifest["real_bank_quotes_available"],
            "basis_data_ready": manifest["basis_data_ready"],
            "news_coverage": news_coverage,
            "new_unused_holdout_available": new_unused_holdout,
            "overlapping_consumed_count": len(overlaps),
            "development_ready": sha_ok and all_purge_ok,
            "strict_production_acceptance_ready": (
                sha_ok
                and all_purge_ok
                and manifest.get("pit_evidence_mode") == "strict_native"
                and bool(manifest["real_bank_quotes_available"])
                and bool(news_coverage["event_coverage_complete"])
                and new_unused_holdout
            ),
            "gaps": gaps,
            "checked_at_utc": datetime.now(UTC).isoformat(),
        }
        cls._atomic_write_json(run_dir / "preflight.json", report)
        return report

    @classmethod
    def validate(
        cls,
        *,
        run_dir: Path,
        evaluator: FullPipelineEvaluator | None = None,
        max_candidates: int = 192,
        base_factor_stride: int = 96,
        kronos_sample_count: int = 8,
    ) -> dict[str, Any]:
        """阶段 3/4（validate）：在冻结开发输入上完成五期限因子诊断、配对消融、逐折底座绑定与四盘同口径搜索。"""
        run_dir = run_dir.resolve()
        manifest = json.loads((run_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
        snapshot_db = Path(manifest["snapshot_db"])
        if cls._sha256_file(snapshot_db) != manifest["db_sha256"]:
            raise ValueError("快照文件 SHA-256 校验失败，中止滚动验证")

        as_of_utc = cls._parse_iso_utc(manifest["as_of_utc"])
        eval_start_utc = cls._parse_iso_utc(manifest["eval_start_utc"])
        eval_bars, _ = cls._load_eval_bars(
            snapshot_db,
            kline_product=manifest["kline_product"],
            kline_source=manifest["kline_source"],
            kline_interval=manifest["kline_interval"],
            eval_start_utc=eval_start_utc,
            as_of_utc=as_of_utc,
            strict_pit=False,
        )
        resolved_evaluator = evaluator or cls._build_default_evaluator(snapshot_db)
        has_trained_bases = resolved_evaluator.has_base_model_services
        calendar, product_cfg = cls._build_session_calendar(snapshot_db, manifest["instrument_id"])
        fee_rule = product_cfg.fee_rule

        fold_ranges = [
            (int(f["fit_end"]), int(f["test_start"]), int(f["test_end"])) for f in manifest["splits"]["folds"]
        ]
        h_split = manifest["splits"]["holdout"]
        holdout_split = (int(h_split["fit_end"]), int(h_split["test_start"]), int(h_split["test_end"]))

        dev_start_utc = FullPipelineEvaluator.bar_time_utc(eval_bars[0])
        dev_end_utc = FullPipelineEvaluator.bar_time_utc(eval_bars[fold_ranges[-1][2] - 1])
        dev_news_engine, dev_news_coverage = cls._build_pit_news_engine(
            snapshot_db,
            window_start_utc=dev_start_utc,
            window_end_utc=dev_end_utc,
        )

        # 1. 五期限全量因子有效性诊断（从实际因子构建器动态登记，仅开发集）
        basis_data_ready = bool(manifest.get("basis_data_ready", False))
        dev_basis_bars = resolved_evaluator.load_basis_reference_bars(as_of=dev_end_utc) if basis_data_ready else []
        factor_diagnostics = cls._evaluate_five_horizon_factors(
            eval_bars,
            fold_ranges=fold_ranges,
            kline_interval=manifest["kline_interval"],
            fee_rule=fee_rule,
            spread_pct=float(manifest["spread_pct"]),
            basis_data_ready=basis_data_ready,
            basis_bars=dev_basis_bars,
        )

        # 2. 解析并严格校验逐折冻结底座（同折四盘复用同一权重与缓存，早期训练行使用前缀锚点模型）
        frozen_models: SelectedBaseModels | None = None
        frozen_evidence_dict: dict[str, Any] | None = None
        fold_base_models_list: list[SelectedBaseModels | None] = [None] * len(fold_ranges)
        per_fold_models_summary: dict[str, Any] = {}
        shared_base_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] = {}

        earliest_cutoff = FullPipelineEvaluator.earliest_factor_anchor_cutoff(
            eval_bars,
            stride=base_factor_stride,
            earliest_train_start_idx=10,
            min_context=1,
            end_idx=fold_ranges[-1][2],
        )
        if has_trained_bases and earliest_cutoff is not None:
            # 校验前缀模型与留出用冻结模型资产完整性
            frozen_models = resolved_evaluator.select_frozen_base_models(
                cutoff=earliest_cutoff,
                kline_interval=manifest["kline_interval"],
                require_interval_evidence=False,
            )
            verified_assets = cls._verify_frozen_base_assets_strict(frozen_models)
            spec = BaseModelSelector.build_spec(
                frozen_models,
                kronos_sample_count=kronos_sample_count,
                stride=base_factor_stride,
                seed=int(manifest["seed"]),
            )
            frozen_ev = BaseModelSelector.build_frozen_evidence(
                frozen_models,
                spec,
                earliest_required_cutoff=earliest_cutoff,
                require_interval_training_evidence=False,
            )
            frozen_evidence_dict = {**frozen_ev.model_dump(mode="json"), "verified_asset_digests": verified_assets}

            for f_idx, f_meta in enumerate(manifest["splits"]["folds"]):
                # 每折优先匹配早于该折验证起始且不晚于最早锚点的前缀合规模型
                fold_cutoff = earliest_cutoff
                f_models = resolved_evaluator.select_frozen_base_models(
                    cutoff=fold_cutoff,
                    kline_interval=manifest["kline_interval"],
                    require_interval_evidence=False,
                )
                f_digests = cls._verify_frozen_base_assets_strict(f_models)
                fold_base_models_list[f_idx] = f_models
                per_fold_models_summary[str(f_meta["label"])] = {
                    "cutoff_utc": fold_cutoff.isoformat(),
                    "shared_across_modes": ["asia", "europe", "us", "fused"],
                    "early_rows_source": "strict_prefix_pre_eval_model",
                    **f_digests,
                }

        search_service = FullPipelineSearchService(evaluator=resolved_evaluator)
        frozen_ev_obj = FullPipelineSnapshotEvidence(
            instrument_id=manifest["instrument_id"],
            kline_product=manifest["kline_product"],
            kline_interval=manifest["kline_interval"],
            kline_source=manifest["kline_source"],
            as_of=as_of_utc,
            total_bars=len(eval_bars),
            first_bar_time=FullPipelineEvaluator.bar_time_utc(eval_bars[0]),
            last_bar_time=FullPipelineEvaluator.bar_time_utc(eval_bars[-1]),
            data_hash=FullPipelineEvaluator.compute_bars_hash(eval_bars, include_exec_open_time=False),
            product_config_version=product_cfg.config_version,
            buy_fee_rate=fee_rule.buy_fee_rate,
            sell_fee_rate=fee_rule.sell_fee_rate,
            spread_pct=float(manifest["spread_pct"]),
        )

        # 3. 共同开发窗口新旧快照固定基线对照（数据归因）
        common_window_baseline_comparison: dict[str, Any] = {"available": False}
        prev_diff = manifest.get("diff_vs_previous") or {}
        prev_db_str = prev_diff.get("previous_snapshot_db")
        if prev_db_str and Path(prev_db_str).is_file():
            try:
                prev_bars, _ = cls._load_eval_bars(
                    Path(prev_db_str),
                    kline_product=manifest["kline_product"],
                    kline_source=manifest["kline_source"],
                    kline_interval=manifest["kline_interval"],
                    eval_start_utc=eval_start_utc,
                    as_of_utc=as_of_utc,
                    strict_pit=False,
                )
                common_len = min(len(prev_bars), len(eval_bars))
                if common_len >= fold_ranges[-1][2]:
                    fixed_cmp_req = FullPipelineExperimentRequest(
                        evaluation_mode="research",
                        instrument_id=manifest["instrument_id"],
                        kline_product=manifest["kline_product"],
                        kline_interval=manifest["kline_interval"],
                        kline_source=manifest["kline_source"],
                        as_of=as_of_utc,
                        horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
                        spread_pct=float(manifest["spread_pct"]),
                        enable_hmm=True,
                        hmm_n_states=3,
                        enable_base_models=False,
                        base_factor_group="tabular_only",
                        session_mode=SessionMode.FUSED,
                        session_ablation=SessionFactorAblation.BASELINE,
                        include_basis_factors=False,
                        auto_promote=False,
                    )
                    curr_cmp = search_service._evaluate_candidate_on_folds(
                        candidate_id="common_win_curr",
                        stage="common_window_baseline",
                        generation_order=0,
                        params=fixed_cmp_req,
                        bars=eval_bars[:common_len],
                        fee_rule=fee_rule,
                        fold_ranges=fold_ranges,
                        seed=int(manifest["seed"]),
                        prediction_cache={},
                        session_calendar=calendar,
                        news_engine=dev_news_engine,
                        daily_loss_trigger_pct=cls._DEFAULT_DAILY_LOSS_TRIGGER_PCT,
                        weekly_loss_trigger_pct=cls._DEFAULT_WEEKLY_LOSS_TRIGGER_PCT,
                    )
                    prev_cmp = search_service._evaluate_candidate_on_folds(
                        candidate_id="common_win_prev",
                        stage="common_window_baseline",
                        generation_order=0,
                        params=fixed_cmp_req,
                        bars=prev_bars[:common_len],
                        fee_rule=fee_rule,
                        fold_ranges=fold_ranges,
                        seed=int(manifest["seed"]),
                        prediction_cache={},
                        session_calendar=calendar,
                        news_engine=dev_news_engine,
                        daily_loss_trigger_pct=cls._DEFAULT_DAILY_LOSS_TRIGGER_PCT,
                        weekly_loss_trigger_pct=cls._DEFAULT_WEEKLY_LOSS_TRIGGER_PCT,
                    )
                    common_window_baseline_comparison = {
                        "available": True,
                        "common_bars": common_len,
                        "previous_cumulative_net_pnl_cny": prev_cmp.cumulative_realized_net_pnl_cny,
                        "current_cumulative_net_pnl_cny": curr_cmp.cumulative_realized_net_pnl_cny,
                        "pnl_delta_cny": (
                            round(
                                float(curr_cmp.cumulative_realized_net_pnl_cny)
                                - float(prev_cmp.cumulative_realized_net_pnl_cny),
                                2,
                            )
                            if curr_cmp.cumulative_realized_net_pnl_cny is not None
                            and prev_cmp.cumulative_realized_net_pnl_cny is not None
                            else None
                        ),
                    }
            except Exception as exc:
                common_window_baseline_comparison = {"available": False, "reason": str(exc)}

        # 4. 固定决策时点与参数的扣费配对消融（含融合盘逐盘移除）与执行时点对照实验
        paired_factor_ablation: dict[str, dict[str, Any]] = {}
        for abl_enum in (
            SessionFactorAblation.BASELINE,
            SessionFactorAblation.SESSION_TAGS,
            SessionFactorAblation.ASIA_FACTORS,
            SessionFactorAblation.EUROPE_FACTORS,
            SessionFactorAblation.US_FACTORS,
            SessionFactorAblation.CROSS_SESSION_FACTORS,
            SessionFactorAblation.DROP_ASIA,
            SessionFactorAblation.DROP_EUROPE,
            SessionFactorAblation.DROP_US,
        ):
            abl_req = FullPipelineExperimentRequest(
                evaluation_mode="research",
                instrument_id=manifest["instrument_id"],
                kline_product=manifest["kline_product"],
                kline_interval=manifest["kline_interval"],
                kline_source=manifest["kline_source"],
                as_of=as_of_utc,
                horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
                spread_pct=float(manifest["spread_pct"]),
                enable_hmm=False,
                lambda_downside=0.0,
                lambda_uncertainty=0.0,
                hmm_entry_penalty=0.0,
                enable_base_models=False,
                base_factor_group="tabular_only",
                session_mode=SessionMode.FUSED,
                session_ablation=abl_enum,
                include_basis_factors=False,
                auto_promote=False,
            )
            abl_res = search_service._evaluate_candidate_on_folds(
                candidate_id=f"paired_abl_{abl_enum.value}",
                stage="paired_factor_ablation",
                generation_order=0,
                params=abl_req,
                bars=eval_bars,
                fee_rule=fee_rule,
                fold_ranges=fold_ranges,
                seed=int(manifest["seed"]),
                prediction_cache={},
                session_calendar=calendar,
                news_engine=dev_news_engine,
                daily_loss_trigger_pct=cls._DEFAULT_DAILY_LOSS_TRIGGER_PCT,
                weekly_loss_trigger_pct=cls._DEFAULT_WEEKLY_LOSS_TRIGGER_PCT,
            )
            paired_factor_ablation[abl_enum.value] = {
                "qualified": abl_res.qualified,
                "cumulative_realized_net_pnl_cny": abl_res.cumulative_realized_net_pnl_cny,
                "worst_fold_max_drawdown_pct": abl_res.worst_fold_max_drawdown_pct,
                "min_fold_trade_count": abl_res.min_fold_trade_count,
            }

        if basis_data_ready and dev_basis_bars:
            # 对开发集表现领先的分组追加 PIT 境内外基差因子配对消融
            for abl_enum in (SessionFactorAblation.US_FACTORS, SessionFactorAblation.BASELINE):
                basis_abl_req = FullPipelineExperimentRequest(
                    evaluation_mode="research",
                    instrument_id=manifest["instrument_id"],
                    kline_product=manifest["kline_product"],
                    kline_interval=manifest["kline_interval"],
                    kline_source=manifest["kline_source"],
                    as_of=as_of_utc,
                    horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
                    spread_pct=float(manifest["spread_pct"]),
                    enable_hmm=False,
                    lambda_downside=0.0,
                    lambda_uncertainty=0.0,
                    hmm_entry_penalty=0.0,
                    enable_base_models=False,
                    base_factor_group="tabular_only",
                    session_mode=SessionMode.FUSED,
                    session_ablation=abl_enum,
                    include_basis_factors=True,
                    auto_promote=False,
                )
                basis_abl_res = search_service._evaluate_candidate_on_folds(
                    candidate_id=f"paired_abl_{abl_enum.value}_with_basis",
                    stage="paired_factor_ablation",
                    generation_order=0,
                    params=basis_abl_req,
                    bars=eval_bars,
                    fee_rule=fee_rule,
                    fold_ranges=fold_ranges,
                    seed=int(manifest["seed"]),
                    prediction_cache={},
                    session_calendar=calendar,
                    news_engine=dev_news_engine,
                    daily_loss_trigger_pct=cls._DEFAULT_DAILY_LOSS_TRIGGER_PCT,
                    weekly_loss_trigger_pct=cls._DEFAULT_WEEKLY_LOSS_TRIGGER_PCT,
                )
                paired_factor_ablation[f"{abl_enum.value}_with_basis"] = {
                    "qualified": basis_abl_res.qualified,
                    "cumulative_realized_net_pnl_cny": basis_abl_res.cumulative_realized_net_pnl_cny,
                    "worst_fold_max_drawdown_pct": basis_abl_res.worst_fold_max_drawdown_pct,
                    "min_fold_trade_count": basis_abl_res.min_fold_trade_count,
                }

        fused_dev_ablation, fused_use_basis = cls._select_dev_mode_ablation_and_basis(
            paired_factor_ablation,
            default_ablation=cls._DEFAULT_MODE_ABLATION[SessionMode.FUSED],
            basis_data_ready=bool(basis_data_ready and dev_basis_bars),
        )

        # 5. 四盘同口径全基座组独立搜索（绝不凭未合格探针排除其余基座组，严格复用冻结行情、费率与折边界）
        groups_to_search: tuple[str, ...] = (
            ("tabular_only", "timesfm_only", "kronos_only", "both_bases")
            if frozen_models is not None
            else ("tabular_only",)
        )
        per_group_budget = max(4, max_candidates // len(groups_to_search))
        base_switch_table: dict[str, dict[str, Any]] = {}
        frozen_modes: dict[str, dict[str, Any]] = {}
        rolling_selected_objs: dict[SessionMode, FullPipelineCandidateResult] = {}

        for mode in cls._ALL_SESSION_MODES:
            mode_all_candidates: list[FullPipelineCandidateResult] = []
            mode_group_summary: dict[str, Any] = {}
            mode_failure_reasons: list[str] = []
            mode_ablation = fused_dev_ablation if mode == SessionMode.FUSED else cls._DEFAULT_MODE_ABLATION[mode]
            mode_include_basis = fused_use_basis if mode == SessionMode.FUSED else False

            for grp in groups_to_search:
                use_base = grp != "tabular_only" and frozen_models is not None
                mode_req = FullPipelineSearchRequest(
                    instrument_id=manifest["instrument_id"],
                    kline_product=manifest["kline_product"],
                    kline_interval=manifest["kline_interval"],
                    kline_source=manifest["kline_source"],
                    as_of=as_of_utc,
                    spread_pct=float(manifest["spread_pct"]),
                    seed=42,
                    max_candidates=per_group_budget,
                    candidate_horizons=list(cls._SWING_HORIZONS),
                    session_mode=mode,
                    session_ablation=mode_ablation,
                    include_basis_factors=mode_include_basis,
                    trailing_stop_vol_scale="daily_atr",
                    enable_base_models=use_base,
                    base_factor_group=grp,  # type: ignore[arg-type]
                    base_factor_stride=base_factor_stride,
                    kronos_sample_count=kronos_sample_count,
                    require_interval_training_evidence=False,
                )
                rep = search_service.search(
                    mode_req,
                    shared_base_factor_cache=shared_base_cache,
                    frozen_base_models=frozen_models if use_base else None,
                    fold_base_models=fold_base_models_list if use_base else None,
                    skip_holdout=True,
                    frozen_bars=eval_bars,
                    frozen_fee_rule=fee_rule,
                    frozen_fold_ranges=fold_ranges,
                    frozen_holdout_split=holdout_split,
                    frozen_snapshot_evidence=frozen_ev_obj,
                    session_calendar=calendar,
                    news_engine=dev_news_engine,
                    daily_loss_trigger_pct=cls._DEFAULT_DAILY_LOSS_TRIGGER_PCT,
                    weekly_loss_trigger_pct=cls._DEFAULT_WEEKLY_LOSS_TRIGGER_PCT,
                )
                # 为跨组候选赋予全局唯一 ID 与 factor_group 标签，保留全轨迹
                grp_candidates: list[FullPipelineCandidateResult] = []
                for c in rep.candidates:
                    tagged = c.model_copy(
                        update={
                            "candidate_id": f"{grp}_{c.candidate_id}",
                            "factor_group": grp,
                        }
                    )
                    grp_candidates.append(tagged)
                mode_all_candidates.extend(grp_candidates)
                grp_best = FullPipelineSearchService._pick_best_qualified(grp_candidates)
                mode_group_summary[grp] = {
                    "candidates_evaluated": len(grp_candidates),
                    "qualified_count": sum(1 for c in grp_candidates if c.qualified),
                    "qualified": grp_best is not None,
                    "best_candidate_id": grp_best.candidate_id if grp_best is not None else None,
                    "cumulative_realized_net_pnl_cny": (
                        grp_best.cumulative_realized_net_pnl_cny if grp_best is not None else None
                    ),
                    "worst_fold_max_drawdown_pct": (
                        grp_best.worst_fold_max_drawdown_pct if grp_best is not None else None
                    ),
                    "min_fold_trade_count": grp_best.min_fold_trade_count if grp_best is not None else 0,
                    "stages_covered": sorted({c.stage for c in grp_candidates}),
                }
                if grp_best is None:
                    mode_failure_reasons.append(f"基座组 {grp} 无合格候选")

            base_switch_table[mode.value] = mode_group_summary
            sel = FullPipelineSearchService._pick_best_qualified(mode_all_candidates)
            if sel is not None:
                rolling_selected_objs[mode] = sel

            fixed_baseline_req = FullPipelineExperimentRequest(
                evaluation_mode="research",
                instrument_id=manifest["instrument_id"],
                kline_product=manifest["kline_product"],
                kline_interval=manifest["kline_interval"],
                kline_source=manifest["kline_source"],
                as_of=as_of_utc,
                horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
                spread_pct=float(manifest["spread_pct"]),
                enable_hmm=True,
                hmm_n_states=3,
                enable_base_models=False,
                base_factor_group="tabular_only",
                session_mode=mode,
                session_ablation=SessionFactorAblation.BASELINE,
                include_basis_factors=False,
                auto_promote=False,
            )

            # 完整保存候选轨迹与逐折成绩（供 verify-report 独立复算排名与状态）
            trajectories: list[dict[str, Any]] = []
            for c in mode_all_candidates:
                trajectories.append(
                    {
                        "candidate_id": c.candidate_id,
                        "stage": c.stage,
                        "factor_group": c.factor_group,
                        "generation_order": c.generation_order,
                        "qualified": c.qualified,
                        "disqualification_reason": c.disqualification_reason,
                        "cumulative_realized_net_pnl_cny": c.cumulative_realized_net_pnl_cny,
                        "median_e11_return_pct": c.median_e11_return_pct,
                        "worst_fold_max_drawdown_pct": c.worst_fold_max_drawdown_pct,
                        "min_fold_trade_count": c.min_fold_trade_count,
                        "horizons": [h.value for h in c.params.horizons],
                        "folds": [
                            {
                                "fold_index": f.fold_index,
                                "fit_end": f.fit_end,
                                "test_start": f.test_start,
                                "test_end": f.test_end,
                                "test_start_time": f.test_start_time.isoformat() if f.test_start_time else None,
                                "test_end_time": f.test_end_time.isoformat() if f.test_end_time else None,
                                "bars_hash": f.bars_hash,
                                "valid": f.valid,
                                "realized_net_pnl_cny": f.realized_net_pnl_cny,
                                "trade_count": f.e11.trade_count if f.e11 else 0,
                                "max_drawdown_pct": f.e11.max_drawdown_pct if f.e11 else None,
                            }
                            for f in c.folds
                        ],
                    }
                )

            frozen_modes[mode.value] = {
                "session_mode": mode.value,
                "session_ablation": mode_ablation.value,
                "include_basis_factors": mode_include_basis,
                "selected_base_factor_group": sel.factor_group if sel is not None else None,
                "candidates_evaluated": len(mode_all_candidates),
                "qualified_count": sum(1 for c in mode_all_candidates if c.qualified),
                "selected_candidate_id": sel.candidate_id if sel is not None else None,
                "selected_params": sel.params.model_dump(mode="json") if sel is not None else None,
                "fixed_baseline_params": fixed_baseline_req.model_dump(mode="json"),
                "rolling_summary": (
                    {
                        "cumulative_realized_net_pnl_cny": sel.cumulative_realized_net_pnl_cny,
                        "median_e11_return_pct": sel.median_e11_return_pct,
                        "worst_fold_max_drawdown_pct": sel.worst_fold_max_drawdown_pct,
                        "min_fold_trade_count": sel.min_fold_trade_count,
                        "horizons": [h.value for h in sel.params.horizons],
                    }
                    if sel is not None
                    else None
                ),
                "candidate_trajectories": trajectories,
                "failure_reasons": [] if sel is not None else (mode_failure_reasons or ["全部基座组无合格候选"]),
            }

        rolling_ranked = sorted(
            rolling_selected_objs.keys(),
            key=lambda m: FullPipelineSearchService._rank_key(rolling_selected_objs[m]),
        )
        rolling_best_mode = rolling_ranked[0].value if rolling_ranked else None

        protocol_fingerprint = cls._compute_protocol_fingerprint(
            manifest=manifest,
            frozen_base_models=frozen_evidence_dict,
            per_fold_base_models=per_fold_models_summary,
            modes=frozen_modes,
            rolling_best_mode=rolling_best_mode,
            fee_rule=fee_rule,
            calendar_timezone=str(calendar.timezone),
        )

        frozen_payload = {
            "snapshot_id": manifest["snapshot_id"],
            "db_sha256": manifest["db_sha256"],
            "protocol_fingerprint": protocol_fingerprint,
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "frozen_base_models": frozen_evidence_dict,
            "per_fold_base_models": per_fold_models_summary,
            "dev_news_coverage": dev_news_coverage,
            "common_window_baseline_comparison": common_window_baseline_comparison,
            "factor_diagnostics_5h": factor_diagnostics,
            "paired_factor_ablation": paired_factor_ablation,
            "base_switch_ablation": base_switch_table,
            "rolling_mode_ranking": [m.value for m in rolling_ranked],
            "rolling_best_mode": rolling_best_mode,
            "modes": frozen_modes,
        }
        cls._atomic_write_json(run_dir / "frozen_candidates.json", frozen_payload)
        return frozen_payload

    @classmethod
    def historical_replay(
        cls,
        *,
        run_dir: Path,
        evaluator: FullPipelineEvaluator | None = None,
        shared_registry_dir: Path | None = None,
        import_default_history: bool = True,
    ) -> dict[str, Any]:
        """独立历史对照阶段（historical-replay）：仅允许对已消费的历史窗口执行对照回放，不写入正式消费记录。"""
        run_dir = run_dir.resolve()
        manifest = json.loads((run_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
        frozen = json.loads((run_dir / "frozen_candidates.json").read_text(encoding="utf-8"))
        snapshot_db = Path(manifest["snapshot_db"])
        if cls._sha256_file(snapshot_db) != manifest["db_sha256"]:
            raise ValueError("快照文件 SHA-256 校验失败，拒绝执行历史对照回放")

        calendar, product_cfg = cls._build_session_calendar(snapshot_db, manifest["instrument_id"])
        recomputed_fp = cls._compute_protocol_fingerprint(
            manifest=manifest,
            frozen_base_models=frozen.get("frozen_base_models"),
            per_fold_base_models=frozen.get("per_fold_base_models"),
            modes=frozen["modes"],
            rolling_best_mode=frozen.get("rolling_best_mode"),
            fee_rule=product_cfg.fee_rule,
            calendar_timezone=str(calendar.timezone),
        )
        if recomputed_fp != frozen.get("protocol_fingerprint"):
            raise ValueError("frozen_candidates.json 协议指纹与实际参数重算不符，拒绝历史对照回放")

        h_split = manifest["splits"]["holdout"]
        shared_reg = cls._resolve_shared_registry(
            run_dir,
            shared_registry_dir=shared_registry_dir,
            import_default_history=import_default_history,
        )
        overlaps = shared_reg.find_overlaps(
            kline_product=manifest["kline_product"],
            kline_source=manifest["kline_source"],
            holdout_start_utc=cls._parse_iso_utc(h_split["test_start_utc"]),
            holdout_end_utc=cls._parse_iso_utc(h_split["test_end_utc"]),
        )
        if not overlaps:
            raise ValueError(
                "当前留出窗尚未被消费，严禁通过 historical-replay 提前窥探未消费窗口，请使用正式 accept 阶段"
            )

        res = cls._run_holdout_evaluation_modes(
            run_dir=run_dir,
            manifest=manifest,
            frozen=frozen,
            evaluator=evaluator,
            evaluation_mode="historical_replay",
        )
        replay_payload = {
            "evaluation_mode": "historical_replay",
            "is_seen_window": True,
            "snapshot_id": manifest["snapshot_id"],
            "db_sha256": manifest["db_sha256"],
            "protocol_fingerprint": recomputed_fp,
            "evaluated_at_utc": datetime.now(UTC).isoformat(),
            "real_bank_quotes_available": bool(manifest.get("real_bank_quotes_available", False)),
            "new_unused_holdout_available": False,
            "overlapping_consumed_records": [r.model_dump(mode="json") for r in overlaps],
            "rolling_best_mode": frozen.get("rolling_best_mode"),
            "recommended_mode": None,
            "overall_status": "historical_replay_only",
            "news_coverage": res["news_coverage"],
            "modes": res["mode_evaluations"],
        }
        cls._atomic_write_json(run_dir / "historical_replay.json", replay_payload)
        md = cls._render_markdown_report(manifest=manifest, frozen=frozen, evaluation=replay_payload, run_dir=run_dir)
        cls._atomic_write_text(run_dir / "historical_replay_report.md", md)
        return replay_payload

    @classmethod
    def accept(
        cls,
        *,
        run_dir: Path,
        evaluator: FullPipelineEvaluator | None = None,
        shared_registry_dir: Path | None = None,
        import_default_history: bool = True,
    ) -> dict[str, Any]:
        """阶段 5（accept）：重算协议指纹、跨目录原子预占新留出窗并执行单次验收；无新窗时返回 pending_data。"""
        run_dir = run_dir.resolve()
        manifest = json.loads((run_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
        frozen = json.loads((run_dir / "frozen_candidates.json").read_text(encoding="utf-8"))
        snapshot_db = Path(manifest["snapshot_db"])
        if cls._sha256_file(snapshot_db) != manifest["db_sha256"]:
            raise ValueError("快照文件 SHA-256 校验失败，拒绝打开留出集")

        # 1. 按实际参数重算协议指纹，绝不盲信 JSON 中已存指纹
        calendar, product_cfg = cls._build_session_calendar(snapshot_db, manifest["instrument_id"])
        recomputed_fp = cls._compute_protocol_fingerprint(
            manifest=manifest,
            frozen_base_models=frozen.get("frozen_base_models"),
            per_fold_base_models=frozen.get("per_fold_base_models"),
            modes=frozen["modes"],
            rolling_best_mode=frozen.get("rolling_best_mode"),
            fee_rule=product_cfg.fee_rule,
            calendar_timezone=str(calendar.timezone),
        )
        if recomputed_fp != frozen.get("protocol_fingerprint"):
            raise ValueError(
                f"frozen_candidates.json 协议指纹 ({frozen.get('protocol_fingerprint')}) "
                f"与按实际参数重算结果 ({recomputed_fp}) 不一致，拒绝打开留出集"
            )

        eval_path = run_dir / "evaluation.json"
        checkpoint_path = run_dir / ".accept_checkpoint.json"
        h_split = manifest["splits"]["holdout"]
        shared_reg = cls._resolve_shared_registry(
            run_dir,
            shared_registry_dir=shared_registry_dir,
            import_default_history=import_default_history,
        )

        # 2. 跨进程/跨目录原子重叠检查与预占
        action, rec, overlaps = shared_reg.reserve_or_check(
            snapshot_id=manifest["snapshot_id"],
            owner_run_dir=run_dir,
            kline_product=manifest["kline_product"],
            kline_source=manifest["kline_source"],
            kline_interval=manifest["kline_interval"],
            holdout_start_utc=cls._parse_iso_utc(h_split["test_start_utc"]),
            holdout_end_utc=cls._parse_iso_utc(h_split["test_end_utc"]),
            protocol_fingerprint=recomputed_fp,
            evaluation_path=eval_path,
        )

        if action == "reuse_completed":
            if not eval_path.is_file():
                raise ValueError(f"已完成留出验收批次缺少报告文件：{eval_path}，保留窗口占用禁止重跑")
            existing_eval = json.loads(eval_path.read_text(encoding="utf-8"))
            if existing_eval.get("protocol_fingerprint") != recomputed_fp:
                raise ValueError("已落盘 evaluation.json 指纹与登记不符，拒绝回读")
            return existing_eval

        if action == "pending_data":
            # 无未消费新窗：绝不读取/计算留出绩效，绝不新增消费或 completed 登记
            pending_modes = {
                m_key: {
                    "session_mode": m_key,
                    "status": "pending_data",
                    "execution_verified": False,
                    "selected_candidate_id": frozen["modes"][m_key].get("selected_candidate_id"),
                    "holdout": None,
                    "execution_reconciliation": None,
                    "failure_reasons": ["无全新未消费留出窗口，正式验收进入待数据（pending_data）状态"],
                }
                for m_key in ("asia", "europe", "us", "fused")
            }
            pending_eval = {
                "evaluation_mode": "formal_accept",
                "snapshot_id": manifest["snapshot_id"],
                "db_sha256": manifest["db_sha256"],
                "protocol_fingerprint": recomputed_fp,
                "evaluated_at_utc": datetime.now(UTC).isoformat(),
                "real_bank_quotes_available": bool(manifest.get("real_bank_quotes_available", False)),
                "new_unused_holdout_available": False,
                "overlapping_consumed_records": [r.model_dump(mode="json") for r in overlaps],
                "rolling_best_mode": frozen.get("rolling_best_mode"),
                "recommended_mode": None,
                "overall_status": "pending_data",
                "modes": pending_modes,
            }
            cls._atomic_write_json(eval_path, pending_eval)
            md = cls._render_markdown_report(manifest=manifest, frozen=frozen, evaluation=pending_eval, run_dir=run_dir)
            cls._atomic_write_text(run_dir / "optimization_report.md", md)
            return pending_eval

        assert rec is not None
        # 3. 获取本批次独占非阻塞锁，防止同目录并发执行，并支持崩溃后原批次检查点恢复
        with cls._file_lock(run_dir / ".accept.lock", non_blocking=True):
            checkpoint_modes: dict[str, dict[str, Any]] = {}
            if action == "resume_owner" and checkpoint_path.is_file():
                cp_data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                if cp_data.get("protocol_fingerprint") == recomputed_fp:
                    checkpoint_modes = dict(cp_data.get("modes") or {})

            def _save_checkpoint(mode_key: str, current_modes: dict[str, dict[str, Any]]) -> None:
                cls._atomic_write_json(
                    checkpoint_path,
                    {
                        "protocol_fingerprint": recomputed_fp,
                        "modes": current_modes,
                        "updated_at_utc": datetime.now(UTC).isoformat(),
                    },
                )
                shared_reg.update_checkpoint(rec.record_id, completed_modes=list(current_modes.keys()))

            try:
                res = cls._run_holdout_evaluation_modes(
                    run_dir=run_dir,
                    manifest=manifest,
                    frozen=frozen,
                    evaluator=evaluator,
                    evaluation_mode="formal_accept",
                    checkpoint_modes=checkpoint_modes,
                    on_mode_completed=_save_checkpoint,
                )
                mode_evaluations = res["mode_evaluations"]
                rolling_best = frozen.get("rolling_best_mode")
                recommended_mode = (
                    rolling_best
                    if rolling_best is not None
                    and mode_evaluations.get(rolling_best, {}).get("status") == "recommended"
                    else None
                )
                evaluation = {
                    "evaluation_mode": "formal_accept",
                    "snapshot_id": manifest["snapshot_id"],
                    "db_sha256": manifest["db_sha256"],
                    "protocol_fingerprint": recomputed_fp,
                    "evaluated_at_utc": datetime.now(UTC).isoformat(),
                    "real_bank_quotes_available": bool(manifest.get("real_bank_quotes_available", False)),
                    "new_unused_holdout_available": True,
                    "rolling_best_mode": rolling_best,
                    "recommended_mode": recommended_mode,
                    "overall_status": "recommended" if recommended_mode is not None else "rejected",
                    "news_coverage": res["news_coverage"],
                    "modes": mode_evaluations,
                }
                cls._atomic_write_json(eval_path, evaluation)
                shared_reg.complete_reservation(
                    rec.record_id,
                    owner_run_dir=run_dir,
                    protocol_fingerprint=recomputed_fp,
                    evaluation_path=eval_path,
                    completed_modes=list(mode_evaluations.keys()),
                )
                checkpoint_path.unlink(missing_ok=True)
                md = cls._render_markdown_report(
                    manifest=manifest, frozen=frozen, evaluation=evaluation, run_dir=run_dir
                )
                cls._atomic_write_text(run_dir / "optimization_report.md", md)
                return evaluation
            except Exception:
                # 保留占用供原批次恢复或审计，不释放已进入留出的窗口
                raise

    @classmethod
    def verify_report(
        cls,
        *,
        run_dir: Path,
        evaluation_filename: str = "evaluation.json",
        report_filename: str = "optimization_report.md",
    ) -> dict[str, Any]:
        """阶段 6（verify-report）：从底层候选轨迹、逐折成绩与场景明细独立复算排名与状态，并逐行比对报告。"""
        run_dir = run_dir.resolve()
        manifest = json.loads((run_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
        frozen = json.loads((run_dir / "frozen_candidates.json").read_text(encoding="utf-8"))
        evaluation = json.loads((run_dir / evaluation_filename).read_text(encoding="utf-8"))
        report_path = run_dir / report_filename
        if not report_path.exists():
            raise ValueError(f"缺少量化报告文件：{report_path}")
        report_text = report_path.read_text(encoding="utf-8")

        errors: list[str] = []
        actual_sha = cls._sha256_file(Path(manifest["snapshot_db"]))
        if actual_sha != manifest["db_sha256"]:
            errors.append("快照数据库 SHA-256 在运行后发生变化")
        if frozen["db_sha256"] != manifest["db_sha256"] or evaluation["db_sha256"] != manifest["db_sha256"]:
            errors.append("manifest / frozen_candidates / evaluation 的 db_sha256 不一致")
        if frozen["protocol_fingerprint"] != evaluation["protocol_fingerprint"]:
            errors.append("frozen_candidates 与 evaluation 的 protocol_fingerprint 不一致")

        # 1. 从 candidate_trajectories 底层逐折明细独立复算每盘滚动利润、胜者与 rolling_best_mode
        recomputed_mode_winners: dict[str, dict[str, Any]] = {}
        for m_key in ("asia", "europe", "us", "fused"):
            m_f = frozen["modes"].get(m_key) or {}
            trajs = m_f.get("candidate_trajectories")
            if not isinstance(trajs, list):
                errors.append(f"盘型 {m_key} 缺少 candidate_trajectories 底层候选轨迹，无法独立复算")
                continue
            qualified_trajs: list[dict[str, Any]] = []
            for c in trajs:
                c_id = c.get("candidate_id")
                folds = c.get("folds") or []
                fold_pnls = [f.get("realized_net_pnl_cny") for f in folds if f.get("valid")]
                if len(fold_pnls) == len(folds) and folds and all(isinstance(v, (int, float)) for v in fold_pnls):
                    recalc_cum = round(sum(float(v) for v in fold_pnls), 2)
                    stated_cum = c.get("cumulative_realized_net_pnl_cny")
                    if stated_cum is not None and abs(float(stated_cum) - recalc_cum) > 0.02:
                        errors.append(f"盘型 {m_key} 候选 {c_id} 汇总累计净利 {stated_cum} != 逐折复算 {recalc_cum}")
                if c.get("qualified"):
                    qualified_trajs.append(c)
            if qualified_trajs:
                qualified_trajs.sort(
                    key=lambda x: (
                        -FullPipelineSearchService.compute_risk_adjusted_rank_score(
                            cumulative_realized_net_pnl_cny=x.get("cumulative_realized_net_pnl_cny"),
                            median_e11_return_pct=x.get("median_e11_return_pct"),
                            worst_fold_max_drawdown_pct=x.get("worst_fold_max_drawdown_pct"),
                        ),
                        float(x["worst_fold_max_drawdown_pct"])
                        if x.get("worst_fold_max_drawdown_pct") is not None
                        else 1e18,
                        int(x.get("generation_order", 0)),
                    )
                )
                winner = qualified_trajs[0]
                recomputed_mode_winners[m_key] = winner
                if m_f.get("selected_candidate_id") != winner.get("candidate_id"):
                    errors.append(
                        f"盘型 {m_key} 声明胜者 {m_f.get('selected_candidate_id')} "
                        f"!= 复算胜者 {winner.get('candidate_id')}"
                    )
                rs = m_f.get("rolling_summary") or {}
                if rs.get("cumulative_realized_net_pnl_cny") != winner.get("cumulative_realized_net_pnl_cny"):
                    errors.append(
                        f"盘型 {m_key} rolling_summary 净利 {rs.get('cumulative_realized_net_pnl_cny')} "
                        f"!= 胜者轨迹 {winner.get('cumulative_realized_net_pnl_cny')}"
                    )
            else:
                if m_f.get("selected_candidate_id") is not None:
                    errors.append(f"盘型 {m_key} 无合格候选却声明胜者 {m_f.get('selected_candidate_id')}")

        if recomputed_mode_winners:
            ranked_modes = sorted(
                recomputed_mode_winners.keys(),
                key=lambda mk: (
                    -FullPipelineSearchService.compute_risk_adjusted_rank_score(
                        cumulative_realized_net_pnl_cny=recomputed_mode_winners[mk].get(
                            "cumulative_realized_net_pnl_cny"
                        ),
                        median_e11_return_pct=recomputed_mode_winners[mk].get("median_e11_return_pct"),
                        worst_fold_max_drawdown_pct=recomputed_mode_winners[mk].get("worst_fold_max_drawdown_pct"),
                    ),
                    float(recomputed_mode_winners[mk]["worst_fold_max_drawdown_pct"])
                    if recomputed_mode_winners[mk].get("worst_fold_max_drawdown_pct") is not None
                    else 1e18,
                ),
            )
            recalc_best_mode: str | None = ranked_modes[0]
        else:
            recalc_best_mode = None
        if frozen.get("rolling_best_mode") != recalc_best_mode:
            errors.append(f"rolling_best_mode 声明 {frozen.get('rolling_best_mode')} != 复算 {recalc_best_mode}")

        # 2. 从 evaluation 底层场景与对账明细独立复算盘级与整体状态
        eval_mode = evaluation.get("evaluation_mode", "formal_accept")
        overall_status = evaluation.get("overall_status")
        if eval_mode == "formal_accept" and overall_status == "pending_data":
            if evaluation.get("recommended_mode") is not None:
                errors.append("pending_data 状态下 recommended_mode 必须为空")
            for m_key in ("asia", "europe", "us", "fused"):
                m_e = evaluation["modes"].get(m_key, {})
                if m_e.get("holdout") is not None:
                    errors.append(f"pending_data 状态下盘型 {m_key} 不得包含留出绩效")
        else:
            for m_key in ("asia", "europe", "us", "fused"):
                m_e = evaluation["modes"].get(m_key, {})
                h = m_e.get("holdout")
                recon = m_e.get("execution_reconciliation") or {}
                if h is not None:
                    stresses = h.get("stress_results") or []
                    present_stress_names = {s.get("scenario_name") for s in stresses}
                    for req_s in cls._STRESS_SCENARIO_NAMES:
                        if req_s not in present_stress_names:
                            errors.append(f"盘型 {m_key} 遗漏预声明压力场景 {req_s}")
                    all_stress_passed = bool(stresses) and all(bool(s.get("passed")) for s in stresses)
                    if h.get("passed") and not all_stress_passed:
                        errors.append(f"盘型 {m_key} 存在未通过的压力场景却标为 holdout.passed=True")
                    expected_exec_verified = bool(recon.get("execution_verified"))
                    if bool(m_e.get("execution_verified")) != expected_exec_verified:
                        errors.append(
                            f"盘型 {m_key} execution_verified={m_e.get('execution_verified')} "
                            f"与对账明细 {expected_exec_verified} 不一致"
                        )
                    if m_e.get("status") == "recommended":
                        if eval_mode != "formal_accept":
                            errors.append(f"非正式验收模式（{eval_mode}）下盘型 {m_key} 禁止标为 recommended")
                        if not expected_exec_verified:
                            errors.append(f"盘型 {m_key} 缺少真实执行核验却被标为 recommended")
                        if not h.get("passed") or not all_stress_passed:
                            errors.append(f"盘型 {m_key} 留出或压力未通过却被标为 recommended")
                        if not evaluation.get("new_unused_holdout_available"):
                            errors.append(f"盘型 {m_key} 无未消费新窗却被标为 recommended")

            rec_mode = evaluation.get("recommended_mode")
            if rec_mode is not None:
                if evaluation["modes"].get(rec_mode, {}).get("status") != "recommended":
                    errors.append(f"recommended_mode={rec_mode} 对应盘级状态并非 recommended")
                if overall_status != "recommended":
                    errors.append(f"recommended_mode 非空但 overall_status={overall_status}")
            elif eval_mode == "formal_accept" and overall_status == "recommended":
                errors.append("recommended_mode 为空但 overall_status 却为 recommended")

        # 3. 规范化重渲染 Markdown 并逐行比对，防止仅篡改报告表格数值或状态
        expected_md = cls._render_markdown_report(
            manifest=manifest,
            frozen=frozen,
            evaluation=evaluation,
            run_dir=run_dir,
        )
        if report_text.strip() != expected_md.strip():
            actual_lines = report_text.splitlines()
            expected_lines = expected_md.splitlines()
            first_diff = "行数不一致"
            for idx, (a_line, e_line) in enumerate(zip(actual_lines, expected_lines, strict=False), start=1):
                if a_line != e_line:
                    first_diff = f"第 {idx} 行不符（实际：{a_line!r} != 期望：{e_line!r}）"
                    break
            errors.append(f"{report_filename} 与结构化 JSON 规范化重渲染结果不一致：{first_diff}")

        return {
            "snapshot_id": manifest["snapshot_id"],
            "evaluation_mode": eval_mode,
            "snapshot_sha256_unchanged": actual_sha == manifest["db_sha256"],
            "passed": not errors,
            "errors": errors,
            "verified_at_utc": datetime.now(UTC).isoformat(),
        }
