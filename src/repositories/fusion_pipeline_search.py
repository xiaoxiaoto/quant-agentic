"""全流程参数搜索报告的原子文件持久化与安全读取仓储。"""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import ClassVar, Literal

from src.commons.logging import LogManager
from src.contracts.schemas.fusion import (
    FullPipelineSearchReport,
    HoldoutWindowRegistration,
    SwingHoldoutConsumptionRecord,
)

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class FusionPipelineSearchRepository:
    """将主流程参数搜索报告按服务端生成的 run_id 原子写入 DATA_DIR/fusion_pipeline_search/。"""

    _SAFE_RUN_ID_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    _REGISTRY_FILENAME: ClassVar[str] = "_registry.json"
    _LOCK_FILENAME: ClassVar[str] = "_registry.lock"

    def __init__(self, storage_dir: str | Path, *, registry_dir: str | Path | None = None) -> None:
        self._storage_dir = Path(storage_dir).resolve()
        self._registry_dir = Path(registry_dir).resolve() if registry_dir is not None else self._storage_dir
        self._lock = Lock()

    def _registry_path(self) -> Path:
        """返回留出区间与幂等指纹登记文件的绝对路径。"""
        return (self._registry_dir / self._REGISTRY_FILENAME).resolve()

    def _legacy_storage_registry_path(self) -> Path | None:
        """若输出目录与稳定登记目录不同，返回输出目录下的历史登记文件路径。"""
        if self._storage_dir == self._registry_dir:
            return None
        return (self._storage_dir / self._REGISTRY_FILENAME).resolve()

    @contextmanager
    def _registry_lock(self, *, create_dir: bool = True) -> Generator[None, None, None]:
        """获取线程锁与跨进程文件排他锁，保护并发 CLI 对留出登记表的原子读写。"""
        with self._lock:
            if create_dir:
                self._registry_dir.mkdir(parents=True, exist_ok=True)
            if not self._registry_dir.is_dir():
                yield
                return
            lock_path = self._registry_dir / self._LOCK_FILENAME
            with lock_path.open("a+", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _load_registry_unlocked(self) -> list[HoldoutWindowRegistration]:
        """在已持锁状态下读取登记记录列表，并自动合并输出目录中尚未导入的历史记录。"""
        records: list[HoldoutWindowRegistration] = []
        seen_ids: set[str] = set()
        paths = [self._registry_path()]
        legacy = self._legacy_storage_registry_path()
        if legacy is not None:
            paths.append(legacy)
        for reg_path in paths:
            if not reg_path.is_file():
                continue
            raw = json.loads(reg_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError(f"留出登记文件损坏（{reg_path}）：顶层结构必须为数组")
            for item in raw:
                rec = HoldoutWindowRegistration.model_validate(item)
                if rec.run_id not in seen_ids:
                    seen_ids.add(rec.run_id)
                    records.append(rec)
        return records

    def _save_registry_unlocked(self, records: list[HoldoutWindowRegistration]) -> None:
        """在已持锁状态下原子写入登记文件并回读校验。"""
        reg_path = self._registry_path()
        self._registry_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([rec.model_dump(mode="json") for rec in records], ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix="._registry.", suffix=".tmp", dir=str(self._registry_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            verified = json.loads(tmp_path.read_text(encoding="utf-8"))
            if not isinstance(verified, list) or len(verified) != len(records):
                raise ValueError("留出登记文件回读校验失败")
            os.replace(tmp_path, reg_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _resolve_report_path(self, run_id: str) -> Path:
        """校验 run_id 合法性并解析位于存储根目录内的报告路径。"""
        cleaned = run_id.strip()
        if not cleaned or not self._SAFE_RUN_ID_PATTERN.fullmatch(cleaned):
            raise ValueError(f"非法搜索报告 ID：{run_id!r}")
        target = (self._storage_dir / f"{cleaned}.json").resolve()
        if not target.is_relative_to(self._storage_dir) or target.parent != self._storage_dir:
            raise ValueError(f"搜索报告路径超出允许存储目录：{run_id!r}")
        return target

    @staticmethod
    def _build_registration_from_report(
        report: FullPipelineSearchReport,
        *,
        report_path: Path | None = None,
    ) -> HoldoutWindowRegistration:
        """从包含留出结果的搜索报告构建完成态留出登记记录。"""
        assert report.holdout is not None
        assert report.holdout.holdout_start_date is not None
        assert report.holdout.holdout_end_date is not None
        ev = report.data_evidence
        ie = report.intraday_evidence
        fb = report.frozen_base_models
        return HoldoutWindowRegistration(
            run_id=report.run_id,
            instrument_id=report.instrument_id,
            kline_product=report.kline_product,
            kline_interval=report.kline_interval,
            execution_mode=report.execution_mode,
            request_fingerprint=report.request_fingerprint or "",
            input_fingerprint=report.input_fingerprint,
            holdout_start_date=report.holdout.holdout_start_date,
            holdout_end_date=report.holdout.holdout_end_date,
            status=report.status,
            reservation_state="completed",
            report_path=str(report_path.resolve()) if report_path is not None else None,
            selected_candidate_id=report.selected_candidate_id,
            data_hash=ev.data_hash if ev else None,
            quote_hash=ie.quote_hash if ie else None,
            snapshot_id=ie.snapshot_id if ie else None,
            authorized_mapping_digest=ie.authorized_mapping_digest if ie else None,
            product_config_version=ev.product_config_version if ev else None,
            calendar_version=ie.calendar_version if ie else None,
            registered_at=report.executed_at,
            enable_base_models=fb is not None,
            timesfm_model_id=fb.timesfm_model_id if fb else None,
            timesfm_checksum_sha256=fb.timesfm_checksum_sha256 if fb else None,
            kronos_model_id=fb.kronos_model_id if fb else None,
            kronos_checksum_sha256=fb.kronos_checksum_sha256 if fb else None,
            session_mode=report.session_mode,
            session_ablation=report.session_ablation,
        )

    @staticmethod
    def _verify_report_matches_registration(
        report: FullPipelineSearchReport,
        rec: HoldoutWindowRegistration,
    ) -> list[str]:
        """核验搜索报告身份、指纹、标的、模式、留出边界与冻结证据是否与登记记录一致。"""
        mismatches: list[str] = []
        if report.run_id != rec.run_id:
            mismatches.append(f"run_id 不符（报告 {report.run_id} != 登记 {rec.run_id}）")
        if report.instrument_id != rec.instrument_id:
            mismatches.append(f"instrument_id 不符（{report.instrument_id} != {rec.instrument_id}）")
        if report.kline_product != rec.kline_product:
            mismatches.append(f"kline_product 不符（{report.kline_product} != {rec.kline_product}）")
        if report.kline_interval != rec.kline_interval:
            mismatches.append(f"kline_interval 不符（{report.kline_interval} != {rec.kline_interval}）")
        if report.execution_mode != rec.execution_mode:
            mismatches.append(f"execution_mode 不符（{report.execution_mode} != {rec.execution_mode}）")
        if rec.session_mode is not None and report.session_mode != rec.session_mode:
            mismatches.append(f"session_mode 不符（{report.session_mode} != {rec.session_mode}）")
        if rec.session_ablation is not None and report.session_ablation != rec.session_ablation:
            mismatches.append(f"session_ablation 不符（{report.session_ablation} != {rec.session_ablation}）")
        if rec.request_fingerprint and report.request_fingerprint != rec.request_fingerprint:
            mismatches.append("request_fingerprint 不符")
        if rec.input_fingerprint and report.input_fingerprint != rec.input_fingerprint:
            mismatches.append("input_fingerprint 不符")
        if report.holdout is None:
            mismatches.append("报告缺少 holdout 留出验收结果")
        else:
            if report.holdout.holdout_start_date != rec.holdout_start_date:
                mismatches.append(
                    f"holdout_start_date 不符（{report.holdout.holdout_start_date} != {rec.holdout_start_date}）"
                )
            if report.holdout.holdout_end_date != rec.holdout_end_date:
                mismatches.append(
                    f"holdout_end_date 不符（{report.holdout.holdout_end_date} != {rec.holdout_end_date}）"
                )
        ev = report.data_evidence
        ie = report.intraday_evidence
        fb = report.frozen_base_models
        if rec.data_hash and (ev is None or ev.data_hash != rec.data_hash):
            mismatches.append("data_hash 不符")
        if rec.quote_hash and (ie is None or ie.quote_hash != rec.quote_hash):
            mismatches.append("quote_hash 不符")
        if rec.snapshot_id and (ie is None or ie.snapshot_id != rec.snapshot_id):
            mismatches.append("snapshot_id 不符")
        if rec.authorized_mapping_digest and (
            ie is None or ie.authorized_mapping_digest != rec.authorized_mapping_digest
        ):
            mismatches.append("authorized_mapping_digest 不符")
        if rec.product_config_version and (ev is None or ev.product_config_version != rec.product_config_version):
            mismatches.append("product_config_version 不符")
        if rec.calendar_version and (ie is None or ie.calendar_version != rec.calendar_version):
            mismatches.append("calendar_version 不符")
        if rec.enable_base_models:
            if fb is None:
                mismatches.append("报告缺少 frozen_base_models 冻结证据")
            else:
                if rec.timesfm_model_id and fb.timesfm_model_id != rec.timesfm_model_id:
                    mismatches.append("timesfm_model_id 不符")
                if rec.timesfm_checksum_sha256 and fb.timesfm_checksum_sha256 != rec.timesfm_checksum_sha256:
                    mismatches.append("timesfm_checksum_sha256 不符")
                if rec.kronos_model_id and fb.kronos_model_id != rec.kronos_model_id:
                    mismatches.append("kronos_model_id 不符")
                if rec.kronos_checksum_sha256 and fb.kronos_checksum_sha256 != rec.kronos_checksum_sha256:
                    mismatches.append("kronos_checksum_sha256 不符")
        return mismatches

    def _inspect_report_for_record(
        self,
        rec: HoldoutWindowRegistration,
    ) -> tuple[FullPipelineSearchReport | None, Path | None, str | None]:
        """严格按登记原路径核验报告（仅无 report_path 的旧登记回退当前存储目录），返回 (报告, 实际路径, 错误诊断)。"""
        candidates: list[Path] = []
        if rec.report_path:
            candidates.append(Path(rec.report_path))
        else:
            try:
                candidates.append(self._resolve_report_path(rec.run_id))
            except ValueError:
                pass
        last_error: str | None = None
        for path in candidates:
            if not path.is_file():
                last_error = f"登记关联原报告文件不存在：{path}"
                continue
            try:
                loaded = FullPipelineSearchReport.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception as exc:
                last_error = f"报告文件 {path} 解析损坏：{exc}"
                continue
            mismatches = self._verify_report_matches_registration(loaded, rec)
            if mismatches:
                last_error = f"报告文件 {path} 与登记身份不符：{'；'.join(mismatches)}"
                continue
            return loaded, path.resolve(), None
        return None, None, last_error or f"未找到运行 {rec.run_id} 对应的已发布报告文件"

    def _load_report_for_record(self, rec: HoldoutWindowRegistration) -> FullPipelineSearchReport | None:
        """优先按登记关联路径读取并核验报告，缺失、损坏或不符时返回 None。"""
        loaded, _, _ = self._inspect_report_for_record(rec)
        return loaded

    def save(self, report: FullPipelineSearchReport) -> Path:
        """原子写入搜索报告并通过回读校验完整性；若已进入留出则在持锁核验身份与终盘回读后完成登记。"""
        target = self._resolve_report_path(report.run_id)
        payload = report.model_dump_json(indent=2)
        has_holdout = bool(
            report.intraday_mode
            and report.request_fingerprint
            and report.holdout is not None
            and report.holdout.holdout_start_date
            and report.holdout.holdout_end_date
        )
        with self._registry_lock(create_dir=True):
            records = self._load_registry_unlocked() if has_holdout else []
            existing_idx: int | None = None
            existing_rec: HoldoutWindowRegistration | None = None
            if has_holdout:
                for idx, existing in enumerate(records):
                    if existing.run_id == report.run_id:
                        if existing.report_path and Path(existing.report_path).resolve() != target.resolve():
                            raise ValueError(
                                f"搜索报告 {report.run_id} 发布路径 {target} 与预占登记路径 "
                                f"{existing.report_path} 不一致，禁止跨目录另行发布"
                            )
                        mismatches = self._verify_report_matches_registration(report, existing)
                        if mismatches:
                            raise ValueError(
                                f"搜索报告 {report.run_id} 与预占登记身份不符，拒绝发布：{'；'.join(mismatches)}"
                            )
                        existing_idx = idx
                        existing_rec = existing
                        break

            self._storage_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{report.run_id}.", suffix=".tmp", dir=str(self._storage_dir))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                verified = FullPipelineSearchReport.model_validate_json(tmp_path.read_text(encoding="utf-8"))
                if verified.run_id != report.run_id:
                    raise ValueError("搜索报告回读校验失败：run_id 不一致")
                os.replace(tmp_path, target)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

            # 回读最终目标文件并核验完整登记身份，确保原子发布成功后才完成登记
            final_verified = FullPipelineSearchReport.model_validate_json(target.read_text(encoding="utf-8"))
            if final_verified.run_id != report.run_id:
                raise ValueError("最终报告文件回读校验失败：run_id 不一致")
            if existing_rec is not None:
                final_mismatches = self._verify_report_matches_registration(final_verified, existing_rec)
                if final_mismatches:
                    raise ValueError(f"最终报告文件 {target} 回读身份与预占登记不符：{'；'.join(final_mismatches)}")

            if has_holdout:
                updated_rec = self._build_registration_from_report(final_verified, report_path=target)
                if existing_idx is not None:
                    records[existing_idx] = updated_rec
                else:
                    records.append(updated_rec)
                self._save_registry_unlocked(records)
        return target

    def load(self, run_id: str) -> FullPipelineSearchReport:
        """按 run_id 安全读取并校验搜索报告；已登记运行严格从登记原路径读取并核验完整身份。"""
        cleaned = run_id.strip()
        fallback_target = self._resolve_report_path(cleaned)
        with self._lock:
            records = self._load_registry_unlocked()
        matched_rec = next((rec for rec in reversed(records) if rec.run_id == cleaned), None)
        if matched_rec is not None:
            target = Path(matched_rec.report_path) if matched_rec.report_path else fallback_target
            if not target.is_file():
                raise ValueError(f"未找到登记运行 {cleaned} 的原报告文件：{target}")
            report = FullPipelineSearchReport.model_validate_json(target.read_text(encoding="utf-8"))
            mismatches = self._verify_report_matches_registration(report, matched_rec)
            if mismatches:
                raise ValueError(f"搜索报告 {cleaned} 与登记身份不符（{target}）：{'；'.join(mismatches)}")
            return report
        if not fallback_target.is_file():
            raise ValueError(f"未找到搜索报告文件：{run_id}")
        raw = fallback_target.read_text(encoding="utf-8")
        report = FullPipelineSearchReport.model_validate_json(raw)
        if report.run_id != cleaned:
            raise ValueError(f"搜索报告内容 run_id={report.run_id!r} 与文件名 {run_id!r} 不一致")
        return report

    def report_path(self, run_id: str) -> Path:
        """返回指定合法 run_id 对应的报告文件路径。"""
        return self._resolve_report_path(run_id)

    def exists(self, run_id: str) -> bool:
        """检查指定 run_id 的报告文件是否存在。"""
        try:
            target = self._resolve_report_path(run_id)
        except ValueError:
            return False
        return target.is_file()

    def list_run_ids(self) -> list[str]:
        """按修改时间倒序列出存储目录中的合法报告 ID。"""
        if not self._storage_dir.is_dir():
            return []
        files = [p for p in self._storage_dir.glob("*.json") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        return [p.stem for p in files if self._SAFE_RUN_ID_PATTERN.fullmatch(p.stem)]

    def register_holdout(self, registration: HoldoutWindowRegistration) -> None:
        """显式登记一条留出区间与输入指纹记录（按 run_id 幂等）。"""
        with self._registry_lock(create_dir=True):
            records = self._load_registry_unlocked()
            if any(r.run_id == registration.run_id for r in records):
                return
            records.append(registration)
            self._save_registry_unlocked(records)

    def reserve_holdout_window(
        self,
        registration: HoldoutWindowRegistration,
    ) -> tuple[Literal["reused", "reserved"], FullPipelineSearchReport | HoldoutWindowRegistration]:
        """在首次访问留出绩效前执行跨进程原子重叠检查、幂等命中/跨目录已发布报告恢复与窗口预占。"""
        planned_report_path = registration.report_path or str(self._resolve_report_path(registration.run_id))
        with self._registry_lock(create_dir=True):
            records = self._load_registry_unlocked()
            for idx in range(len(records) - 1, -1, -1):
                rec = records[idx]
                fp_match = rec.request_fingerprint == registration.request_fingerprint or (
                    registration.input_fingerprint is not None
                    and rec.input_fingerprint == registration.input_fingerprint
                )
                if not fp_match:
                    continue
                loaded, actual_path, diag = self._inspect_report_for_record(rec)
                if rec.reservation_state == "completed":
                    if loaded is not None:
                        return "reused", loaded
                    raise ValueError(f"已登记留出运行 {rec.run_id} 报告不可验证（{diag}），保留窗口占用禁止重复消耗")
                if rec.reservation_state in ("reserved", "aborted"):
                    if loaded is not None and actual_path is not None and loaded.holdout is not None:
                        records[idx] = self._build_registration_from_report(loaded, report_path=actual_path)
                        self._save_registry_unlocked(records)
                        return "reused", loaded
                    raise ValueError(
                        f"留出窗口已被未完成运行 {rec.run_id}（状态 {rec.reservation_state}）占用，"
                        f"且无法恢复有效已发布报告（{diag}），保留窗口占用"
                    )

            same_scope = [
                rec
                for rec in records
                if rec.instrument_id == registration.instrument_id
                and rec.kline_product == registration.kline_product
                and rec.kline_interval == registration.kline_interval
                and rec.holdout_start_date
                and rec.holdout_end_date
                and rec.status != "insufficient_data"
            ]
            if same_scope:
                same_scope.sort(key=lambda r: (r.holdout_end_date, r.registered_at))
                latest = same_scope[-1]
                if registration.holdout_start_date <= latest.holdout_end_date:
                    raise ValueError(
                        f"并发或重复留出预占冲突：拟预占 [{registration.holdout_start_date}, "
                        f"{registration.holdout_end_date}] 与已登记区间（run_id={latest.run_id}，"
                        f"状态 {latest.reservation_state}/{latest.status}，截至 {latest.holdout_end_date}）重叠"
                    )

            reserved = registration.model_copy(
                update={
                    "status": "reserved",
                    "reservation_state": "reserved",
                    "report_path": planned_report_path,
                }
            )
            records.append(reserved)
            self._save_registry_unlocked(records)
            return "reserved", reserved

    def abort_holdout_reservation(self, run_id: str) -> None:
        """留出评估异常中断时保留预占区间并标记为 aborted 审计状态。"""
        with self._registry_lock(create_dir=True):
            records = self._load_registry_unlocked()
            changed = False
            for idx, existing in enumerate(records):
                if existing.run_id == run_id and existing.reservation_state == "reserved":
                    records[idx] = existing.model_copy(update={"status": "aborted", "reservation_state": "aborted"})
                    changed = True
                    break
            if changed:
                self._save_registry_unlocked(records)

    def find_registration_by_fingerprint(
        self,
        request_fingerprint: str,
        *,
        input_fingerprint: str | None = None,
    ) -> HoldoutWindowRegistration | None:
        """纯只读查询登记元数据中匹配指纹的记录，不打开任何留出报告文件也不建锁文件。"""
        with self._lock:
            records = self._load_registry_unlocked()
        for rec in reversed(records):
            if rec.request_fingerprint == request_fingerprint or (
                input_fingerprint is not None and rec.input_fingerprint == input_fingerprint
            ):
                return rec
        return None

    def try_reuse_or_recover_by_fingerprint(
        self,
        request_fingerprint: str,
        *,
        input_fingerprint: str | None = None,
    ) -> FullPipelineSearchReport | None:
        """在正式搜索候选执行前按指纹复用已完成报告，或跨输出目录恢复已发布但登记中断的原运行。"""
        matched = self.find_registration_by_fingerprint(request_fingerprint, input_fingerprint=input_fingerprint)
        if matched is None:
            return None
        if matched.reservation_state == "completed":
            loaded, _, diag = self._inspect_report_for_record(matched)
            if loaded is not None:
                return loaded
            raise ValueError(f"已登记留出运行 {matched.run_id} 报告不可验证（{diag}），保留窗口占用禁止重复消耗")
        with self._registry_lock(create_dir=True):
            records = self._load_registry_unlocked()
            for idx in range(len(records) - 1, -1, -1):
                rec = records[idx]
                fp_match = rec.request_fingerprint == request_fingerprint or (
                    input_fingerprint is not None and rec.input_fingerprint == input_fingerprint
                )
                if not fp_match:
                    continue
                loaded, actual_path, diag = self._inspect_report_for_record(rec)
                if loaded is not None and actual_path is not None and loaded.holdout is not None:
                    if rec.reservation_state != "completed":
                        records[idx] = self._build_registration_from_report(loaded, report_path=actual_path)
                        self._save_registry_unlocked(records)
                    return loaded
                raise ValueError(
                    f"留出窗口已被未完成运行 {rec.run_id}（状态 {rec.reservation_state}）占用，"
                    f"且无法恢复有效已发布报告（{diag}），保留窗口占用"
                )
        return None

    def resolve_report_path_for_run(self, run_id: str) -> Path:
        """优先返回登记中记录的实际报告落盘路径（支持跨输出目录复用），否则回退当前存储目录。"""
        with self._lock:
            records = self._load_registry_unlocked()
        for rec in reversed(records):
            if rec.run_id == run_id and rec.report_path:
                return Path(rec.report_path)
        return self.report_path(run_id)

    def list_holdout_registrations(
        self,
        *,
        instrument_id: str,
        kline_product: str,
        kline_interval: str,
        execution_mode: str | None = None,
    ) -> list[HoldoutWindowRegistration]:
        """按标的、品种、周期与可选执行模式返回升序排列的已登记留出区间（纯只读，不建锁文件）。"""
        with self._lock:
            records = self._load_registry_unlocked()
        matched = [
            rec
            for rec in records
            if rec.instrument_id == instrument_id
            and rec.kline_product == kline_product
            and rec.kline_interval == kline_interval
            and rec.status != "insufficient_data"
            and (execution_mode is None or rec.execution_mode == execution_mode)
        ]
        matched.sort(key=lambda r: (r.holdout_end_date, r.registered_at))
        return matched

    def find_by_fingerprint(
        self,
        request_fingerprint: str,
        *,
        input_fingerprint: str | None = None,
    ) -> FullPipelineSearchReport | None:
        """按边界指纹或稳定输入身份指纹查找已持久化的历史搜索报告（纯只读，不建锁文件）。"""
        with self._lock:
            records = self._load_registry_unlocked()
        for rec in reversed(records):
            if rec.reservation_state != "completed":
                continue
            if rec.request_fingerprint == request_fingerprint or (
                input_fingerprint is not None and rec.input_fingerprint == input_fingerprint
            ):
                loaded = self._load_report_for_record(rec)
                if loaded is not None:
                    return loaded
        return None

    def latest_v1_baseline(
        self,
        *,
        instrument_id: str,
        kline_product: str,
        kline_interval: str,
    ) -> FullPipelineSearchReport | None:
        """返回最近一份通过 V1 银行双边报价、非空压力验收与有效报价证据的推荐研究基线报告。"""
        regs = self.list_holdout_registrations(
            instrument_id=instrument_id,
            kline_product=kline_product,
            kline_interval=kline_interval,
            execution_mode="bank_quote_v1",
        )
        for rec in reversed(regs):
            if rec.status != "recommended" or rec.reservation_state != "completed":
                continue
            report = self._load_report_for_record(rec)
            if report is None:
                continue
            ie = report.intraday_evidence
            has_v1_quote_evidence = (
                ie is not None
                and ie.evidence_level == "bank_quote_verified"
                and ie.quote_count > 0
                and bool(ie.quote_hash)
            )
            if (
                report.status == "recommended"
                and report.execution_mode == "bank_quote_v1"
                and has_v1_quote_evidence
                and report.holdout is not None
                and report.holdout.passed
                and bool(report.holdout.stress_results)
                and all(s.passed for s in report.holdout.stress_results)
            ):
                return report
        return None


@LogManager.trace_class
class SwingHoldoutRegistryRepository:
    """跨研究批次共享的波段留出消费原子事务登记仓储。

    通过跨进程文件排他锁与临时文件原子替换，按规范化 (kline_product, kline_source)
    和 UTC 重叠区间检查所有历史与并发留出占用，防止换目录、换频率别名、
    并发双进程或复制目录冒充恢复造成重复消费留出窗口。
    """

    _REGISTRY_FILENAME: ClassVar[str] = "swing_holdout_registry.json"
    _LOCK_FILENAME: ClassVar[str] = "swing_holdout_registry.lock"
    _DEFAULT_HISTORICAL_WINDOWS: ClassVar[tuple[dict[str, str], ...]] = (
        {
            "record_id": "historical:intraday_opt_20261206_v0",
            "snapshot_id": "intraday_opt_20261206_v0",
            "kline_product": "WG-XAUUSD",
            "kline_source": "dukascopy_bid",
            "kline_interval": "m15",
            "holdout_start_utc": "2026-05-05T00:00:00+00:00",
            "holdout_end_utc": "2026-10-19T13:45:00+00:00",
            "source_origin": "data/research/intraday_opt_20261206/session_optimization_report.md",
        },
        {
            "record_id": "historical:intraday_opt_20261207_v1",
            "snapshot_id": "intraday_opt_20261207_v1",
            "kline_product": "WG-XAUUSD",
            "kline_source": "dukascopy_bid",
            "kline_interval": "m15",
            "holdout_start_utc": "2026-05-05T00:00:00+00:00",
            "holdout_end_utc": "2026-10-19T13:45:00+00:00",
            "source_origin": "data/research/intraday_opt_20261207_v1/round2_optimization_report.md",
        },
    )

    def __init__(
        self,
        registry_dir: str | Path,
        *,
        legacy_research_root: str | Path | None = None,
        import_default_history: bool = True,
    ) -> None:
        self._registry_dir = Path(registry_dir).resolve()
        self._legacy_research_root = Path(legacy_research_root).resolve() if legacy_research_root is not None else None
        self._import_default_history = import_default_history
        self._lock = Lock()

    @staticmethod
    def _normalize_product(product: str) -> str:
        """规范化品种标识，避免大小写或空白绕过重叠检查。"""
        return product.strip().upper()

    @staticmethod
    def _normalize_source(source: str) -> str:
        """规范化行情来源标识，避免大小写或空白绕过重叠检查。"""
        return source.strip().lower()

    @staticmethod
    def _to_utc(dt: datetime | str) -> datetime:
        """将时间对象或 ISO8601 字符串规范化为 UTC 时区时间。"""
        if isinstance(dt, str):
            clean = dt.strip()
            if clean.endswith("Z"):
                clean = clean[:-1] + "+00:00"
            parsed = datetime.fromisoformat(clean)
            return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)

    def _registry_path(self) -> Path:
        """返回共享留出消费登记文件绝对路径。"""
        return (self._registry_dir / self._REGISTRY_FILENAME).resolve()

    @contextmanager
    def _registry_lock(self, *, create_dir: bool = True) -> Generator[None, None, None]:
        """获取进程内线程锁与跨进程文件排他锁。"""
        with self._lock:
            if create_dir:
                self._registry_dir.mkdir(parents=True, exist_ok=True)
            if not self._registry_dir.is_dir():
                yield
                return
            lock_path = self._registry_dir / self._LOCK_FILENAME
            with lock_path.open("a+", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _collect_legacy_records(self) -> list[SwingHoldoutConsumptionRecord]:
        """只读收集历史日内报告与历史研究目录的 holdout_reservation.json 消费证据。"""
        collected: list[SwingHoldoutConsumptionRecord] = []
        now = datetime.now(UTC)
        if self._import_default_history:
            for item in self._DEFAULT_HISTORICAL_WINDOWS:
                src_path = Path(item["source_origin"])
                # 若默认历史报告存在于当前工作区，则导入对应消费窗口
                if src_path.exists():
                    collected.append(
                        SwingHoldoutConsumptionRecord(
                            record_id=item["record_id"],
                            snapshot_id=item["snapshot_id"],
                            owner_run_dir=str(src_path.parent.resolve()),
                            kline_product=self._normalize_product(item["kline_product"]),
                            kline_source=self._normalize_source(item["kline_source"]),
                            kline_interval=item["kline_interval"],
                            holdout_start_utc=self._to_utc(item["holdout_start_utc"]),
                            holdout_end_utc=self._to_utc(item["holdout_end_utc"]),
                            protocol_fingerprint=f"historical:{item['snapshot_id']}",
                            status="historical_imported",
                            source_origin=str(src_path.resolve()),
                            created_at_utc=now,
                            updated_at_utc=now,
                        )
                    )
        if self._legacy_research_root is not None and self._legacy_research_root.is_dir():
            for res_file in sorted(self._legacy_research_root.glob("*/holdout_reservation.json")):
                try:
                    res_data = json.loads(res_file.read_text(encoding="utf-8"))
                    bounds = res_data.get("holdout_bounds") or {}
                    start_raw = bounds.get("test_start_utc")
                    end_raw = bounds.get("test_end_utc")
                    if not start_raw or not end_raw:
                        continue
                    manifest_file = res_file.parent / "snapshot_manifest.json"
                    manifest_data = (
                        json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.is_file() else {}
                    )
                    snap_id = str(res_data.get("snapshot_id") or res_file.parent.name)
                    k_prod = str(manifest_data.get("kline_product") or "WG-XAUUSD")
                    k_src = str(manifest_data.get("kline_source") or "dukascopy_bid")
                    k_itv = str(manifest_data.get("kline_interval") or "m15")
                    fp = str(res_data.get("protocol_fingerprint") or f"legacy:{snap_id}")
                    eval_file = res_file.parent / "evaluation.json"
                    collected.append(
                        SwingHoldoutConsumptionRecord(
                            record_id=f"legacy_reservation:{snap_id}",
                            snapshot_id=snap_id,
                            owner_run_dir=str(res_file.parent.resolve()),
                            kline_product=self._normalize_product(k_prod),
                            kline_source=self._normalize_source(k_src),
                            kline_interval=k_itv,
                            holdout_start_utc=self._to_utc(start_raw),
                            holdout_end_utc=self._to_utc(end_raw),
                            protocol_fingerprint=fp,
                            status="historical_imported",
                            source_origin=str(res_file.resolve()),
                            created_at_utc=now,
                            updated_at_utc=now,
                            evaluation_path=str(eval_file.resolve()) if eval_file.is_file() else None,
                        )
                    )
                except Exception as exc:
                    logger.warning("导入历史留出预占记录失败（%s）：%s", res_file, exc)
        return collected

    def _load_records_unlocked(self, *, sync_legacy: bool = True) -> tuple[list[SwingHoldoutConsumptionRecord], bool]:
        """在持锁状态下加载登记记录并幂等合并历史记录，返回 (记录列表, 是否发生新增合并)。"""
        reg_path = self._registry_path()
        records: list[SwingHoldoutConsumptionRecord] = []
        seen_ids: set[str] = set()
        if reg_path.is_file():
            raw = json.loads(reg_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError(f"波段共享留出登记文件损坏（{reg_path}）：顶层结构必须为数组")
            for item in raw:
                rec = SwingHoldoutConsumptionRecord.model_validate(item)
                if rec.record_id not in seen_ids:
                    seen_ids.add(rec.record_id)
                    records.append(rec)
        changed = False
        if sync_legacy:
            for legacy_rec in self._collect_legacy_records():
                if legacy_rec.record_id not in seen_ids:
                    seen_ids.add(legacy_rec.record_id)
                    records.append(legacy_rec)
                    changed = True
        return records, changed

    def _save_records_unlocked(self, records: Sequence[SwingHoldoutConsumptionRecord]) -> None:
        """在持锁状态下以临时文件 fsync + 回读校验 + os.replace 原子落盘登记表。"""
        reg_path = self._registry_path()
        self._registry_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([rec.model_dump(mode="json") for rec in records], ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix=".swing_holdout_reg.", suffix=".tmp", dir=str(self._registry_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            verified = json.loads(tmp_path.read_text(encoding="utf-8"))
            if not isinstance(verified, list) or len(verified) != len(records):
                raise ValueError("波段共享留出登记回读校验失败")
            os.replace(tmp_path, reg_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def _windows_overlap(
        cls,
        start_a: datetime,
        end_a: datetime,
        start_b: datetime,
        end_b: datetime,
    ) -> bool:
        """判断两个 UTC 闭区间是否存在重叠。"""
        sa, ea = cls._to_utc(start_a), cls._to_utc(end_a)
        sb, eb = cls._to_utc(start_b), cls._to_utc(end_b)
        return not (ea < sb or sa > eb)

    def list_records(self, *, persist_legacy: bool = False) -> list[SwingHoldoutConsumptionRecord]:
        """列出全部已登记与历史导入的波段留出消费记录。"""
        if persist_legacy:
            with self._registry_lock(create_dir=True):
                records, changed = self._load_records_unlocked(sync_legacy=True)
                if changed:
                    self._save_records_unlocked(records)
                return records
        with self._lock:
            records, _ = self._load_records_unlocked(sync_legacy=True)
            return records

    def find_overlaps(
        self,
        *,
        kline_product: str,
        kline_source: str,
        holdout_start_utc: datetime,
        holdout_end_utc: datetime,
    ) -> list[SwingHoldoutConsumptionRecord]:
        """按规范化品种、来源与 UTC 重叠区间查询所有冲突消费记录（不按周期或目录豁免）。"""
        norm_prod = self._normalize_product(kline_product)
        norm_src = self._normalize_source(kline_source)
        records = self.list_records(persist_legacy=False)
        return [
            rec
            for rec in records
            if self._normalize_product(rec.kline_product) == norm_prod
            and self._normalize_source(rec.kline_source) == norm_src
            and self._windows_overlap(holdout_start_utc, holdout_end_utc, rec.holdout_start_utc, rec.holdout_end_utc)
        ]

    def reserve_or_check(
        self,
        *,
        snapshot_id: str,
        owner_run_dir: Path,
        kline_product: str,
        kline_source: str,
        kline_interval: str,
        holdout_start_utc: datetime,
        holdout_end_utc: datetime,
        protocol_fingerprint: str,
        evaluation_path: Path,
    ) -> tuple[
        Literal["reserved", "reuse_completed", "resume_owner", "pending_data"],
        SwingHoldoutConsumptionRecord | None,
        list[SwingHoldoutConsumptionRecord],
    ]:
        """在跨进程排他锁内执行留出窗口重叠判定、原批次恢复或原子预占。

        - 若同一运行目录且同一协议指纹已完成 -> 返回 reuse_completed；
        - 若同一运行目录且同一协议指纹处于 in_progress -> 返回 resume_owner；
        - 若另一运行目录处于 in_progress（并发争抢）或同指纹跨目录冒充恢复 -> 抛出 ValueError；
        - 若同一运行目录更换指纹 -> 抛出 ValueError；
        - 若与历史已消费或其他已完成批次时间重叠 -> 返回 pending_data（不新增消费登记）；
        - 若为全新未消费窗口 -> 原子预占并返回 reserved。
        """
        owner_norm = str(owner_run_dir.resolve())
        norm_prod = self._normalize_product(kline_product)
        norm_src = self._normalize_source(kline_source)
        start_utc = self._to_utc(holdout_start_utc)
        end_utc = self._to_utc(holdout_end_utc)

        with self._registry_lock(create_dir=True):
            records, changed = self._load_records_unlocked(sync_legacy=True)
            if changed:
                self._save_records_unlocked(records)

            overlaps = [
                rec
                for rec in records
                if self._normalize_product(rec.kline_product) == norm_prod
                and self._normalize_source(rec.kline_source) == norm_src
                and self._windows_overlap(start_utc, end_utc, rec.holdout_start_utc, rec.holdout_end_utc)
            ]
            if overlaps:
                # 1. 优先检查是否存在同一运行目录的既有登记
                same_owner = [rec for rec in overlaps if rec.owner_run_dir == owner_norm]
                if same_owner:
                    latest_owner = same_owner[-1]
                    if latest_owner.protocol_fingerprint != protocol_fingerprint:
                        raise ValueError(
                            f"运行目录 {owner_norm} 已登记指纹 {latest_owner.protocol_fingerprint}，"
                            f"与当前重算指纹 {protocol_fingerprint} 不一致，禁止更换候选或参数重复验收"
                        )
                    if latest_owner.status == "completed":
                        return "reuse_completed", latest_owner, overlaps
                    if latest_owner.status == "in_progress":
                        return "resume_owner", latest_owner, overlaps
                    raise ValueError(
                        f"运行目录 {owner_norm} 留出预占处于不可恢复状态 {latest_owner.status}，保留占用禁止重跑"
                    )

                # 2. 检查跨目录冒充恢复（指纹相同但 owner_run_dir 不同）
                for rec in overlaps:
                    if rec.protocol_fingerprint == protocol_fingerprint and rec.owner_run_dir != owner_norm:
                        raise ValueError(
                            f"拒绝跨目录冒充恢复：协议指纹 {protocol_fingerprint} 归属于 {rec.owner_run_dir}，"
                            f"当前目录为 {owner_norm}"
                        )

                # 3. 检查跨目录/跨进程并发争抢（其他目录正处于 in_progress）
                active_other = [rec for rec in overlaps if rec.status == "in_progress"]
                if active_other:
                    holder = active_other[0]
                    raise ValueError(
                        f"留出窗口 [{start_utc.isoformat()}, {end_utc.isoformat()}] 已被其他批次 "
                        f"{holder.snapshot_id}（{holder.owner_run_dir}）并发预占，拒绝第二个执行者进入"
                    )

                # 4. 其余情况为已消费历史窗口重叠：不新增任何消费记录，返回 pending_data
                return "pending_data", None, overlaps

            now = datetime.now(UTC)
            record_id = f"swing:{snapshot_id}:{protocol_fingerprint[:16]}"
            new_rec = SwingHoldoutConsumptionRecord(
                record_id=record_id,
                snapshot_id=snapshot_id,
                owner_run_dir=owner_norm,
                kline_product=norm_prod,
                kline_source=norm_src,
                kline_interval=kline_interval,
                holdout_start_utc=start_utc,
                holdout_end_utc=end_utc,
                protocol_fingerprint=protocol_fingerprint,
                status="in_progress",
                source_origin=str(owner_run_dir.resolve() / "frozen_candidates.json"),
                created_at_utc=now,
                updated_at_utc=now,
                evaluation_path=str(evaluation_path.resolve()),
                completed_modes=[],
            )
            records.append(new_rec)
            self._save_records_unlocked(records)
            return "reserved", new_rec, []

    def update_checkpoint(self, record_id: str, *, completed_modes: Sequence[str]) -> None:
        """原子更新进行中批次的盘型完成检查点，供崩溃后原批次独占恢复。"""
        with self._registry_lock(create_dir=True):
            records, _ = self._load_records_unlocked(sync_legacy=False)
            for idx, rec in enumerate(records):
                if rec.record_id == record_id and rec.status == "in_progress":
                    records[idx] = rec.model_copy(
                        update={
                            "completed_modes": list(completed_modes),
                            "updated_at_utc": datetime.now(UTC),
                        }
                    )
                    self._save_records_unlocked(records)
                    return

    def complete_reservation(
        self,
        record_id: str,
        *,
        owner_run_dir: Path,
        protocol_fingerprint: str,
        evaluation_path: Path,
        completed_modes: Sequence[str],
    ) -> SwingHoldoutConsumptionRecord:
        """在验收报告落盘后核验身份并原子提交为 completed 状态。"""
        owner_norm = str(owner_run_dir.resolve())
        with self._registry_lock(create_dir=True):
            records, _ = self._load_records_unlocked(sync_legacy=False)
            for idx, rec in enumerate(records):
                if rec.record_id != record_id:
                    continue
                if rec.owner_run_dir != owner_norm or rec.protocol_fingerprint != protocol_fingerprint:
                    raise ValueError(f"预占记录 {record_id} 身份不符，拒绝提交 completed")
                updated = rec.model_copy(
                    update={
                        "status": "completed",
                        "evaluation_path": str(evaluation_path.resolve()),
                        "completed_modes": list(completed_modes),
                        "updated_at_utc": datetime.now(UTC),
                    }
                )
                records[idx] = updated
                self._save_records_unlocked(records)
                return updated
        raise ValueError(f"未找到待提交的留出预占记录：{record_id}")

    def abort_reservation(self, record_id: str) -> None:
        """异常中断时保留窗口占用并标记为 aborted 审计状态（不释放已消费窗口）。"""
        with self._registry_lock(create_dir=True):
            records, _ = self._load_records_unlocked(sync_legacy=False)
            for idx, rec in enumerate(records):
                if rec.record_id == record_id and rec.status == "in_progress":
                    records[idx] = rec.model_copy(update={"status": "aborted", "updated_at_utc": datetime.now(UTC)})
                    self._save_records_unlocked(records)
                    return
