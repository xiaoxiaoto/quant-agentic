"""多品种多周期 TimesFM / Kronos LoRA 通用底座离线训练与注册服务。

按 `(product_code, interval)` 混合采样并施加高频去重叠步长，在严格不越过
`data_cutoff_at` 的历史窗口上分别执行 TimesFM LoRA 与 Kronos LoRA 微调，
登记为 `instrument_id="ALL"` 的通用底座供融合流程按时间合规选用。
"""

from __future__ import annotations

import gc
import hashlib
import json
import operator
import re
import shutil
import tempfile
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from src.agents.base_artifact import BaseArtifactStore
from src.agents.kronos import KronosAgent
from src.agents.timesfm import TimesFMAgent
from src.commons.logging import LogManager
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.model_registry import ModelRegistryEntry
from src.contracts.enums.trading import ModelStage
from src.contracts.schemas.universal_base import (
    BaseFamily,
    BaseInterval,
    SeriesTrainingLineage,
    UniversalBaseTrainReport,
    UniversalBaseTrainRequest,
)
from src.repositories.market_bar import MarketBarRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.services.market.session_windows import MarketSessionEngine
from src.services.prediction.base_model_factors import SHARED_BASE_INSTRUMENT
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator


@LogManager.trace_class
class UniversalBaseTrainer:
    """编排多品种多周期 LoRA 微调，并将通用底座登记至 SQLite 注册表。"""

    _SAFE_SEGMENT_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

    def __init__(
        self,
        *,
        market_bars: MarketBarRepository,
        registry: ModelRegistryRepository,
        models_root: str | Path,
        timesfm_agent: TimesFMAgent,
        kronos_agent: KronosAgent,
    ) -> None:
        self._market_bars = market_bars
        self._registry = registry
        self._models_root = Path(models_root).resolve()
        self._timesfm = timesfm_agent
        self._kronos = kronos_agent

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _compute_session_coverage(bars: Sequence[KLineBar]) -> dict[str, float]:
        """统计参与微调的 K 线序列在亚盘、欧盘、美盘及欧盘/美盘重叠区间的覆盖比例。"""
        if not bars:
            return {"asia": 0.0, "europe": 0.0, "us": 0.0, "eu_us_overlap": 0.0}
        engine = MarketSessionEngine()
        asia_cnt = 0
        europe_cnt = 0
        us_cnt = 0
        overlap_cnt = 0
        total = len(bars)
        for bar in bars:
            info = engine.classify(FullPipelineEvaluator.bar_time_utc(bar))
            if info.is_asia:
                asia_cnt += 1
            if info.is_europe:
                europe_cnt += 1
            if info.is_us:
                us_cnt += 1
            if info.is_eu_us_overlap:
                overlap_cnt += 1
        return {
            "asia": round(asia_cnt / total, 4),
            "europe": round(europe_cnt / total, 4),
            "us": round(us_cnt / total, 4),
            "eu_us_overlap": round(overlap_cnt / total, 4),
        }

    @staticmethod
    def _aggregate_session_coverage(lineage: Sequence[SeriesTrainingLineage]) -> dict[str, float]:
        """按各序列实际参与 K 线根数加权汇总通用底座的分盘覆盖率。"""
        total_bars = sum(item.bar_count for item in lineage)
        keys = ("asia", "europe", "us", "eu_us_overlap")
        if total_bars <= 0:
            return dict.fromkeys(keys, 0.0)
        return {
            k: round(sum(item.bar_count * float(item.session_coverage.get(k, 0.0)) for item in lineage) / total_bars, 4)
            for k in keys
        }

    @staticmethod
    def _pick_indices(total: int, *, start: int, stop: int, stride: int, quota: int) -> list[int]:
        """在 [start, stop) 范围内按步长去重叠并均匀抽取不超过配额的样本索引。"""
        if stop <= start or total <= 0:
            return []
        candidates = list(range(start, stop, max(1, stride)))
        if len(candidates) <= quota:
            return candidates
        picks = np.linspace(0, len(candidates) - 1, quota, dtype=int)
        return [candidates[int(i)] for i in picks]

    def _next_model_dir(self, family: str, artifact_key: str) -> Path:
        """使用服务端生成的安全目录名构造产物目录，并校验解析后路径严格位于模型根目录内。"""
        if not self._SAFE_SEGMENT_PATTERN.fullmatch(family) or not self._SAFE_SEGMENT_PATTERN.fullmatch(artifact_key):
            raise ValueError("模型产物目录标识包含非法字符")
        family_root = (self._models_root / family).resolve()
        if not family_root.is_relative_to(self._models_root) or family_root == self._models_root:
            raise ValueError("模型产物家族目录超出允许的模型根目录边界")
        target = (family_root / artifact_key).resolve()
        if not target.is_relative_to(family_root) or target == family_root:
            raise ValueError("模型产物目录超出允许的模型根目录边界")
        return target

    def _publish_artifact_and_register(
        self,
        *,
        family: BaseFamily,
        model_id: str,
        now: datetime,
        resolved_cutoff: datetime,
        build_artifact: Callable[[Path], tuple[dict[str, Any], dict[str, Any]]],
    ) -> ModelRegistryEntry:
        """在临时目录完成微调与清单落盘，计算摘要后原子发布并注册，异常时清理残留目录。"""
        out_dir = self._next_model_dir(family, model_id)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        if out_dir.exists():
            raise FileExistsError(f"正式模型产物目录已存在，拒绝覆盖既有产物：{out_dir}")
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}_tmp_", dir=out_dir.parent))
        published = False
        try:
            manifest, metrics = build_artifact(tmp_dir)
            BaseArtifactStore.write_manifest(tmp_dir, manifest)
            checksum = BaseArtifactStore.compute_checksum(tmp_dir)
            if out_dir.exists():
                raise FileExistsError(f"正式模型产物目录已存在，拒绝覆盖既有产物：{out_dir}")
            try:
                tmp_dir.rename(out_dir)
            except OSError as exc:
                if out_dir.exists():
                    raise FileExistsError(f"正式模型产物目录已存在，拒绝覆盖既有产物：{out_dir}") from exc
                raise
            published = True
            entry = ModelRegistryEntry(
                model_id=model_id,
                family=family,
                instrument_id=SHARED_BASE_INSTRUMENT,
                artifact_dir=str(out_dir),
                checksum_sha256=checksum,
                parent_model_ids=[],
                data_cutoff_at=resolved_cutoff,
                calibrated_until=resolved_cutoff,
                metrics=metrics,
                stage=ModelStage.CANDIDATE,
                created_at=now,
                updated_at=now,
            )
            self._registry.register(entry)
            return entry
        except BaseException:
            if published and out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    @staticmethod
    def _resolve_global_val_boundary_utc(
        series_indices: Sequence[tuple[Sequence[KLineBar], Sequence[int], int, int]],
        *,
        explicit_boundary: datetime | None = None,
    ) -> datetime | None:
        """基于所有参与序列的候选窗口计算统一的全局 UTC 训练/验证分界时刻。"""
        if explicit_boundary is not None:
            return (
                explicit_boundary.astimezone(UTC)
                if explicit_boundary.tzinfo is not None
                else explicit_boundary.replace(tzinfo=UTC)
            )
        all_anchor_times: list[datetime] = []
        for bars, indices, _ctx_len, _steps in series_indices:
            for idx in indices:
                all_anchor_times.append(FullPipelineEvaluator.bar_time_utc(bars[idx]))
        if len(all_anchor_times) < 2:
            return None
        all_anchor_times.sort()
        split = max(1, min(len(all_anchor_times) - 1, int(len(all_anchor_times) * 0.8)))
        return all_anchor_times[split]

    @staticmethod
    def _evaluate_timesfm_validation_predictions(
        val_contexts: Sequence[np.ndarray],
        val_targets: Sequence[np.ndarray],
        distributions: Sequence[Any],
    ) -> dict[str, Any]:
        """根据 TimesFM 真实分布预测的 point_return 计算相对 MAE、方向准确率与覆盖率。

        严格要求每个验证样本均返回有限的 point_return；零预测面对非零真实收益不计为方向命中。
        """
        expected = len(val_contexts)
        if expected == 0:
            return {
                "expected_count": 0,
                "val_eval_count": 0,
                "val_eval_coverage": 0.0,
                "val_rel_mae": None,
                "val_direction_accuracy": None,
                "val_eval_passed": False,
                "val_eval_error": "验证集为空，无法完成 TimesFM 真实验证",
            }
        if len(distributions) != expected:
            return {
                "expected_count": expected,
                "val_eval_count": 0,
                "val_eval_coverage": 0.0,
                "val_rel_mae": None,
                "val_direction_accuracy": None,
                "val_eval_passed": False,
                "val_eval_error": f"TimesFM 验证批量预测返回长度 ({len(distributions)}) 与验证集 ({expected}) 不一致",
            }
        abs_errs: list[float] = []
        dir_hits = 0
        eval_count = 0
        missing_or_invalid = 0
        for v_ctx, v_tgt, dist in zip(val_contexts, val_targets, distributions, strict=True):
            last_p = float(v_ctx[-1])
            true_ret = (float(v_tgt[-1]) - last_p) / max(last_p, 1e-8)
            raw_pred = getattr(dist, "point_return", None)
            if raw_pred is None:
                missing_or_invalid += 1
                continue
            try:
                pred_ret = float(raw_pred)
            except (TypeError, ValueError):
                missing_or_invalid += 1
                continue
            if not (np.isfinite(pred_ret) and np.isfinite(true_ret)):
                missing_or_invalid += 1
                continue
            abs_errs.append(abs(pred_ret - true_ret))
            eval_count += 1
            # 零预测面对非零真实收益一律判定为未命中，仅同向非零或双零才计为方向命中
            if (abs(pred_ret) > 1e-12 and abs(true_ret) > 1e-12 and (pred_ret * true_ret) > 0.0) or (
                abs(pred_ret) <= 1e-12 and abs(true_ret) <= 1e-12
            ):
                dir_hits += 1

        coverage = round(eval_count / expected, 4)
        if eval_count == 0:
            return {
                "expected_count": expected,
                "val_eval_count": 0,
                "val_eval_coverage": 0.0,
                "val_rel_mae": None,
                "val_direction_accuracy": None,
                "val_eval_passed": False,
                "val_eval_error": f"TimesFM 验证预测全部缺失或非有限（失败 {missing_or_invalid}/{expected}）",
            }
        rel_mae = round(float(np.mean(abs_errs)), 6)
        dir_acc = round(float(dir_hits / eval_count), 4)
        passed = eval_count == expected
        error_msg = (
            None
            if passed
            else f"TimesFM 验证覆盖不足：成功 {eval_count}/{expected}（缺失或非有限 {missing_or_invalid}）"
        )
        return {
            "expected_count": expected,
            "val_eval_count": eval_count,
            "val_eval_coverage": coverage,
            "val_rel_mae": rel_mae,
            "val_direction_accuracy": dir_acc,
            "val_eval_passed": passed,
            "val_eval_error": error_msg,
        }

    def _load_series(
        self,
        products: Sequence[str],
        intervals: Sequence[BaseInterval],
        cutoff_utc: datetime,
        *,
        kline_source: str | None = None,
    ) -> dict[tuple[str, str, BaseInterval], list[KLineBar]]:
        """按 (product, source, interval) 独立加载截至 cutoff_utc 可见的去重 K 线序列，严禁多来源混并。"""
        series: dict[tuple[str, str, BaseInterval], list[KLineBar]] = {}
        source_clean = kline_source.strip() if kline_source and kline_source.strip() else None

        # 优先按仓储实际存在的 (product, source, interval) 键分别读取版本快照
        key_triples: list[tuple[str, str | None, BaseInterval]] = []
        list_keys_fn = getattr(self._market_bars, "list_distinct_series_keys", None)
        if callable(list_keys_fn):
            raw_keys: Any = list_keys_fn(products=list(products), intervals=list(intervals), source=source_clean)
            for prod, src, itv in raw_keys:
                if itv in intervals:
                    key_triples.append((str(prod), str(src), itv))
        if not key_triples:
            for product in products:
                for interval in intervals:
                    key_triples.append((product, source_clean, interval))

        for product, src_filter, interval in key_triples:
            raw: list[KLineBar]
            query_ver_fn = getattr(self._market_bars, "query_klines_as_of_with_version", None)
            if callable(query_ver_fn) and src_filter is not None:
                try:
                    ver_result: Any = query_ver_fn(
                        product,
                        interval,
                        as_of_cutoff=cutoff_utc,
                        source=src_filter,
                        limit=None,
                    )
                    raw = list(ver_result[0])
                except TypeError:
                    raw = self._market_bars.query_klines(
                        product,
                        interval,
                        source=src_filter,
                        end_time=cutoff_utc,
                        limit=None,
                    )
            else:
                raw = self._market_bars.query_klines(
                    product,
                    interval,
                    source=src_filter,
                    end_time=cutoff_utc,
                    limit=None,
                )

            # 按实际 bar.source 分组，确保即使仓储回退也绝不混并多来源
            grouped_by_source: dict[str, list[KLineBar]] = {}
            for bar in raw:
                src_name = str(bar.source or src_filter or "unknown")
                grouped_by_source.setdefault(src_name, []).append(bar)

            for src_name, src_bars in sorted(grouped_by_source.items()):
                deduped = FullPipelineEvaluator.dedupe_bars(src_bars)
                eligible: list[KLineBar] = []
                prev_avail: datetime | None = None
                for bar in deduped:
                    bar_ts = FullPipelineEvaluator.bar_time_utc(bar)
                    if source_clean is not None:
                        if bar.available_at is None:
                            raise ValueError(
                                f"锁定来源 {source_clean} 的 {product}/{interval} 在 "
                                f"{bar_ts.isoformat()} 缺失 available_at"
                            )
                        avail_utc = self._to_utc(bar.available_at)
                        if avail_utc < bar_ts:
                            raise ValueError(
                                f"锁定来源 {source_clean} 的 {product}/{interval} 在 "
                                f"{bar_ts.isoformat()} 的 available_at 早于 bar_time"
                            )
                        if prev_avail is not None and avail_utc < prev_avail:
                            raise ValueError(
                                f"锁定来源 {source_clean} 的 {product}/{interval} 在 "
                                f"{bar_ts.isoformat()} 的 available_at 随 bar_time 倒退"
                            )
                        prev_avail = avail_utc
                    if FullPipelineEvaluator.bar_available_at_utc(bar) <= cutoff_utc:
                        eligible.append(bar)
                if source_clean is not None and interval != "day" and len(eligible) >= 10:
                    distinct_avail = {FullPipelineEvaluator.bar_available_at_utc(b) for b in eligible}
                    if len(distinct_avail) == 1:
                        raise ValueError(
                            f"锁定来源 {source_clean} 的 {product}/{interval} 全部柱共享同一批量回填时间戳，"
                            "禁止将其作为可信历史训练证据"
                        )
                if eligible:
                    series[(product, src_name, interval)] = eligible
        return series

    @staticmethod
    def _compute_sample_hash(
        *,
        family: BaseFamily,
        product: str,
        interval: BaseInterval,
        bars: Sequence[KLineBar],
        train_indices: Sequence[int],
        val_indices: Sequence[int],
        ctx_len: int,
        steps: int,
    ) -> str:
        """按实际入样窗口的边界时间戳与收盘价计算确定性样本哈希。"""
        digest = hashlib.sha256()
        digest.update(f"{family}|{product}|{interval}|{ctx_len}|{steps}\n".encode())
        for split_label, idxs in (("train", train_indices), ("val", val_indices)):
            for idx in idxs:
                ctx_start = FullPipelineEvaluator.bar_time_utc(bars[idx - ctx_len + 1]).isoformat()
                ctx_end = FullPipelineEvaluator.bar_time_utc(bars[idx]).isoformat()
                tgt_end = FullPipelineEvaluator.bar_time_utc(bars[idx + steps]).isoformat()
                tgt_avail = FullPipelineEvaluator.bar_available_at_utc(bars[idx + steps]).isoformat()
                payload = {
                    "split": split_label,
                    "ctx_start": ctx_start,
                    "ctx_end": ctx_end,
                    "tgt_end": tgt_end,
                    "tgt_avail": tgt_avail,
                    "ctx_close": repr(float(bars[idx].close_price)),
                    "tgt_close": repr(float(bars[idx + steps].close_price)),
                }
                digest.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
                digest.update(b"\n")
        return digest.hexdigest()

    def _build_timesfm_samples(
        self,
        series: dict[tuple[str, str, BaseInterval], list[KLineBar]] | dict[tuple[str, BaseInterval], list[KLineBar]],
        request: UniversalBaseTrainRequest,
    ) -> tuple[
        list[np.ndarray],
        list[np.ndarray],
        list[np.ndarray],
        list[np.ndarray],
        datetime | None,
        list[SeriesTrainingLineage],
    ]:
        """按统一全局 UTC 边界构造严格截止于 data_cutoff_at 的 TimesFM 训练/验证样本（含完整标签路径检查）与血缘。"""
        ctx_len = request.timesfm_context_length
        steps = request.forecast_steps
        train_contexts: list[np.ndarray] = []
        train_targets: list[np.ndarray] = []
        val_contexts: list[np.ndarray] = []
        val_targets: list[np.ndarray] = []
        max_avail: datetime | None = None
        lineage: list[SeriesTrainingLineage] = []

        prepared: list[tuple[str, str, BaseInterval, list[KLineBar], list[int]]] = []
        for raw_key, bars in sorted(series.items(), key=operator.itemgetter(0)):
            if len(raw_key) == 3:
                prod, src_name, interval = raw_key
            else:
                prod, interval = raw_key
                src_name = str(bars[0].source) if bars and bars[0].source else (request.kline_source or "unknown")
            if len(bars) < ctx_len + steps:
                continue
            stride = request.high_freq_stride if interval in {"m15", "m60"} else 1
            indices = self._pick_indices(
                len(bars),
                start=ctx_len - 1,
                stop=len(bars) - steps,
                stride=stride,
                quota=request.max_samples_per_series,
            )
            if indices:
                prepared.append((prod, src_name, interval, bars, indices))

        global_val_boundary = self._resolve_global_val_boundary_utc(
            [(bars, indices, ctx_len, steps) for _, _, _, bars, indices in prepared],
            explicit_boundary=request.global_val_boundary_utc,
        )
        max_train_target_avail: datetime | None = None
        min_val_anchor_time: datetime | None = None

        for prod, src_name, interval, bars, indices in prepared:
            closes = np.asarray([float(b.close_price) for b in bars], dtype=np.float32)
            if global_val_boundary is not None:
                train_idx = [
                    i
                    for i in indices
                    if max(FullPipelineEvaluator.bar_available_at_utc(b) for b in bars[i - ctx_len + 1 : i + 1 + steps])
                    < global_val_boundary
                ]
                val_idx = [
                    i
                    for i in indices
                    if FullPipelineEvaluator.bar_time_utc(bars[i]) >= global_val_boundary
                    and FullPipelineEvaluator.bar_available_at_utc(bars[i]) >= global_val_boundary
                ]
            else:
                train_idx = list(indices)
                val_idx = []
            if not train_idx and not val_idx:
                continue
            series_max_avail: datetime | None = None
            series_train_max_avail: datetime | None = None
            series_val_min_anchor: datetime | None = None
            for ctx_bucket, tgt_bucket, idxs, is_val in (
                (train_contexts, train_targets, train_idx, False),
                (val_contexts, val_targets, val_idx, True),
            ):
                for idx in idxs:
                    ctx_bucket.append(closes[idx - ctx_len + 1 : idx + 1])
                    tgt_bucket.append(closes[idx + 1 : idx + 1 + steps])
                    win_avail = max(
                        FullPipelineEvaluator.bar_available_at_utc(b) for b in bars[idx - ctx_len + 1 : idx + 1 + steps]
                    )
                    if not is_val:
                        if series_train_max_avail is None or win_avail > series_train_max_avail:
                            series_train_max_avail = win_avail
                        if max_train_target_avail is None or win_avail > max_train_target_avail:
                            max_train_target_avail = win_avail
                    else:
                        anchor_ts = FullPipelineEvaluator.bar_time_utc(bars[idx])
                        if series_val_min_anchor is None or anchor_ts < series_val_min_anchor:
                            series_val_min_anchor = anchor_ts
                        if min_val_anchor_time is None or anchor_ts < min_val_anchor_time:
                            min_val_anchor_time = anchor_ts
                    if series_max_avail is None or win_avail > series_max_avail:
                        series_max_avail = win_avail
                    if max_avail is None or win_avail > max_avail:
                        max_avail = win_avail
            all_used_idx = sorted(train_idx + val_idx)
            used_start = all_used_idx[0] - ctx_len + 1
            used_end = all_used_idx[-1] + steps + 1
            used_bars = bars[used_start:used_end]
            lineage.append(
                SeriesTrainingLineage(
                    family="timesfm",
                    product=prod,
                    interval=interval,
                    source=src_name,
                    bar_count=len(used_bars),
                    sample_count=len(all_used_idx),
                    train_sample_count=len(train_idx),
                    val_sample_count=len(val_idx),
                    first_bar_time=FullPipelineEvaluator.bar_time_utc(used_bars[0]),
                    last_bar_time=FullPipelineEvaluator.bar_time_utc(used_bars[-1]),
                    context_start_time=FullPipelineEvaluator.bar_time_utc(bars[all_used_idx[0] - ctx_len + 1]),
                    context_end_time=FullPipelineEvaluator.bar_time_utc(bars[all_used_idx[-1]]),
                    target_start_time=FullPipelineEvaluator.bar_time_utc(bars[all_used_idx[0] + 1]),
                    target_end_time=FullPipelineEvaluator.bar_time_utc(bars[all_used_idx[-1] + steps]),
                    max_available_at=series_max_avail,
                    train_max_target_available_at=series_train_max_avail,
                    val_min_anchor_time=series_val_min_anchor,
                    global_val_boundary_utc=global_val_boundary,
                    data_hash=FullPipelineEvaluator.compute_bars_hash(used_bars, include_exec_open_time=False),
                    sample_hash=self._compute_sample_hash(
                        family="timesfm",
                        product=f"{prod}:{src_name}",
                        interval=interval,
                        bars=bars,
                        train_indices=train_idx,
                        val_indices=val_idx,
                        ctx_len=ctx_len,
                        steps=steps,
                    ),
                    session_coverage=self._compute_session_coverage(used_bars),
                )
            )
        if global_val_boundary is not None and max_train_target_avail is not None:
            if max_train_target_avail >= global_val_boundary:
                raise ValueError(
                    f"TimesFM 训练标签成熟时间 ({max_train_target_avail.isoformat()}) "
                    f"未严格早于全局验证边界 ({global_val_boundary.isoformat()})"
                )
        if max_train_target_avail is not None and min_val_anchor_time is not None:
            if max_train_target_avail >= min_val_anchor_time:
                raise ValueError(
                    f"TimesFM 训练标签成熟时间 ({max_train_target_avail.isoformat()}) "
                    f"未严格早于验证锚点 ({min_val_anchor_time.isoformat()})"
                )
        return train_contexts, train_targets, val_contexts, val_targets, max_avail, lineage

    def _build_kronos_samples(
        self,
        series: dict[tuple[str, str, BaseInterval], list[KLineBar]] | dict[tuple[str, BaseInterval], list[KLineBar]],
        request: UniversalBaseTrainRequest,
    ) -> tuple[
        list[tuple[list[list[float]], list[datetime]]],
        list[tuple[list[list[float]], list[datetime]]],
        datetime | None,
        list[SeriesTrainingLineage],
    ]:
        """按统一全局 UTC 边界与完整标签成熟检查构造 Kronos LoRA 训练集、验证集与分家族血缘。"""
        ctx_len = request.kronos_context_length
        steps = request.forecast_steps
        train_samples: list[tuple[list[list[float]], list[datetime]]] = []
        val_samples: list[tuple[list[list[float]], list[datetime]]] = []
        max_avail: datetime | None = None
        lineage: list[SeriesTrainingLineage] = []

        prepared: list[tuple[str, str, BaseInterval, list[KLineBar], list[int]]] = []
        for raw_key, bars in sorted(series.items(), key=operator.itemgetter(0)):
            if len(raw_key) == 3:
                prod, src_name, interval = raw_key
            else:
                prod, interval = raw_key
                src_name = str(bars[0].source) if bars and bars[0].source else (request.kline_source or "unknown")
            if len(bars) < ctx_len + steps + 2:
                continue
            stride = request.high_freq_stride if interval in {"m15", "m60"} else 1
            indices = self._pick_indices(
                len(bars),
                start=ctx_len - 1,
                stop=len(bars) - steps,
                stride=stride,
                quota=request.max_samples_per_series,
            )
            if len(indices) >= 2:
                prepared.append((prod, src_name, interval, bars, indices))

        global_val_boundary = self._resolve_global_val_boundary_utc(
            [(bars, indices, ctx_len, steps) for _, _, _, bars, indices in prepared],
            explicit_boundary=request.global_val_boundary_utc,
        )
        max_train_target_avail: datetime | None = None
        min_val_anchor_time: datetime | None = None

        for prod, src_name, interval, bars, indices in prepared:
            if global_val_boundary is not None:
                train_idx = [
                    i
                    for i in indices
                    if max(FullPipelineEvaluator.bar_available_at_utc(b) for b in bars[i - ctx_len + 1 : i + 1 + steps])
                    < global_val_boundary
                ]
                val_idx = [
                    i
                    for i in indices
                    if FullPipelineEvaluator.bar_time_utc(bars[i]) >= global_val_boundary
                    and FullPipelineEvaluator.bar_available_at_utc(bars[i]) >= global_val_boundary
                ]
            elif not request.strict_global_val_split:
                split = max(1, int(len(indices) * 0.8))
                train_end_bar = indices[split - 1] + steps
                train_idx = indices[:split]
                val_idx = [i for i in indices[split:] if i > train_end_bar]
            else:
                train_idx = []
                val_idx = []
            if not train_idx and not val_idx:
                continue
            series_max_avail: datetime | None = None
            series_train_max_avail: datetime | None = None
            series_val_min_anchor: datetime | None = None
            for bucket, idxs, is_val in ((train_samples, train_idx, False), (val_samples, val_idx, True)):
                for idx in idxs:
                    window = bars[idx - ctx_len + 1 : idx + steps + 1]
                    values = [
                        [
                            float(b.open_price),
                            float(b.high_price),
                            float(b.low_price),
                            float(b.close_price),
                            float(b.volume or 0.0),
                            float(b.turnover or 0.0),
                        ]
                        for b in window
                    ]
                    stamps = [self._to_utc(b.bar_time) for b in window]
                    bucket.append((values, stamps))
                    win_avail = max(FullPipelineEvaluator.bar_available_at_utc(b) for b in window)
                    if not is_val:
                        if series_train_max_avail is None or win_avail > series_train_max_avail:
                            series_train_max_avail = win_avail
                        if max_train_target_avail is None or win_avail > max_train_target_avail:
                            max_train_target_avail = win_avail
                    else:
                        anchor_ts = FullPipelineEvaluator.bar_time_utc(bars[idx])
                        if series_val_min_anchor is None or anchor_ts < series_val_min_anchor:
                            series_val_min_anchor = anchor_ts
                        if min_val_anchor_time is None or anchor_ts < min_val_anchor_time:
                            min_val_anchor_time = anchor_ts
                    if series_max_avail is None or win_avail > series_max_avail:
                        series_max_avail = win_avail
                    if max_avail is None or win_avail > max_avail:
                        max_avail = win_avail
            all_used_idx = sorted(train_idx + val_idx)
            used_start = all_used_idx[0] - ctx_len + 1
            used_end = all_used_idx[-1] + steps + 1
            used_bars = bars[used_start:used_end]
            lineage.append(
                SeriesTrainingLineage(
                    family="kronos",
                    product=prod,
                    interval=interval,
                    source=src_name,
                    bar_count=len(used_bars),
                    sample_count=len(all_used_idx),
                    train_sample_count=len(train_idx),
                    val_sample_count=len(val_idx),
                    first_bar_time=FullPipelineEvaluator.bar_time_utc(used_bars[0]),
                    last_bar_time=FullPipelineEvaluator.bar_time_utc(used_bars[-1]),
                    context_start_time=FullPipelineEvaluator.bar_time_utc(bars[all_used_idx[0] - ctx_len + 1]),
                    context_end_time=FullPipelineEvaluator.bar_time_utc(bars[all_used_idx[-1]]),
                    target_start_time=FullPipelineEvaluator.bar_time_utc(bars[all_used_idx[0] + 1]),
                    target_end_time=FullPipelineEvaluator.bar_time_utc(bars[all_used_idx[-1] + steps]),
                    max_available_at=series_max_avail,
                    train_max_target_available_at=series_train_max_avail,
                    val_min_anchor_time=series_val_min_anchor,
                    global_val_boundary_utc=global_val_boundary,
                    data_hash=FullPipelineEvaluator.compute_bars_hash(used_bars, include_exec_open_time=False),
                    sample_hash=self._compute_sample_hash(
                        family="kronos",
                        product=f"{prod}:{src_name}",
                        interval=interval,
                        bars=bars,
                        train_indices=train_idx,
                        val_indices=val_idx,
                        ctx_len=ctx_len,
                        steps=steps,
                    ),
                    session_coverage=self._compute_session_coverage(used_bars),
                )
            )
        if global_val_boundary is not None and max_train_target_avail is not None:
            if max_train_target_avail >= global_val_boundary:
                raise ValueError(
                    f"Kronos 训练标签成熟时间 ({max_train_target_avail.isoformat()}) "
                    f"未严格早于全局验证边界 ({global_val_boundary.isoformat()})"
                )
        if max_train_target_avail is not None and min_val_anchor_time is not None:
            if max_train_target_avail >= min_val_anchor_time:
                raise ValueError(
                    f"Kronos 训练标签成熟时间 ({max_train_target_avail.isoformat()}) "
                    f"未严格早于验证锚点 ({min_val_anchor_time.isoformat()})"
                )
        return train_samples, val_samples, max_avail, lineage

    def _train_timesfm(
        self,
        series: dict[tuple[str, str, BaseInterval], list[KLineBar]],
        request: UniversalBaseTrainRequest,
        cutoff_utc: datetime,
    ) -> tuple[ModelRegistryEntry, list[SeriesTrainingLineage]]:
        contexts, targets, val_contexts, val_targets, max_avail, family_lineage = self._build_timesfm_samples(
            series, request
        )
        if not contexts or not family_lineage:
            raise ValueError("TimesFM 通用底座可用训练窗口不足，请检查本地 K 线数据或放宽 data_cutoff_at")
        now = datetime.now(UTC)
        model_id = f"timesfm_lora_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        resolved_cutoff = min(max_avail or cutoff_utc, cutoff_utc)
        actual_products = sorted({item.product for item in family_lineage})
        actual_intervals = sorted({item.interval for item in family_lineage})
        session_coverage = self._aggregate_session_coverage(family_lineage)

        def _build_artifact(stage_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
            ckpt_dir = BaseArtifactStore.checkpoint_dir(stage_dir)
            raw_backbone = str(getattr(self._timesfm, "_checkpoint", "") or "") or None
            backbone_id, backbone_revision, backbone_digest, pinned_load_path = (
                BaseArtifactStore.resolve_pinned_timesfm_backbone(raw_backbone)
            )
            agent = (
                self._timesfm.clone_isolated(checkpoint_path=pinned_load_path)
                if pinned_load_path is not None
                else self._timesfm.clone_isolated()
            )
            try:
                summary = agent.finetune_backbone(
                    contexts=contexts,
                    targets=targets,
                    steps=request.forecast_steps,
                    checkpoint_dir=ckpt_dir,
                    epochs=request.epochs,
                    learning_rate=request.learning_rate,
                    batch_size=request.batch_size,
                    use_lora=True,
                    lora_rank=request.lora_rank,
                    lora_alpha=request.lora_alpha,
                    lora_dropout=request.lora_dropout,
                )
            finally:
                del agent
                gc.collect()

            # 使用全新隔离适配器重新加载本轮落盘 LoRA 权重并执行真实批量验证预测
            val_eval: dict[str, Any] = {
                "expected_count": len(val_contexts),
                "val_eval_count": 0,
                "val_eval_coverage": 0.0,
                "val_rel_mae": None,
                "val_direction_accuracy": None,
                "val_eval_passed": False,
                "val_eval_error": "验证集为空，无法完成 TimesFM 真实验证" if not val_contexts else None,
            }
            if val_contexts:
                if not callable(getattr(self._timesfm, "predict_multifactor_batch", None)):
                    val_eval["val_eval_error"] = "TimesFMAgent 缺少 predict_multifactor_batch 接口"
                else:
                    eval_agent = (
                        self._timesfm.clone_isolated(checkpoint_path=pinned_load_path)
                        if pinned_load_path is not None
                        else self._timesfm.clone_isolated()
                    )
                    try:
                        predict_batch_fn = getattr(eval_agent, "predict_multifactor_batch", None)
                        reload_fn = getattr(eval_agent, "reload_checkpoint", None)
                        if callable(reload_fn) and ckpt_dir.exists():
                            reload_fn(ckpt_dir)
                        dists = predict_batch_fn(val_contexts, horizon_steps=request.forecast_steps)  # type: ignore[misc]
                        if isinstance(dists, list):
                            val_eval = self._evaluate_timesfm_validation_predictions(val_contexts, val_targets, dists)
                        else:
                            val_eval["val_eval_error"] = "TimesFM 验证批量预测未返回列表结果"
                    except Exception as exc:
                        val_eval["val_eval_error"] = f"{type(exc).__name__}: {exc}"
                    finally:
                        del eval_agent
                        gc.collect()

            summary_payload = summary.model_dump(mode="json")
            if backbone_id is None:
                fallback_raw = str(summary_payload.get("checkpoint_path") or "") or None
                backbone_id, backbone_revision, backbone_digest, _ = BaseArtifactStore.resolve_pinned_timesfm_backbone(
                    fallback_raw
                )
            manifest: dict[str, Any] = {
                "model_id": model_id,
                "family": "timesfm",
                "universal": True,
                "use_lora": True,
                "lora_rank": request.lora_rank,
                "lora_alpha": request.lora_alpha,
                "forecast_steps": request.forecast_steps,
                "context_length": request.timesfm_context_length,
                "products": actual_products,
                "intervals": actual_intervals,
                "kline_source": request.kline_source,
                "backbone": backbone_id,
                "backbone_revision": backbone_revision,
                "backbone_digest": backbone_digest,
                "series_lineage": [item.model_dump(mode="json") for item in family_lineage],
                "session_coverage": session_coverage,
                "data_cutoff_at": resolved_cutoff.isoformat(),
                "calibrated_until": resolved_cutoff.isoformat(),
                "train_sample_count": len(contexts),
                "val_sample_count": len(val_contexts),
                "val_eval_count": val_eval["val_eval_count"],
                "val_eval_coverage": val_eval["val_eval_coverage"],
                "val_eval_passed": val_eval["val_eval_passed"],
                "val_eval_error": val_eval["val_eval_error"],
                "val_rel_mae": val_eval["val_rel_mae"],
                "val_direction_accuracy": val_eval["val_direction_accuracy"],
                "train_final_loss": summary.final_loss,
                "finetune_summary": summary_payload,
            }
            metrics: dict[str, Any] = {
                "universal": True,
                "use_lora": True,
                "lora_rank": request.lora_rank,
                "forecast_steps": request.forecast_steps,
                "context_length": request.timesfm_context_length,
                "sample_count": len(contexts) + len(val_contexts),
                "train_sample_count": len(contexts),
                "val_sample_count": len(val_contexts),
                "val_eval_count": val_eval["val_eval_count"],
                "val_eval_coverage": val_eval["val_eval_coverage"],
                "val_eval_passed": val_eval["val_eval_passed"],
                "val_eval_error": val_eval["val_eval_error"],
                "series_count": len(family_lineage),
                "session_coverage_asia": session_coverage["asia"],
                "session_coverage_europe": session_coverage["europe"],
                "session_coverage_us": session_coverage["us"],
                "session_coverage_eu_us_overlap": session_coverage["eu_us_overlap"],
                "train_final_loss": summary.final_loss,
                "final_loss": summary.final_loss,
                "val_rel_mae": val_eval["val_rel_mae"],
                "val_direction_accuracy": val_eval["val_direction_accuracy"],
            }
            return manifest, metrics

        entry = self._publish_artifact_and_register(
            family="timesfm",
            model_id=model_id,
            now=now,
            resolved_cutoff=resolved_cutoff,
            build_artifact=_build_artifact,
        )
        return entry, family_lineage

    def _train_kronos(
        self,
        series: dict[tuple[str, str, BaseInterval], list[KLineBar]],
        request: UniversalBaseTrainRequest,
        cutoff_utc: datetime,
    ) -> tuple[ModelRegistryEntry, list[SeriesTrainingLineage]]:
        train_samples, val_samples, max_avail, family_lineage = self._build_kronos_samples(series, request)
        if not train_samples or not val_samples or not family_lineage:
            raise ValueError("Kronos 通用底座可用训练或验证窗口不足，请检查本地 K 线数据或放宽 data_cutoff_at")
        now = datetime.now(UTC)
        model_id = f"kronos_lora_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        resolved_cutoff = min(max_avail or cutoff_utc, cutoff_utc)
        actual_products = sorted({item.product for item in family_lineage})
        actual_intervals = sorted({item.interval for item in family_lineage})
        session_coverage = self._aggregate_session_coverage(family_lineage)

        def _build_artifact(stage_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
            ckpt_dir = BaseArtifactStore.checkpoint_dir(stage_dir)
            agent = self._kronos.clone_isolated()
            try:
                summary = agent.finetune(
                    train_samples,
                    val_samples,
                    output=ckpt_dir,
                    pred_steps=request.forecast_steps,
                    epochs=request.epochs,
                    lr=request.learning_rate,
                    batch_size=request.batch_size,
                    seed=request.seed,
                    use_lora=True,
                    lora_rank=request.lora_rank,
                    lora_alpha=request.lora_alpha,
                    lora_dropout=request.lora_dropout,
                )
            finally:
                del agent
                gc.collect()
            summary_payload = summary.model_dump(mode="json")
            raw_source = getattr(self._kronos, "_source", None)
            raw_backbone = summary_payload.get("model_path") or getattr(self._kronos, "_model_path", None)
            raw_tokenizer = summary_payload.get("tokenizer_path") or getattr(self._kronos, "_tokenizer_path", None)
            source_str = str(raw_source) if raw_source is not None else None
            backbone_str = str(raw_backbone) if raw_backbone is not None else None
            tokenizer_str = str(raw_tokenizer) if raw_tokenizer is not None else None
            manifest: dict[str, Any] = {
                "model_id": model_id,
                "family": "kronos",
                "universal": True,
                "use_lora": True,
                "lora_rank": request.lora_rank,
                "lora_alpha": request.lora_alpha,
                "forecast_steps": request.forecast_steps,
                "context_length": request.kronos_context_length,
                "products": actual_products,
                "intervals": actual_intervals,
                "kline_source": request.kline_source,
                "backbone": backbone_str,
                "backbone_digest": BaseArtifactStore.compute_asset_digest(backbone_str),
                "source_path": source_str,
                "source_digest": BaseArtifactStore.compute_asset_digest(source_str),
                "tokenizer_path": tokenizer_str,
                "tokenizer_digest": BaseArtifactStore.compute_asset_digest(tokenizer_str),
                "series_lineage": [item.model_dump(mode="json") for item in family_lineage],
                "session_coverage": session_coverage,
                "data_cutoff_at": resolved_cutoff.isoformat(),
                "calibrated_until": resolved_cutoff.isoformat(),
                "finetune_summary": summary_payload,
            }
            metrics: dict[str, Any] = {
                "universal": True,
                "use_lora": True,
                "lora_rank": request.lora_rank,
                "forecast_steps": request.forecast_steps,
                "context_length": request.kronos_context_length,
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
                "series_count": len(family_lineage),
                "session_coverage_asia": session_coverage["asia"],
                "session_coverage_europe": session_coverage["europe"],
                "session_coverage_us": session_coverage["us"],
                "session_coverage_eu_us_overlap": session_coverage["eu_us_overlap"],
                "best_val_loss": summary.best_val_loss,
            }
            return manifest, metrics

        entry = self._publish_artifact_and_register(
            family="kronos",
            model_id=model_id,
            now=now,
            resolved_cutoff=resolved_cutoff,
            build_artifact=_build_artifact,
        )
        return entry, family_lineage

    def train_and_register(self, request: UniversalBaseTrainRequest) -> UniversalBaseTrainReport:
        """按顺序执行 TimesFM / Kronos LoRA 通用底座训练并登记至 SQLite 注册表。"""
        cutoff_utc = self._to_utc(request.data_cutoff_at)
        series = self._load_series(
            request.products,
            request.intervals,
            cutoff_utc,
            kline_source=request.kline_source,
        )
        if not series:
            raise ValueError(f"在 {cutoff_utc.isoformat()} 之前未找到任何可用 K 线数据")
        entries: list[ModelRegistryEntry] = []
        lineage: list[SeriesTrainingLineage] = []
        if "timesfm" in request.families:
            tfm_entry, tfm_lineage = self._train_timesfm(series, request, cutoff_utc)
            entries.append(tfm_entry)
            lineage.extend(tfm_lineage)
        if "kronos" in request.families:
            kr_entry, kr_lineage = self._train_kronos(series, request, cutoff_utc)
            entries.append(kr_entry)
            lineage.extend(kr_lineage)
        return UniversalBaseTrainReport(
            entries=entries,
            series_bars={f"{prod}:{src}:{itv}": len(bars) for (prod, src, itv), bars in series.items()},
            series_lineage=lineage,
            data_cutoff_at=cutoff_utc,
        )
