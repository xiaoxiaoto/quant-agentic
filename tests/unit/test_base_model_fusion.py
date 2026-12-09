"""TimesFM / Kronos LoRA 通用底座选用、因子生成、离线训练与融合接入单元测试。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.agents.base_artifact import BaseArtifactError, BaseArtifactStore
from src.agents.fusion import FusionModelAgent
from src.contracts.domains.feature import FeatureSet, KronosPathStats
from src.contracts.domains.kronos import KronosFinetuneSummary
from src.contracts.domains.market_bar import KLineBar, KLineSource
from src.contracts.domains.model_registry import BaseFactorSpec, ModelRegistryEntry
from src.contracts.domains.timesfm_multifactor import TimesFMFinetuneSummary, TimesFMForecastDistribution
from src.contracts.enums.trading import HoldingPeriod, ModelStage
from src.contracts.exceptions import BaseModelUnavailableError
from src.contracts.schemas.fusion import FullPipelineExperimentRequest
from src.contracts.schemas.universal_base import UniversalBaseTrainRequest
from src.repositories.factor_store import FactorStoreRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.repositories.product import ProductRepository
from src.services.prediction.bar_aligned_fusion import BarAlignedFusionModel
from src.services.prediction.base_model_factors import (
    BASE_FACTOR_KEYS,
    SHARED_BASE_INSTRUMENT,
    BaseModelFactorService,
    BaseModelSelector,
)
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_experiment import FullPipelineExperimentService
from src.services.prediction.fusion_training import FusionTrainingService
from src.services.prediction.model_registry_service import ModelRegistryService
from src.services.prediction.universal_base_trainer import UniversalBaseTrainer


def _seed_bars(
    repo: MarketBarRepository,
    *,
    product_code: str = "SGE-Au99.99",
    interval: str = "day",
    source: KLineSource = "jd_public_kline",
    count: int = 120,
    start: datetime | None = None,
) -> list[KLineBar]:
    base_time = start or datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    if interval == "day":
        step = timedelta(days=1)
    elif interval == "m60":
        step = timedelta(hours=1)
    else:
        step = timedelta(minutes=15)
    bars: list[KLineBar] = []
    price = 600.0
    for idx in range(count):
        bar_time = base_time + step * idx
        avail = bar_time + step
        delta = math.sin(idx / 6.0) * 1.8 + 0.25
        open_p = round(price, 4)
        close_p = round(max(100.0, price + delta), 4)
        bars.append(
            KLineBar(
                product_code=product_code,
                interval=interval,
                source=source,
                bar_time=bar_time,
                trade_date=bar_time.strftime("%Y-%m-%d"),
                open_price=open_p,
                high_price=round(max(open_p, close_p) + 0.8, 4),
                low_price=round(min(open_p, close_p) - 0.8, 4),
                close_price=close_p,
                volume=1000.0 + idx,
                turnover=close_p * (1000.0 + idx),
                collected_at=avail,
                available_at=avail,
            )
        )
        price = close_p
    repo.save_klines(bars)
    return bars


def _register_fake_base(
    registry: ModelRegistryRepository,
    root: Path,
    *,
    family: str,
    model_id: str,
    cutoff: datetime,
    universal: bool = True,
    use_lora: bool = True,
    instrument_id: str = SHARED_BASE_INSTRUMENT,
    forecast_steps: int = 5,
    context_length: int = 32,
    stage: ModelStage = ModelStage.CANDIDATE,
) -> ModelRegistryEntry:
    out_dir = root / family / model_id
    ckpt_dir = BaseArtifactStore.checkpoint_dir(out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "model.safetensors").write_bytes(f"weights:{model_id}".encode())
    BaseArtifactStore.write_manifest(
        out_dir,
        {
            "model_id": model_id,
            "family": family,
            "universal": universal,
            "use_lora": use_lora,
            "forecast_steps": forecast_steps,
            "context_length": context_length,
        },
    )
    checksum = BaseArtifactStore.compute_checksum(out_dir)
    now = datetime.now(UTC)
    entry = ModelRegistryEntry(
        model_id=model_id,
        family=family,  # type: ignore[arg-type]
        instrument_id=instrument_id,
        artifact_dir=str(out_dir),
        checksum_sha256=checksum,
        parent_model_ids=[],
        data_cutoff_at=cutoff,
        calibrated_until=cutoff,
        metrics={
            "universal": universal,
            "use_lora": use_lora,
            "forecast_steps": forecast_steps,
            "context_length": context_length,
        },
        stage=stage,
        created_at=now,
        updated_at=now,
    )
    registry.register(entry)
    return entry


class _FakeTimesFM:
    def __init__(self) -> None:
        self.calls: int = 0

    def predict_multifactor_batch(
        self,
        contexts: Sequence[np.ndarray],
        horizon_steps: int,
        *,
        past_only_covariates: Sequence[np.ndarray] | None = None,
        past_future_covariates: Sequence[np.ndarray] | None = None,
        batch_size: int = 16,
    ) -> list[TimesFMForecastDistribution]:
        del horizon_steps, past_only_covariates, past_future_covariates, batch_size
        self.calls += len(contexts)
        dists: list[TimesFMForecastDistribution] = []
        for ctx in contexts:
            ret = float(ctx[-1] / ctx[0] - 1.0) * 0.1
            dists.append(
                TimesFMForecastDistribution(
                    point_return=ret,
                    q10_return=ret - 0.01,
                    q90_return=ret + 0.012,
                    iqr_return=0.011,
                    path_mean_return=ret * 0.6,
                    path_min_return=ret - 0.008,
                    skew=0.1,
                )
            )
        return dists

    def clone_isolated(self, *, checkpoint_path: str | None = None) -> _FakeTimesFM:
        del checkpoint_path
        return self

    def finetune_backbone(
        self,
        *,
        contexts: Sequence[np.ndarray],
        targets: Sequence[np.ndarray],
        steps: int,
        checkpoint_dir: Path,
        epochs: int = 3,
        learning_rate: float = 1e-4,
        batch_size: int = 4,
        use_lora: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        **_: Any,
    ) -> TimesFMFinetuneSummary:
        del targets, steps, batch_size, lora_dropout
        assert use_lora is True
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "model.safetensors").write_bytes(b"timesfm-lora-weights")
        return TimesFMFinetuneSummary(
            enabled=True,
            use_lora=True,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_adapted_layers=8,
            epochs=epochs,
            learning_rate=learning_rate,
            trainable_params=1024,
            total_params=100000,
            sample_count=len(contexts),
            initial_loss=0.5,
            final_loss=0.2,
            checkpoint_saved=True,
        )


class _FakeKronos:
    def __init__(self) -> None:
        self.calls: int = 0

    def extract_path_stats(
        self,
        values: list[list[float]],
        history: list[datetime],
        future: list[datetime],
        *,
        sample_count: int = 12,
        seed: int = 42,
        tp_pct: float = 0.005,
        sl_pct: float = 0.005,
    ) -> KronosPathStats:
        del history, future, seed, tp_pct, sl_pct
        self.calls += 1
        ret = float(values[-1][3] / values[0][3] - 1.0) * 0.08
        return KronosPathStats(
            ret_mean=ret,
            ret_std=0.006,
            mfe=abs(ret) + 0.005,
            mae=-0.004,
            range_pct=0.012,
            up_barrier_prob=0.55,
            sample_count=sample_count,
        )

    def clone_isolated(self, **_: Any) -> _FakeKronos:
        return self

    def finetune(
        self,
        train: list[tuple[list[list[float]], list[datetime]]],
        validation: list[tuple[list[list[float]], list[datetime]]],
        *,
        output: Path,
        pred_steps: int,
        epochs: int,
        lr: float = 1e-4,
        batch_size: int = 4,
        seed: int = 42,
        use_lora: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        **_: Any,
    ) -> KronosFinetuneSummary:
        del validation, pred_steps, batch_size, seed, lora_dropout
        assert use_lora is True
        output.mkdir(parents=True, exist_ok=True)
        (output / "model.safetensors").write_bytes(b"kronos-lora-weights")
        return KronosFinetuneSummary(
            enabled=True,
            use_lora=True,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_adapted_layers=12,
            trainable_params=2048,
            total_params=200000,
            epochs=epochs,
            learning_rate=lr,
            sample_count=len(train),
            best_val_loss=0.18,
            checkpoint_saved=True,
        )


def test_base_selector_enforces_cutoff_lora_and_checksum(tmp_path: Path) -> None:
    """底座选用器必须拦截超前截止、非 LoRA 产物与被篡改的校验和。"""
    db_path = tmp_path / "selector.sqlite3"
    registry = ModelRegistryRepository(db_path)
    selector = BaseModelSelector(registry)
    cutoff = datetime(2026, 2, 1, tzinfo=UTC)

    # 1. 空注册表直接失败
    with pytest.raises(BaseModelUnavailableError, match="timesfm"):
        selector.select(cutoff)

    # 2. 截止时间晚于融合训练起点的底座不可选
    _register_fake_base(
        registry,
        tmp_path / "models",
        family="timesfm",
        model_id="timesfm_lora_future",
        cutoff=cutoff + timedelta(days=1),
    )
    _register_fake_base(
        registry, tmp_path / "models", family="kronos", model_id="kronos_lora_ok", cutoff=cutoff - timedelta(days=1)
    )
    with pytest.raises(BaseModelUnavailableError, match="timesfm"):
        selector.select(cutoff)

    # 3. 非 LoRA 底座不可选
    _register_fake_base(
        registry,
        tmp_path / "models",
        family="timesfm",
        model_id="timesfm_nolora",
        cutoff=cutoff - timedelta(days=1),
        use_lora=False,
    )
    with pytest.raises(BaseModelUnavailableError, match="timesfm"):
        selector.select(cutoff)

    # 4. 合法 LoRA 底座可选中，且优先选最新截止版本（已归档版本即使截止时间更新也必须排除）
    _register_fake_base(
        registry, tmp_path / "models", family="timesfm", model_id="timesfm_lora_old", cutoff=cutoff - timedelta(days=10)
    )
    latest = _register_fake_base(
        registry, tmp_path / "models", family="timesfm", model_id="timesfm_lora_new", cutoff=cutoff - timedelta(days=2)
    )
    _register_fake_base(
        registry,
        tmp_path / "models",
        family="timesfm",
        model_id="timesfm_lora_archived_newer",
        cutoff=cutoff - timedelta(days=1),
        stage=ModelStage.ARCHIVED,
    )
    selected = selector.select(cutoff)
    assert selected.timesfm.model_id == "timesfm_lora_new"
    assert selected.kronos.model_id == "kronos_lora_ok"

    # 5. 产物被篡改时 SHA256 校验失败
    (BaseArtifactStore.checkpoint_dir(latest.artifact_dir) / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(BaseModelUnavailableError, match="SHA256"):
        selector.select(cutoff)


def test_base_artifact_store_manifest_verify_and_load(tmp_path: Path) -> None:
    """BaseArtifactStore 应统一负责底座清单读写、完整性校验与隔离加载。"""
    db_path = tmp_path / "artifact_store.sqlite3"
    registry = ModelRegistryRepository(db_path)
    cutoff = datetime(2026, 2, 1, tzinfo=UTC)
    tfm_entry = _register_fake_base(
        registry, tmp_path / "models", family="timesfm", model_id="timesfm_lora_store", cutoff=cutoff
    )
    kr_entry = _register_fake_base(
        registry, tmp_path / "models", family="kronos", model_id="kronos_lora_store", cutoff=cutoff
    )

    manifest = BaseArtifactStore.read_manifest(tfm_entry.artifact_dir)
    assert manifest["model_id"] == "timesfm_lora_store"
    assert BaseArtifactStore.verify(
        tfm_entry.artifact_dir, expected_sha256=tfm_entry.checksum_sha256, model_id=tfm_entry.model_id
    ) == BaseArtifactStore.checkpoint_dir(tfm_entry.artifact_dir)

    captured: dict[str, Any] = {}

    class _StubTimesFM:
        def clone_isolated(self, *, checkpoint_path: str | None = None) -> str:
            captured["timesfm"] = checkpoint_path
            return "timesfm_isolated"

    class _StubKronos:
        def clone_isolated(self, *, model_path: Path | None = None) -> str:
            captured["kronos"] = model_path
            return "kronos_isolated"

    assert BaseArtifactStore.load_timesfm(_StubTimesFM(), tfm_entry) == "timesfm_isolated"  # type: ignore[arg-type]
    assert captured["timesfm"] == str(BaseArtifactStore.checkpoint_dir(tfm_entry.artifact_dir))
    assert BaseArtifactStore.load_kronos(_StubKronos(), kr_entry) == "kronos_isolated"  # type: ignore[arg-type]
    assert captured["kronos"] == BaseArtifactStore.checkpoint_dir(kr_entry.artifact_dir)

    (BaseArtifactStore.checkpoint_dir(tfm_entry.artifact_dir) / "model.safetensors").write_bytes(b"corrupted")
    with pytest.raises(BaseArtifactError, match="SHA256"):
        BaseArtifactStore.load_timesfm(_StubTimesFM(), tfm_entry)  # type: ignore[arg-type]


def test_base_factor_service_causality_and_cache(tmp_path: Path) -> None:
    """底座因子生成必须严格因果（修改未来 K 线不影响当前因子）且支持缓存复用。"""
    db_path = tmp_path / "factors.sqlite3"
    market_bars = MarketBarRepository(db_path)
    registry = ModelRegistryRepository(db_path)
    bars_a = _seed_bars(market_bars, count=80)
    bars_b = list(bars_a)
    # 篡改第 60 根之后的 K 线
    for i in range(60, len(bars_b)):
        bars_b[i] = bars_b[i].model_copy(update={"close_price": bars_b[i].close_price * 3.0})

    cutoff = bars_a[0].available_at or bars_a[0].bar_time
    _register_fake_base(registry, tmp_path / "models", family="timesfm", model_id="timesfm_lora_1", cutoff=cutoff)
    _register_fake_base(registry, tmp_path / "models", family="kronos", model_id="kronos_lora_1", cutoff=cutoff)
    selector = BaseModelSelector(registry)
    models = selector.select(cutoff)
    spec = BaseModelSelector.build_spec(models, kronos_sample_count=4, stride=2, seed=42)

    tfm = _FakeTimesFM()
    kr = _FakeKronos()
    service = BaseModelFactorService(timesfm_loader=lambda _: tfm, kronos_loader=lambda _: kr)
    cache: dict[int, dict[str, float | None]] = {}
    rows_a = service.compute(bars_a, models=models, spec=spec, interval="day", start_idx=35, end_idx=60, cache=cache)
    first_calls = (tfm.calls, kr.calls)
    assert first_calls[0] > 0
    assert first_calls[1] > 0

    # 命中缓存不再重复推理
    rows_a2 = service.compute(bars_a, models=models, spec=spec, interval="day", start_idx=35, end_idx=60, cache=cache)
    assert (tfm.calls, kr.calls) == first_calls
    assert rows_a == rows_a2

    # 未来 K 线被篡改不影响 [35, 60) 内的因子
    rows_b = service.compute(bars_b, models=models, spec=spec, interval="day", start_idx=35, end_idx=60)
    assert rows_a[35:60] == rows_b[35:60]
    assert rows_a[50]["timesfm_ret"] is not None
    assert rows_a[50]["kronos_ret"] is not None


def test_full_pipeline_with_universal_lora_bases_and_online_parity(tmp_path: Path) -> None:
    """全流程接入 TimesFM/Kronos LoRA 通用底座：血缘含 3 项、双降级校验通过、线上按同口径加载。"""
    db_path = tmp_path / "e2e_base.sqlite3"
    market_bars = MarketBarRepository(db_path)
    bars = _seed_bars(market_bars, product_code="SGE-Au99.99", interval="day", source="jd_public_kline", count=120)
    products = ProductRepository(db_path)
    factor_store = FactorStoreRepository(db_path)
    registry = ModelRegistryRepository(db_path)
    fusion_training = FusionTrainingService(
        factor_store=factor_store,
        registry=registry,
        models_root=tmp_path / "models",
    )

    # 先验证缺少合规底座时直接失败且不残留任何持久化记录
    selector = BaseModelSelector(registry)
    tfm = _FakeTimesFM()
    kr = _FakeKronos()
    base_service = BaseModelFactorService(timesfm_loader=lambda _: tfm, kronos_loader=lambda _: kr)
    evaluator = FullPipelineEvaluator(
        market_bars=market_bars,
        products=products,
        base_selector=selector,
        base_factor_service=base_service,
    )
    pipeline = FullPipelineExperimentService(
        market_bars=market_bars,
        products=products,
        fusion_training=fusion_training,
        model_registry_repo=registry,
        model_registry_service=ModelRegistryService(registry),
        evaluator=evaluator,
    )
    as_of = (bars[-1].available_at or bars[-1].bar_time) + timedelta(minutes=1)
    req = FullPipelineExperimentRequest(
        evaluation_mode="registered",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="jd_public_kline",
        as_of=as_of,
        horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
        enable_hmm=True,
        enable_base_models=True,
        base_factor_stride=4,
        kronos_sample_count=4,
        num_boost_round=20,
    )
    with pytest.raises(BaseModelUnavailableError):
        pipeline.run_full_pipeline(req)
    assert registry.list_models(limit=50) == []

    # 注册截止早于融合首样本的通用 LoRA 底座后跑通全流程
    early_cutoff = bars[5].available_at or bars[5].bar_time
    tfm_entry = _register_fake_base(
        registry, tmp_path / "models", family="timesfm", model_id="timesfm_lora_u1", cutoff=early_cutoff
    )
    kr_entry = _register_fake_base(
        registry, tmp_path / "models", family="kronos", model_id="kronos_lora_u1", cutoff=early_cutoff
    )

    report = pipeline.run_full_pipeline(req)
    assert report.degradation_check_passed is True
    assert report.factor_coverage["timesfm"] > 0.0
    assert report.factor_coverage["kronos"] > 0.0
    assert any(stage.stage == "Stage A2 · Base Models" and stage.status == "ok" for stage in report.stages)

    fusion_entry = registry.get(report.registered_model_ids[-1])
    assert fusion_entry is not None
    assert len(fusion_entry.parent_model_ids) == 3
    assert tfm_entry.model_id in fusion_entry.parent_model_ids
    assert kr_entry.model_id in fusion_entry.parent_model_ids

    # 线上 BarAlignedFusionModel 按血缘装配并推理
    fusion_agent = FusionModelAgent(fusion_entry.artifact_dir, verify_checksum=True)
    source = fusion_agent.bar_feature_source
    assert source is not None
    assert source.base_factors is not None
    assert isinstance(source.base_factors, BaseFactorSpec)

    # 未传入底座服务时拒绝装配
    with pytest.raises(ValueError, match="底座因子"):
        BarAlignedFusionModel(fusion_agent, market_bars, source, None)

    resolved = selector.resolve(source.base_factors.timesfm_model_id, source.base_factors.kronos_model_id)
    hmm_entry = registry.get(source.hmm_model_id or "")
    assert hmm_entry is not None
    from src.agents.hmm import HMMRegimeAgent

    online_model = BarAlignedFusionModel(
        fusion_agent,
        market_bars,
        source,
        HMMRegimeAgent.load(hmm_entry.artifact_dir),
        base_service=base_service,
        base_models=resolved,
    )
    feat = FeatureSet(
        quote_id="q-1",
        as_of=as_of,
    )
    pred = online_model.predict(feat, HoldingPeriod.D1)
    assert math.isfinite(pred.expected_net_return)
    assert "DEGRADED_TIMESFM" not in pred.feature_importance
    assert "DEGRADED_KRONOS" not in pred.feature_importance


def test_universal_base_trainer_registers_selectable_lora_bases(tmp_path: Path) -> None:
    """UniversalBaseTrainer 离线混合微调后登记的通用底座可被 BaseModelSelector 直接选中。"""
    db_path = tmp_path / "trainer.sqlite3"
    market_bars = MarketBarRepository(db_path)
    registry = ModelRegistryRepository(db_path)
    bars_xau = _seed_bars(market_bars, product_code="WG-XAUUSD", interval="day", source="xauusd_merged", count=80)
    _seed_bars(market_bars, product_code="SGE-Au99.99", interval="m60", source="jd_public_kline", count=90)

    cutoff = bars_xau[60].available_at or bars_xau[60].bar_time
    trainer = UniversalBaseTrainer(
        market_bars=market_bars,
        registry=registry,
        models_root=tmp_path / "models",
        timesfm_agent=_FakeTimesFM(),  # type: ignore[arg-type]
        kronos_agent=_FakeKronos(),  # type: ignore[arg-type]
    )
    report = trainer.train_and_register(
        UniversalBaseTrainRequest(
            products=["WG-XAUUSD", "SGE-Au99.99"],
            intervals=["day", "m60"],
            data_cutoff_at=cutoff,
            forecast_steps=5,
            timesfm_context_length=32,
            kronos_context_length=32,
            max_samples_per_series=24,
            high_freq_stride=2,
            epochs=1,
        )
    )
    assert len(report.entries) == 2
    assert {e.family for e in report.entries} == {"timesfm", "kronos"}
    for entry in report.entries:
        assert entry.instrument_id == SHARED_BASE_INSTRUMENT
        assert entry.metrics["universal"] is True
        assert entry.metrics["use_lora"] is True
        assert entry.data_cutoff_at is not None
        assert entry.data_cutoff_at <= cutoff

    # 登记后可立即通过校验并被融合流程选用
    selected = BaseModelSelector(registry).select(cutoff)
    assert {selected.timesfm.model_id, selected.kronos.model_id} == {e.model_id for e in report.entries}


def test_universal_base_trainer_validates_dir_boundary_and_cleans_up_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """通用底座训练器应校验产物目录边界，并在微调或注册失败时不残留临时与正式目录。"""
    db_path = tmp_path / "trainer_atomic.sqlite3"
    models_root = tmp_path / "models"
    market_bars = MarketBarRepository(db_path)
    registry = ModelRegistryRepository(db_path)
    bars_xau = _seed_bars(market_bars, product_code="WG-XAUUSD", interval="day", source="xauusd_merged", count=80)
    cutoff = bars_xau[60].available_at or bars_xau[60].bar_time

    # 1. 目录段合法性与根目录边界校验
    trainer = UniversalBaseTrainer(
        market_bars=market_bars,
        registry=registry,
        models_root=models_root,
        timesfm_agent=_FakeTimesFM(),  # type: ignore[arg-type]
        kronos_agent=_FakeKronos(),  # type: ignore[arg-type]
    )
    for bad_family, bad_key in (("../escape", "valid_id"), ("timesfm", "../escape"), ("timesfm", "bad/seg")):
        with pytest.raises(ValueError, match="非法字符"):
            trainer._next_model_dir(bad_family, bad_key)
    valid_dir = trainer._next_model_dir("timesfm", "timesfm_lora_20260101_000000_abcd1234")
    assert valid_dir.is_relative_to(models_root.resolve())

    # 2. TimesFM 微调中途写半成品后失败：不残留临时目录或正式产物目录
    class _FailingTimesFM(_FakeTimesFM):
        def finetune_backbone(self, *, checkpoint_dir: Path, **_: Any) -> TimesFMFinetuneSummary:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            (checkpoint_dir / "partial.bin").write_bytes(b"half-written")
            raise RuntimeError("模拟 TimesFM 微调崩溃")

    failing_tfm_trainer = UniversalBaseTrainer(
        market_bars=market_bars,
        registry=registry,
        models_root=models_root,
        timesfm_agent=_FailingTimesFM(),  # type: ignore[arg-type]
        kronos_agent=_FakeKronos(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="模拟 TimesFM 微调崩溃"):
        failing_tfm_trainer.train_and_register(
            UniversalBaseTrainRequest(
                products=["WG-XAUUSD"],
                intervals=["day"],
                families=["timesfm"],
                data_cutoff_at=cutoff,
                forecast_steps=5,
                timesfm_context_length=32,
                max_samples_per_series=16,
                epochs=1,
            )
        )
    tfm_dir = models_root / "timesfm"
    assert list(tfm_dir.iterdir()) == [] if tfm_dir.exists() else True
    assert registry.list_models(limit=50) == []

    # 3. Kronos 微调中途写半成品后失败：不残留临时目录或正式产物目录
    class _FailingKronos(_FakeKronos):
        def finetune(self, *_: Any, output: Path, **__: Any) -> KronosFinetuneSummary:
            output.mkdir(parents=True, exist_ok=True)
            (output / "partial.bin").write_bytes(b"half-written")
            raise RuntimeError("模拟 Kronos 微调崩溃")

    failing_kr_trainer = UniversalBaseTrainer(
        market_bars=market_bars,
        registry=registry,
        models_root=models_root,
        timesfm_agent=_FakeTimesFM(),  # type: ignore[arg-type]
        kronos_agent=_FailingKronos(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="模拟 Kronos 微调崩溃"):
        failing_kr_trainer.train_and_register(
            UniversalBaseTrainRequest(
                products=["WG-XAUUSD"],
                intervals=["day"],
                families=["kronos"],
                data_cutoff_at=cutoff,
                forecast_steps=5,
                kronos_context_length=32,
                max_samples_per_series=16,
                epochs=1,
            )
        )
    kr_dir = models_root / "kronos"
    assert list(kr_dir.iterdir()) == [] if kr_dir.exists() else True
    assert registry.list_models(limit=50) == []

    # 4. 原子发布后 SQLite 注册失败：回滚清理正式目录与临时目录
    def _fail_register(_entry: ModelRegistryEntry) -> None:
        raise RuntimeError("模拟 SQLite 注册失败")

    monkeypatch.setattr(registry, "register", _fail_register)
    with pytest.raises(RuntimeError, match="模拟 SQLite 注册失败"):
        trainer.train_and_register(
            UniversalBaseTrainRequest(
                products=["WG-XAUUSD"],
                intervals=["day"],
                families=["timesfm"],
                data_cutoff_at=cutoff,
                forecast_steps=5,
                timesfm_context_length=32,
                max_samples_per_series=16,
                epochs=1,
            )
        )
    assert list(tfm_dir.iterdir()) == [] if tfm_dir.exists() else True
    assert registry.list_models(limit=50) == []


def test_fusion_factor_builder_price_ma20_dev_is_causal() -> None:
    """price_ma20_dev 在样本不足 20 时返回 None，满 20 时严格因果计算且不受未来价格影响。"""
    from src.services.prediction.fusion_factors import FusionFactorBuilder

    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    times = [t0 + timedelta(days=i) for i in range(25)]
    prices = [600.0 + i for i in range(25)]

    short_factors = FusionFactorBuilder.build_point_factors(timestamps=times[:19], prices=prices[:19], spread_pct=0.002)
    assert short_factors["price_ma20_dev"] is None

    full_factors = FusionFactorBuilder.build_point_factors(timestamps=times[:20], prices=prices[:20], spread_pct=0.002)
    expected = round((prices[19] / (sum(prices[:20]) / 20.0)) - 1.0, 6)
    assert full_factors["price_ma20_dev"] == pytest.approx(expected, abs=1e-6)


def test_runtime_dependencies_startup_binds_fusion_model_with_base_factors(tmp_path: Path) -> None:
    """配置 FUSION_MODEL_DIR 指向绑定底座因子的融合产物时，RuntimeDependencies 启动不抛 AttributeError。"""
    import asyncio

    from src.configs.settings import Settings
    from src.runtime.dependencies import RuntimeDependencies

    db_path = tmp_path / "quant-agentic.sqlite3"
    market_bars = MarketBarRepository(db_path)
    registry = ModelRegistryRepository(db_path)
    factor_store = FactorStoreRepository(db_path)
    products = ProductRepository(database_path=db_path)
    bars = _seed_bars(market_bars, count=140)
    early_cutoff = bars[5].available_at or bars[5].bar_time
    _register_fake_base(
        registry, tmp_path / "models", family="timesfm", model_id="timesfm_lora_rt1", cutoff=early_cutoff
    )
    _register_fake_base(registry, tmp_path / "models", family="kronos", model_id="kronos_lora_rt1", cutoff=early_cutoff)

    selector = BaseModelSelector(registry)
    base_service = BaseModelFactorService(
        timesfm_loader=lambda _e: _FakeTimesFM(),  # type: ignore[arg-type,return-value]
        kronos_loader=lambda _e: _FakeKronos(),  # type: ignore[arg-type,return-value]
    )
    fusion_training = FusionTrainingService(
        factor_store=factor_store,
        registry=registry,
        models_root=tmp_path / "models",
    )
    evaluator = FullPipelineEvaluator(
        market_bars=market_bars,
        products=products,
        base_selector=selector,
        base_factor_service=base_service,
    )
    pipeline = FullPipelineExperimentService(
        market_bars=market_bars,
        products=products,
        fusion_training=fusion_training,
        model_registry_repo=registry,
        model_registry_service=ModelRegistryService(registry),
        evaluator=evaluator,
    )
    as_of = (bars[-1].available_at or bars[-1].bar_time) + timedelta(minutes=1)
    report = pipeline.run_full_pipeline(
        FullPipelineExperimentRequest(
            evaluation_mode="registered",
            instrument_id="SGE_AU9999",
            kline_product="SGE-Au99.99",
            kline_interval="day",
            kline_source="jd_public_kline",
            as_of=as_of,
            horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
            enable_hmm=True,
            enable_base_models=True,
            base_factor_stride=4,
            kronos_sample_count=4,
            num_boost_round=20,
        )
    )
    fusion_entry = registry.get(report.registered_model_ids[-1])
    assert fusion_entry is not None

    settings = Settings(
        data_dir=str(tmp_path),
        predictor_backend="fusion",
        fusion_model_dir=fusion_entry.artifact_dir,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        news_sync_enabled=False,
        news_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=False,
    )
    deps = RuntimeDependencies(settings)
    try:
        assert isinstance(deps.model, BarAlignedFusionModel)
        assert deps.instrument_models[deps._primary_instrument_id] is deps.model
        assert deps.predictor._model is deps.model
    finally:
        asyncio.run(deps.jd_http.aclose())


def test_bar_aligned_fusion_base_cache_uses_business_key_invalidates_on_backfill_and_bounds_size(
    tmp_path: Path,
) -> None:
    """底座因子缓存应按业务时间键索引、历史补录时自动失效且严格受容量上限约束。"""
    from src.contracts.domains.model_registry import FusionBarFeatureSource

    db_path = tmp_path / "bar_cache.sqlite3"
    market_bars = MarketBarRepository(db_path)
    registry = ModelRegistryRepository(db_path)
    # 故意在中间留一个空洞（跳过第 20 根），后续模拟历史补录该根 K 线
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    initial_bars: list[KLineBar] = []
    price = 600.0
    for i in range(50):
        if i == 20:
            continue
        ts = start + timedelta(days=i)
        open_p = price
        close_p = round(open_p + 1.0, 4)
        initial_bars.append(
            KLineBar(
                product_code="SGE-Au99.99",
                interval="day",
                source="jd_public_kline",
                bar_time=ts,
                trade_date=ts.strftime("%Y-%m-%d"),
                open_price=open_p,
                high_price=round(close_p * 1.005, 4),
                low_price=round(open_p * 0.995, 4),
                close_price=close_p,
                volume=100.0,
                collected_at=ts,
                available_at=ts,
            )
        )
        price = close_p
    market_bars.save_klines(initial_bars)

    early_cutoff = initial_bars[5].available_at or initial_bars[5].bar_time
    tfm_entry = _register_fake_base(
        registry, tmp_path / "models", family="timesfm", model_id="timesfm_lora_c1", cutoff=early_cutoff
    )
    kr_entry = _register_fake_base(
        registry, tmp_path / "models", family="kronos", model_id="kronos_lora_c1", cutoff=early_cutoff
    )
    resolved = BaseModelSelector(registry).resolve(tfm_entry.model_id, kr_entry.model_id)

    load_calls = {"tfm": 0, "kr": 0}

    def _load_tfm(_e: ModelRegistryEntry) -> _FakeTimesFM:
        load_calls["tfm"] += 1
        return _FakeTimesFM()

    def _load_kr(_e: ModelRegistryEntry) -> _FakeKronos:
        load_calls["kr"] += 1
        return _FakeKronos()

    base_service = BaseModelFactorService(
        timesfm_loader=_load_tfm,  # type: ignore[arg-type]
        kronos_loader=_load_kr,  # type: ignore[arg-type]
    )
    source = FusionBarFeatureSource(
        product_code="SGE-Au99.99",
        interval="day",
        source="jd_public_kline",
        spread_pct=0.002,
        first_bar_time=initial_bars[0].bar_time,
        base_factors=BaseFactorSpec(
            timesfm_model_id=tfm_entry.model_id,
            kronos_model_id=kr_entry.model_id,
            forecast_steps=5,
            stride=4,
            min_context=16,
            timesfm_context_length=32,
            kronos_context_length=32,
            kronos_sample_count=4,
            seed=42,
        ),
    )

    class _DummyFusion:
        def predict_from_factors(self, *_args: Any, **_kwargs: Any) -> Any:
            return None

        def get_model_info(self) -> dict[str, object]:
            return {}

    aligned = BarAlignedFusionModel(
        _DummyFusion(),  # type: ignore[arg-type]
        market_bars,
        source,
        None,
        base_service=base_service,
        base_models=resolved,
    )
    aligned._BASE_CACHE_MAX_SIZE = 3  # type: ignore[misc]

    # 首次刷新：填充业务时间键缓存并受容量上限 3 约束
    aligned._refresh()
    assert load_calls["tfm"] == 1
    assert load_calls["kr"] == 1
    assert len(aligned._base_cache) == 3
    assert all(isinstance(k, tuple) and len(k) == 2 and isinstance(k[0], datetime) for k in aligned._base_cache)

    # 尾部追加 1 根非新锚点 K 线（len 49 -> 50，仍命中既有锚点）：缓存命中且不重复推理
    tail_ts = start + timedelta(days=50)
    market_bars.save_klines(
        [
            KLineBar(
                product_code="SGE-Au99.99",
                interval="day",
                source="jd_public_kline",
                bar_time=tail_ts,
                trade_date=tail_ts.strftime("%Y-%m-%d"),
                open_price=650.0,
                high_price=653.0,
                low_price=648.0,
                close_price=651.0,
                volume=100.0,
                collected_at=tail_ts,
                available_at=tail_ts,
            )
        ]
    )
    aligned._BASE_CACHE_MAX_SIZE = 32  # type: ignore[misc]
    aligned._refresh()
    # 之前被 LRU 淘汰的较早锚点需要补算一次；紧接着再刷新一次（无新数据）应 100% 命中缓存
    prev_tfm_calls = load_calls["tfm"]
    aligned._refresh()
    assert load_calls["tfm"] == prev_tfm_calls

    # 补录历史第 20 根缺失 K 线：序列前缀偏移，缓存必须失效并重新计算
    backfill_ts = start + timedelta(days=20)
    market_bars.save_klines(
        [
            KLineBar(
                product_code="SGE-Au99.99",
                interval="day",
                source="jd_public_kline",
                bar_time=backfill_ts,
                trade_date=backfill_ts.strftime("%Y-%m-%d"),
                open_price=620.0,
                high_price=623.0,
                low_price=618.0,
                close_price=621.0,
                volume=100.0,
                collected_at=backfill_ts,
                available_at=backfill_ts,
            )
        ]
    )
    aligned._refresh()
    assert load_calls["tfm"] == prev_tfm_calls + 1
    assert load_calls["kr"] == prev_tfm_calls + 1


def test_build_bar_series_factors_matches_point_factors_bit_for_bit() -> None:
    """O(N) 滑动窗口因子构建结果与逐点 build_point_factors / build_hmm_observations 完全一致。"""
    from src.services.prediction.fusion_factors import FusionFactorBuilder

    start = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    for i in range(45):
        # 构造含不规则间隔与重复时间戳的序列，验证双指针回望边界
        delta_hours = i * 12 if i != 10 else 9 * 12
        ts = start + timedelta(hours=delta_hours)
        price = 600.0 + i * 1.3 + (2.5 if i % 3 == 0 else -1.1)
        bars.append(
            KLineBar(
                product_code="SGE-Au99.99",
                interval="m60",
                source="jd_public_kline",
                bar_time=ts,
                trade_date=ts.strftime("%Y-%m-%d"),
                open_price=price - 0.5,
                high_price=price + 1.5,
                low_price=price - 1.2,
                close_price=price,
                volume=100.0,
                collected_at=ts,
                available_at=ts,
            )
        )

    series_factors, hmm_obs = FusionFactorBuilder.build_bar_series_factors(bars, spread_pct=0.002, hmm_n_states=3)
    timestamps = [b.bar_time for b in bars]
    closes = [float(b.close_price) for b in bars]
    highs = [float(b.high_price) for b in bars]
    lows = [float(b.low_price) for b in bars]
    expected_obs = FusionFactorBuilder.build_hmm_observations(timestamps, closes, highs=highs, lows=lows)

    assert len(series_factors) == len(bars)
    assert np.array_equal(hmm_obs, expected_obs)
    for idx in range(len(bars)):
        expected_point = FusionFactorBuilder.build_point_factors(
            timestamps=timestamps[: idx + 1],
            prices=closes[: idx + 1],
            spread_pct=0.002,
            intl_ref_cny=None,
            mid_price=closes[idx],
            timesfm_forecast_return=None,
            kronos_stats=None,
            hmm_state=None,
            hmm_n_states=3,
        )
        assert series_factors[idx] == expected_point


def test_bar_aligned_fusion_skips_unchanged_refresh_and_uses_single_flight_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """K 线签名未变时跳过全量查询与重算；TTL 过期时后台单飞刷新不阻塞并发 predict 并原子替换快照。"""
    import threading

    from src.contracts.domains.model_registry import FusionBarFeatureSource

    db_path = tmp_path / "fusion_refresh.sqlite3"
    market_bars = MarketBarRepository(db_path)
    start = datetime(2026, 2, 1, 9, 0, tzinfo=UTC)
    initial_bars = [
        KLineBar(
            product_code="SGE-Au99.99",
            interval="day",
            source="jd_public_kline",
            bar_time=start + timedelta(days=i),
            trade_date=(start + timedelta(days=i)).strftime("%Y-%m-%d"),
            open_price=600.0 + i,
            high_price=602.0 + i,
            low_price=599.0 + i,
            close_price=601.0 + i,
            volume=100.0,
            collected_at=start + timedelta(days=i),
            available_at=start + timedelta(days=i),
        )
        for i in range(15)
    ]
    market_bars.save_klines(initial_bars)

    class _EchoFusion:
        def predict_from_factors(
            self, factors: dict[str, float | None], horizon: HoldingPeriod, *, as_of: datetime
        ) -> Any:
            return {"as_of": as_of, "horizon": horizon, "return_1d": factors.get("return_1d")}

        def get_model_info(self) -> dict[str, object]:
            return {}

    source = FusionBarFeatureSource(
        product_code="SGE-Au99.99",
        interval="day",
        source="jd_public_kline",
        first_bar_time=start,
        spread_pct=0.002,
    )
    aligned = BarAlignedFusionModel(_EchoFusion(), market_bars, source, None)  # type: ignore[arg-type]

    query_calls = 0
    orig_query_klines = market_bars.query_klines

    def _counting_query(*args: Any, **kwargs: Any) -> list[KLineBar]:
        nonlocal query_calls
        query_calls += 1
        return orig_query_klines(*args, **kwargs)

    monkeypatch.setattr(market_bars, "query_klines", _counting_query)

    # 1. 首次冷启动触发全量查询；紧接着无新数据再刷新应跳过全量查询
    feat = FeatureSet(quote_id="q-1", as_of=start + timedelta(days=20))
    first_pred = aligned.predict(feat, HoldingPeriod.D1)
    assert query_calls == 1
    aligned._refresh()
    assert query_calls == 1

    # 2. 写入新 K 线并使 TTL 过期，验证后台单飞刷新不阻塞并发 predict 且完成后原子替换快照
    new_ts = start + timedelta(days=15)
    market_bars.save_klines(
        [
            KLineBar(
                product_code="SGE-Au99.99",
                interval="day",
                source="jd_public_kline",
                bar_time=new_ts,
                trade_date=new_ts.strftime("%Y-%m-%d"),
                open_price=680.0,
                high_price=685.0,
                low_price=678.0,
                close_price=684.0,
                volume=100.0,
                collected_at=new_ts,
                available_at=new_ts,
            )
        ]
    )

    entered_refresh = threading.Event()
    release_refresh = threading.Event()

    def _blocking_query(*args: Any, **kwargs: Any) -> list[KLineBar]:
        entered_refresh.set()
        assert release_refresh.wait(timeout=5.0)
        return _counting_query(*args, **kwargs)

    monkeypatch.setattr(market_bars, "query_klines", _blocking_query)
    aligned._refreshed_at = 0.0

    # 触发后台刷新：当前 predict 与并发 predict 均立即返回旧快照，不阻塞在 _blocking_query 上
    pred_during_refresh = aligned.predict(feat, HoldingPeriod.D1)
    assert pred_during_refresh == first_pred
    assert entered_refresh.wait(timeout=3.0)
    concurrent_pred = aligned.predict(feat, HoldingPeriod.D1)
    assert concurrent_pred == first_pred

    # 放行后台刷新后等待结束：仅执行一次单飞刷新并原子切换为包含新 K 线的快照
    release_refresh.set()
    deadline = threading.Event()
    for _ in range(100):
        if not aligned._refresh_in_progress and query_calls == 2:
            break
        deadline.wait(0.02)
    assert query_calls == 2
    assert not aligned._refresh_in_progress
    updated_pred = aligned.predict(feat, HoldingPeriod.D1)
    assert updated_pred != first_pred


def test_bar_aligned_fusion_backfills_historical_base_factors_on_demand(tmp_path: Path) -> None:
    """历史回测查询早于尾部 64 根窗口的时点时，应按需补算底座因子而非静默降级为空值。"""
    from src.contracts.domains.model_registry import FusionBarFeatureSource

    db_path = tmp_path / "historical_backfill.sqlite3"
    market_bars = MarketBarRepository(db_path)
    registry = ModelRegistryRepository(db_path)
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    price = 600.0
    for i in range(90):
        ts = start + timedelta(days=i)
        open_p = price
        close_p = round(open_p + 1.0, 4)
        bars.append(
            KLineBar(
                product_code="SGE-Au99.99",
                interval="day",
                source="jd_public_kline",
                bar_time=ts,
                trade_date=ts.strftime("%Y-%m-%d"),
                open_price=open_p,
                high_price=round(close_p * 1.005, 4),
                low_price=round(open_p * 0.995, 4),
                close_price=close_p,
                volume=100.0,
                collected_at=ts,
                available_at=ts,
            )
        )
        price = close_p
    market_bars.save_klines(bars)

    early_cutoff = bars[5].available_at or bars[5].bar_time
    tfm_entry = _register_fake_base(
        registry, tmp_path / "models", family="timesfm", model_id="timesfm_lora_h1", cutoff=early_cutoff
    )
    kr_entry = _register_fake_base(
        registry, tmp_path / "models", family="kronos", model_id="kronos_lora_h1", cutoff=early_cutoff
    )
    resolved = BaseModelSelector(registry).resolve(tfm_entry.model_id, kr_entry.model_id)

    load_calls = {"tfm": 0, "kr": 0}

    def _load_tfm(_e: ModelRegistryEntry) -> _FakeTimesFM:
        load_calls["tfm"] += 1
        return _FakeTimesFM()

    def _load_kr(_e: ModelRegistryEntry) -> _FakeKronos:
        load_calls["kr"] += 1
        return _FakeKronos()

    base_service = BaseModelFactorService(
        timesfm_loader=_load_tfm,  # type: ignore[arg-type]
        kronos_loader=_load_kr,  # type: ignore[arg-type]
    )
    spec = BaseFactorSpec(
        timesfm_model_id=tfm_entry.model_id,
        kronos_model_id=kr_entry.model_id,
        forecast_steps=5,
        stride=4,
        min_context=16,
        timesfm_context_length=32,
        kronos_context_length=32,
        kronos_sample_count=4,
        seed=42,
    )
    source = FusionBarFeatureSource(
        product_code="SGE-Au99.99",
        interval="day",
        source="jd_public_kline",
        spread_pct=0.002,
        first_bar_time=bars[0].bar_time,
        base_factors=spec,
    )

    captured: list[dict[str, float | None]] = []

    class _CaptureFusion:
        def predict_from_factors(
            self, factors: dict[str, float | None], horizon: HoldingPeriod, *, as_of: datetime
        ) -> Any:
            captured.append(dict(factors))
            return {"as_of": as_of, "horizon": horizon, "timesfm_ret": factors.get("timesfm_ret")}

        def get_model_info(self) -> dict[str, object]:
            return {}

    aligned = BarAlignedFusionModel(
        _CaptureFusion(),  # type: ignore[arg-type]
        market_bars,
        source,
        None,
        base_service=base_service,
        base_models=resolved,
    )

    # 1. 首次查询尾部 K 线：仅执行一次尾部窗口刷新
    tail_idx = 85
    aligned.predict(FeatureSet(quote_id="q-tail", as_of=bars[tail_idx].bar_time), HoldingPeriod.D1)
    assert load_calls == {"tfm": 1, "kr": 1}
    assert all(captured[-1][key] is not None for key in BASE_FACTOR_KEYS)

    # 2. 查询早于尾部 64 根窗口（len=90 -> 尾部起始为 26）但满足 min_context=16 的历史时点（idx=18）
    hist_idx = 18
    aligned.predict(FeatureSet(quote_id="q-hist-1", as_of=bars[hist_idx].bar_time), HoldingPeriod.D1)
    assert load_calls == {"tfm": 2, "kr": 2}
    assert all(captured[-1][key] is not None for key in BASE_FACTOR_KEYS)

    # 与离线全量口径逐键比对，确认按需补算结果完全一致
    offline_rows = base_service.compute(bars, models=resolved, spec=spec, interval="day", start_idx=0)
    for key in BASE_FACTOR_KEYS:
        assert captured[-1][key] == offline_rows[hist_idx][key]

    # 3. 继续查询同补算窗口内的历史时点（idx=21）应直接命中缓存，不重复加载底座
    aligned.predict(FeatureSet(quote_id="q-hist-2", as_of=bars[21].bar_time), HoldingPeriod.D1)
    assert load_calls == {"tfm": 3, "kr": 3}  # 其中 +1 来自上面的 offline_rows
    for key in BASE_FACTOR_KEYS:
        assert captured[-1][key] == offline_rows[21][key]

    # 4. 查询早于 min_context 的极早期时点（idx=5，anchor=4 < 15）：保持空值且不触发额外底座推理
    aligned.predict(FeatureSet(quote_id="q-early", as_of=bars[5].bar_time), HoldingPeriod.D1)
    assert load_calls == {"tfm": 3, "kr": 3}
    assert all(captured[-1][key] is None for key in BASE_FACTOR_KEYS)


def _register_intraday_base(
    registry: ModelRegistryRepository,
    root: Path,
    *,
    family: str,
    model_id: str,
    cutoff: datetime,
    intervals: list[str],
    series_lineage: list[dict[str, Any]] | None = None,
    calibrated_until: datetime | None = None,
    forecast_steps: int = 5,
    context_length: int = 32,
    write_manifest: bool = True,
    tamper_checksum: bool = False,
) -> ModelRegistryEntry:
    out_dir = root / family / model_id
    ckpt_dir = BaseArtifactStore.checkpoint_dir(out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    (ckpt_dir / "model.safetensors").write_bytes(f"weights:{model_id}".encode())
    cal_dt = calibrated_until or cutoff
    if write_manifest:
        lineage = (
            series_lineage
            if series_lineage is not None
            else [
                {
                    "family": family,
                    "product": "WG-JDAU",
                    "interval": itv,
                    "sample_count": 32,
                    "train_sample_count": 24,
                    "val_sample_count": 8,
                    "max_available_at": cutoff.isoformat(),
                }
                for itv in intervals
            ]
        )
        tfm_backbone_dir = root / f"{family}_backbone_snap"
        tfm_backbone_dir.mkdir(parents=True, exist_ok=True)
        if not (tfm_backbone_dir / "model.safetensors").exists():
            (tfm_backbone_dir / "model.safetensors").write_bytes(f"bb:{family}".encode())
        backbone_id, backbone_rev, backbone_digest, _ = BaseArtifactStore.resolve_pinned_timesfm_backbone(
            str(tfm_backbone_dir)
        )
        kr_src: Path | None = None
        kr_tok: Path | None = None
        if family == "kronos":
            kr_src = root / "kronos_src"
            kr_tok = root / "kronos_tok"
            (kr_src / "model").mkdir(parents=True, exist_ok=True)
            if not (kr_src / "model" / "__init__.py").exists():
                (kr_src / "model" / "__init__.py").write_text("# kronos stub\n", encoding="utf-8")
            kr_tok.mkdir(parents=True, exist_ok=True)
            if not (kr_tok / "config.json").exists():
                (kr_tok / "config.json").write_text('{"ver": 1}', encoding="utf-8")
            if not (kr_tok / "tokenizer_config.json").exists():
                (kr_tok / "tokenizer_config.json").write_text('{"ver": 1}', encoding="utf-8")
            if not (kr_tok / "model.safetensors").exists():
                (kr_tok / "model.safetensors").write_bytes(b"tok-weights-v1")
        BaseArtifactStore.write_manifest(
            out_dir,
            {
                "model_id": model_id,
                "family": family,
                "universal": True,
                "use_lora": True,
                "forecast_steps": forecast_steps,
                "context_length": context_length,
                "products": ["WG-JDAU"],
                "intervals": intervals,
                "data_cutoff_at": cutoff.isoformat(),
                "calibrated_until": cal_dt.isoformat(),
                "backbone": backbone_id,
                "backbone_revision": backbone_rev,
                "backbone_digest": backbone_digest,
                "source_path": str(kr_src) if kr_src is not None else None,
                "source_digest": BaseArtifactStore.compute_asset_digest(kr_src) if kr_src is not None else None,
                "tokenizer_path": str(kr_tok) if kr_tok is not None else None,
                "tokenizer_digest": BaseArtifactStore.compute_asset_digest(kr_tok) if kr_tok is not None else None,
                "series_lineage": lineage,
            },
        )
    checksum = BaseArtifactStore.compute_checksum(out_dir)
    if tamper_checksum:
        (ckpt_dir / "model.safetensors").write_bytes(b"corrupted")
    now = datetime.now(UTC)
    entry = ModelRegistryEntry(
        model_id=model_id,
        family=family,  # type: ignore[arg-type]
        instrument_id=SHARED_BASE_INSTRUMENT,
        artifact_dir=str(out_dir),
        checksum_sha256=checksum,
        parent_model_ids=[],
        data_cutoff_at=cutoff,
        calibrated_until=cal_dt,
        metrics={
            "universal": True,
            "use_lora": True,
            "forecast_steps": forecast_steps,
            "context_length": context_length,
        },
        stage=ModelStage.CANDIDATE,
        created_at=now,
        updated_at=now,
    )
    registry.register(entry)
    return entry


def test_intraday_base_selector_reads_manifest_and_rejects_noncompliant_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认 m15 选型应读取清单并选中合规对；坏校验和、缺清单、错周期、空血缘、晚于锚点的训练或校准证据应跳过或拒绝。"""
    import hashlib

    from src.clients.kronos_assets import KronosAssetsClient

    monkeypatch.setattr(
        KronosAssetsClient,
        "_FILES",
        {"model/__init__.py": hashlib.sha256(b"# kronos stub\n").hexdigest()},
    )
    db_path = tmp_path / "intraday_sel.sqlite3"
    registry = ModelRegistryRepository(db_path)
    selector = BaseModelSelector(registry, verify_checksum=True)
    anchor_cutoff = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
    valid_cutoff = datetime(2026, 7, 15, 0, 0, tzinfo=UTC)

    # 注册各类不合规候选（时间更新，优先被检查但必须全部跳过）
    _register_intraday_base(
        registry,
        tmp_path,
        family="timesfm",
        model_id="tfm_bad_sha",
        cutoff=valid_cutoff + timedelta(days=5),
        intervals=["m15"],
        tamper_checksum=True,
    )
    _register_intraday_base(
        registry,
        tmp_path,
        family="timesfm",
        model_id="tfm_no_manifest",
        cutoff=valid_cutoff + timedelta(days=4),
        intervals=["m15"],
        write_manifest=False,
    )
    _register_intraday_base(
        registry,
        tmp_path,
        family="timesfm",
        model_id="tfm_wrong_interval",
        cutoff=valid_cutoff + timedelta(days=3),
        intervals=["day"],
    )
    _register_intraday_base(
        registry,
        tmp_path,
        family="timesfm",
        model_id="tfm_empty_lineage",
        cutoff=valid_cutoff + timedelta(days=2),
        intervals=["m15"],
        series_lineage=[],
    )
    _register_intraday_base(
        registry,
        tmp_path,
        family="timesfm",
        model_id="tfm_late_cal",
        cutoff=valid_cutoff + timedelta(days=1),
        intervals=["m15"],
        calibrated_until=anchor_cutoff + timedelta(hours=1),
    )
    _register_intraday_base(
        registry,
        tmp_path,
        family="timesfm",
        model_id="tfm_late_lineage",
        cutoff=valid_cutoff + timedelta(hours=12),
        intervals=["m15"],
        series_lineage=[
            {
                "family": "timesfm",
                "product": "WG-JDAU",
                "interval": "m15",
                "sample_count": 10,
                "max_available_at": (anchor_cutoff + timedelta(minutes=15)).isoformat(),
            }
        ],
    )
    # 缺少 Kronos 底座时应拒绝
    tfm_ok = _register_intraday_base(
        registry,
        tmp_path,
        family="timesfm",
        model_id="tfm_valid_m15",
        cutoff=valid_cutoff,
        intervals=["m15"],
    )
    with pytest.raises(BaseModelUnavailableError, match="kronos"):
        selector.select_for_intraday(anchor_cutoff, required_interval="m15", require_interval_evidence=True)

    # 补齐合规 Kronos 底座后默认开关应成功选中，并复用已验证清单构建冻结证据
    kr_ok = _register_intraday_base(
        registry,
        tmp_path,
        family="kronos",
        model_id="kr_valid_m15",
        cutoff=valid_cutoff,
        intervals=["m15"],
    )
    selected = selector.select_for_intraday(anchor_cutoff, required_interval="m15", require_interval_evidence=True)
    assert selected.timesfm.model_id == tfm_ok.model_id
    assert selected.kronos.model_id == kr_ok.model_id
    assert selected.timesfm_manifest is not None
    assert selected.kronos_manifest is not None

    spec = BaseModelSelector.build_spec(selected, kronos_sample_count=4, stride=1, seed=42)
    evidence = BaseModelSelector.build_frozen_evidence(selected, spec, earliest_required_cutoff=anchor_cutoff)
    assert evidence.timesfm_intervals == ["m15"]
    assert evidence.kronos_intervals == ["m15"]
    assert evidence.timesfm_backbone == str((tmp_path / "timesfm_backbone_snap").resolve())
    assert evidence.timesfm_backbone_digest is not None
    assert evidence.kronos_source_digest is not None
    assert evidence.kronos_tokenizer_digest is not None
    assert evidence.is_retrospective_replay is True


def test_universal_base_trainer_per_family_lineage_and_backfill_rejection(tmp_path: Path) -> None:
    """分家族血缘应只记录实际入样序列（跳过序列不产生训练证据），且锁定来源时拒绝批量回填时间。"""
    db_path = tmp_path / "lineage.sqlite3"
    market_bars = MarketBarRepository(db_path)
    registry = ModelRegistryRepository(db_path)
    # day 有 100 根（两家都够），m15 仅有 40 根（TimesFM ctx=32 够，Kronos ctx=64 跳过）
    day_bars = _seed_bars(market_bars, product_code="WG-JDAU", interval="day", source="jd_sim_kline", count=100)
    _seed_bars(market_bars, product_code="WG-JDAU", interval="m15", source="jd_sim_kline", count=40)

    class _FakeTimesFMTrain:
        _checkpoint = "google/timesfm-2.5"

        def clone_isolated(self) -> _FakeTimesFMTrain:
            return self

        def finetune_backbone(self, *, checkpoint_dir: Path, **kwargs: Any) -> TimesFMFinetuneSummary:
            del kwargs
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            (checkpoint_dir / "lora.bin").write_bytes(b"tfm")
            return TimesFMFinetuneSummary(
                enabled=True,
                epochs=1,
                final_loss=0.1,
                use_lora=True,
            )

    class _FakeKronosTrain:
        _source = tmp_path / "k_src"
        _model_path = tmp_path / "k_model"
        _tokenizer_path = tmp_path / "k_tok"

        def clone_isolated(self) -> _FakeKronosTrain:
            return self

        def finetune(self, train_s: Any, val_s: Any, *, output: Path, **kwargs: Any) -> KronosFinetuneSummary:
            del train_s, val_s, kwargs
            output.mkdir(parents=True, exist_ok=True)
            (output / "lora.bin").write_bytes(b"kr")
            return KronosFinetuneSummary(
                enabled=True,
                epochs=1,
                best_val_loss=0.2,
                use_lora=True,
            )

    trainer = UniversalBaseTrainer(
        market_bars=market_bars,
        registry=registry,
        models_root=tmp_path / "models",
        timesfm_agent=_FakeTimesFMTrain(),  # type: ignore[arg-type]
        kronos_agent=_FakeKronosTrain(),  # type: ignore[arg-type]
    )
    req = UniversalBaseTrainRequest(
        products=["WG-JDAU"],
        intervals=["day", "m15"],
        kline_source="jd_sim_kline",
        data_cutoff_at=day_bars[-1].available_at or day_bars[-1].bar_time,
        forecast_steps=4,
        timesfm_context_length=32,
        kronos_context_length=64,
        epochs=1,
    )
    report = trainer.train_and_register(req)
    tfm_entry = next(e for e in report.entries if e.family == "timesfm")
    kr_entry = next(e for e in report.entries if e.family == "kronos")
    tfm_manifest = BaseArtifactStore.read_manifest(tfm_entry.artifact_dir)
    kr_manifest = BaseArtifactStore.read_manifest(kr_entry.artifact_dir)

    assert sorted(tfm_manifest["intervals"]) == ["day", "m15"]
    assert kr_manifest["intervals"] == ["day"]
    assert all(item["family"] == "timesfm" and item["sample_hash"] for item in tfm_manifest["series_lineage"])
    assert all(item["family"] == "kronos" and item["val_sample_count"] > 0 for item in kr_manifest["series_lineage"])

    # 批量回填时间戳在锁定来源的分钟线严格训练路径必须被拒绝
    bf_bars = _seed_bars(market_bars, product_code="SGE-Au99.99", interval="m15", source="jd_public_kline", count=50)
    fixed_avail = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    market_bars.save_klines([b.model_copy(update={"available_at": fixed_avail}) for b in bf_bars])
    with pytest.raises(ValueError, match="批量回填"):
        trainer.train_and_register(
            req.model_copy(
                update={
                    "products": ["SGE-Au99.99"],
                    "intervals": ["m15"],
                    "kline_source": "jd_public_kline",
                    "data_cutoff_at": fixed_avail,
                }
            )
        )


def test_prefix_hashed_base_factor_cache_invalidation_and_append_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """改动历史成交额使受影响锚点缓存失效，追加窗口后新柱仍可复用未变前缀，仅切换消融组可复用底座因子。"""
    import hashlib

    from src.clients.kronos_assets import KronosAssetsClient

    monkeypatch.setattr(
        KronosAssetsClient,
        "_FILES",
        {"model/__init__.py": hashlib.sha256(b"# kronos stub\n").hexdigest()},
    )
    db_path = tmp_path / "cache.sqlite3"
    market_bars = MarketBarRepository(db_path)
    registry = ModelRegistryRepository(db_path)
    bars = _seed_bars(market_bars, product_code="WG-JDAU", interval="m15", source="jd_sim_kline", count=80)
    cutoff = bars[0].bar_time - timedelta(days=1)
    _register_intraday_base(
        registry,
        tmp_path,
        family="timesfm",
        model_id="tfm_c",
        cutoff=cutoff,
        intervals=["m15"],
        context_length=32,
        forecast_steps=4,
    )
    _register_intraday_base(
        registry,
        tmp_path,
        family="kronos",
        model_id="kr_c",
        cutoff=cutoff,
        intervals=["m15"],
        context_length=32,
        forecast_steps=4,
    )
    models = BaseModelSelector(registry).select_for_intraday(bars[0].bar_time, required_interval="m15")
    spec = BaseModelSelector.build_spec(models, kronos_sample_count=2, stride=4, seed=42)

    fake_tfm = _FakeTimesFM()
    fake_kr = _FakeKronos()
    svc = BaseModelFactorService(timesfm_loader=lambda _e: fake_tfm, kronos_loader=lambda _e: fake_kr)
    cache: dict[Any, dict[str, float | None]] = {}

    # 1. 首次计算前 60 根
    h1 = FullPipelineEvaluator.compute_bars_hash(bars[:60])
    svc.compute(
        bars[:60],
        models=models,
        spec=spec,
        interval="m15",
        start_idx=32,
        end_idx=60,
        cache=cache,
        use_prefix_cache_key=True,
    )
    calls_1 = fake_tfm.calls
    assert calls_1 > 0

    # 2. 追加 20 根新柱（60..80）：前 60 根的锚点全部命中缓存，只新增尾部新锚点推理
    svc.compute(
        bars[:80],
        models=models,
        spec=spec,
        interval="m15",
        start_idx=32,
        end_idx=80,
        cache=cache,
        use_prefix_cache_key=True,
    )
    calls_2 = fake_tfm.calls
    assert 0 < (calls_2 - calls_1) < calls_1

    # 3. 修订历史某柱的 turnover：快照哈希变更且受影响锚点缓存自动失效重算
    modified = list(bars[:60])
    modified[40] = modified[40].model_copy(update={"turnover": (modified[40].turnover or 0.0) + 99999.0})
    assert FullPipelineEvaluator.compute_bars_hash(modified) != h1
    svc.compute(
        modified,
        models=models,
        spec=spec,
        interval="m15",
        start_idx=32,
        end_idx=60,
        cache=cache,
        use_prefix_cache_key=True,
    )
    assert fake_tfm.calls > calls_2


def test_frozen_kronos_assets_survive_active_switch_and_detect_inplace_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """离线冻结 Kronos 资产切换活动路径不受影响，在原路径替换文件时推理前必须显式失败。"""
    import hashlib

    from src.clients.kronos_assets import KronosAssetsClient

    src_dir = tmp_path / "kronos_src"
    tok_dir = tmp_path / "kronos_tok"
    src_dir.mkdir()
    tok_dir.mkdir()
    (src_dir / "model.py").write_text("v = 1\n", encoding="utf-8")
    monkeypatch.setattr(KronosAssetsClient, "_FILES", {"model.py": hashlib.sha256(b"v = 1\n").hexdigest()})
    (tok_dir / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text('{"ver": 1}', encoding="utf-8")
    (tok_dir / "model.safetensors").write_bytes(b"tok-weights")

    out_dir = tmp_path / "models" / "kronos" / "kr_frozen_1"
    ckpt_dir = BaseArtifactStore.checkpoint_dir(out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    (ckpt_dir / "model.safetensors").write_bytes(b"kr-weights")
    BaseArtifactStore.write_manifest(
        out_dir,
        {
            "model_id": "kr_frozen_1",
            "family": "kronos",
            "universal": True,
            "use_lora": True,
            "forecast_steps": 4,
            "context_length": 32,
            "source_path": str(src_dir),
            "source_digest": BaseArtifactStore.compute_asset_digest(src_dir),
            "tokenizer_path": str(tok_dir),
            "tokenizer_digest": BaseArtifactStore.compute_asset_digest(tok_dir),
        },
    )
    entry = ModelRegistryEntry(
        model_id="kr_frozen_1",
        family="kronos",
        instrument_id=SHARED_BASE_INSTRUMENT,
        artifact_dir=str(out_dir),
        checksum_sha256=BaseArtifactStore.compute_checksum(out_dir),
        parent_model_ids=[],
        data_cutoff_at=datetime(2026, 7, 1, tzinfo=UTC),
        calibrated_until=datetime(2026, 7, 1, tzinfo=UTC),
        metrics={"universal": True, "use_lora": True, "forecast_steps": 4, "context_length": 32},
        stage=ModelStage.CANDIDATE,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )

    captured_clone: dict[str, Any] = {}

    class _StubKronosAgent:
        def clone_isolated(
            self,
            *,
            model_path: Any = None,
            source: Any = None,
            tokenizer_path: Any = None,
        ) -> _StubKronosAgent:
            captured_clone["model_path"] = model_path
            captured_clone["source"] = source
            captured_clone["tokenizer_path"] = tokenizer_path
            return self

    # 1. 正常校验通过，且精确绑定清单冻结的 source 与 tokenizer（不受外部活动资产切换影响）
    BaseArtifactStore.load_kronos(
        _StubKronosAgent(),  # type: ignore[arg-type]
        entry,
        verify_checksum=True,
        verify_frozen_assets=True,
    )
    assert captured_clone["source"] == src_dir
    assert captured_clone["tokenizer_path"] == tok_dir

    # 2. 原路径替换分词器文件 -> 推理前校验必须显式失败
    (tok_dir / "tokenizer_config.json").write_text('{"ver": 2}', encoding="utf-8")
    with pytest.raises(BaseArtifactError, match="冻结分词器摘要不一致"):
        BaseArtifactStore.load_kronos(
            _StubKronosAgent(),  # type: ignore[arg-type]
            entry,
            verify_checksum=True,
            verify_frozen_assets=True,
        )


def test_strict_frozen_asset_digest_detects_same_size_weight_swap_missing_digest_and_cached_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证同大小二进制权重替换、缺清单/缺摘要不继承活动资产，以及缓存已有预测时篡改仍被拒绝。"""
    import hashlib

    from src.clients.kronos_assets import KronosAssetsClient

    src_dir = tmp_path / "kronos_src"
    (src_dir / "model").mkdir(parents=True)
    (src_dir / "model" / "__init__.py").write_text("# v1\n", encoding="utf-8")
    monkeypatch.setattr(
        KronosAssetsClient,
        "_FILES",
        {"model/__init__.py": hashlib.sha256(b"# v1\n").hexdigest()},
    )
    tok_dir = tmp_path / "kronos_tok"
    tok_dir.mkdir(parents=True)
    (tok_dir / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text('{"ver": 1}', encoding="utf-8")
    # 写入相同大小的二进制权重（此前仅按大小摘要会漏检）
    weights_file = tok_dir / "model.safetensors"
    weights_file.write_bytes(b"A" * 4096)

    digest_before = BaseArtifactStore.compute_asset_digest(tok_dir)
    assert digest_before is not None

    out_kr = tmp_path / "models" / "kronos" / "kr_strict_1"
    ckpt_kr = BaseArtifactStore.checkpoint_dir(out_kr)
    ckpt_kr.mkdir(parents=True)
    (ckpt_kr / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    (ckpt_kr / "model.safetensors").write_bytes(b"K" * 1024)
    BaseArtifactStore.write_manifest(
        out_kr,
        {
            "model_id": "kr_strict_1",
            "family": "kronos",
            "universal": True,
            "use_lora": True,
            "forecast_steps": 4,
            "context_length": 32,
            "backbone": "kronos-base-v1",
            "backbone_digest": BaseArtifactStore.compute_asset_digest("kronos-base-v1"),
            "source_path": str(src_dir),
            "source_digest": BaseArtifactStore.compute_asset_digest(src_dir),
            "tokenizer_path": str(tok_dir),
            "tokenizer_digest": digest_before,
        },
    )
    kr_entry = ModelRegistryEntry(
        model_id="kr_strict_1",
        family="kronos",
        instrument_id=SHARED_BASE_INSTRUMENT,
        artifact_dir=str(out_kr),
        checksum_sha256=BaseArtifactStore.compute_checksum(out_kr),
        parent_model_ids=[],
        data_cutoff_at=datetime(2026, 7, 1, tzinfo=UTC),
        calibrated_until=datetime(2026, 7, 1, tzinfo=UTC),
        metrics={"universal": True, "use_lora": True, "forecast_steps": 4, "context_length": 32},
        stage=ModelStage.CANDIDATE,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )

    out_tfm = tmp_path / "models" / "timesfm" / "tfm_strict_1"
    ckpt_tfm = BaseArtifactStore.checkpoint_dir(out_tfm)
    ckpt_tfm.mkdir(parents=True)
    (ckpt_tfm / "model.safetensors").write_bytes(b"T" * 1024)
    tfm_bb_dir = tmp_path / "tfm_bb_local"
    tfm_bb_dir.mkdir(parents=True)
    (tfm_bb_dir / "model.safetensors").write_bytes(b"tfm-bb-v1")
    tfm_bb_id, tfm_bb_rev, tfm_bb_digest, _ = BaseArtifactStore.resolve_pinned_timesfm_backbone(str(tfm_bb_dir))
    BaseArtifactStore.write_manifest(
        out_tfm,
        {
            "model_id": "tfm_strict_1",
            "family": "timesfm",
            "universal": True,
            "use_lora": True,
            "forecast_steps": 4,
            "context_length": 32,
            "backbone": tfm_bb_id,
            "backbone_revision": tfm_bb_rev,
            "backbone_digest": tfm_bb_digest,
        },
    )
    tfm_entry = ModelRegistryEntry(
        model_id="tfm_strict_1",
        family="timesfm",
        instrument_id=SHARED_BASE_INSTRUMENT,
        artifact_dir=str(out_tfm),
        checksum_sha256=BaseArtifactStore.compute_checksum(out_tfm),
        parent_model_ids=[],
        data_cutoff_at=datetime(2026, 7, 1, tzinfo=UTC),
        calibrated_until=datetime(2026, 7, 1, tzinfo=UTC),
        metrics={"universal": True, "use_lora": True, "forecast_steps": 4, "context_length": 32},
        stage=ModelStage.CANDIDATE,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )

    # 1. 真实 KronosAgent 即使已指向其他活动资产，严格加载也必须绑定冻结路径且清空 assets_resolver
    from src.agents.kronos import KronosAgent

    other_src = tmp_path / "active_src"
    other_tok = tmp_path / "active_tok"
    other_src.mkdir()
    other_tok.mkdir()
    active_kronos = KronosAgent(
        is_enabled=True,
        source=other_src,
        model_path=other_tok,
        tokenizer_path=other_tok,
        assets_resolver=lambda: None,
    )
    frozen_kronos = BaseArtifactStore.load_kronos(
        active_kronos,
        kr_entry,
        verify_checksum=True,
        verify_frozen_assets=True,
    )
    assert frozen_kronos._source == src_dir
    assert frozen_kronos._tokenizer_path == tok_dir
    assert frozen_kronos._model_path == ckpt_kr
    assert frozen_kronos._assets_resolver is None

    # 2. 缺少 source_path / tokenizer_digest 时严格模式必须显式失败，绝不继承活动资产
    out_incomplete = tmp_path / "models" / "kronos" / "kr_incomplete"
    ckpt_inc = BaseArtifactStore.checkpoint_dir(out_incomplete)
    ckpt_inc.mkdir(parents=True)
    (ckpt_inc / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    (ckpt_inc / "model.safetensors").write_bytes(b"K" * 64)
    BaseArtifactStore.write_manifest(
        out_incomplete,
        {"model_id": "kr_incomplete", "family": "kronos", "universal": True, "use_lora": True},
    )
    inc_entry = kr_entry.model_copy(
        update={
            "model_id": "kr_incomplete",
            "artifact_dir": str(out_incomplete),
            "checksum_sha256": BaseArtifactStore.compute_checksum(out_incomplete),
        }
    )
    with pytest.raises(BaseArtifactError, match="缺少冻结源码路径"):
        BaseArtifactStore.load_kronos(active_kronos, inc_entry, verify_checksum=True, verify_frozen_assets=True)

    # 3. 缓存已命中全部锚点时，若磁盘上同大小替换分词器二进制权重，compute() 仍必须通过 model_verifier 立即拒绝
    from src.services.prediction.base_model_factors import SelectedBaseModels

    models = SelectedBaseModels(timesfm=tfm_entry, kronos=kr_entry)
    spec = BaseModelSelector.build_spec(models, kronos_sample_count=4, stride=1, seed=42)
    bars = [
        KLineBar(
            product_code="WG-JDAU",
            interval="m15",
            bar_time=datetime(2026, 7, 2, 1, 0, tzinfo=UTC) + timedelta(minutes=15 * i),
            trade_date="2026-07-02",
            open_price=600.0 + i * 0.1,
            high_price=600.5 + i * 0.1,
            low_price=599.5 + i * 0.1,
            close_price=600.2 + i * 0.1,
            volume=100.0,
            turnover=60000.0,
            source="jd_sim_kline",
            collected_at=datetime(2026, 7, 2, 1, 15, tzinfo=UTC) + timedelta(minutes=15 * i),
            available_at=datetime(2026, 7, 2, 1, 15, tzinfo=UTC) + timedelta(minutes=15 * i),
        )
        for i in range(40)
    ]

    def _verifier(sel: SelectedBaseModels) -> None:
        BaseArtifactStore.resolve_and_verify_frozen_assets(sel.timesfm, "timesfm", verify_checksum=True)
        BaseArtifactStore.resolve_and_verify_frozen_assets(sel.kronos, "kronos", verify_checksum=True)

    svc = BaseModelFactorService(
        timesfm_loader=lambda _e: _FakeTimesFM(),
        kronos_loader=lambda _e: _FakeKronos(),
        model_verifier=_verifier,
    )
    cache: dict[Any, dict[str, float | None]] = {}
    rows1 = svc.compute(
        bars, models=models, spec=spec, interval="m15", start_idx=31, end_idx=40, cache=cache, use_prefix_cache_key=True
    )
    assert rows1[35]["timesfm_ret"] is not None
    assert len(cache) > 0

    # 同大小字节替换 tokenizer/model.safetensors（4096B -> 4096B）
    weights_file.write_bytes(b"B" * 4096)
    assert BaseArtifactStore.compute_asset_digest(tok_dir) != digest_before
    with pytest.raises(BaseModelUnavailableError, match="冻结分词器摘要不一致"):
        svc.compute(
            bars,
            models=models,
            spec=spec,
            interval="m15",
            start_idx=31,
            end_idx=40,
            cache=cache,
            use_prefix_cache_key=True,
        )


def test_timesfm_bare_remote_backbone_rejected_and_fold_prediction_cache_hit_rechecks_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 TimesFM 仅有可变远端主干名或无本地资产修订字符串均被拒，且折预测缓存命中前仍复核冻结资产篡改。"""
    import hashlib

    from src.clients.kronos_assets import KronosAssetsClient
    from src.contracts.enums.trading import HoldingPeriod
    from src.contracts.schemas.fusion import FullPipelineExperimentRequest
    from src.repositories.market_bar import MarketBarRepository
    from src.repositories.product import ProductRepository
    from src.services.prediction.base_model_factors import SelectedBaseModels
    from src.services.prediction.full_pipeline_evaluator import (
        FoldPredictionCacheEntry,
        FullPipelineEvaluator,
    )

    monkeypatch.setattr(
        KronosAssetsClient,
        "_FILES",
        {"model/__init__.py": hashlib.sha256(b"# v1\n").hexdigest()},
    )
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf_home"))

    # 1a. TimesFM 仅记录可变远端名称字符串散列（无固定 backbone_revision）必须被严格校验拒绝
    out_bare = tmp_path / "models" / "timesfm" / "tfm_bare_remote"
    ckpt_bare = BaseArtifactStore.checkpoint_dir(out_bare)
    ckpt_bare.mkdir(parents=True)
    (ckpt_bare / "model.safetensors").write_bytes(b"T" * 128)
    BaseArtifactStore.write_manifest(
        out_bare,
        {
            "model_id": "tfm_bare_remote",
            "family": "timesfm",
            "universal": True,
            "use_lora": True,
            "forecast_steps": 4,
            "context_length": 32,
            "backbone": "google/timesfm-3.0-pytorch",
            "backbone_digest": BaseArtifactStore.compute_asset_digest("google/timesfm-3.0-pytorch"),
        },
    )
    bare_entry = ModelRegistryEntry(
        model_id="tfm_bare_remote",
        family="timesfm",
        instrument_id=SHARED_BASE_INSTRUMENT,
        artifact_dir=str(out_bare),
        checksum_sha256=BaseArtifactStore.compute_checksum(out_bare),
        parent_model_ids=[],
        data_cutoff_at=datetime(2026, 7, 1, tzinfo=UTC),
        calibrated_until=datetime(2026, 7, 1, tzinfo=UTC),
        metrics={"universal": True, "use_lora": True, "forecast_steps": 4, "context_length": 32},
        stage=ModelStage.CANDIDATE,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    with pytest.raises(BaseArtifactError, match="缺少可验证的固定修订哈希"):
        BaseArtifactStore.resolve_and_verify_frozen_assets(bare_entry, "timesfm", verify_checksum=True)

    # 1b. 仅有修订字符串 + SHA256(repo@rev) 但本地无对应可核验快照资产时也必须拒绝
    out_rev_only = tmp_path / "models" / "timesfm" / "tfm_rev_only"
    ckpt_rev_only = BaseArtifactStore.checkpoint_dir(out_rev_only)
    ckpt_rev_only.mkdir(parents=True)
    (ckpt_rev_only / "model.safetensors").write_bytes(b"T" * 128)
    fake_rev = "deadbeef12345678"
    BaseArtifactStore.write_manifest(
        out_rev_only,
        {
            "model_id": "tfm_rev_only",
            "family": "timesfm",
            "universal": True,
            "use_lora": True,
            "forecast_steps": 4,
            "context_length": 32,
            "backbone": "google/timesfm-3.0-pytorch",
            "backbone_revision": fake_rev,
            "backbone_digest": BaseArtifactStore.compute_pinned_backbone_digest("google/timesfm-3.0-pytorch", fake_rev),
        },
    )
    rev_only_entry = bare_entry.model_copy(
        update={
            "model_id": "tfm_rev_only",
            "artifact_dir": str(out_rev_only),
            "checksum_sha256": BaseArtifactStore.compute_checksum(out_rev_only),
        }
    )
    with pytest.raises(BaseArtifactError, match="拒绝仅凭修订字符串通过严格校验"):
        BaseArtifactStore.resolve_and_verify_frozen_assets(rev_only_entry, "timesfm", verify_checksum=True)

    # 2. 预填充 FoldPredictionCacheEntry 后同路径同大小替换 Kronos 分词器权重 -> 缓存命中前必须拒绝
    src_dir = tmp_path / "kr_src"
    (src_dir / "model").mkdir(parents=True)
    (src_dir / "model" / "__init__.py").write_text("# v1\n", encoding="utf-8")
    tok_dir = tmp_path / "kr_tok"
    tok_dir.mkdir(parents=True)
    (tok_dir / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text('{"ver": 1}', encoding="utf-8")
    tok_w = tok_dir / "model.safetensors"
    tok_w.write_bytes(b"X" * 2048)

    tfm_bb_dir = tmp_path / "tfm_bb_cache"
    tfm_bb_dir.mkdir(parents=True)
    (tfm_bb_dir / "model.safetensors").write_bytes(b"tfm-bb-cache")
    tfm_bb_id, tfm_bb_rev, tfm_bb_digest, _ = BaseArtifactStore.resolve_pinned_timesfm_backbone(str(tfm_bb_dir))

    out_tfm = tmp_path / "models" / "timesfm" / "tfm_ok"
    ckpt_tfm = BaseArtifactStore.checkpoint_dir(out_tfm)
    ckpt_tfm.mkdir(parents=True)
    (ckpt_tfm / "model.safetensors").write_bytes(b"T" * 128)
    BaseArtifactStore.write_manifest(
        out_tfm,
        {
            "model_id": "tfm_ok",
            "family": "timesfm",
            "universal": True,
            "use_lora": True,
            "forecast_steps": 4,
            "context_length": 32,
            "backbone": tfm_bb_id,
            "backbone_revision": tfm_bb_rev,
            "backbone_digest": tfm_bb_digest,
        },
    )
    tfm_entry = bare_entry.model_copy(
        update={
            "model_id": "tfm_ok",
            "artifact_dir": str(out_tfm),
            "checksum_sha256": BaseArtifactStore.compute_checksum(out_tfm),
        }
    )

    out_kr = tmp_path / "models" / "kronos" / "kr_ok"
    ckpt_kr = BaseArtifactStore.checkpoint_dir(out_kr)
    ckpt_kr.mkdir(parents=True)
    (ckpt_kr / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    (ckpt_kr / "model.safetensors").write_bytes(b"K" * 128)
    BaseArtifactStore.write_manifest(
        out_kr,
        {
            "model_id": "kr_ok",
            "family": "kronos",
            "universal": True,
            "use_lora": True,
            "forecast_steps": 4,
            "context_length": 32,
            "source_path": str(src_dir),
            "source_digest": BaseArtifactStore.compute_asset_digest(src_dir),
            "tokenizer_path": str(tok_dir),
            "tokenizer_digest": BaseArtifactStore.compute_asset_digest(tok_dir),
        },
    )
    kr_entry = bare_entry.model_copy(
        update={
            "model_id": "kr_ok",
            "family": "kronos",
            "artifact_dir": str(out_kr),
            "checksum_sha256": BaseArtifactStore.compute_checksum(out_kr),
        }
    )
    frozen_pair = SelectedBaseModels(
        timesfm=tfm_entry,
        kronos=kr_entry,
        timesfm_manifest=BaseArtifactStore.read_manifest(out_tfm),
        kronos_manifest=BaseArtifactStore.read_manifest(out_kr),
    )

    db_path = tmp_path / "fold_cache.sqlite3"
    bars_repo = MarketBarRepository(db_path)
    prod_repo = ProductRepository(database_path=db_path)
    evaluator = FullPipelineEvaluator(
        market_bars=bars_repo,
        products=prod_repo,
        base_selector=BaseModelSelector(ModelRegistryRepository(db_path)),
        base_factor_service=BaseModelFactorService(
            timesfm_loader=lambda _e: _FakeTimesFM(),
            kronos_loader=lambda _e: _FakeKronos(),
        ),
    )
    bars = [
        KLineBar(
            product_code="WG-JDAU",
            interval="m15",
            bar_time=datetime(2026, 7, 2, 1, 0, tzinfo=UTC) + timedelta(minutes=15 * i),
            trade_date="2026-07-02",
            open_price=600.0 + i * 0.05,
            high_price=600.3 + i * 0.05,
            low_price=599.7 + i * 0.05,
            close_price=600.1 + i * 0.05,
            volume=100.0,
            turnover=60000.0,
            source="jd_sim_kline",
            collected_at=datetime(2026, 7, 2, 1, 15, tzinfo=UTC) + timedelta(minutes=15 * i),
            available_at=datetime(2026, 7, 2, 1, 15, tzinfo=UTC) + timedelta(minutes=15 * i),
        )
        for i in range(60)
    ]
    req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=bars[-1].available_at,
        horizons=[HoldingPeriod.H1],
        intraday_mode=True,
        enable_base_models=True,
        base_factor_group="both_bases",
        num_boost_round=10,
    )
    pred_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] = {}
    evaluator.evaluate_fold_with_diagnostics(
        bars,
        req,
        fit_end=40,
        test_start=44,
        test_end=60,
        prediction_cache=pred_cache,
        ablation_codes=("E11",),
        frozen_base_models=frozen_pair,
    )
    assert len(pred_cache) == 1

    # 同路径同大小替换 tokenizer/model.safetensors -> 命中 FoldPredictionCacheEntry 前必须拒绝
    tok_w.write_bytes(b"Y" * 2048)
    with pytest.raises(BaseModelUnavailableError, match="冻结分词器摘要不一致"):
        evaluator.evaluate_fold_with_diagnostics(
            bars,
            req,
            fit_end=40,
            test_start=44,
            test_end=60,
            prediction_cache=pred_cache,
            ablation_codes=("E11",),
            frozen_base_models=frozen_pair,
        )


def test_timesfm_trainer_pins_hf_snapshot_before_finetune_and_kronos_rejects_missing_layout_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 TimesFM 微调前即固定 HF 快照不受训练期 refs/main 变更影响，且 Kronos 缺必需文件即使摘要匹配也被拒。"""
    import hashlib

    from src.clients.kronos_assets import KronosAssetsClient
    from src.contracts.schemas.universal_base import UniversalBaseTrainRequest
    from src.repositories.market_bar import MarketBarRepository
    from src.services.prediction.universal_base_trainer import UniversalBaseTrainer

    # 1. 构造含 rev_a 与 rev_b 的隔离 HF_HOME，训练开始前 refs/main 指向 rev_a，微调中途切向 rev_b
    hf_home = tmp_path / "hf_home"
    repo_root = hf_home / "hub" / "models--google--timesfm-3.0-pytorch"
    rev_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    rev_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    snap_a = repo_root / "snapshots" / rev_a
    snap_b = repo_root / "snapshots" / rev_b
    snap_a.mkdir(parents=True)
    snap_b.mkdir(parents=True)
    (snap_a / "model.safetensors").write_bytes(b"weights-rev-a")
    (snap_b / "model.safetensors").write_bytes(b"weights-rev-b")
    refs_dir = repo_root / "refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / "main").write_text(rev_a, encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(hf_home))

    captured_clone_ckpt: list[str | None] = []

    class _StubTimesFMAgent:
        _checkpoint = "google/timesfm-3.0-pytorch"

        def clone_isolated(self, *, checkpoint_path: str | None = None) -> _StubTimesFMAgent:
            captured_clone_ckpt.append(checkpoint_path)
            return self

        def finetune_backbone(self, *, checkpoint_dir: Path, **_kwargs: Any) -> TimesFMFinetuneSummary:
            # 模拟训练进行期间 refs/main 漂移到 rev_b
            (refs_dir / "main").write_text(rev_b, encoding="utf-8")
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            (checkpoint_dir / "model.safetensors").write_bytes(b"merged-lora-a")
            return TimesFMFinetuneSummary(
                enabled=True,
                use_lora=True,
                lora_rank=4,
                lora_alpha=8.0,
                lora_adapted_layers=2,
                epochs=1,
                learning_rate=1e-4,
                unfreeze_last_layers=0,
                trainable_params=10,
                total_params=100,
                sample_count=4,
                initial_loss=0.5,
                final_loss=0.3,
                checkpoint_saved=True,
            )

    db_path = tmp_path / "pin_train.sqlite3"
    bars_repo = MarketBarRepository(db_path)
    reg_repo = ModelRegistryRepository(db_path)
    bars = [
        KLineBar(
            product_code="WG-JDAU",
            interval="m15",
            bar_time=datetime(2026, 7, 1, 1, 0, tzinfo=UTC) + timedelta(minutes=15 * i),
            trade_date="2026-07-01",
            open_price=600.0 + i * 0.1,
            high_price=600.5 + i * 0.1,
            low_price=599.5 + i * 0.1,
            close_price=600.2 + i * 0.1,
            volume=100.0,
            turnover=60000.0,
            source="jd_sim_kline",
            collected_at=datetime(2026, 7, 1, 1, 15, tzinfo=UTC) + timedelta(minutes=15 * i),
            available_at=datetime(2026, 7, 1, 1, 15, tzinfo=UTC) + timedelta(minutes=15 * i),
        )
        for i in range(60)
    ]
    bars_repo.save_klines(bars)
    trainer = UniversalBaseTrainer(
        market_bars=bars_repo,
        registry=reg_repo,
        models_root=tmp_path / "models_out",
        timesfm_agent=_StubTimesFMAgent(),  # type: ignore[arg-type]
        kronos_agent=None,  # type: ignore[arg-type]
    )
    res = trainer.train_and_register(
        UniversalBaseTrainRequest(
            data_cutoff_at=bars[-1].available_at or bars[-1].bar_time,
            products=["WG-JDAU"],
            intervals=["m15"],
            families=["timesfm"],
            kline_source="jd_sim_kline",
            forecast_steps=4,
            timesfm_context_length=32,
            epochs=1,
            batch_size=4,
        )
    )
    assert captured_clone_ckpt == [str(snap_a.resolve())]
    entry_a = reg_repo.get(res.entries[0].model_id)
    assert entry_a is not None
    manifest_a = BaseArtifactStore.read_manifest(entry_a.artifact_dir)
    assert manifest_a["backbone_revision"] == rev_a
    assert manifest_a["backbone_digest"] == BaseArtifactStore.compute_asset_digest(snap_a)
    resolved_a = BaseArtifactStore.resolve_and_verify_frozen_assets(entry_a, "timesfm", verify_checksum=True)
    assert resolved_a.backbone_revision == rev_a

    # 2. Kronos 摘要完全匹配，但检查点缺 config.json / 分词器缺 config.json / 源码缺必需文件均在预检/校验阶段拒绝
    kr_src_bad = tmp_path / "kr_src_bad"
    (kr_src_bad / "model").mkdir(parents=True)
    (kr_src_bad / "model" / "__init__.py").write_text("# incomplete\n", encoding="utf-8")
    kr_tok_bad = tmp_path / "kr_tok_bad"
    kr_tok_bad.mkdir(parents=True)
    (kr_tok_bad / "model.safetensors").write_bytes(b"tok-no-config")
    out_kr_bad = tmp_path / "models_out" / "kronos" / "kr_missing_cfg"
    ckpt_kr_bad = BaseArtifactStore.checkpoint_dir(out_kr_bad)
    ckpt_kr_bad.mkdir(parents=True)
    (ckpt_kr_bad / "model.safetensors").write_bytes(b"ckpt-no-config")
    BaseArtifactStore.write_manifest(
        out_kr_bad,
        {
            "model_id": "kr_missing_cfg",
            "family": "kronos",
            "universal": True,
            "use_lora": True,
            "source_path": str(kr_src_bad),
            "source_digest": BaseArtifactStore.compute_asset_digest(kr_src_bad),
            "tokenizer_path": str(kr_tok_bad),
            "tokenizer_digest": BaseArtifactStore.compute_asset_digest(kr_tok_bad),
        },
    )
    kr_bad_entry = entry_a.model_copy(
        update={
            "model_id": "kr_missing_cfg",
            "family": "kronos",
            "artifact_dir": str(out_kr_bad),
            "checksum_sha256": BaseArtifactStore.compute_checksum(out_kr_bad),
        }
    )
    with pytest.raises(BaseArtifactError, match="检查点目录缺少加载必需文件.*config.json"):
        BaseArtifactStore.resolve_and_verify_frozen_assets(kr_bad_entry, "kronos", verify_checksum=True)

    # 补齐检查点 config.json 后，仍因上游源码缺必需文件被拒绝
    (ckpt_kr_bad / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    kr_bad_entry = kr_bad_entry.model_copy(update={"checksum_sha256": BaseArtifactStore.compute_checksum(out_kr_bad)})
    with pytest.raises(BaseArtifactError, match="冻结源码布局不完整"):
        BaseArtifactStore.resolve_and_verify_frozen_assets(kr_bad_entry, "kronos", verify_checksum=True)

    # 满足源码校验后，仍因分词器缺少 config.json 被拒绝
    monkeypatch.setattr(
        KronosAssetsClient,
        "_FILES",
        {"model/__init__.py": hashlib.sha256(b"# incomplete\n").hexdigest()},
    )
    with pytest.raises(BaseArtifactError, match="分词器目录缺少加载必需文件.*config.json"):
        BaseArtifactStore.resolve_and_verify_frozen_assets(kr_bad_entry, "kronos", verify_checksum=True)
