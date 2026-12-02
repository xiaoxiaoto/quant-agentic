"""KronosAssetsClient 与 KronosAgent 契约一致性单元测试。"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType

import httpx
import numpy as np
import pytest

from src.agents.kronos import KronosAgent
from src.clients.kronos_assets import KronosAssetsClient
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.kronos import KronosPredictedBar
from src.contracts.domains.market_bar import KLineBar
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.exceptions import KronosDatasetError, KronosTrainingError
from src.services.kronos.backtest_engine import _MappedModel

MODEL_NAME = "test-org/Kronos-test"
MODEL_REVISION = "a" * 40


def test_kronos_assets_client_and_agent_responsibility_boundaries() -> None:
    """验证下载职责收口在 KronosAssetsClient，本地模型产物清单解析与校验收口在 KronosAgent。"""
    assert not hasattr(KronosAgent, "bootstrap")
    assert hasattr(KronosAssetsClient, "bootstrap")
    assert hasattr(KronosAssetsClient, "verify_source")
    for artifact_attr in ("MANIFEST_NAME", "CHECKSUM_NAME", "sha256_file", "load_manifest", "resolve_artifact_assets"):
        assert hasattr(KronosAgent, artifact_attr)
        assert not hasattr(KronosAssetsClient, artifact_attr)


def test_kronos_assets_client_bootstrap_rejects_short_revision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="完整提交 SHA"):
        KronosAssetsClient.bootstrap(
            tmp_path / ".upstream", "short-sha", KronosAssetsClient.TOKENIZER_REVISION, model_name=MODEL_NAME
        )


def test_kronos_assets_client_bootstrap_auto_resolves_revisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_bytes = {"LICENSE": b"ok"}
    monkeypatch.setattr(KronosAssetsClient, "_FILES", {"LICENSE": hashlib.sha256(b"ok").hexdigest()})

    resolved_model_sha = "b" * 40
    resolved_tok_sha = "c" * 40
    queried: list[str] = []

    class _FakeInfo:
        def __init__(self, sha: str) -> None:
            self.sha = sha

    class _FakeHfApi:
        def model_info(self, repo: str) -> _FakeInfo:
            queried.append(repo)
            return _FakeInfo(resolved_model_sha if repo == MODEL_NAME else resolved_tok_sha)

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    fake_hf.snapshot_download = lambda repo, revision, allow_patterns: str(tmp_path / repo.replace("/", "_") / revision)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=file_bytes["LICENSE"]))
    with httpx.Client(transport=transport) as http:
        model_path, tokenizer_path = KronosAssetsClient.bootstrap(
            tmp_path / ".upstream",
            None,
            "   ",
            model_name=MODEL_NAME,
            http=http,
        )

    assert queried == [MODEL_NAME, KronosAssetsClient.TOKENIZER]
    assert model_path == tmp_path / "test-org_Kronos-test" / resolved_model_sha
    assert tokenizer_path == tmp_path / "NeoQuasar_Kronos-Tokenizer-base" / resolved_tok_sha


def test_kronos_assets_client_resolve_revision_rejects_invalid_remote_sha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeHfApi:
        def model_info(self, _repo: str) -> object:
            return type("_Info", (), {"sha": None})()

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    with pytest.raises(ValueError, match="无法自动解析 Hugging Face 仓库"):
        KronosAssetsClient.resolve_revision(MODEL_NAME, None)


def test_kronos_assets_client_bootstrap_uses_httpx_and_verifies_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_bytes = {
        "model/__init__.py": b"init-bytes",
        "model/kronos.py": b"kronos-bytes",
    }
    digests = {name: hashlib.sha256(content).hexdigest() for name, content in file_bytes.items()}
    monkeypatch.setattr(KronosAssetsClient, "_FILES", digests)

    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        prefix = f"https://raw.githubusercontent.com/shiyu-coder/Kronos/{KronosAssetsClient.UPSTREAM}/"
        assert str(request.url).startswith(prefix)
        rel = str(request.url).removeprefix(prefix)
        requested.append(rel)
        return httpx.Response(200, content=file_bytes[rel])

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.snapshot_download = lambda repo, revision, allow_patterns: str(tmp_path / repo.replace("/", "_") / revision)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    source_dir = tmp_path / ".upstream"
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        model_path, tokenizer_path = KronosAssetsClient.bootstrap(
            source_dir,
            MODEL_REVISION,
            KronosAssetsClient.TOKENIZER_REVISION,
            model_name=MODEL_NAME,
            http=http,
        )

    assert requested == ["model/__init__.py", "model/kronos.py"]
    assert (source_dir / "model" / "__init__.py").read_bytes() == b"init-bytes"
    assert (source_dir / "model" / "kronos.py").read_bytes() == b"kronos-bytes"
    assert model_path == tmp_path / "test-org_Kronos-test" / MODEL_REVISION
    assert tokenizer_path == tmp_path / "NeoQuasar_Kronos-Tokenizer-base" / KronosAssetsClient.TOKENIZER_REVISION

    requested.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        KronosAssetsClient.bootstrap(
            source_dir,
            MODEL_REVISION,
            KronosAssetsClient.TOKENIZER_REVISION,
            model_name=MODEL_NAME,
            http=http,
        )
    assert requested == []


def test_kronos_assets_client_bootstrap_rejects_corrupted_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(KronosAssetsClient, "_FILES", {"LICENSE": hashlib.sha256(b"expected").hexdigest()})
    fake_hf = ModuleType("huggingface_hub")
    fake_hf.snapshot_download = lambda repo, revision, allow_patterns: str(tmp_path / repo)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"tampered")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(ValueError, match="Kronos 上游源码校验失败：LICENSE"):
            KronosAssetsClient.bootstrap(
                tmp_path / ".upstream",
                MODEL_REVISION,
                KronosAssetsClient.TOKENIZER_REVISION,
                model_name=MODEL_NAME,
                http=http,
            )


def test_kronos_agent_manifest_and_checksum_verification(tmp_path: Path) -> None:
    model_dir = tmp_path / "exported_model"
    (model_dir / "pretrained").mkdir(parents=True)
    (model_dir / "tokenizer").mkdir(parents=True)
    (model_dir / "checkpoint").mkdir(parents=True)
    manifest = {
        "run_id": "kronos_test_01",
        "assets": {"model": "/orig/model", "tokenizer": "/orig/tokenizer"},
        "checkpoint": "checkpoint",
    }
    (model_dir / KronosAgent.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    (model_dir / "pretrained" / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer" / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "checkpoint" / "config.json").write_text("{}", encoding="utf-8")

    files = {
        str(file.relative_to(model_dir)): KronosAgent.sha256_file(file)
        for file in sorted(model_dir.rglob("*"))
        if file.is_file()
    }
    (model_dir / KronosAgent.CHECKSUM_NAME).write_text(json.dumps(files), encoding="utf-8")

    loaded = KronosAgent.load_manifest(model_dir, exported=True)
    assert loaded["run_id"] == "kronos_test_01"
    assets, checkpoint = KronosAgent.resolve_artifact_assets(model_dir, loaded)
    assert assets["model"] == str(model_dir / "pretrained")
    assert assets["tokenizer"] == str(model_dir / "tokenizer")
    assert checkpoint == model_dir / "checkpoint"


def test_kronos_fit_calibration_and_net_return_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    entry = KronosAgent.fit_calibration_entry(
        predicted_returns=np.array([0.002, 0.004, 0.006, 0.008, 0.01]),
        actual_returns=np.array([0.001, 0.003, 0.005, 0.007, 0.009]),
        confidence_level=0.9,
        steps=1,
        trained_until=now - timedelta(days=2),
        calibrated_until=now - timedelta(days=1),
    )

    model_dir = tmp_path / "model_pkg"
    (model_dir / "pretrained").mkdir(parents=True)
    (model_dir / "tokenizer").mkdir(parents=True)
    manifest = {
        "run_id": "kronos_run_42",
        "product_code": "SGE-Au99.99",
        "freq": "day",
        "context_length": 16,
        "calibrated_until": (now - timedelta(days=1)).isoformat(),
        "assets": {"model": str(model_dir / "pretrained"), "tokenizer": str(model_dir / "tokenizer")},
        "horizons": {"1d": entry},
    }
    KronosAgent.save_artifact(model_dir, manifest=manifest)

    bars = [
        KLineBar(
            product_code="SGE-Au99.99",
            interval="day",
            source="sge_daily",
            bar_time=now - timedelta(days=20 - i),
            trade_date=(now - timedelta(days=20 - i)).date().isoformat(),
            open_price=600.0 + i,
            high_price=602.0 + i,
            low_price=599.0 + i,
            close_price=601.0 + i,
            volume=100.0,
            turnover=60000.0,
            collected_at=now - timedelta(days=20 - i),
            available_at=now - timedelta(days=20 - i),
        )
        for i in range(18)
    ]

    agent = KronosAgent.from_model_dir(
        model_dir,
        source=tmp_path / ".upstream",
        device="cpu",
        kline_loader=lambda product, freq, as_of, limit: bars[-limit:],
    )
    monkeypatch.setattr(
        KronosAgent,
        "forecast_klines",
        lambda self, values, history, future, *, seed=42, sample_count=8: [
            KronosPredictedBar(
                bar_time=future[-1],
                open_price=620.0,
                high_price=625.0,
                low_price=619.0,
                close_price=624.0,
                volume=120.0,
            )
        ],
    )

    info = agent.get_model_info()
    assert info["backend"] == "kronos"
    assert info["run_id"] == "kronos_run_42"
    assert info["product_code"] == "SGE-Au99.99"
    assert info["freq"] == "day"
    assert info["horizons"] == ["1d"]
    assert info["production_approved"] is False

    features = FeatureSet(quote_id="q-kronos-1", as_of=now, spread_pct=0.002, realized_volatility=0.01)
    pred = agent.predict(features, HoldingPeriod.D1)
    assert isinstance(pred, ModelPrediction)
    assert pred.model_version == "kronos_run_42"
    assert pred.is_calibrated is True
    assert pred.horizon == HoldingPeriod.D1
    assert pred.expected_net_return > 0


def test_mapped_kronos_model_uses_unbounded_precomputed_table_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证预计算表超过 256 条时不发生驱逐、不回退在线推理，并在缺失时显式报错。"""
    agent = KronosAgent(is_enabled=False, kline_loader=None)

    def _forbid_predict(*_args: object, **_kwargs: object) -> ModelPrediction:
        raise AssertionError("影子回测不应回退到 KronosAgent.predict")

    monkeypatch.setattr(agent, "predict", _forbid_predict)

    base = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    precomputed: dict[tuple[int, HoldingPeriod], ModelPrediction] = {}
    total_steps = 200
    for step in range(total_steps):
        ts = base + timedelta(hours=step)
        epoch = round(ts.timestamp())
        for horizon in (HoldingPeriod.D1, HoldingPeriod.W1):
            precomputed[(epoch, horizon)] = ModelPrediction(
                model_version="kronos_test",
                is_calibrated=True,
                horizon=horizon,
                expected_net_return=round(0.001 + step * 1e-5, 6),
                net_return_lcb=0.0005,
                win_probability=0.65,
                uncertainty=0.001,
                feature_importance={"kronos_kline_path": 1.0},
            )

    # 200 * 2 = 400 > KronosAgent._MAX_CACHE_SIZE (256)
    assert len(precomputed) > KronosAgent._MAX_CACHE_SIZE
    mapped_model = _MappedModel(
        agent,
        {HoldingPeriod.W1: HoldingPeriod.W1, HoldingPeriod.D1: HoldingPeriod.D1},
        precomputed,
    )

    # 早段（第 0 步）与尾段（第 199 步）均直接命中预计算表
    for step in (0, 1, total_steps - 1):
        ts = base + timedelta(hours=step)
        features = FeatureSet(quote_id=f"q-{step}", as_of=ts, spread_pct=0.002, realized_volatility=0.01)
        for horizon in (HoldingPeriod.W1, HoldingPeriod.D1):
            pred = mapped_model.predict(features, horizon)
            assert pred.horizon == horizon
            assert pred.expected_net_return == round(0.001 + step * 1e-5, 6)

    # 未预计算的时点必须显式报错，禁止回退在线推理
    missing = FeatureSet(
        quote_id="q-missing",
        as_of=base + timedelta(hours=total_steps + 5),
        spread_pct=0.002,
        realized_volatility=0.01,
    )
    with pytest.raises(KronosDatasetError, match="影子回测缺少预计算预测"):
        mapped_model.predict(missing, HoldingPeriod.W1)


def test_kronos_agent_load_is_thread_safe_double_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证并发调用 _load 时双重检查锁定仅加载一次权重并完整发布属性。"""
    source_dir = tmp_path / ".upstream"
    model_dir = tmp_path / "pretrained"
    tokenizer_dir = tmp_path / "tokenizer"
    for directory in (model_dir, tokenizer_dir):
        directory.mkdir(parents=True)
        (directory / "config.json").write_text("{}", encoding="utf-8")
        (directory / "model.safetensors").write_bytes(b"weights")

    load_calls = 0
    entered = threading.Barrier(4)

    class _FakeModule:
        def eval(self) -> None:
            return None

        def requires_grad_(self, _flag: bool) -> None:
            return None

    class _FakePredictor:
        def __init__(self, model: _FakeModule, tokenizer: _FakeModule, *, device: str, max_context: int) -> None:
            self.model = model
            self.tokenizer = tokenizer
            self.device = device
            self.max_context = max_context

    class _FakeModelClass:
        @staticmethod
        def from_pretrained(_path: str, *, local_files_only: bool) -> _FakeModule:
            nonlocal load_calls
            assert local_files_only is True
            load_calls += 1
            time.sleep(0.02)
            return _FakeModule()

    fake_upstream = ModuleType("model")
    fake_upstream.Kronos = _FakeModelClass  # type: ignore[attr-defined]
    fake_upstream.KronosTokenizer = _FakeModelClass  # type: ignore[attr-defined]
    fake_upstream.KronosPredictor = _FakePredictor  # type: ignore[attr-defined]

    fake_kronos_mod = ModuleType("model.kronos")
    fake_kronos_mod.calc_time_stamps = lambda series: series  # type: ignore[attr-defined]
    fake_torch = ModuleType("torch")

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "model", fake_upstream)
    monkeypatch.setitem(sys.modules, "model.kronos", fake_kronos_mod)
    monkeypatch.setattr(KronosAgent, "_load_source", classmethod(lambda cls, src: fake_upstream))

    agent = KronosAgent(
        is_enabled=True,
        source=source_dir,
        model_path=model_dir,
        tokenizer_path=tokenizer_dir,
        device="cpu",
    )

    def _worker() -> None:
        entered.wait()
        agent._load()
        assert agent._predictor is not None
        assert agent._torch is fake_torch
        assert agent._time_features is fake_kronos_mod.calc_time_stamps
        assert agent._resolved_device == "cpu"

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_worker) for _ in range(4)]
        for fut in futures:
            fut.result()

    # Kronos 与 KronosTokenizer 各调用一次 from_pretrained
    assert load_calls == 2


def test_kronos_agent_prediction_cache_is_thread_safe() -> None:
    """验证多线程并发读写与 LRU 淘汰 _prediction_cache 不发生异常且遵守容量上限。"""
    agent = KronosAgent(is_enabled=False)
    base = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)

    def _make_pred(idx: int) -> ModelPrediction:
        return ModelPrediction(
            model_version="kronos_test",
            is_calibrated=True,
            horizon=HoldingPeriod.D1,
            expected_net_return=round(0.001 + idx * 1e-6, 6),
            net_return_lcb=0.0005,
            win_probability=0.6,
            uncertainty=0.001,
            feature_importance={"kronos_kline_path": 1.0},
        )

    # 预先写入一批缓存供并发 predict 命中
    for i in range(64):
        agent.cache_prediction(base + timedelta(minutes=i), HoldingPeriod.D1, _make_pred(i))

    def _writer(worker_id: int) -> None:
        for i in range(200):
            ts = base + timedelta(minutes=worker_id * 1000 + i)
            agent.cache_prediction(ts, HoldingPeriod.D1, _make_pred(i))

    def _reader() -> None:
        for i in range(200):
            ts = base + timedelta(minutes=i % 64)
            features = FeatureSet(quote_id=f"q-{i}", as_of=ts, spread_pct=0.002, realized_volatility=0.01)
            try:
                pred = agent.predict(features, HoldingPeriod.D1)
                assert pred.horizon == HoldingPeriod.D1
            except KronosDatasetError:
                # 若条目已被并发 LRU 淘汰，predict 会继续检查 manifest 并抛出业务异常，不应出现容器并发错误
                pass

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_writer, idx) for idx in range(4)] + [pool.submit(_reader) for _ in range(2)]
        for fut in futures:
            fut.result()

    assert len(agent._prediction_cache) <= KronosAgent._MAX_CACHE_SIZE


def _make_fake_finetune_env(
    *,
    fail_on_train_step: bool = False,
) -> tuple[KronosAgent, list[list[int]], list[str]]:
    """构造用于测试 KronosAgent.finetune 的轻量级桩对象。"""
    from contextlib import nullcontext
    from types import SimpleNamespace

    seen_epochs: list[list[int]] = []
    mode_events: list[str] = []

    class _FakeLoss:
        def __init__(self, value: float) -> None:
            self._value = value

        def backward(self) -> None:
            if fail_on_train_step:
                raise RuntimeError("模拟反向传播异常")

        def detach(self) -> _FakeLoss:
            return self

        def cpu(self) -> float:
            return self._value

    class _FakeOptimizer:
        def zero_grad(self) -> None:
            return None

        def step(self) -> None:
            return None

    class _FakeModel:
        def __init__(self) -> None:
            self.is_training = False
            self.head = SimpleNamespace(
                compute_loss=lambda *_args: (_FakeLoss(0.25), None, None),
            )

        def parameters(self) -> list[object]:
            return []

        def train(self, mode: bool = True) -> None:
            self.is_training = mode
            mode_events.append("train" if mode else "val")
            if mode:
                seen_epochs.append([])

        def eval(self) -> None:
            self.is_training = False
            mode_events.append("eval")

        def __call__(self, coarse: np.ndarray, fine: np.ndarray, _stamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return coarse, fine

        def save_pretrained(self, output: str) -> None:
            Path(output).mkdir(parents=True, exist_ok=True)

    model = _FakeModel()

    def _time_features(series: object) -> object:
        first_ts = series.iloc[0]  # type: ignore[attr-defined]
        if model.is_training:
            seen_epochs[-1].append(int(first_ts.day))
        arr = np.zeros((len(series), 1), dtype=np.float32)  # type: ignore[arg-type]
        return SimpleNamespace(to_numpy=lambda: arr)

    fake_torch = SimpleNamespace(
        float32=np.float32,
        optim=SimpleNamespace(AdamW=lambda _params, lr, weight_decay=0.01: _FakeOptimizer()),
        random=SimpleNamespace(fork_rng=lambda devices: nullcontext()),
        manual_seed=lambda _seed: None,
        as_tensor=lambda arr, device=None, dtype=None: np.asarray(arr, dtype=dtype or np.float32),
        no_grad=lambda: nullcontext(),
        set_grad_enabled=lambda _flag: nullcontext(),
        nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=lambda _params, _max: None)),
    )

    agent = KronosAgent(is_enabled=True, device="cpu")
    agent._torch = fake_torch
    agent._predictor = SimpleNamespace(
        model=model,
        tokenizer=SimpleNamespace(encode=lambda tensor, half=True: (tensor, tensor)),
        device="cpu",
    )
    agent._time_features = _time_features
    agent._load = lambda: None  # type: ignore[method-assign]
    return agent, seen_epochs, mode_events


def _make_finetune_samples(count: int, length: int) -> list[tuple[list[list[float]], list[datetime]]]:
    """生成带可区分日期标记的微调样本。"""
    samples: list[tuple[list[list[float]], list[datetime]]] = []
    for idx in range(count):
        start = datetime(2026, 1, idx + 1, 0, 0, tzinfo=UTC)
        values = [[float(idx + step + 1), float(idx + step + 2)] for step in range(length)]
        timestamps = [start + timedelta(hours=step) for step in range(length)]
        samples.append((values, timestamps))
    return samples


def test_kronos_finetune_validates_pred_steps_and_sample_length(tmp_path: Path) -> None:
    """验证 pred_steps <= 0 或样本长度不大于 pred_steps 时在加载前显式报错。"""
    agent = KronosAgent(is_enabled=True, device="cpu")
    agent._load = lambda: (_ for _ in ()).throw(AssertionError("校验失败前不应调用 _load"))  # type: ignore[method-assign]
    train = _make_finetune_samples(2, 4)
    val = _make_finetune_samples(2, 4)

    with pytest.raises(KronosDatasetError, match="预测步数必须大于 0"):
        agent.finetune(train, val, output=tmp_path / "ckpt", pred_steps=0, epochs=1)

    with pytest.raises(KronosDatasetError, match="预测步数必须大于 0"):
        agent.finetune(train, val, output=tmp_path / "ckpt", pred_steps=-2, epochs=1)

    with pytest.raises(KronosDatasetError, match="样本长度必须大于预测步数"):
        agent.finetune(train, val, output=tmp_path / "ckpt", pred_steps=4, epochs=1)


def test_kronos_finetune_validates_hyperparams_and_lora_config(tmp_path: Path) -> None:
    """验证微调超参与 LoRA 参数校验失败时统一抛出 KronosTrainingError。"""
    agent = KronosAgent(is_enabled=True, device="cpu")
    agent._load = lambda: (_ for _ in ()).throw(AssertionError("校验失败前不应调用 _load"))  # type: ignore[method-assign]
    train = _make_finetune_samples(2, 4)
    val = _make_finetune_samples(2, 4)

    with pytest.raises(KronosTrainingError, match="批大小或权重衰减参数无效"):
        agent.finetune(train, val, output=tmp_path / "ckpt", pred_steps=1, epochs=1, batch_size=0)

    with pytest.raises(KronosTrainingError, match="批大小或权重衰减参数无效"):
        agent.finetune(train, val, output=tmp_path / "ckpt", pred_steps=1, epochs=1, weight_decay=-0.1)

    with pytest.raises(KronosTrainingError, match="梯度裁剪阈值必须为有限正数"):
        agent.finetune(train, val, output=tmp_path / "ckpt", pred_steps=1, epochs=1, grad_clip=0.0)

    with pytest.raises(KronosTrainingError, match="LoRA 秩（rank）必须为正整数"):
        agent.finetune(train, val, output=tmp_path / "ckpt", pred_steps=1, epochs=1, use_lora=True, lora_rank=0)

    with pytest.raises(KronosTrainingError, match="LoRA 缩放系数（alpha）必须为有限正数"):
        agent.finetune(train, val, output=tmp_path / "ckpt", pred_steps=1, epochs=1, use_lora=True, lora_alpha=0.0)

    with pytest.raises(KronosTrainingError, match="LoRA Dropout 必须在"):
        agent.finetune(train, val, output=tmp_path / "ckpt", pred_steps=1, epochs=1, use_lora=True, lora_dropout=1.0)


def test_kronos_finetune_shuffles_across_epochs_and_restores_eval_on_error(tmp_path: Path) -> None:
    """验证多轮微调不会重置随机种子，且异常中断时仍会恢复模型为 eval() 模式。"""
    train = _make_finetune_samples(8, 5)
    val = _make_finetune_samples(2, 5)

    agent, seen_epochs, mode_events = _make_fake_finetune_env(fail_on_train_step=False)
    summary = agent.finetune(
        train,
        val,
        output=tmp_path / "ckpt",
        pred_steps=2,
        epochs=3,
        seed=42,
    )
    assert summary.sample_count == 8
    assert summary.best_val_loss == 0.25
    assert len(seen_epochs) == 3
    assert seen_epochs[0] != seen_epochs[1] or seen_epochs[1] != seen_epochs[2]
    assert mode_events[-1] == "eval"

    failing_agent, _seen, failing_modes = _make_fake_finetune_env(fail_on_train_step=True)
    with pytest.raises(RuntimeError, match="模拟反向传播异常"):
        failing_agent.finetune(
            train,
            val,
            output=tmp_path / "ckpt_fail",
            pred_steps=2,
            epochs=2,
            seed=42,
        )
    assert failing_modes[-1] == "eval"
    assert failing_agent._predictor.model.is_training is False


def test_kronos_agent_to_utc_handles_naive_and_aware_timestamps_consistently(tmp_path: Path) -> None:
    """验证 fit_calibration_entry、forecast_klines 与 finetune 对朴素时间统一按 UTC 解释且正确转换带时区时间。"""
    from contextlib import nullcontext
    from types import SimpleNamespace

    import pandas as pd

    tz_plus_8 = timezone(timedelta(hours=8))
    naive_train = datetime(2026, 6, 1, 8, 0)
    aware_calib = datetime(2026, 6, 2, 16, 0, tzinfo=tz_plus_8)

    entry = KronosAgent.fit_calibration_entry(
        predicted_returns=np.array([0.002, 0.004, 0.006]),
        actual_returns=np.array([0.001, 0.003, 0.005]),
        confidence_level=0.9,
        steps=1,
        trained_until=naive_train,
        calibrated_until=aware_calib,
    )
    assert entry["trained_until"] == "2026-06-01T08:00:00+00:00"
    assert entry["calibrated_until"] == "2026-06-02T08:00:00+00:00"

    captured_forecast: list[tuple[list[pd.Timestamp], list[pd.Timestamp]]] = []

    class _FakeForecastPredictor:
        def predict(
            self,
            _frame: object,
            hist_series: pd.Series,
            fut_series: pd.Series,
            *,
            pred_len: int,
            sample_count: int,
            verbose: bool,
        ) -> pd.DataFrame:
            assert pred_len == 1
            assert sample_count == 2
            assert verbose is False
            captured_forecast.append((list(hist_series), list(fut_series)))
            return pd.DataFrame({"open": [600.0], "high": [602.0], "low": [599.0], "close": [601.0], "volume": [10.0]})

    forecast_agent = KronosAgent(is_enabled=True, device="cpu")
    forecast_agent._torch = SimpleNamespace(
        inference_mode=lambda: nullcontext(),
        random=SimpleNamespace(fork_rng=lambda devices: nullcontext()),
        manual_seed=lambda _seed: None,
    )
    forecast_agent._predictor = _FakeForecastPredictor()
    forecast_agent._load = lambda: None  # type: ignore[method-assign]

    bars = forecast_agent.forecast_klines(
        values=[[600.0, 602.0, 599.0, 601.0, 10.0, 6000.0], [601.0, 603.0, 600.0, 602.0, 12.0, 7200.0]],
        history=[datetime(2026, 6, 1, 8, 0), datetime(2026, 6, 1, 17, 0, tzinfo=tz_plus_8)],
        future=[datetime(2026, 6, 2, 8, 0)],
        sample_count=2,
    )
    assert captured_forecast == [
        (
            [pd.Timestamp("2026-06-01 08:00:00"), pd.Timestamp("2026-06-01 09:00:00")],
            [pd.Timestamp("2026-06-02 08:00:00")],
        )
    ]
    assert bars[0].bar_time == datetime(2026, 6, 2, 8, 0, tzinfo=UTC)

    finetune_agent, _seen, _modes = _make_fake_finetune_env(fail_on_train_step=False)
    captured_finetune: list[list[pd.Timestamp]] = []

    def _capture_time_features(series: pd.Series) -> object:
        captured_finetune.append(list(series))
        arr = np.zeros((len(series), 1), dtype=np.float32)
        return SimpleNamespace(to_numpy=lambda: arr)

    finetune_agent._time_features = _capture_time_features
    sample_values = [[float(step + 1), float(step + 2)] for step in range(3)]
    sample_timestamps = [
        datetime(2026, 6, 1, 8, 0),
        datetime(2026, 6, 1, 17, 0, tzinfo=tz_plus_8),
        datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
    ]
    finetune_agent.finetune(
        [(sample_values, sample_timestamps)],
        [(sample_values, sample_timestamps)],
        output=tmp_path / "ckpt_tz",
        pred_steps=1,
        epochs=1,
    )
    expected_series = [
        pd.Timestamp("2026-06-01 08:00:00"),
        pd.Timestamp("2026-06-01 09:00:00"),
        pd.Timestamp("2026-06-01 10:00:00"),
    ]
    assert captured_finetune == [expected_series, expected_series]
