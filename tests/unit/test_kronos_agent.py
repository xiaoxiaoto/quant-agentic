"""KronosAssetsClient 与 KronosAgent 契约一致性单元测试。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from src.agents.kronos import KronosAgent
from src.clients.kronos_assets import KronosAssetsClient
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.kronos import KronosCalibratedForecast
from src.contracts.enums.trading import HoldingPeriod


def _sample_fit(*, proxy: bool = False, eligible: bool = True) -> dict[str, Any]:
    return {
        "sample_count": 20,
        "eligible": eligible,
        "proxy": proxy,
        "intercept": 0.002,
        "coefficient": 0.8,
        "residuals": [-0.005, -0.001, 0.001, 0.004],
        "residual_std": 0.003,
        "q10": -0.004,
    }


def test_kronos_agent_removes_asset_download_and_manifest_responsibilities() -> None:
    for removed in ("bootstrap", "sha256_file", "load_manifest", "resolve_artifact_assets"):
        assert not hasattr(KronosAgent, removed)
    assert hasattr(KronosAssetsClient, "bootstrap")
    assert hasattr(KronosAssetsClient, "sha256_file")
    assert hasattr(KronosAssetsClient, "load_manifest")
    assert hasattr(KronosAssetsClient, "resolve_artifact_assets")


def test_kronos_assets_client_bootstrap_rejects_short_revision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="完整提交 SHA"):
        KronosAssetsClient.bootstrap(tmp_path / ".upstream", "short-sha", KronosAssetsClient.TOKENIZER_REVISION)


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
            KronosAssetsClient.MODEL_REVISION,
            KronosAssetsClient.TOKENIZER_REVISION,
            http=http,
        )

    assert requested == ["model/__init__.py", "model/kronos.py"]
    assert (source_dir / "model" / "__init__.py").read_bytes() == b"init-bytes"
    assert (source_dir / "model" / "kronos.py").read_bytes() == b"kronos-bytes"
    assert model_path == tmp_path / "NeoQuasar_Kronos-small" / KronosAssetsClient.MODEL_REVISION
    assert tokenizer_path == tmp_path / "NeoQuasar_Kronos-Tokenizer-base" / KronosAssetsClient.TOKENIZER_REVISION

    # 本地源码已通过校验时不再重复发起 HTTP 请求
    requested.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        KronosAssetsClient.bootstrap(
            source_dir,
            KronosAssetsClient.MODEL_REVISION,
            KronosAssetsClient.TOKENIZER_REVISION,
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
                KronosAssetsClient.MODEL_REVISION,
                KronosAssetsClient.TOKENIZER_REVISION,
                http=http,
            )


def test_kronos_assets_client_manifest_and_checksum_verification(tmp_path: Path) -> None:
    model_dir = tmp_path / "exported_model"
    (model_dir / "pretrained").mkdir(parents=True)
    (model_dir / "tokenizer").mkdir(parents=True)
    (model_dir / "checkpoint").mkdir(parents=True)
    manifest = {
        "run_id": "kronos_test_01",
        "assets": {"model": "/orig/model", "tokenizer": "/orig/tokenizer"},
        "checkpoint": "checkpoint",
    }
    (model_dir / KronosAssetsClient.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    (model_dir / "pretrained" / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer" / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "checkpoint" / "config.json").write_text("{}", encoding="utf-8")

    files = {
        str(file.relative_to(model_dir)): KronosAssetsClient.sha256_file(file)
        for file in sorted(model_dir.rglob("*"))
        if file.is_file()
    }
    (model_dir / KronosAssetsClient.CHECKSUM_NAME).write_text(json.dumps(files), encoding="utf-8")

    loaded = KronosAssetsClient.load_manifest(model_dir, exported=True)
    assert loaded["run_id"] == "kronos_test_01"
    assets, checkpoint = KronosAssetsClient.resolve_artifact_assets(model_dir, loaded)
    assert assets["model"] == str(model_dir / "pretrained")
    assert assets["tokenizer"] == str(model_dir / "tokenizer")
    assert checkpoint == model_dir / "checkpoint"


def test_kronos_calibrate_forecast_returns_strongly_typed_model() -> None:
    calibrated = KronosAgent.calibrate_forecast([600.0, 606.0], _sample_fit(proxy=False), "kronos_run_1")
    assert isinstance(calibrated, KronosCalibratedForecast)
    assert isinstance(calibrated.prediction, ModelPrediction)
    assert calibrated.prediction.model_version == "kronos_run_1"
    assert calibrated.prediction.is_calibrated is True
    assert calibrated.prediction.horizon == HoldingPeriod.D1
    assert calibrated.close_forecast == [600.0, 606.0]
    assert calibrated.is_proxy is False

    payload = calibrated.to_signal_payload()
    assert payload["model_version"] == "kronos_run_1"
    assert payload["net_return_lcb"] == calibrated.prediction.net_return_lcb
    assert payload["close_forecast"] == [600.0, 606.0]
    assert payload["is_proxy"] is False

    assert KronosAgent.calibrate_forecast([600.0, 606.0], _sample_fit(eligible=False), "kronos_run_1") is None


def test_kronos_from_model_dir_predict_and_model_info(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "model_pkg"
    (model_dir / "pretrained").mkdir(parents=True)
    (model_dir / "tokenizer").mkdir(parents=True)
    (model_dir / "checkpoint").mkdir(parents=True)
    manifest = {
        "run_id": "kronos_run_42",
        "upstream": KronosAssetsClient.UPSTREAM,
        "assets": {"model": "/unused", "tokenizer": "/unused"},
        "checkpoint": "checkpoint",
        "calibrated_until": "2024-11-29",
        "eligible_candidate": True,
        "horizon": "1d",
        "bank_calibration": _sample_fit(proxy=False),
        "proxy_calibration": _sample_fit(proxy=True),
    }
    (model_dir / KronosAssetsClient.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    captured: dict[str, Any] = {}

    def fake_init(
        self: KronosAgent,
        source: str | Path,
        model: str | Path,
        tokenizer: str | Path,
        *,
        device: str = "cpu",
        model_dir: str | Path | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self._source = Path(source)
        self._model_path = Path(model)
        self._tokenizer_path = Path(tokenizer)
        self._device = device
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._manifest = manifest
        captured["model"] = Path(model)
        captured["tokenizer"] = Path(tokenizer)

    monkeypatch.setattr(KronosAgent, "__init__", fake_init)
    monkeypatch.setattr(KronosAgent, "forecast", lambda self, values, history, future, seed: [600.0, 606.0])

    agent = KronosAgent.from_model_dir(model_dir, source=tmp_path / ".upstream", device="cpu")
    assert captured["model"] == model_dir / "checkpoint"
    assert captured["tokenizer"] == model_dir / "tokenizer"

    info = agent.get_model_info()
    assert info["model_version"] == "kronos_v1"
    assert info["run_id"] == "kronos_run_42"
    assert info["model_dir"] == str(model_dir)
    assert info["calibrated_until"] == "2024-11-29"
    assert info["eligible_candidate"] is True
    assert info["production_approved"] is False

    pred = agent.predict([[600.0] * 6], ["2024-12-01"], ["2024-12-02", "2024-12-03"], seed=42)
    assert isinstance(pred, ModelPrediction)
    assert pred.model_version == "kronos_run_42"
    assert pred.is_calibrated is True
    assert pred.horizon == HoldingPeriod.D1
