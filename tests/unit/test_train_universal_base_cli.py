"""UniversalBaseTrainCommand 命令行参数解析、时区校验与标准输出隔离单元测试。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.apps.clis.train_universal_base import UniversalBaseTrainCommand
from src.configs.settings import Settings
from src.contracts.schemas.universal_base import (
    UniversalBaseTrainReport,
    UniversalBaseTrainRequest,
)


def test_build_parser_defaults_and_overrides() -> None:
    """参数解析器应正确提供默认值并支持覆盖各项超参。"""
    parser = UniversalBaseTrainCommand.build_parser()

    default_args = parser.parse_args(["--cutoff", "2026-06-01T00:00:00+00:00"])
    assert default_args.cutoff == "2026-06-01T00:00:00+00:00"
    assert default_args.products == ["WG-XAUUSD", "SGE-Au99.99", "CMBC-JCJ"]
    assert default_args.intervals == ["day", "m60", "m15"]
    assert default_args.families == ["timesfm", "kronos"]
    assert default_args.forecast_steps == 5
    assert default_args.timesfm_context == 128
    assert default_args.kronos_context == 128
    assert default_args.epochs == 3
    assert default_args.lora_rank == 16

    custom_args = parser.parse_args(
        [
            "--cutoff",
            "2026-05-01T08:00:00+08:00",
            "--products",
            "SGE-Au99.99",
            "--intervals",
            "day",
            "m60",
            "--families",
            "timesfm",
            "--forecast-steps",
            "7",
            "--epochs",
            "2",
            "--lr",
            "0.0005",
            "--batch-size",
            "8",
            "--lora-rank",
            "8",
            "--lora-alpha",
            "16.0",
            "--lora-dropout",
            "0.1",
            "--seed",
            "99",
        ]
    )
    assert custom_args.products == ["SGE-Au99.99"]
    assert custom_args.intervals == ["day", "m60"]
    assert custom_args.families == ["timesfm"]
    assert custom_args.forecast_steps == 7
    assert custom_args.epochs == 2
    assert custom_args.lr == pytest.approx(5e-4)
    assert custom_args.batch_size == 8
    assert custom_args.lora_rank == 8
    assert custom_args.lora_alpha == pytest.approx(16.0)
    assert custom_args.lora_dropout == pytest.approx(0.1)
    assert custom_args.seed == 99

    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_run_rejects_naive_cutoff_without_timezone(capsys: pytest.CaptureFixture[str]) -> None:
    """未携带时区的 --cutoff 应向 stderr 输出结构化 JSON 错误并返回退出码 2。"""
    exit_code = UniversalBaseTrainCommand.run(["--cutoff", "2026-06-01T00:00:00"])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    err_payload = json.loads(captured.err)
    assert "error" in err_payload
    assert "timezone" in err_payload["error"]


def test_run_isolates_upstream_stdout_and_outputs_valid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI 应通过离线装配构造训练器（不构造 RuntimeDependencies）并将上游 stdout 重定向至 stderr。"""
    captured_requests: list[UniversalBaseTrainRequest] = []

    class _FakeTrainer:
        def train_and_register(self, request: UniversalBaseTrainRequest) -> UniversalBaseTrainReport:
            print("NOISY_TRAINING_STDOUT")
            captured_requests.append(request)
            return UniversalBaseTrainReport(
                entries=[],
                series_bars={"SGE-Au99.99:day": 120},
                data_cutoff_at=request.data_cutoff_at,
            )

    def _fake_build_trainer(cls: type[UniversalBaseTrainCommand], resolved: Settings) -> _FakeTrainer:
        del cls, resolved
        print("NOISY_MODEL_LOAD_STDOUT")
        return _FakeTrainer()

    def _forbid_runtime(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("离线补训 CLI 不得依赖 RuntimeDependencies")

    monkeypatch.setattr("src.runtime.dependencies.RuntimeDependencies", _forbid_runtime)
    monkeypatch.setattr(UniversalBaseTrainCommand, "_build_trainer", classmethod(_fake_build_trainer))

    settings = Settings(
        data_dir=str(tmp_path),
        timesfm_enabled=False,
        kronos_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
    )
    exit_code = UniversalBaseTrainCommand.run(
        [
            "--cutoff",
            "2026-06-01T00:00:00+00:00",
            "--products",
            "SGE-Au99.99",
            "--intervals",
            "day",
            "--families",
            "timesfm",
            "--epochs",
            "1",
        ],
        settings=settings,
    )

    assert exit_code == 0
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.products == ["SGE-Au99.99"]
    assert req.intervals == ["day"]
    assert req.families == ["timesfm"]
    assert req.epochs == 1
    assert req.data_cutoff_at == datetime(2026, 6, 1, 0, 0, tzinfo=UTC)

    captured = capsys.readouterr()
    assert "NOISY_MODEL_LOAD_STDOUT" not in captured.out
    assert "NOISY_TRAINING_STDOUT" not in captured.out
    assert "NOISY_MODEL_LOAD_STDOUT" in captured.err
    assert "NOISY_TRAINING_STDOUT" in captured.err

    payload = json.loads(captured.out)
    assert payload["entries"] == []
    assert payload["series_bars"] == {"SGE-Au99.99:day": 120}
    assert payload["data_cutoff_at"].startswith("2026-06-01T00:00:00")


def test_run_returns_structured_error_on_business_and_runtime_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """业务 ValueError 返回退出码 2，未预期运行时异常返回退出码 1，均向 stderr 输出结构化 JSON。"""
    settings = Settings(
        data_dir=str(tmp_path),
        timesfm_enabled=False,
        kronos_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
    )

    class _ValueErrorTrainer:
        def train_and_register(self, request: UniversalBaseTrainRequest) -> UniversalBaseTrainReport:
            raise ValueError("历史样本不足")

    monkeypatch.setattr(
        UniversalBaseTrainCommand,
        "_build_trainer",
        classmethod(lambda cls, _resolved: _ValueErrorTrainer()),
    )
    code_val = UniversalBaseTrainCommand.run(["--cutoff", "2026-06-01T00:00:00+00:00"], settings=settings)
    assert code_val == 2
    cap_val = capsys.readouterr()
    assert cap_val.out == ""
    assert json.loads(cap_val.err) == {"error": "历史样本不足"}

    class _CrashTrainer:
        def train_and_register(self, request: UniversalBaseTrainRequest) -> UniversalBaseTrainReport:
            raise RuntimeError("设备显存不足")

    monkeypatch.setattr(
        UniversalBaseTrainCommand,
        "_build_trainer",
        classmethod(lambda cls, _resolved: _CrashTrainer()),
    )
    code_err = UniversalBaseTrainCommand.run(["--cutoff", "2026-06-01T00:00:00+00:00"], settings=settings)
    assert code_err == 1
    cap_err = capsys.readouterr()
    assert cap_err.out == ""
    assert json.loads(cap_err.err) == {"error": "设备显存不足"}
