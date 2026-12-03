"""Kronos 多周期 K 线研究全链路与主流程接入集成测试（覆盖 Au99.99 与国际金价 WG-XAUUSD）。"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from src.agents.kronos import KronosAgent
from src.apps.clis.kronos_pipeline import KronosPipelineCommand
from src.configs.settings import Settings
from src.contracts.domains.feature import FeatureSet
from src.contracts.domains.kronos import KronosActiveAssets, KronosFinetuneSummary, KronosPredictedBar
from src.contracts.domains.market_bar import SGE_AU9999_PRODUCT, XAUUSD_PRODUCT, KLineBar
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.exceptions import KronosTrainingError
from src.contracts.schemas.kronos import (
    KronosBacktestRequest,
    KronosExportRequest,
    KronosForecastRequest,
    KronosFullPipelineRequest,
    KronosPrepareRequest,
    KronosTrainRequest,
)
from src.repositories.market_bar import MarketBarRepository
from src.runtime.dependencies import RuntimeDependencies


def _seed_klines(
    repo: MarketBarRepository,
    *,
    product_code: str,
    interval: str,
    source: str,
    count: int,
    base_price: float,
    step_delta: timedelta,
) -> None:
    start = datetime(2025, 1, 1, 8, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    for idx in range(count):
        ts = start + step_delta * idx
        close = base_price + idx * 0.6 + (idx % 5) * 0.25
        bars.append(
            KLineBar(
                product_code=product_code,
                interval=interval,
                source=source,  # type: ignore[arg-type]
                bar_time=ts,
                trade_date=ts.date().isoformat(),
                open_price=close - 0.3,
                high_price=close + 0.5,
                low_price=close - 0.6,
                close_price=close,
                volume=1000.0 + idx,
                turnover=(1000.0 + idx) * close,
                collected_at=ts,
                available_at=ts,
            )
        )
    repo.save_klines_with_counts({interval: bars})


def _mock_forecast_klines(
    _self: KronosAgent,
    values: list[list[float]],
    _history: list[datetime],
    future: list[datetime],
    *,
    seed: int = 42,
    sample_count: int = 8,
) -> list[KronosPredictedBar]:
    last_close = float(values[-1][3])
    bars: list[KronosPredictedBar] = []
    for idx, bar_time in enumerate(future, start=1):
        target_close = last_close * (1.0 + 0.002 * idx)
        bars.append(
            KronosPredictedBar(
                bar_time=bar_time,
                open_price=round(last_close, 4),
                high_price=round(target_close * 1.001, 4),
                low_price=round(last_close * 0.999, 4),
                close_price=round(target_close, 4),
                volume=1200.0,
            )
        )
    return bars


def _seed_fake_assets(runtime: RuntimeDependencies, root: Path) -> None:
    pretrained = root / "fake_pretrained"
    tokenizer = root / "fake_tokenizer"
    for directory in (pretrained, tokenizer):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text("{}", encoding="utf-8")
        (directory / "model.safetensors").write_bytes(b"weights")
    assets = KronosActiveAssets(
        source=str(root / "fake_upstream"),
        model=str(pretrained),
        tokenizer=str(tokenizer),
        model_name="test/Kronos",
    )
    runtime.kronos_pipeline._repo.save_active_assets(assets)
    assert runtime.kronos_pipeline._repo.get_active_assets() == assets


def test_kronos_au9999_full_pipeline_and_main_flow_predictor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(KronosAgent, "forecast_klines", _mock_forecast_klines)
    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=True,
    )
    bar_repo = MarketBarRepository(settings.database_path)
    _seed_klines(
        bar_repo,
        product_code=SGE_AU9999_PRODUCT,
        interval="day",
        source="sge_daily",
        count=100,
        base_price=580.0,
        step_delta=timedelta(days=1),
    )

    runtime = RuntimeDependencies(settings)
    _seed_fake_assets(runtime, tmp_path)

    backtest_req = KronosBacktestRequest(edge_threshold=0.0005)
    assert backtest_req.use_lcb_gate is False
    report = runtime.kronos_pipeline.run_full_pipeline(
        KronosFullPipelineRequest(
            prepare=KronosPrepareRequest(
                product_code=SGE_AU9999_PRODUCT,
                freq="day",
                context_length=16,
                horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
            ),
            train=KronosTrainRequest(
                experiment_name="au9999_day_test",
                n_splits=2,
                holdout_ratio=0.25,
            ),
            backtest=backtest_req,
            output_model_dir="models/kronos/v_au9999",
        )
    )
    assert report.prepare.manifest.product_code == SGE_AU9999_PRODUCT
    assert report.prepare.manifest.freq == "day"
    assert "1d" in report.backtest.horizon_metrics
    assert report.backtest.backtest_summary is not None
    assert report.backtest.backtest_summary.product_code == SGE_AU9999_PRODUCT
    assert report.export is not None
    assert report.export.verified is True

    # 验证导出模型可直接以 PREDICTOR_BACKEND=kronos 接入主流程 ModelPredictor
    live_settings = settings.model_copy(
        update={
            "predictor_backend": "kronos",
            "kronos_model_dir": report.export.output_model_dir,
        }
    )
    live_runtime = RuntimeDependencies(live_settings)
    assert live_runtime.model is not None
    assert live_runtime.model.get_model_info()["backend"] == "kronos"
    pred = live_runtime.predictor.predict(
        FeatureSet(
            quote_id="q-kronos-live",
            as_of=datetime(2025, 5, 1, 8, 0, tzinfo=UTC),
            spread_pct=0.002,
            realized_volatility=0.01,
        ),
        horizon=HoldingPeriod.D1,
    )
    assert pred.is_calibrated is True
    assert pred.horizon == HoldingPeriod.D1


def test_kronos_xauusd_intraday_pipeline_and_direct_kline_forecast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(KronosAgent, "forecast_klines", _mock_forecast_klines)
    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=True,
    )
    bar_repo = MarketBarRepository(settings.database_path)
    _seed_klines(
        bar_repo,
        product_code=XAUUSD_PRODUCT,
        interval="m60",
        source="xauusd_merged",
        count=120,
        base_price=2650.0,
        step_delta=timedelta(hours=1),
    )

    runtime = RuntimeDependencies(settings)
    _seed_fake_assets(runtime, tmp_path)

    prep = runtime.kronos_pipeline.prepare_dataset(
        KronosPrepareRequest(
            product_code=XAUUSD_PRODUCT,
            freq="m60",
            context_length=16,
            horizons=[HoldingPeriod.H1, HoldingPeriod.H4],
        )
    )
    assert prep.manifest.product_code == XAUUSD_PRODUCT
    assert prep.manifest.freq == "m60"
    assert prep.manifest.horizon_steps == {"1h": 1, "4h": 4}

    trained = runtime.kronos_pipeline.train_and_record(
        KronosTrainRequest(
            dataset_dir=prep.manifest.dataset_dir,
            experiment_name="xauusd_m60_test",
            n_splits=2,
            holdout_ratio=0.25,
        )
    )
    bt = runtime.kronos_pipeline.run_backtest(KronosBacktestRequest(run_id=trained.experiment.run_id))
    assert "1h" in bt.horizon_metrics
    assert "4h" in bt.horizon_metrics
    # 国际金价为 USD/oz，不进入 CNY/g 积存金交易层仿真
    assert bt.backtest_summary is None

    exported = runtime.kronos_pipeline.export_model(
        KronosExportRequest(run_id=trained.experiment.run_id, output_model_dir="models/kronos/v_xauusd")
    )
    assert exported.verified is True

    # 直接预测国际金价 4h 周期未来 3 根完整 K 线（自动从 m60 无前视聚合 4h）
    forecast = runtime.kronos_pipeline.forecast_klines(
        KronosForecastRequest(
            product_code=XAUUSD_PRODUCT,
            freq="4h",
            lookback=16,
            pred_len=3,
            as_of=datetime(2025, 1, 10, 0, 0, tzinfo=UTC),
        )
    )
    assert forecast.product_code == XAUUSD_PRODUCT
    assert forecast.freq == "4h"
    assert len(forecast.predicted_bars) == 3
    assert forecast.predicted_return > 0

    assert KronosPipelineCommand.run(["status"], settings=settings) == 0


def test_kronos_runtime_picks_up_assets_bootstrapped_after_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证服务启动后再执行 bootstrap 时，在线推理与离线工厂均可动态感知新资产路径且通过 _load() 检查。"""
    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=True,
        kronos_device="cpu",
    )
    bar_repo = MarketBarRepository(settings.database_path)
    _seed_klines(
        bar_repo,
        product_code=XAUUSD_PRODUCT,
        interval="m60",
        source="xauusd_merged",
        count=40,
        base_price=2650.0,
        step_delta=timedelta(hours=1),
    )

    # 1. 启动时尚未执行 bootstrap，路径均缺失，_load() 必须抛出 KronosTrainingError
    runtime = RuntimeDependencies(settings)
    assert runtime.kronos_pipeline.get_status().assets_ready is False
    assert runtime.kronos.is_available() is False
    with pytest.raises(KronosTrainingError, match="请先执行 bootstrap"):
        runtime.kronos._load()
    with pytest.raises(KronosTrainingError, match="请先执行 bootstrap"):
        runtime._create_offline_kronos_agent()._load()

    # 2. 模拟运行期通过 CLI 执行 bootstrap 写入 active_assets.json
    _seed_fake_assets(runtime, tmp_path)
    expected_source = tmp_path / "fake_upstream"
    expected_model = tmp_path / "fake_pretrained"
    expected_tokenizer = tmp_path / "fake_tokenizer"
    assert runtime.kronos_pipeline.get_status().assets_ready is True
    assert runtime.kronos.is_available() is True

    # 3. 仅桩掉底层 torch 与上游模型加载，不绕过 KronosAgent.forecast_klines / _load() 前置路径与检查点校验
    loaded_calls: list[tuple[Path, str, str]] = []

    class _DummyModule:
        def eval(self) -> None:
            return None

        def requires_grad_(self, _flag: bool) -> None:
            return None

    class _FakePredictor:
        def __init__(self, model: object, tokenizer: object, *, device: str, max_context: int) -> None:
            self.model = model
            self.tokenizer = tokenizer
            self.device = device
            self.max_context = max_context

        def predict(
            self,
            frame: pd.DataFrame,
            _hist: pd.Series,
            _fut: pd.Series,
            *,
            pred_len: int,
            sample_count: int,
            verbose: bool,
        ) -> pd.DataFrame:
            last_close = float(frame["close"].iloc[-1])
            rows = [
                {
                    "open": last_close,
                    "high": last_close * (1.0 + 0.003 * step),
                    "low": last_close * 0.999,
                    "close": last_close * (1.0 + 0.002 * step),
                    "volume": 1000.0,
                }
                for step in range(1, pred_len + 1)
            ]
            return pd.DataFrame(rows)

    def _fake_load_source(source: Path) -> ModuleType:
        upstream = ModuleType("model")

        class _FakeKronos:
            @staticmethod
            def from_pretrained(path: str, *, local_files_only: bool = True) -> _DummyModule:
                assert local_files_only is True
                upstream._last_model = path  # type: ignore[attr-defined]
                return _DummyModule()

        class _FakeTokenizer:
            @staticmethod
            def from_pretrained(path: str, *, local_files_only: bool = True) -> _DummyModule:
                assert local_files_only is True
                loaded_calls.append((source, upstream._last_model, path))  # type: ignore[attr-defined]
                return _DummyModule()

        upstream.Kronos = _FakeKronos  # type: ignore[attr-defined]
        upstream.KronosTokenizer = _FakeTokenizer  # type: ignore[attr-defined]
        upstream.KronosPredictor = _FakePredictor  # type: ignore[attr-defined]
        return upstream

    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    fake_torch.random = SimpleNamespace(fork_rng=lambda devices=(): nullcontext())  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _seed: None  # type: ignore[attr-defined]

    fake_model_kronos = ModuleType("model.kronos")
    fake_model_kronos.calc_time_stamps = lambda s: s  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "model.kronos", fake_model_kronos)
    monkeypatch.setattr(KronosAgent, "_load_source", staticmethod(_fake_load_source))

    # 离线工厂克隆出的实例能通过真实 _load() 并拿到 bootstrap 写入的路径
    offline_agent = runtime._create_offline_kronos_agent()
    offline_agent._load()
    assert loaded_calls[-1] == (expected_source, str(expected_model), str(expected_tokenizer))

    # 离线工厂传入微调检查点时，保留自定义 model_path 并同步 bootstrap 的 source 与 tokenizer
    custom_ckpt = tmp_path / "custom_ckpt"
    custom_ckpt.mkdir()
    (custom_ckpt / "config.json").write_text("{}", encoding="utf-8")
    (custom_ckpt / "model.safetensors").write_bytes(b"ft-weights")
    offline_ft = runtime._create_offline_kronos_agent(checkpoint_path=custom_ckpt)
    offline_ft._load()
    assert loaded_calls[-1] == (expected_source, str(custom_ckpt), str(expected_tokenizer))

    # 未传 model_dir 的直接 K 线预测走 runtime.kronos，同样能通过真实 _load() 完成推理
    forecast = runtime.kronos_pipeline.forecast_klines(
        KronosForecastRequest(
            product_code=XAUUSD_PRODUCT,
            freq="m60",
            lookback=16,
            pred_len=3,
            as_of=datetime(2025, 1, 2, 16, 0, tzinfo=UTC),
        )
    )
    assert len(forecast.predicted_bars) == 3
    assert forecast.predicted_return > 0
    assert loaded_calls[-1] == (expected_source, str(expected_model), str(expected_tokenizer))


def test_kronos_cli_write_commands_respect_research_file_lock(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证 CLI 写与重计算子命令会获取跨进程研究文件锁，冲突时返回非零退出码；只读子命令不受阻塞。"""
    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=True,
        kronos_device="cpu",
    )
    runtime = RuntimeDependencies(settings)
    with runtime.kronos_file_lock("research"):
        for argv in (["bootstrap"], ["prepare"], ["train"], ["backtest"], ["export"], ["run-all"]):
            exit_code = KronosPipelineCommand.run(argv, settings=settings)
            captured = capsys.readouterr()
            assert exit_code == 2
            assert "当前已有 Kronos 任务正在执行" in captured.err

        # 只读子命令不争抢研究写锁
        assert KronosPipelineCommand.run(["status"], settings=settings) == 0
        assert KronosPipelineCommand.run(["experiments"], settings=settings) == 0


def test_kronos_backbone_finetune_purges_val_and_isolates_walk_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 backbone_finetune 模式下微调训练/验证存在 purge 间隔，且滚动评估与校准严格晚于微调结束时刻。"""
    captured_ft: dict[str, object] = {}
    eval_anchors: list[datetime] = []

    def _recording_forecast_klines(
        self: KronosAgent,
        values: list[list[float]],
        history: list[datetime],
        future: list[datetime],
        *,
        seed: int = 42,
        sample_count: int = 8,
    ) -> list[KronosPredictedBar]:
        eval_anchors.append(history[-1])
        return _mock_forecast_klines(self, values, history, future, seed=seed, sample_count=sample_count)

    def _fake_finetune(
        _self: KronosAgent,
        train_samples: list[tuple[list[list[float]], list[datetime]]],
        val_samples: list[tuple[list[list[float]], list[datetime]]],
        *,
        output: Path,
        pred_steps: int,
        epochs: int = 1,
        lr: float = 1e-4,
        batch_size: int = 4,
        weight_decay: float = 0.01,
        grad_clip: float = 3.0,
        seed: int = 42,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        lora_target_modules: list[str] | None = None,
    ) -> KronosFinetuneSummary:
        captured_ft["train_samples"] = train_samples
        captured_ft["val_samples"] = val_samples
        captured_ft["pred_steps"] = pred_steps
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text("{}", encoding="utf-8")
        (output / "model.safetensors").write_bytes(b"ft-weights")
        return KronosFinetuneSummary(
            enabled=True,
            use_lora=use_lora,
            lora_rank=lora_rank if use_lora else None,
            lora_alpha=lora_alpha if use_lora else None,
            epochs=epochs,
            learning_rate=lr,
            sample_count=len(train_samples),
            best_val_loss=0.123,
            checkpoint_saved=True,
        )

    monkeypatch.setattr(KronosAgent, "forecast_klines", _recording_forecast_klines)
    monkeypatch.setattr(KronosAgent, "finetune", _fake_finetune)

    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=True,
    )
    bar_repo = MarketBarRepository(settings.database_path)
    _seed_klines(
        bar_repo,
        product_code=SGE_AU9999_PRODUCT,
        interval="day",
        source="sge_daily",
        count=140,
        base_price=580.0,
        step_delta=timedelta(days=1),
    )

    runtime = RuntimeDependencies(settings)
    _seed_fake_assets(runtime, tmp_path)

    prep = runtime.kronos_pipeline.prepare_dataset(
        KronosPrepareRequest(
            product_code=SGE_AU9999_PRODUCT,
            freq="day",
            context_length=16,
            horizons=[HoldingPeriod.D3, HoldingPeriod.W1],
        )
    )
    trained = runtime.kronos_pipeline.train_and_record(
        KronosTrainRequest(
            dataset_dir=prep.manifest.dataset_dir,
            experiment_name="au9999_ft_isolation_test",
            train_mode="backbone_finetune",
            n_splits=2,
            holdout_ratio=0.2,
            finetune_epochs=1,
        )
    )

    assert trained.experiment.finetune_summary.enabled is True
    assert trained.experiment.finetune_summary.checkpoint_saved is True
    assert trained.experiment.oos_summary

    train_samples = captured_ft["train_samples"]
    val_samples = captured_ft["val_samples"]
    pred_steps = captured_ft["pred_steps"]
    assert isinstance(train_samples, list)
    assert train_samples
    assert isinstance(val_samples, list)
    assert val_samples
    assert isinstance(pred_steps, int)

    # 1. 微调验证集首条样本锚点时刻必须严格晚于微调训练集末条样本的标签结束时刻
    train_last_label_end = train_samples[-1][1][-1]
    val_first_anchor = val_samples[0][1][-pred_steps - 1]
    assert val_first_anchor > train_last_label_end

    # 2. 后续校准与滚动评估使用的所有样本锚点及各折测试起点必须严格晚于微调最晚标签结束时刻
    finetune_max_end = val_samples[-1][1][-1]
    assert eval_anchors
    assert min(eval_anchors) > finetune_max_end
    for folds in trained.walk_forward_folds.values():
        assert folds
        for fold in folds:
            assert fold.test_start_at > finetune_max_end


def test_kronos_walk_forward_purges_overlapping_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 Walk-Forward 各折拟合校准参数前会裁剪重叠标签，确保 calibrated_until 严格早于验证起点。"""
    fit_calls: list[tuple[int, int, datetime]] = []
    orig_fit = KronosAgent.fit_calibration_entry

    def _recording_fit(**kwargs: object) -> dict[str, object]:
        predicted = kwargs["predicted_returns"]
        steps = kwargs["steps"]
        calibrated_until = kwargs["calibrated_until"]
        assert isinstance(steps, int)
        assert isinstance(calibrated_until, datetime)
        fit_calls.append((len(predicted), steps, calibrated_until))  # type: ignore[arg-type]
        return orig_fit(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(KronosAgent, "forecast_klines", _mock_forecast_klines)
    monkeypatch.setattr(KronosAgent, "fit_calibration_entry", staticmethod(_recording_fit))

    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=True,
    )
    bar_repo = MarketBarRepository(settings.database_path)
    _seed_klines(
        bar_repo,
        product_code=SGE_AU9999_PRODUCT,
        interval="day",
        source="sge_daily",
        count=100,
        base_price=580.0,
        step_delta=timedelta(days=1),
    )

    runtime = RuntimeDependencies(settings)
    _seed_fake_assets(runtime, tmp_path)
    prep = runtime.kronos_pipeline.prepare_dataset(
        KronosPrepareRequest(
            product_code=SGE_AU9999_PRODUCT,
            freq="day",
            context_length=16,
            stride=1,
            horizons=[HoldingPeriod.W1],
        )
    )
    trained = runtime.kronos_pipeline.train_and_record(
        KronosTrainRequest(
            dataset_dir=prep.manifest.dataset_dir,
            experiment_name="au9999_wf_purge_test",
            n_splits=2,
            holdout_ratio=0.25,
        )
    )
    w1_folds = trained.walk_forward_folds[HoldingPeriod.W1.value]
    assert len(w1_folds) == 2

    # 前两次拟合对应 2 个 Walk-Forward 折，最后一次为全量校准拟合
    fold_fits = fit_calls[: len(w1_folds)]
    pool_count = trained.sample_counts[HoldingPeriod.W1.value]
    fold_size = max(2, pool_count // 3)
    for fold, (fit_count, steps, calibrated_until) in zip(w1_folds, fold_fits, strict=True):
        assert steps == 5
        assert calibrated_until < fold.test_start_at
        assert fold.train_count == fit_count
        assert fold.train_count == fold_size * fold.fold_index - steps


def test_kronos_walk_forward_brier_uses_calibrated_win_probability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 Walk-Forward 折的 brier_score 使用 calibrate_return 输出的校准胜率而非硬二值预测。"""
    orig_calibrate = KronosAgent.calibrate_return
    fixed_win_prob = 0.65

    def _calibrated_with_fixed_prob(
        self: KronosAgent,
        raw_return: float,
        horizon: HoldingPeriod,
        *,
        entry: dict[str, object] | None = None,
    ):
        pred = orig_calibrate(self, raw_return, horizon, entry=entry)
        return pred.model_copy(update={"win_probability": fixed_win_prob})

    monkeypatch.setattr(KronosAgent, "forecast_klines", _mock_forecast_klines)
    monkeypatch.setattr(KronosAgent, "calibrate_return", _calibrated_with_fixed_prob)

    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=True,
    )
    bar_repo = MarketBarRepository(settings.database_path)
    _seed_klines(
        bar_repo,
        product_code=SGE_AU9999_PRODUCT,
        interval="day",
        source="sge_daily",
        count=100,
        base_price=580.0,
        step_delta=timedelta(days=1),
    )

    runtime = RuntimeDependencies(settings)
    _seed_fake_assets(runtime, tmp_path)
    prep = runtime.kronos_pipeline.prepare_dataset(
        KronosPrepareRequest(
            product_code=SGE_AU9999_PRODUCT,
            freq="day",
            context_length=16,
            stride=1,
            horizons=[HoldingPeriod.D1],
        )
    )
    trained = runtime.kronos_pipeline.train_and_record(
        KronosTrainRequest(
            dataset_dir=prep.manifest.dataset_dir,
            experiment_name="au9999_wf_brier_test",
            n_splits=2,
            holdout_ratio=0.25,
        )
    )
    d1_folds = trained.walk_forward_folds[HoldingPeriod.D1.value]
    assert len(d1_folds) == 2
    for fold in d1_folds:
        # 若仍使用硬二值预测，brier_score 将恒等于 1 - directional_accuracy；使用 0.65 胜率时必不相等
        assert fold.brier_score != pytest.approx(1.0 - fold.directional_accuracy, abs=1e-4)
        # 所有样本使用固定胜率 0.65 时，单样本平方误差只可能是 (0.65-1)^2=0.1225 或 (0.65-0)^2=0.4225
        assert 0.1225 - 1e-6 <= fold.brier_score <= 0.4225 + 1e-6


def test_kronos_backtest_metrics_distinguish_gross_direction_and_support_exit_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(KronosAgent, "forecast_klines", _mock_forecast_klines)
    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=True,
    )
    bar_repo = MarketBarRepository(settings.database_path)
    _seed_klines(
        bar_repo,
        product_code=SGE_AU9999_PRODUCT,
        interval="day",
        source="sge_daily",
        count=100,
        base_price=580.0,
        step_delta=timedelta(days=1),
    )
    runtime = RuntimeDependencies(settings)
    _seed_fake_assets(runtime, tmp_path)

    prep = runtime.kronos_pipeline.prepare_dataset(
        KronosPrepareRequest(
            product_code=SGE_AU9999_PRODUCT,
            freq="day",
            context_length=16,
            horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
        )
    )
    trained = runtime.kronos_pipeline.train_and_record(
        KronosTrainRequest(
            dataset_dir=prep.manifest.dataset_dir,
            experiment_name="au9999_metrics_check",
            n_splits=2,
            holdout_ratio=0.25,
        )
    )
    report = runtime.kronos_pipeline.run_backtest(
        KronosBacktestRequest(
            run_id=trained.experiment.run_id,
            edge_threshold=0.0005,
            exit_threshold=-0.02,
        )
    )
    d1_metrics = report.horizon_metrics[HoldingPeriod.D1.value]
    w1_metrics = report.horizon_metrics[HoldingPeriod.W1.value]
    for metric in (d1_metrics, w1_metrics):
        assert metric.gross_directional_accuracy is not None
        assert 0.0 <= metric.gross_directional_accuracy <= 1.0
        assert metric.positive_pred_rate is not None
        assert 0.0 <= metric.positive_pred_rate <= 1.0
        assert metric.positive_actual_rate is not None
        assert 0.0 <= metric.positive_actual_rate <= 1.0


def test_kronos_backbone_finetune_aligns_to_w1_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_steps: list[int] = []

    def _fake_finetune(
        _self: KronosAgent,
        train: list[tuple[list[list[float]], list[datetime]]],
        _validation: list[tuple[list[list[float]], list[datetime]]],
        *,
        output: Path,
        pred_steps: int,
        **_kwargs: object,
    ) -> KronosFinetuneSummary:
        captured_steps.append(pred_steps)
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text("{}", encoding="utf-8")
        (output / "model.safetensors").write_bytes(b"ft")
        return KronosFinetuneSummary(
            enabled=True,
            epochs=1,
            learning_rate=1e-4,
            sample_count=len(train),
            best_val_loss=0.12,
            checkpoint_saved=True,
        )

    monkeypatch.setattr(KronosAgent, "forecast_klines", _mock_forecast_klines)
    monkeypatch.setattr(KronosAgent, "finetune", _fake_finetune)

    settings = Settings(
        data_dir=str(tmp_path),
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
        timesfm_enabled=False,
        kronos_enabled=True,
    )
    bar_repo = MarketBarRepository(settings.database_path)
    _seed_klines(
        bar_repo,
        product_code=SGE_AU9999_PRODUCT,
        interval="day",
        source="sge_daily",
        count=120,
        base_price=580.0,
        step_delta=timedelta(days=1),
    )
    runtime = RuntimeDependencies(settings)
    _seed_fake_assets(runtime, tmp_path)

    prep = runtime.kronos_pipeline.prepare_dataset(
        KronosPrepareRequest(
            product_code=SGE_AU9999_PRODUCT,
            freq="day",
            context_length=16,
            horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
        )
    )
    trained = runtime.kronos_pipeline.train_and_record(
        KronosTrainRequest(
            dataset_dir=prep.manifest.dataset_dir,
            experiment_name="au9999_ft_align_w1",
            train_mode="backbone_finetune",
            n_splits=2,
            holdout_ratio=0.2,
        )
    )
    assert captured_steps == [5]
    assert trained.experiment.finetune_summary.finetune_horizon == HoldingPeriod.W1


def test_kronos_cli_backtest_gate_and_train_lora_args() -> None:
    """校验 backtest、train 与 run-all 子命令默认门禁值与微调/LoRA 参数透传一致。"""
    parser = KronosPipelineCommand.build_parser()

    default_bt = KronosPipelineCommand._backtest_request(parser.parse_args(["backtest"]))
    assert default_bt.edge_threshold == pytest.approx(0.001)
    assert default_bt.exit_threshold == pytest.approx(-0.005)
    assert default_bt.use_lcb_gate is False
    assert default_bt.apply_news_risk is False

    custom_bt = KronosPipelineCommand._backtest_request(
        parser.parse_args(
            [
                "backtest",
                "--edge-threshold",
                "0.0025",
                "--exit-threshold",
                "-0.01",
                "--use-lcb-gate",
                "--apply-news-risk",
            ]
        )
    )
    assert custom_bt.edge_threshold == pytest.approx(0.0025)
    assert custom_bt.exit_threshold == pytest.approx(-0.01)
    assert custom_bt.use_lcb_gate is True
    assert custom_bt.apply_news_risk is True

    disabled_bt = KronosPipelineCommand._backtest_request(
        parser.parse_args(["run-all", "--no-use-lcb-gate", "--edge-threshold", "0.002"])
    )
    assert disabled_bt.edge_threshold == pytest.approx(0.002)
    assert disabled_bt.use_lcb_gate is False

    default_train = KronosPipelineCommand._train_request(parser.parse_args(["train"]))
    assert default_train.finetune_epochs == 5
    assert default_train.finetune_lr == pytest.approx(3e-4)
    assert default_train.finetune_batch_size == 4
    assert default_train.finetune_weight_decay == pytest.approx(0.01)
    assert default_train.finetune_grad_clip == pytest.approx(3.0)
    assert default_train.use_lora is False
    assert default_train.lora_rank == 16
    assert default_train.lora_alpha == pytest.approx(32.0)
    assert default_train.lora_dropout == pytest.approx(0.05)
    assert default_train.lora_target_modules is None

    custom_train = KronosPipelineCommand._train_request(
        parser.parse_args(
            [
                "train",
                "--train-mode",
                "backbone_finetune",
                "--finetune-horizon",
                "1w",
                "--finetune-batch-size",
                "8",
                "--finetune-weight-decay",
                "0.02",
                "--finetune-grad-clip",
                "1.5",
                "--use-lora",
                "--lora-rank",
                "16",
                "--lora-alpha",
                "32.0",
                "--lora-dropout",
                "0.1",
                "--lora-target-modules",
                "q_proj",
                "v_proj",
            ]
        )
    )
    assert custom_train.train_mode == "backbone_finetune"
    assert custom_train.finetune_horizon == HoldingPeriod.W1
    assert custom_train.finetune_batch_size == 8
    assert custom_train.finetune_weight_decay == pytest.approx(0.02)
    assert custom_train.finetune_grad_clip == pytest.approx(1.5)
    assert custom_train.use_lora is True
    assert custom_train.lora_rank == 16
    assert custom_train.lora_alpha == pytest.approx(32.0)
    assert custom_train.lora_dropout == pytest.approx(0.1)
    assert custom_train.lora_target_modules == ["q_proj", "v_proj"]
