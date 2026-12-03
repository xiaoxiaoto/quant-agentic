"""主流程参数搜索服务、原子报告仓储与 CLI 单元测试。"""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.apps.clis.fusion_pipeline_search import FusionPipelineSearchCommand
from src.configs.settings import Settings
from src.contracts.domains.market_bar import KLineBar, KLineSource
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.schemas.fusion import (
    AblationMetricRow,
    FullPipelineExperimentRequest,
    FullPipelineSearchReport,
    FullPipelineSearchRequest,
)
from src.repositories.factor_store import FactorStoreRepository
from src.repositories.fusion_pipeline_search import FusionPipelineSearchRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.repositories.product import ProductRepository
from src.repositories.runtime_state import RuntimeStateRepository
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_search import FullPipelineSearchService


def _seed_bars(
    repo: MarketBarRepository,
    *,
    product_code: str = "SGE-Au99.99",
    source: KLineSource = "sge_daily",
    count: int = 240,
) -> datetime:
    rng = np.random.default_rng(42)
    t0 = datetime(2025, 1, 1, 7, 30, tzinfo=UTC)
    price = 600.0
    bars: list[KLineBar] = []
    for i in range(count):
        drift = 0.0025 if (i % 18) < 11 else -0.0018
        ret = drift + float(rng.normal(0.0, 0.004))
        open_p = price
        close_p = max(100.0, open_p * (1.0 + ret))
        high_p = max(open_p, close_p) * 1.003
        low_p = min(open_p, close_p) * 0.997
        ts = t0 + timedelta(days=i)
        bars.append(
            KLineBar(
                product_code=product_code,
                interval="day",
                source=source,
                bar_time=ts,
                trade_date=ts.strftime("%Y-%m-%d"),
                open_price=round(open_p, 4),
                high_price=round(high_p, 4),
                low_price=round(low_p, 4),
                close_price=round(close_p, 4),
                volume=100.0,
                collected_at=ts,
                available_at=ts,
            )
        )
        price = close_p
    repo.save_klines(bars)
    return t0 + timedelta(days=count)


def _make_ablation_rows(
    *,
    e11_ret: float,
    e11_mdd: float = 1.5,
    e11_trades: int = 4,
    e00_ret: float = 0.5,
    e01_ret: float = 0.4,
) -> list[AblationMetricRow]:
    return [
        AblationMetricRow(
            experiment_code="E00",
            name="买入持有基线",
            backend="buy_and_hold",
            total_net_return_pct=e00_ret,
            sharpe_ratio=0.5,
            max_drawdown_pct=2.0,
            win_rate=1.0,
            trade_count=1,
            fee_drag_pct=0.2,
        ),
        AblationMetricRow(
            experiment_code="E01",
            name="纯表格动量基线",
            backend="tabular_baseline",
            total_net_return_pct=e01_ret,
            sharpe_ratio=0.4,
            max_drawdown_pct=2.0,
            win_rate=0.5,
            trade_count=3,
            fee_drag_pct=0.3,
        ),
        AblationMetricRow(
            experiment_code="E06",
            name="两级融合模型 (Fusion)",
            backend="fusion_lgb",
            total_net_return_pct=e11_ret,
            sharpe_ratio=1.0,
            max_drawdown_pct=e11_mdd,
            win_rate=0.6,
            trade_count=e11_trades,
            fee_drag_pct=0.4,
        ),
        AblationMetricRow(
            experiment_code="E09",
            name="融合模型 + 因果 HMM 体制",
            backend="fusion_hmm",
            total_net_return_pct=e11_ret,
            sharpe_ratio=1.0,
            max_drawdown_pct=e11_mdd,
            win_rate=0.6,
            trade_count=e11_trades,
            fee_drag_pct=0.4,
        ),
        AblationMetricRow(
            experiment_code="E11",
            name="完整主流程（融合 + HMM + 状态机 + 组合风控）",
            backend="full_pipeline",
            total_net_return_pct=e11_ret,
            sharpe_ratio=1.2,
            max_drawdown_pct=e11_mdd,
            win_rate=0.7,
            trade_count=e11_trades,
            fee_drag_pct=0.4,
        ),
    ]


def test_search_deterministic_ranking_shared_folds_and_single_holdout(tmp_path: Path) -> None:
    """验证确定性排序、三折共用边界以及留出集仅对冻结首选与基线评估一次（失败不补选）。"""
    db_path = tmp_path / "search.sqlite3"
    market_bars = MarketBarRepository(db_path)
    as_of = _seed_bars(market_bars, count=200)
    products = ProductRepository(database_path=db_path)
    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)

    holdout_calls: list[tuple[int, int, int, int, tuple[str, ...] | None]] = []

    def _fake_eval(
        bars: Any,
        request: FullPipelineExperimentRequest,
        *,
        fit_end: int,
        test_start: int,
        test_end: int,
        seed: int = 42,
        fee_rule: Any = None,
        prediction_cache: Any = None,
        ablation_codes: Any = None,
    ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
        del bars, seed, fee_rule, prediction_cache
        # 留出集 fit_end == 140
        if fit_end == int(200 * 0.70):
            codes_tuple = tuple(ablation_codes) if ablation_codes is not None else None
            holdout_calls.append(
                (fit_end, test_start, test_end, request.hmm_n_states if request.enable_hmm else 0, codes_tuple)
            )
            # 首选（hmm_n_states=4）故意在留出集低于基线，验证不会补选次优候选
            if request.enable_hmm and request.hmm_n_states == 4:
                rows = _make_ablation_rows(e11_ret=0.3, e11_mdd=2.0, e11_trades=4)
            else:
                rows = _make_ablation_rows(e11_ret=1.0, e11_mdd=1.5, e11_trades=4)
            if codes_tuple is not None:
                rows = [r for r in rows if r.experiment_code in codes_tuple]
            return rows, True, {"timesfm": 0.0, "kronos": 0.0}

        # 三折验证：hmm_n_states=4 与 hmm_n_states=2 同中位数收益 2.5%，但 4 态最差回撤更小 -> 应排第一
        if request.enable_hmm and request.hmm_n_states == 4:
            return _make_ablation_rows(e11_ret=2.5, e11_mdd=1.1, e11_trades=2), True, {"timesfm": 0.0, "kronos": 0.0}
        if request.enable_hmm and request.hmm_n_states == 2:
            return _make_ablation_rows(e11_ret=2.5, e11_mdd=1.8, e11_trades=2), True, {"timesfm": 0.0, "kronos": 0.0}
        return _make_ablation_rows(e11_ret=1.2, e11_mdd=1.5, e11_trades=2), True, {"timesfm": 0.0, "kronos": 0.0}

    evaluator.evaluate_fold_with_diagnostics = _fake_eval  # type: ignore[method-assign]
    service = FullPipelineSearchService(evaluator=evaluator)
    req = FullPipelineSearchRequest(
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=as_of,
        max_candidates=6,
    )
    report = service.search(req)

    assert report.status == "rejected"
    assert report.recommended_params is None
    assert report.selected_candidate_id is not None
    selected = next(c for c in report.candidates if c.candidate_id == report.selected_candidate_id)
    assert selected.params.hmm_n_states == 4
    # 验证三折共用边界（40/50/60% -> 50/60/70%，全局最大步长 5）
    assert [(f.fit_end, f.test_start, f.test_end) for f in selected.folds] == [
        (80, 85, 100),
        (100, 105, 120),
        (120, 125, 140),
    ]
    # 留出集仅调用 2 次（1 次冻结首选全消融 + 1 次基线仅 E11），E00/E01 只执行一次，绝不补选次优候选
    assert len(holdout_calls) == 2
    assert holdout_calls[0][4] is None
    assert holdout_calls[1][4] == ("E11",)
    assert report.holdout is not None
    assert report.holdout.passed is False
    assert any("未超过内置默认 E11" in reason for reason in report.failure_reasons)


def test_search_no_qualified_candidates_skips_holdout(tmp_path: Path) -> None:
    """三折均无交易导致无合格候选时，直接 rejected 且不触碰留出集。"""
    db_path = tmp_path / "search_empty.sqlite3"
    market_bars = MarketBarRepository(db_path)
    as_of = _seed_bars(market_bars, count=200)
    products = ProductRepository(database_path=db_path)
    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)

    holdout_touched = False

    def _zero_trade_eval(
        *args: Any, fit_end: int, **kwargs: Any
    ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
        nonlocal holdout_touched
        del args, kwargs
        if fit_end == int(200 * 0.70):
            holdout_touched = True
        return _make_ablation_rows(e11_ret=0.0, e11_mdd=0.0, e11_trades=0), True, {"timesfm": 0.0, "kronos": 0.0}

    evaluator.evaluate_fold_with_diagnostics = _zero_trade_eval  # type: ignore[method-assign]
    service = FullPipelineSearchService(evaluator=evaluator)
    report = service.search(
        FullPipelineSearchRequest(
            instrument_id="SGE_AU9999",
            kline_product="SGE-Au99.99",
            kline_interval="day",
            kline_source="sge_daily",
            as_of=as_of,
            max_candidates=4,
        )
    )
    assert report.status == "rejected"
    assert report.selected_candidate_id is None
    assert report.holdout is None
    assert holdout_touched is False


def test_search_has_zero_side_effects_and_cleans_temp_dirs(tmp_path: Path) -> None:
    """真实小规模搜索前后，模型注册表、因子库、持仓状态均保持不变且不残留临时目录。"""
    db_path = tmp_path / "clean.sqlite3"
    market_bars = MarketBarRepository(db_path)
    as_of = _seed_bars(market_bars, count=180)
    products = ProductRepository(database_path=db_path)
    registry_repo = ModelRegistryRepository(db_path)
    factor_store = FactorStoreRepository(db_path)
    state_store = RuntimeStateRepository(db_path)

    before_models = registry_repo.list_models(limit=50)
    before_experiments = registry_repo.list_experiments(limit=50)
    before_factors = factor_store.load_series(
        instrument_id="SGE_AU9999", bar_freq="day", horizon=HoldingPeriod.D1, is_oof=True
    )
    before_positions = state_store.load_position_state("SGE_AU9999")
    tmp_root = Path(tempfile.gettempdir())
    before_tmp = {p.name for p in tmp_root.glob("fusion_eval_*")}

    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)
    service = FullPipelineSearchService(evaluator=evaluator)
    report = service.search(
        FullPipelineSearchRequest(
            instrument_id="SGE_AU9999",
            kline_product="SGE-Au99.99",
            kline_interval="day",
            kline_source="sge_daily",
            as_of=as_of,
            max_candidates=2,
        )
    )
    assert len(report.candidates) == 2
    assert report.data_evidence is not None
    assert report.data_evidence.total_bars == 180

    assert registry_repo.list_models(limit=50) == before_models
    assert registry_repo.list_experiments(limit=50) == before_experiments
    assert (
        factor_store.load_series(instrument_id="SGE_AU9999", bar_freq="day", horizon=HoldingPeriod.D1, is_oof=True)
        == before_factors
    )
    assert state_store.load_position_state("SGE_AU9999") == before_positions
    after_tmp = {p.name for p in tmp_root.glob("fusion_eval_*")}
    assert after_tmp == before_tmp


def test_search_repository_atomic_write_and_traversal_guard(tmp_path: Path) -> None:
    """验证搜索报告原子写入、回读一致以及路径穿越防护。"""
    repo = FusionPipelineSearchRepository(tmp_path / "fusion_pipeline_search")
    now = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    base_req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=now,
    )
    report = FullPipelineSearchReport(
        run_id="fsearch_20261201_000000_abcd1234",
        status="rejected",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=now,
        baseline_params=base_req,
        executed_at=now,
    )
    saved_path = repo.save(report)
    assert saved_path.is_file()
    loaded = repo.load(report.run_id)
    assert loaded.run_id == report.run_id
    assert list((tmp_path / "fusion_pipeline_search").glob("*.tmp")) == []

    with pytest.raises(ValueError, match="非法搜索报告 ID"):
        repo.load("../escape")


def test_cli_returns_exit_code_2_on_insufficient_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """数据不足时离线搜索 CLI 写入报告并返回退出码 2。"""
    settings = Settings(
        data_dir=str(tmp_path),
        timesfm_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        news_sync_enabled=False,
    )
    code = FusionPipelineSearchCommand.run(
        [
            "--instrument-id",
            "SGE_AU9999",
            "--kline-product",
            "SGE-Au99.99",
            "--kline-interval",
            "day",
            "--kline-source",
            "sge_daily",
            "--as-of",
            "2026-11-26T07:30:00Z",
        ],
        settings=settings,
    )
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "insufficient_data"
    assert Path(payload["report_path"]).is_file()


def test_runtime_preset_loading_validates_internal_consistency(tmp_path: Path) -> None:
    """校验运行时加载推荐报告时复核数据证据、三折记录、唯一冻结候选、内部作用域与留出绩效门槛。"""
    import asyncio

    from src.contracts.schemas.fusion import (
        FullPipelineCandidateResult,
        FullPipelineFoldMetrics,
        FullPipelineHoldoutResult,
        FullPipelineSnapshotEvidence,
    )
    from src.runtime.dependencies import RuntimeDependencies

    repo = FusionPipelineSearchRepository(tmp_path / "fusion_pipeline_search")
    as_of = datetime(2026, 11, 26, 7, 30, tzinfo=UTC)
    req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=as_of,
    )
    cand_rows = _make_ablation_rows(e11_ret=4.5, e11_mdd=1.2, e11_trades=5, e00_ret=2.0, e01_ret=1.8)
    base_e11 = _make_ablation_rows(e11_ret=2.2, e11_mdd=1.8, e11_trades=4)[4]
    fold_bounds = FullPipelineSearchService.compute_validation_fold_ranges(total_bars=500, kline_interval="day")
    valid_folds = [
        FullPipelineFoldMetrics(
            fold_index=idx,
            fit_end=fe,
            test_start=ts,
            test_end=te,
            e11=_make_ablation_rows(e11_ret=2.0, e11_mdd=1.0, e11_trades=2)[4],
            valid=True,
        )
        for idx, (fe, ts, te) in enumerate(fold_bounds)
    ]
    valid_report = FullPipelineSearchReport(
        run_id="fsearch_20261203_010101_valid111",
        status="recommended",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=as_of,
        data_evidence=FullPipelineSnapshotEvidence(
            instrument_id="SGE_AU9999",
            kline_product="SGE-Au99.99",
            kline_interval="day",
            kline_source="sge_daily",
            as_of=as_of,
            total_bars=500,
            data_hash="b" * 64,
            product_config_version="SGE_AU9999:v1",
            buy_fee_rate=0.0005,
            sell_fee_rate=0.0005,
            spread_pct=0.002,
            execution_time_policy="sge_daily_session_open_v2",
        ),
        baseline_params=req,
        candidates=[
            FullPipelineCandidateResult(
                candidate_id="cand_01",
                stage="stage1_hmm",
                generation_order=1,
                params=req,
                folds=valid_folds,
                qualified=True,
                median_e11_return_pct=2.0,
                worst_fold_max_drawdown_pct=1.0,
                min_fold_trade_count=2,
            )
        ],
        selected_candidate_id="cand_01",
        recommended_params=req,
        holdout=FullPipelineHoldoutResult(
            fit_end=350,
            test_start=355,
            test_end=500,
            candidate_id="cand_01",
            candidate_ablations=cand_rows,
            baseline_e11=base_e11,
            passed=True,
        ),
        executed_at=as_of,
    )
    repo.save(valid_report)

    ok_settings = Settings(
        data_dir=str(tmp_path),
        fusion_pipeline_preset_reports=(valid_report.run_id,),
        timesfm_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        news_sync_enabled=False,
    )
    rt = RuntimeDependencies(ok_settings)
    try:
        defaults = rt.full_pipeline_experiment.get_defaults(
            instrument_id="SGE_AU9999",
            kline_product="SGE-Au99.99",
            kline_interval="day",
        )
        assert defaults.source == "preset_report"
        assert defaults.defaults.preset_run_id == valid_report.run_id
    finally:
        asyncio.run(rt.close())

    # 1. 缺失 data_evidence 必须拒绝
    no_ev = valid_report.model_copy(update={"run_id": "fsearch_20261203_010102_noev0000", "data_evidence": None})
    repo.save(no_ev)
    with pytest.raises(ValueError, match="缺少有效的快照数据证据"):
        RuntimeDependencies(ok_settings.model_copy(update={"fusion_pipeline_preset_reports": (no_ev.run_id,)}))

    # 2. 内部推荐参数来源与顶层不一致必须拒绝
    bad_scope_req = req.model_copy(update={"kline_source": "jd_public_kline"})
    bad_scope = valid_report.model_copy(
        update={
            "run_id": "fsearch_20261203_010103_badscope",
            "recommended_params": bad_scope_req,
            "candidates": [valid_report.candidates[0].model_copy(update={"params": bad_scope_req})],
        }
    )
    repo.save(bad_scope)
    with pytest.raises(ValueError, match="内部作用域、数据证据或推荐参数口径不一致"):
        RuntimeDependencies(ok_settings.model_copy(update={"fusion_pipeline_preset_reports": (bad_scope.run_id,)}))

    # 3. 候选缺失三折记录必须拒绝
    no_folds = valid_report.model_copy(
        update={
            "run_id": "fsearch_20261203_010104_nofolds0",
            "candidates": [valid_report.candidates[0].model_copy(update={"folds": []})],
        }
    )
    repo.save(no_folds)
    with pytest.raises(ValueError, match="缺少完整的三折验证记录"):
        RuntimeDependencies(ok_settings.model_copy(update={"fusion_pipeline_preset_reports": (no_folds.run_id,)}))

    # 4. 留出结果缺 E00/E01 或首选 E11 未严格优于基线 E11 必须拒绝
    assert valid_report.holdout is not None
    missing_e00 = valid_report.model_copy(
        update={
            "run_id": "fsearch_20261203_010105_noe00000",
            "holdout": valid_report.holdout.model_copy(update={"candidate_ablations": [cand_rows[4]]}),
        }
    )
    repo.save(missing_e00)
    with pytest.raises(ValueError, match="缺少必需消融指标 E00"):
        RuntimeDependencies(ok_settings.model_copy(update={"fusion_pipeline_preset_reports": (missing_e00.run_id,)}))

    tie_baseline = valid_report.model_copy(
        update={
            "run_id": "fsearch_20261203_010106_tiebase0",
            "holdout": valid_report.holdout.model_copy(update={"baseline_e11": cand_rows[4]}),
        }
    )
    repo.save(tie_baseline)
    with pytest.raises(ValueError, match="未满足留出集验收门槛"):
        RuntimeDependencies(ok_settings.model_copy(update={"fusion_pipeline_preset_reports": (tie_baseline.run_id,)}))


def test_cli_isolated_from_broken_online_presets_and_handles_init_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """在线推荐配置失效时离线搜索仍可运行；真实初始化异常时返回约定退出码 1。"""
    broken_preset_settings = Settings(
        data_dir=str(tmp_path),
        fusion_pipeline_preset_reports=("nonexistent_report_id",),
        timesfm_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        news_sync_enabled=False,
    )
    code = FusionPipelineSearchCommand.run(
        [
            "--instrument-id",
            "SGE_AU9999",
            "--kline-product",
            "SGE-Au99.99",
            "--kline-interval",
            "day",
            "--kline-source",
            "sge_daily",
            "--as-of",
            "2026-11-26T07:30:00Z",
        ],
        settings=broken_preset_settings,
    )
    assert code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "insufficient_data"

    # 模拟初始化失败 -> 返回 1 而不是抛出未捕获异常
    def _boom(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError("init boom")

    monkeypatch.setattr("src.apps.clis.fusion_pipeline_search.MarketBarRepository", _boom)
    err_code = FusionPipelineSearchCommand.run(
        [
            "--instrument-id",
            "SGE_AU9999",
            "--kline-source",
            "sge_daily",
            "--as-of",
            "2026-11-26T07:30:00Z",
        ],
        settings=broken_preset_settings,
    )
    assert err_code == 1
    assert "init boom" in capsys.readouterr().err

    # 参数解析失败统一返回 1（不与已写报告的退出码 2 混淆），--help 返回 0
    assert FusionPipelineSearchCommand.run(["--help"], settings=broken_preset_settings) == 0
    assert FusionPipelineSearchCommand.run(["--kline-source", "sge_daily"], settings=broken_preset_settings) == 1
    assert (
        FusionPipelineSearchCommand.run(
            [
                "--kline-source",
                "sge_daily",
                "--as-of",
                "2026-11-26T07:30:00Z",
                "--kline-interval",
                "invalid",
            ],
            settings=broken_preset_settings,
        )
        == 1
    )
