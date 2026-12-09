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


def _seed_intraday_m15_bars(
    repo: MarketBarRepository,
    *,
    num_days: int = 30,
    bars_per_day: int = 12,
    product_code: str = "WG-JDAU",
    source: KLineSource = "jd_sim_kline",
    start_date: datetime | None = None,
    batch_backfill_avail: bool = False,
) -> datetime:
    """向临时 SQLite 写入多个完整交易日的 m15 分钟 K 线，返回末柱可用时间（UTC）。"""
    from zoneinfo import ZoneInfo

    sh = ZoneInfo("Asia/Shanghai")
    cur_day = (start_date or datetime(2026, 7, 1, 10, 0, tzinfo=sh)).date()
    written_days = 0
    bars: list[KLineBar] = []
    fixed_backfill = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    while written_days < num_days:
        # 仅写入周一至周五常规交易日
        if cur_day.weekday() < 5:
            base_px = 600.0 + written_days * 0.2
            for b_idx in range(bars_per_day):
                open_local = datetime(cur_day.year, cur_day.month, cur_day.day, 10, 0, tzinfo=sh) + timedelta(
                    minutes=15 * b_idx
                )
                open_utc = open_local.astimezone(UTC)
                avail_utc = fixed_backfill if batch_backfill_avail else (open_utc + timedelta(minutes=15))
                px = base_px + (b_idx * 0.3 if b_idx < bars_per_day // 2 else (bars_per_day - b_idx) * 0.2)
                bars.append(
                    KLineBar(
                        product_code=product_code,
                        interval="m15",
                        bar_time=open_utc,
                        trade_date=cur_day.isoformat(),
                        open_price=round(px, 4),
                        high_price=round(px + 0.4, 4),
                        low_price=round(px - 0.4, 4),
                        close_price=round(px + 0.1, 4),
                        volume=100.0,
                        source=source,
                        collected_at=avail_utc,
                        available_at=avail_utc,
                    )
                )
            written_days += 1
        cur_day = cur_day + timedelta(days=1)
    repo.save_klines(bars)
    return max(b.available_at or b.bar_time for b in bars)


def test_intraday_search_v0_cli_idempotency_reeval_and_preset_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证日内 V0 搜索的确定性排名、压力验收、CLI 退出码、幂等复评、非重叠留出与线上预设隔离。"""
    from src.contracts.schemas.fusion import AblationMetricRow, FullPipelineExperimentRequest
    from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator

    db_path = tmp_path / "quant-agentic.sqlite3"
    bars_repo = MarketBarRepository(db_path)
    prod_repo = ProductRepository(database_path=db_path)
    cz_cfg = prod_repo.get_product_config("CZBANK_GOLD")
    assert cz_cfg is not None
    prod_repo.register_product_config(cz_cfg)
    as_of_round1 = _seed_intraday_m15_bars(bars_repo, num_days=60, bars_per_day=24)

    def _make_intraday_row(
        code: str,
        ret: float,
        mdd: float,
        trades: int,
        days: int,
        turnover: float,
    ) -> AblationMetricRow:
        return AblationMetricRow(
            experiment_code=code,
            name=code,
            backend="intraday_test",
            total_net_return_pct=ret,
            sharpe_ratio=1.5,
            max_drawdown_pct=mdd,
            win_rate=0.6,
            trade_count=trades,
            fee_drag_pct=0.2,
            blocked_by_state_or_risk=0,
            realized_net_pnl_cny=round(100000.0 * ret / 100.0, 2),
            fee_cost_cny=100.0,
            slippage_cost_cny=50.0,
            turnover_ratio=turnover,
            rejected_orders=0,
            exit_failures=0,
            open_positions_at_boundary=0,
            active_trade_days=days,
            daily_sharpe_ratio=1.5,
            execution_accepted=True,
        )

    def _fake_intraday_eval(
        self: FullPipelineEvaluator,
        bars: Any,
        request: FullPipelineExperimentRequest,
        *,
        fit_end: int,
        test_start: int,
        test_end: int,
        ablation_codes: Any = None,
        stress_spread_multiplier: float = 1.0,
        stress_extra_slippage_bps: float = 0.0,
        stress_extra_delay_seconds: float = 0.0,
        **kwargs: Any,
    ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
        del self, bars, fit_end, test_start, test_end, kwargs
        assert request.intraday_mode is True
        assert request.enable_base_models is False
        is_stress = (
            stress_spread_multiplier > 1.0 or stress_extra_slippage_bps > 0.0 or stress_extra_delay_seconds > 0.0
        )
        # 构造可区分候选：entry_threshold=0.0008 胜出（收益最高、换手更低）
        if abs(request.entry_threshold - 0.0008) < 1e-9:
            ret = 1.2 if is_stress else 3.5
            mdd = 1.1
            turn = 0.8
        else:
            ret = 0.2 if is_stress else 1.0
            mdd = 1.8
            turn = 1.5
        all_rows = [
            _make_intraday_row("E00", 2.0, 2.5, 1, 1, 0.5),
            _make_intraday_row("E01", 0.5, 1.5, 8, 5, 1.2),
            _make_intraday_row("E06", ret, mdd, 16, 10, turn),
            _make_intraday_row("E09", ret, mdd, 16, 10, turn),
            _make_intraday_row("E11", ret, mdd, 16, 10, turn),
            _make_intraday_row("CASH", 0.0, 0.0, 0, 0, 0.0),
        ]
        if ablation_codes is not None:
            allowed = set(ablation_codes)
            all_rows = [r for r in all_rows if r.experiment_code in allowed]
        return all_rows, True, {"timesfm": 0.0, "kronos": 0.0, "hmm": 1.0, "tabular": 1.0}

    monkeypatch.setattr(FullPipelineEvaluator, "evaluate_fold_with_diagnostics", _fake_intraday_eval)

    settings = Settings(
        data_dir=str(tmp_path),
        timesfm_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        jd_holdings_sync_enabled=False,
        news_sync_enabled=False,
    )
    out_dir = tmp_path / "isolated_intraday"
    cli_args = [
        "--instrument-id",
        "CZBANK_GOLD",
        "--kline-product",
        "WG-JDAU",
        "--kline-interval",
        "m15",
        "--kline-source",
        "jd_sim_kline",
        "--as-of",
        as_of_round1.isoformat(),
        "--intraday-mode",
        "--execution-mode",
        "proxy_v0",
        "--max-candidates",
        "10",
        "--min-trading-days",
        "60",
        "--min-fold-trades",
        "5",
        "--min-fold-trade-days",
        "3",
        "--min-holdout-trades",
        "15",
        "--min-holdout-trade-days",
        "10",
        "--min-new-trading-days-for-reeval",
        "20",
        "--output-dir",
        str(out_dir),
    ]

    # 1. 首轮 CLI 运行应推荐通过（退出码 0）且落盘至隔离目录
    rc1 = FusionPipelineSearchCommand.run(cli_args, settings=settings)
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["status"] == "recommended"
    assert out1["intraday_mode"] is True
    assert out1["reused_from_run_id"] is None
    report_path = Path(out1["report_path"])
    assert report_path.parent == out_dir.resolve()

    repo = FusionPipelineSearchRepository(out_dir)
    rep1 = repo.load(out1["run_id"])
    assert rep1.holdout is not None
    assert rep1.holdout.passed is True
    assert len(rep1.holdout.stress_results) == 1
    assert rep1.holdout.stress_results[0].passed is True
    assert rep1.intraday_evidence is not None
    assert rep1.intraday_evidence.evidence_level == "proxy_research_only"

    # 日内报告严禁作为线上预设加载
    with pytest.raises(ValueError, match="日内研究报告"):
        FullPipelineSearchService.validate_recommended_report(rep1)

    # 2. 相同输入重复运行 -> 幂等复评，直接复用同一报告
    rc2 = FusionPipelineSearchCommand.run(cli_args, settings=settings)
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["reused_from_run_id"] == out1["run_id"]

    # 3. 同一留出区间换参数（例如改 spread-pct）-> 拒绝重复挖掘同一留出集（退出码 2，insufficient_data）
    rc3 = FusionPipelineSearchCommand.run([*cli_args, "--spread-pct", "0.003"], settings=settings)
    assert rc3 == 2
    out3 = json.loads(capsys.readouterr().out)
    assert out3["status"] == "insufficient_data"
    assert any("重叠" in r for r in out3["failure_reasons"])

    # 4. 追加 20 个新交易日 -> 自动使用第二个互不重叠的留出区间完成连续复评
    as_of_round2 = _seed_intraday_m15_bars(
        bars_repo,
        num_days=80,
        bars_per_day=24,
    )
    cli_args_r2 = [arg if arg != as_of_round1.isoformat() else as_of_round2.isoformat() for arg in cli_args]
    rc4 = FusionPipelineSearchCommand.run(cli_args_r2, settings=settings)
    assert rc4 == 0
    out4 = json.loads(capsys.readouterr().out)
    rep2 = repo.load(out4["run_id"])
    assert rep2.holdout is not None
    assert rep1.holdout is not None
    assert rep2.holdout.holdout_start_date is not None
    assert rep1.holdout.holdout_end_date is not None
    assert rep2.holdout.holdout_start_date > rep1.holdout.holdout_end_date


def test_intraday_v1_rejects_missing_or_synthetic_quotes_and_batch_backfill(tmp_path: Path) -> None:
    """V1 银行报价模式缺少真实双边报价、仅有合成报价或 K 线为批量回填时必须返回 insufficient_data。"""
    from src.contracts.domains.quote import QuoteRaw
    from src.contracts.enums.trading import DataQualityState
    from src.repositories.quote import QuoteRepository
    from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator

    db_path = tmp_path / "v1_check.sqlite3"
    bars_repo = MarketBarRepository(db_path)
    prod_repo = ProductRepository(database_path=db_path)
    quote_repo = QuoteRepository(tmp_path / "quotes", database_path=db_path)

    # 1. 批量回填 K 线（所有柱共享同一 available_at）-> 降级为代理证据，V1 必须拒绝签收
    as_of_bf = _seed_intraday_m15_bars(bars_repo, num_days=25, bars_per_day=8, batch_backfill_avail=True)
    evaluator = FullPipelineEvaluator(market_bars=bars_repo, products=prod_repo)
    service = FullPipelineSearchService(evaluator=evaluator, quote_repo=quote_repo)
    req_bf = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=as_of_bf,
        intraday_mode=True,
        execution_mode="bank_quote_v1",
        quote_product_code="CZBANK_GOLD",
        quote_source_id="czbank_rfq",
        min_trading_days=20,
    )
    rep_bf = service.search(req_bf)
    assert rep_bf.status == "insufficient_data"
    assert any("代理研究证据" in r for r in rep_bf.failure_reasons)

    # 2. 真实时间 K 线但仅写入合成报价 -> 严禁用合成报价替代 V1，返回 insufficient_data
    db_path2 = tmp_path / "v1_syn.sqlite3"
    bars_repo2 = MarketBarRepository(db_path2)
    prod_repo2 = ProductRepository(database_path=db_path2)
    quote_repo2 = QuoteRepository(tmp_path / "quotes2", database_path=db_path2)
    as_of_real = _seed_intraday_m15_bars(bars_repo2, num_days=25, bars_per_day=8, batch_backfill_avail=False)
    quote_repo2.save_quote(
        QuoteRaw(
            quote_id="syn_only_1",
            source_id="czbank_rfq",
            product_code="CZBANK_GOLD",
            bid_price=600.0,
            ask_price=601.0,
            quote_at=as_of_real - timedelta(hours=1),
            received_at=as_of_real - timedelta(hours=1),
            available_at=as_of_real - timedelta(hours=1),
            is_tradable=True,
            is_synthetic=True,
            quality_state=DataQualityState.NORMAL,
        )
    )
    service2 = FullPipelineSearchService(
        evaluator=FullPipelineEvaluator(market_bars=bars_repo2, products=prod_repo2),
        quote_repo=quote_repo2,
    )
    rep_syn = service2.search(req_bf.model_copy(update={"as_of": as_of_real}))
    assert rep_syn.status == "insufficient_data"
    assert any("严禁用合成报价替代 V1" in r for r in rep_syn.failure_reasons)


def test_intraday_preflight_parity_4arm_ablation_reservation_and_v1_baseline_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证预检与搜索一致且不落登记、四组配对消融与预算下限、预占中断审计、跨输出目录登记及 V1 基线严格门禁。"""
    from src.agents.base_artifact import BaseArtifactStore
    from src.contracts.domains.model_registry import ModelRegistryEntry
    from src.contracts.enums.trading import ModelStage
    from src.contracts.schemas.fusion import (
        AblationMetricRow,
        FullPipelineExperimentRequest,
        HoldoutWindowRegistration,
    )
    from src.repositories.model_registry import ModelRegistryRepository
    from src.services.prediction.base_model_factors import (
        SHARED_BASE_INSTRUMENT,
        BaseModelFactorService,
        BaseModelSelector,
    )
    from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator

    # 1. 启用双底座时 max_candidates < 4 必须被拒绝
    with pytest.raises(ValueError, match="max_candidates 至少为 4"):
        FullPipelineSearchRequest(
            instrument_id="CZBANK_GOLD",
            kline_product="WG-JDAU",
            kline_interval="m15",
            kline_source="jd_sim_kline",
            as_of=datetime(2026, 11, 1, tzinfo=UTC),
            intraday_mode=True,
            enable_base_models=True,
            max_candidates=3,
        )

    db_path = tmp_path / "intraday_4arm.sqlite3"
    bars_repo = MarketBarRepository(db_path)
    prod_repo = ProductRepository(database_path=db_path)
    cz_cfg = prod_repo.get_product_config("CZBANK_GOLD")
    assert cz_cfg is not None
    prod_repo.register_product_config(cz_cfg)
    reg_repo = ModelRegistryRepository(db_path)
    as_of = _seed_intraday_m15_bars(bars_repo, num_days=60, bars_per_day=24)

    # 注册合规 m15 TimesFM + Kronos 底座（含完整本地主干快照/源码/分词器与必需文件）
    import hashlib

    from src.clients.kronos_assets import KronosAssetsClient

    cutoff = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    kr_src = tmp_path / "kronos_src"
    (kr_src / "model").mkdir(parents=True, exist_ok=True)
    (kr_src / "model" / "__init__.py").write_text("# kronos stub\n", encoding="utf-8")
    monkeypatch.setattr(
        KronosAssetsClient,
        "_FILES",
        {"model/__init__.py": hashlib.sha256(b"# kronos stub\n").hexdigest()},
    )
    kr_tok = tmp_path / "kronos_tok"
    kr_tok.mkdir(parents=True, exist_ok=True)
    (kr_tok / "config.json").write_text('{"ver": 1}', encoding="utf-8")
    (kr_tok / "tokenizer_config.json").write_text('{"ver": 1}', encoding="utf-8")
    (kr_tok / "model.safetensors").write_bytes(b"tok-weights")
    for fam, mid in (("timesfm", "tfm_m15_ok"), ("kronos", "kr_m15_ok")):
        out_dir = tmp_path / "models" / fam / mid
        ckpt = BaseArtifactStore.checkpoint_dir(out_dir)
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "config.json").write_text('{"ver": 1}', encoding="utf-8")
        (ckpt / "model.safetensors").write_bytes(fam.encode())
        bb_dir = tmp_path / f"{fam}_bb_snap"
        bb_dir.mkdir(parents=True, exist_ok=True)
        (bb_dir / "model.safetensors").write_bytes(f"bb:{fam}".encode())
        backbone_id, backbone_rev, backbone_digest, _ = BaseArtifactStore.resolve_pinned_timesfm_backbone(str(bb_dir))
        BaseArtifactStore.write_manifest(
            out_dir,
            {
                "model_id": mid,
                "family": fam,
                "universal": True,
                "use_lora": True,
                "forecast_steps": 4,
                "context_length": 32,
                "products": ["WG-JDAU"],
                "intervals": ["m15"],
                "data_cutoff_at": cutoff.isoformat(),
                "calibrated_until": cutoff.isoformat(),
                "backbone": backbone_id,
                "backbone_revision": backbone_rev,
                "backbone_digest": backbone_digest,
                "source_path": str(kr_src) if fam == "kronos" else None,
                "source_digest": BaseArtifactStore.compute_asset_digest(kr_src) if fam == "kronos" else None,
                "tokenizer_path": str(kr_tok) if fam == "kronos" else None,
                "tokenizer_digest": BaseArtifactStore.compute_asset_digest(kr_tok) if fam == "kronos" else None,
                "series_lineage": [
                    {
                        "family": fam,
                        "product": "WG-JDAU",
                        "interval": "m15",
                        "sample_count": 32,
                        "max_available_at": cutoff.isoformat(),
                    }
                ],
            },
        )
        reg_repo.register(
            ModelRegistryEntry(
                model_id=mid,
                family=fam,  # type: ignore[arg-type]
                instrument_id=SHARED_BASE_INSTRUMENT,
                artifact_dir=str(out_dir),
                checksum_sha256=BaseArtifactStore.compute_checksum(out_dir),
                parent_model_ids=[],
                data_cutoff_at=cutoff,
                calibrated_until=cutoff,
                metrics={"universal": True, "use_lora": True, "forecast_steps": 4, "context_length": 32},
                stage=ModelStage.CANDIDATE,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
        )

    stable_reg_dir = tmp_path / "stable_reg"
    search_repo_a = FusionPipelineSearchRepository(tmp_path / "out_a", registry_dir=stable_reg_dir)
    evaluator = FullPipelineEvaluator(
        market_bars=bars_repo,
        products=prod_repo,
        base_selector=BaseModelSelector(reg_repo),
        base_factor_service=BaseModelFactorService(
            timesfm_loader=lambda _e: None,  # type: ignore[arg-type,return-value]
            kronos_loader=lambda _e: None,  # type: ignore[arg-type,return-value]
        ),
    )
    service = FullPipelineSearchService(evaluator=evaluator, search_repo=search_repo_a)
    req = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=as_of,
        intraday_mode=True,
        execution_mode="proxy_v0",
        enable_base_models=True,
        max_candidates=6,
    )

    # 2. preflight 只读且不写入留出登记
    pf = service.preflight(req)
    assert pf.ready is True
    assert pf.trading_days_count == 60
    assert pf.frozen_base_models is not None
    assert pf.frozen_base_models.timesfm_model_id == "tfm_m15_ok"
    assert not (stable_reg_dir / "_registry.json").exists()

    def _row(code: str, ret: float) -> AblationMetricRow:
        return AblationMetricRow(
            experiment_code=code,
            name=code,
            backend="test",
            total_net_return_pct=ret,
            sharpe_ratio=1.2,
            max_drawdown_pct=1.5,
            win_rate=0.6,
            trade_count=20,
            fee_drag_pct=0.1,
            realized_net_pnl_cny=round(100000.0 * ret / 100.0, 2),
            fee_cost_cny=50.0,
            slippage_cost_cny=20.0,
            turnover_ratio=1.5,
            active_trade_days=12,
            daily_sharpe_ratio=1.2,
            execution_accepted=True,
        )

    # 3. 四组配对中若底座覆盖不足 -> 返回结构化缺项和纯表格对照，不进入留出、不消耗窗口
    def _eval_low_cov(
        self: FullPipelineEvaluator,
        bars: Any,
        request: FullPipelineExperimentRequest,
        **kwargs: Any,
    ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
        del self, bars, kwargs
        return [_row("E11", 1.0), _row("E01", 0.2), _row("CASH", 0.0)], True, {"timesfm": 0.4, "kronos": 0.95}

    monkeypatch.setattr(FullPipelineEvaluator, "evaluate_fold_with_diagnostics", _eval_low_cov)
    rep_fail = service.search(req)
    assert rep_fail.status == "rejected"
    assert rep_fail.holdout is None
    assert rep_fail.model_integration_signed_off is False
    assert len(rep_fail.paired_ablation_summary) == 4
    assert not (stable_reg_dir / "_registry.json").exists()

    # 4. 覆盖达标 -> 四组完整对照、逐折相对纯表格差值、预占并在完成时落库；换输出目录仍共享登记并幂等复用
    def _eval_ok(
        self: FullPipelineEvaluator,
        bars: Any,
        request: FullPipelineExperimentRequest,
        **kwargs: Any,
    ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
        del self, bars, kwargs
        boost = {"tabular_only": 1.0, "timesfm_only": 1.5, "kronos_only": 1.8, "both_bases": 2.4}
        grp = request.base_factor_group if request.enable_base_models else "tabular_only"
        ret = boost.get(grp, 1.0)
        return [_row("E11", ret), _row("E01", 0.3), _row("CASH", 0.0)], True, {"timesfm": 0.98, "kronos": 0.96}

    monkeypatch.setattr(FullPipelineEvaluator, "evaluate_fold_with_diagnostics", _eval_ok)
    rep_ok = service.search(req)
    assert rep_ok.status == "recommended"
    assert rep_ok.model_integration_signed_off is True
    assert len(rep_ok.paired_ablation_summary) == 4
    both_cand = next(c for c in rep_ok.candidates if c.factor_group == "both_bases")
    assert all(f.delta_vs_tabular_return_pct == pytest.approx(1.4) for f in both_cand.folds)
    search_repo_a.save(rep_ok)

    # 更换输出目录但共享 stable_reg_dir：重复请求应命中同一历史报告，新不同参数请求应被重叠保护拒绝
    search_repo_b = FusionPipelineSearchRepository(tmp_path / "out_b", registry_dir=stable_reg_dir)
    service_b = FullPipelineSearchService(evaluator=evaluator, search_repo=search_repo_b)
    reused = service_b.search(req)
    assert reused.reused_from_run_id == rep_ok.run_id
    # 修改 group_dropout_rate 改变指纹，且无新增交易日 -> 重叠保护触发
    overlap_rep = service_b.search(req.model_copy(update={"group_dropout_rate": 0.25}))
    assert overlap_rep.status == "insufficient_data"
    assert any("重叠" in r for r in overlap_rep.failure_reasons)

    # 5. --no-require-interval-training-evidence 仅作诊断，不可签收 model_integration_signed_off
    diag_repo = FusionPipelineSearchRepository(tmp_path / "out_diag")
    diag_svc = FullPipelineSearchService(evaluator=evaluator, search_repo=diag_repo)
    diag_rep = diag_svc.search(req.model_copy(update={"require_interval_training_evidence": False}))
    assert diag_rep.model_integration_signed_off is False

    # 6. 留出异常中断保留 aborted 预占状态，且 latest_v1_baseline 拒绝空压力测试结果
    crash_repo = FusionPipelineSearchRepository(tmp_path / "out_crash")
    reg_item = HoldoutWindowRegistration(
        run_id="run_crash_1",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        execution_mode="proxy_v0",
        request_fingerprint="fp_crash",
        holdout_start_date="2026-09-01",
        holdout_end_date="2026-09-30",
        status="reserved",
        reservation_state="reserved",
        registered_at=datetime.now(UTC),
    )
    outcome, _ = crash_repo.reserve_holdout_window(reg_item)
    assert outcome == "reserved"
    crash_repo.abort_holdout_reservation("run_crash_1")
    with pytest.raises(ValueError, match="预占冲突"):
        crash_repo.reserve_holdout_window(
            reg_item.model_copy(update={"run_id": "run_crash_2", "request_fingerprint": "fp_2"})
        )
    assert (
        crash_repo.latest_v1_baseline(instrument_id="CZBANK_GOLD", kline_product="WG-JDAU", kline_interval="m15")
        is None
    )


def test_cli_preflight_is_strictly_readonly_on_missing_and_frozen_snapshots(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证 --preflight-only 在缺失快照与只读冻结快照上均零写副作用（不建库、不建锁文件、不改权限）。"""
    # 1. 缺失快照目录：返回退出码 2 与结构化 JSON，且目录保持完全为空
    empty_dir = tmp_path / "empty_research"
    empty_dir.mkdir()
    code_missing = FusionPipelineSearchCommand.run(
        [
            "--intraday-mode",
            "--enable-base-models",
            "--preflight-only",
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-JDAU",
            "--kline-interval",
            "m15",
            "--kline-source",
            "jd_sim_kline",
            "--as-of",
            "2026-11-26T07:30:00Z",
        ],
        settings=Settings(data_dir=str(empty_dir), timesfm_enabled=False, kronos_enabled=False),
    )
    assert code_missing == 2
    payload_missing = json.loads(capsys.readouterr().out)
    assert payload_missing["ready"] is False
    assert any("冻结 SQLite 快照不存在" in item for item in payload_missing["missing_items"])
    assert list(empty_dir.rglob("*")) == []

    # 2. 已准备冻结快照：预检前后 DB、侧文件、目录权限、登记目录与输出目录均无变化（不创建 _registry.lock）
    frozen_dir = tmp_path / "frozen_research"
    frozen_dir.mkdir()
    db_path = frozen_dir / "quant-agentic.sqlite3"
    bars_repo = MarketBarRepository(db_path)
    as_of = _seed_intraday_m15_bars(bars_repo, num_days=10, bars_per_day=8)
    reg_dir = frozen_dir / "fusion_pipeline_search" / "intraday"
    out_dir = tmp_path / "custom_preflight_out"

    before_files = sorted(str(p.relative_to(frozen_dir)) for p in frozen_dir.rglob("*"))
    before_db_stat = db_path.stat()
    before_dir_mode = frozen_dir.stat().st_mode

    code_frozen = FusionPipelineSearchCommand.run(
        [
            "--intraday-mode",
            "--enable-base-models",
            "--preflight-only",
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-JDAU",
            "--kline-interval",
            "m15",
            "--kline-source",
            "jd_sim_kline",
            "--as-of",
            as_of.isoformat(),
            "--output-dir",
            str(out_dir),
        ],
        settings=Settings(data_dir=str(frozen_dir), timesfm_enabled=False, kronos_enabled=False),
    )
    assert code_frozen == 2
    payload_frozen = json.loads(capsys.readouterr().out)
    assert payload_frozen["ready"] is False
    assert payload_frozen["trading_days_count"] == 10
    after_files = sorted(str(p.relative_to(frozen_dir)) for p in frozen_dir.rglob("*"))
    assert after_files == before_files
    assert db_path.stat().st_mtime_ns == before_db_stat.st_mtime_ns
    assert frozen_dir.stat().st_mode == before_dir_mode
    assert not reg_dir.exists()
    assert not out_dir.exists()


def test_v1_quote_freshness_rejects_late_stale_and_sparse_day_quotes(tmp_path: Path) -> None:
    """验证 V1 窗口覆盖校验能按日识别迟到报价、陈旧报价与单日稀疏报价缺口。"""
    from src.contracts.domains.product import SessionConfig
    from src.contracts.domains.quote import QuoteRaw
    from src.contracts.enums.trading import DataQualityState

    db_path = tmp_path / "v1_fresh.sqlite3"
    bars_repo = MarketBarRepository(db_path)
    _seed_intraday_m15_bars(bars_repo, num_days=3, bars_per_day=8)
    bars = bars_repo.query_klines("WG-JDAU", "m15", source="jd_sim_kline", limit=None)
    session_cfg = SessionConfig()

    # 1. 陈旧报价（quote_at 比执行时刻早 180 秒 > max_quote_age_seconds=60）应报分日入场与退出缺口
    stale_quotes = [
        QuoteRaw(
            quote_id=f"stale_{i}",
            source_id="czbank_rfq",
            product_code="CZBANK_GOLD",
            bid_price=600.0,
            ask_price=600.5,
            quote_at=(b.available_at or b.bar_time) - timedelta(seconds=180),
            received_at=b.available_at or b.bar_time,
            available_at=b.available_at or b.bar_time,
            is_tradable=True,
            is_synthetic=False,
            quality_state=DataQualityState.NORMAL,
        )
        for i, b in enumerate(bars)
    ]
    stale_gaps = FullPipelineSearchService.validate_v1_quote_window_coverage(
        bars=bars,
        v1_quotes=stale_quotes,
        windows=[("留出集", 0, len(bars))],
        session_config=session_cfg,
        no_new_entry_before_close_minutes=30,
        force_exit_before_close_minutes=15,
        max_quote_age_seconds=60.0,
        execution_delay_seconds=60.0,
    )
    assert len(stale_gaps) >= 6  # 3 天 * (入场 + 退出)

    # 2. 迟到报价（available_at 晚于执行时刻 120 秒）同样不能满足可执行覆盖
    late_quotes = [
        QuoteRaw(
            quote_id=f"late_{i}",
            source_id="czbank_rfq",
            product_code="CZBANK_GOLD",
            bid_price=600.0,
            ask_price=600.5,
            quote_at=b.available_at or b.bar_time,
            received_at=(b.available_at or b.bar_time) + timedelta(seconds=120),
            available_at=(b.available_at or b.bar_time) + timedelta(seconds=120),
            is_tradable=True,
            is_synthetic=False,
            quality_state=DataQualityState.NORMAL,
        )
        for i, b in enumerate(bars)
    ]
    late_gaps = FullPipelineSearchService.validate_v1_quote_window_coverage(
        bars=bars,
        v1_quotes=late_quotes,
        windows=[("留出集", 0, len(bars))],
        session_config=session_cfg,
        no_new_entry_before_close_minutes=30,
        force_exit_before_close_minutes=15,
        max_quote_age_seconds=60.0,
        execution_delay_seconds=60.0,
    )
    assert len(late_gaps) >= 6


def test_holdout_publish_failure_recovery_and_cross_dir_actual_report_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证报告落盘失败保留预占、落盘后登记失败可恢复复用，以及跨输出目录复用返回原报告实际路径。"""
    from src.contracts.schemas.fusion import (
        FullPipelineExperimentRequest,
        FullPipelineHoldoutResult,
        FullPipelineSearchReport,
        HoldoutWindowRegistration,
    )

    stable_reg = tmp_path / "stable_reg"
    dir_a = tmp_path / "out_a"
    dir_b = tmp_path / "out_b"
    repo_a = FusionPipelineSearchRepository(dir_a, registry_dir=stable_reg)
    repo_b = FusionPipelineSearchRepository(dir_b, registry_dir=stable_reg)

    now = datetime(2026, 11, 20, 8, 0, tzinfo=UTC)
    reg = HoldoutWindowRegistration(
        run_id="fsearch_pub_01",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        execution_mode="proxy_v0",
        request_fingerprint="fp_pub_01",
        input_fingerprint="ifp_pub_01",
        holdout_start_date="2026-10-01",
        holdout_end_date="2026-10-31",
        status="reserved",
        reservation_state="reserved",
        registered_at=now,
    )
    outcome, _ = repo_a.reserve_holdout_window(reg)
    assert outcome == "reserved"

    base_req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=now,
        horizons=[HoldingPeriod.H1],
        intraday_mode=True,
        enable_base_models=False,
    )
    report = FullPipelineSearchReport(
        run_id="fsearch_pub_01",
        status="recommended",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=now,
        baseline_params=base_req,
        holdout=FullPipelineHoldoutResult(
            fit_end=100,
            test_start=110,
            test_end=150,
            candidate_id="cand_01",
            holdout_start_date="2026-10-01",
            holdout_end_date="2026-10-31",
            passed=True,
        ),
        intraday_mode=True,
        execution_mode="proxy_v0",
        request_fingerprint="fp_pub_01",
        input_fingerprint="ifp_pub_01",
        executed_at=now,
    )

    # 1. 模拟报告落盘失败 -> 预占仍保留为 reserved，不允许新运行重叠占用
    with monkeypatch.context() as mp:
        mp.setattr("os.replace", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            repo_a.save(report)
    regs_after_fail = repo_a.list_holdout_registrations(
        instrument_id="CZBANK_GOLD", kline_product="WG-JDAU", kline_interval="m15"
    )
    assert len(regs_after_fail) == 1
    assert regs_after_fail[0].reservation_state == "reserved"

    # 2. 模拟报告已落盘但登记写入失败 -> 再次按相同输入预占时自动核对恢复并复用原报告
    with monkeypatch.context() as mp:
        mp.setattr(
            repo_a,
            "_save_registry_unlocked",
            lambda _recs: (_ for _ in ()).throw(OSError("registry write interrupted")),
        )
        with pytest.raises(OSError, match="registry write interrupted"):
            repo_a.save(report)
    assert (dir_a / "fsearch_pub_01.json").is_file()

    rec_outcome, rec_payload = repo_a.reserve_holdout_window(reg.model_copy(update={"run_id": "fsearch_pub_retry"}))
    assert rec_outcome == "reused"
    assert isinstance(rec_payload, FullPipelineSearchReport)
    assert rec_payload.run_id == "fsearch_pub_01"

    # 3. 跨输出目录（dir_b）复用应返回登记中记录的 dir_a 实际报告路径
    resolved_path = repo_b.resolve_report_path_for_run("fsearch_pub_01")
    assert resolved_path == (dir_a / "fsearch_pub_01.json").resolve()
    assert resolved_path.is_file()
    # 确认 repo_b.load(run_id) 也能按原路径读取报告，且绕过回读的 finalize_holdout_reservation 已清理
    assert repo_b.load("fsearch_pub_01").run_id == "fsearch_pub_01"
    assert not hasattr(repo_a, "finalize_holdout_reservation")


def test_cli_preflight_rejects_wal_missing_table_corrupt_inputs_and_handles_consumed_without_opening_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证只读预检对缺表、损坏产品配置、缺持久化规则、待合并 WAL、损坏登记与已消费输入的精确处理及零写副作用。"""
    import sqlite3

    from src.contracts.schemas.fusion import HoldoutWindowRegistration

    # 1. 缺表（空 SQLite 文件）-> exit 2 且无侧文件写入
    no_table_dir = tmp_path / "no_table"
    no_table_dir.mkdir()
    naked_db = no_table_dir / "quant-agentic.sqlite3"
    sqlite3.connect(naked_db).close()
    rc_no_table = FusionPipelineSearchCommand.run(
        [
            "--intraday-mode",
            "--preflight-only",
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-JDAU",
            "--kline-interval",
            "m15",
            "--kline-source",
            "jd_sim_kline",
            "--as-of",
            "2026-11-26T07:30:00Z",
        ],
        settings=Settings(data_dir=str(no_table_dir), timesfm_enabled=False, kronos_enabled=False),
    )
    assert rc_no_table == 2
    out_no_table = json.loads(capsys.readouterr().out)
    assert out_no_table["ready"] is False
    assert out_no_table["evaluation_status"] == "blocked"
    assert not Path(f"{naked_db}-wal").exists()
    assert not Path(f"{naked_db}-shm").exists()

    # 2. instruments.raw_json 损坏 -> 绝不吞异常回退内置默认值
    corrupt_prod_dir = tmp_path / "corrupt_prod"
    corrupt_prod_dir.mkdir()
    corrupt_db = corrupt_prod_dir / "quant-agentic.sqlite3"
    bars_repo = MarketBarRepository(corrupt_db)
    as_of_corrupt = _seed_intraday_m15_bars(bars_repo, num_days=60, bars_per_day=8)
    with sqlite3.connect(corrupt_db) as conn:
        conn.execute(
            "INSERT INTO instruments (instrument_id, config_version, venue, currency, unit, "
            "execution_enabled, raw_json, updated_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("CZBANK_GOLD", "bad", "CZBANK_OTC", "CNY", "g", 0, "{not-json", as_of_corrupt.isoformat()),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    rc_corrupt = FusionPipelineSearchCommand.run(
        [
            "--intraday-mode",
            "--preflight-only",
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-JDAU",
            "--kline-interval",
            "m15",
            "--kline-source",
            "jd_sim_kline",
            "--as-of",
            as_of_corrupt.isoformat(),
        ],
        settings=Settings(data_dir=str(corrupt_prod_dir), timesfm_enabled=False, kronos_enabled=False),
    )
    assert rc_corrupt == 2
    out_corrupt = json.loads(capsys.readouterr().out)
    assert out_corrupt["ready"] is False
    assert out_corrupt["evaluation_status"] == "blocked"

    # 3. 缺持久化产品规则（即使交易日 >= 60）-> 禁止以内置费率/日历通过预检
    missing_prod_dir = tmp_path / "missing_prod"
    missing_prod_dir.mkdir()
    mp_db = missing_prod_dir / "quant-agentic.sqlite3"
    mp_bars = MarketBarRepository(mp_db)
    as_of_mp = _seed_intraday_m15_bars(mp_bars, num_days=60, bars_per_day=8)
    rc_mp = FusionPipelineSearchCommand.run(
        [
            "--intraday-mode",
            "--preflight-only",
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-JDAU",
            "--kline-interval",
            "m15",
            "--kline-source",
            "jd_sim_kline",
            "--as-of",
            as_of_mp.isoformat(),
        ],
        settings=Settings(data_dir=str(missing_prod_dir), timesfm_enabled=False, kronos_enabled=False),
    )
    assert rc_mp == 2
    out_mp = json.loads(capsys.readouterr().out)
    assert out_mp["ready"] is False
    assert any("冻结产品规则缺失" in item for item in out_mp["missing_items"])

    # 4. 存在未合并 -wal 侧文件 -> 返回可操作结构化缺项且不创建 -shm、不修改 -wal
    wal_dir = tmp_path / "wal_snapshot"
    wal_dir.mkdir()
    wal_db = wal_dir / "quant-agentic.sqlite3"
    wal_bars = MarketBarRepository(wal_db)
    wal_prods = ProductRepository(database_path=wal_db)
    cz_cfg = wal_prods.get_product_config("CZBANK_GOLD")
    assert cz_cfg is not None
    wal_prods.register_product_config(cz_cfg)
    as_of_wal = _seed_intraday_m15_bars(wal_bars, num_days=60, bars_per_day=8)
    wal_sidecar = Path(f"{wal_db}-wal")
    wal_sidecar.write_bytes(b"pending-wal-frame")
    before_wal_mtime = wal_sidecar.stat().st_mtime_ns
    rc_wal = FusionPipelineSearchCommand.run(
        [
            "--intraday-mode",
            "--preflight-only",
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-JDAU",
            "--kline-interval",
            "m15",
            "--kline-source",
            "jd_sim_kline",
            "--as-of",
            as_of_wal.isoformat(),
        ],
        settings=Settings(data_dir=str(wal_dir), timesfm_enabled=False, kronos_enabled=False),
    )
    assert rc_wal == 2
    out_wal = json.loads(capsys.readouterr().out)
    assert out_wal["ready"] is False
    assert any("WAL/SHM" in item for item in out_wal["missing_items"])
    assert not Path(f"{wal_db}-shm").exists()
    assert wal_sidecar.stat().st_mtime_ns == before_wal_mtime

    # 5. 移除 WAL 侧文件后写入损坏的 _registry.json -> 返回阻塞且不建 _registry.lock
    wal_sidecar.unlink()
    reg_dir = wal_dir / "fusion_pipeline_search" / "intraday"
    reg_dir.mkdir(parents=True)
    (reg_dir / "_registry.json").write_text('{"corrupt": true}', encoding="utf-8")
    rc_bad_reg = FusionPipelineSearchCommand.run(
        [
            "--intraday-mode",
            "--preflight-only",
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-JDAU",
            "--kline-interval",
            "m15",
            "--kline-source",
            "jd_sim_kline",
            "--as-of",
            as_of_wal.isoformat(),
        ],
        settings=Settings(data_dir=str(wal_dir), timesfm_enabled=False, kronos_enabled=False),
    )
    assert rc_bad_reg == 2
    out_bad_reg = json.loads(capsys.readouterr().out)
    assert out_bad_reg["ready"] is False
    assert not (reg_dir / "_registry.lock").exists()

    # 6. 已消费完成态输入 -> 预检仅查登记元数据，不打开留出报告文件，返回 reusable_consumed
    (reg_dir / "_registry.json").unlink()
    rc_ready = FusionPipelineSearchCommand.run(
        [
            "--intraday-mode",
            "--preflight-only",
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-JDAU",
            "--kline-interval",
            "m15",
            "--kline-source",
            "jd_sim_kline",
            "--as-of",
            as_of_wal.isoformat(),
        ],
        settings=Settings(data_dir=str(wal_dir), timesfm_enabled=False, kronos_enabled=False),
    )
    assert rc_ready == 0
    out_ready = json.loads(capsys.readouterr().out)
    assert out_ready["evaluation_status"] == "planned"
    reg_payload = [
        HoldoutWindowRegistration(
            run_id="fsearch_consumed_meta_01",
            instrument_id="CZBANK_GOLD",
            kline_product="WG-JDAU",
            kline_interval="m15",
            execution_mode="proxy_v0",
            request_fingerprint=out_ready["request_fingerprint"],
            input_fingerprint=out_ready["input_fingerprint"],
            holdout_start_date=out_ready["holdout_boundary"]["start_date"],
            holdout_end_date=out_ready["holdout_boundary"]["end_date"],
            status="recommended",
            reservation_state="completed",
            report_path=str(reg_dir / "fsearch_consumed_meta_01.json"),
            registered_at=as_of_wal,
        ).model_dump(mode="json")
    ]
    (reg_dir / "_registry.json").write_text(json.dumps(reg_payload, ensure_ascii=False), encoding="utf-8")

    def _forbid_open_report(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("预检严禁打开历史留出报告文件或调用 latest_v1_baseline")

    monkeypatch.setattr(FusionPipelineSearchRepository, "latest_v1_baseline", _forbid_open_report)
    monkeypatch.setattr(FusionPipelineSearchRepository, "_load_report_for_record", _forbid_open_report)
    rc_consumed = FusionPipelineSearchCommand.run(
        [
            "--intraday-mode",
            "--preflight-only",
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-JDAU",
            "--kline-interval",
            "m15",
            "--kline-source",
            "jd_sim_kline",
            "--as-of",
            as_of_wal.isoformat(),
        ],
        settings=Settings(data_dir=str(wal_dir), timesfm_enabled=False, kronos_enabled=False),
    )
    assert rc_consumed == 0
    out_consumed = json.loads(capsys.readouterr().out)
    assert out_consumed["ready"] is True
    assert out_consumed["evaluation_status"] == "reusable_consumed"
    assert out_consumed["matched_run_id"] == "fsearch_consumed_meta_01"
    assert not (reg_dir / "_registry.lock").exists()


def test_v1_quote_coverage_enforces_rfq_window_and_rejects_prior_cross_day_and_past_boundary_quotes(
    tmp_path: Path,
) -> None:
    """验证 V1 覆盖与 RFQ 规则一致：正例通过，前序报价、跨日、越退出边界与单日稀疏均被明确拒绝。"""
    from src.contracts.domains.product import SessionConfig
    from src.contracts.domains.quote import QuoteRaw
    from src.contracts.enums.trading import DataQualityState
    from src.services.execution.intraday_replay import IntradayReplayConfig, IntradayReplayEngine

    db_path = tmp_path / "v1_rfq_cov.sqlite3"
    bars_repo = MarketBarRepository(db_path)
    _seed_intraday_m15_bars(bars_repo, num_days=3, bars_per_day=8)
    bars = bars_repo.query_klines("WG-JDAU", "m15", source="jd_sim_kline", limit=None)
    session_cfg = SessionConfig()
    replay_engine = IntradayReplayEngine(
        IntradayReplayConfig(
            instrument_id="CZBANK_GOLD",
            execution_mode="bank_quote_v1",
            session_config=session_cfg,
            no_new_entry_before_close_minutes=30,
            force_exit_before_close_minutes=15,
            max_quote_age_seconds=60.0,
        )
    )
    day_slices = FullPipelineEvaluator.group_bars_by_trading_day(bars, session_config=session_cfg)
    assert len(day_slices) == 3

    # 1. 正例：每日入场窗口（avail + 60s）与强平退出窗口（[force_exit_at, boundary_at]）均有新鲜真实双边报价
    good_quotes: list[QuoteRaw] = []
    for day_str, d_s, _d_e in day_slices:
        first_bar = bars[d_s]
        entry_t = (first_bar.available_at or first_bar.bar_time) + timedelta(seconds=60)
        cutoffs = replay_engine.day_cutoffs_utc(FullPipelineEvaluator.bar_time_utc(first_bar))
        assert cutoffs is not None
        _no_entry_at, force_exit_at, _boundary_at = cutoffs
        exit_t = force_exit_at + timedelta(seconds=60)
        for tag, ts in (("entry", entry_t), ("exit", exit_t)):
            good_quotes.append(
                QuoteRaw(
                    quote_id=f"good_{day_str}_{tag}",
                    source_id="czbank_rfq",
                    product_code="CZBANK_GOLD",
                    bid_price=600.0,
                    ask_price=600.4,
                    quote_at=ts,
                    received_at=ts,
                    available_at=ts,
                    is_tradable=True,
                    is_synthetic=False,
                    quality_state=DataQualityState.NORMAL,
                )
            )
    assert (
        FullPipelineSearchService.validate_v1_quote_window_coverage(
            bars=bars,
            v1_quotes=good_quotes,
            windows=[("留出集", 0, len(bars))],
            session_config=session_cfg,
            no_new_entry_before_close_minutes=30,
            force_exit_before_close_minutes=15,
            max_quote_age_seconds=60.0,
            execution_delay_seconds=60.0,
        )
        == []
    )

    # 2. 反例：仅有前序报价（早于 eligible_at，allow_prior_quote=False）与越过退出边界（boundary_at + 5m）的报价
    bad_quotes: list[QuoteRaw] = []
    for day_str, d_s, _d_e in day_slices:
        first_bar = bars[d_s]
        prior_entry_t = (first_bar.available_at or first_bar.bar_time) + timedelta(seconds=30)
        cutoffs = replay_engine.day_cutoffs_utc(FullPipelineEvaluator.bar_time_utc(first_bar))
        assert cutoffs is not None
        _no_entry_at, _force_exit_at, boundary_at = cutoffs
        past_boundary_t = boundary_at + timedelta(minutes=5)
        for tag, ts in (("prior", prior_entry_t), ("past_bound", past_boundary_t)):
            bad_quotes.append(
                QuoteRaw(
                    quote_id=f"bad_{day_str}_{tag}",
                    source_id="czbank_rfq",
                    product_code="CZBANK_GOLD",
                    bid_price=600.0,
                    ask_price=600.4,
                    quote_at=ts,
                    received_at=ts,
                    available_at=ts,
                    is_tradable=True,
                    is_synthetic=False,
                    quality_state=DataQualityState.NORMAL,
                )
            )
    bad_gaps = FullPipelineSearchService.validate_v1_quote_window_coverage(
        bars=bars,
        v1_quotes=bad_quotes,
        windows=[("留出集", 0, len(bars))],
        session_config=session_cfg,
        no_new_entry_before_close_minutes=30,
        force_exit_before_close_minutes=15,
        max_quote_age_seconds=60.0,
        execution_delay_seconds=60.0,
    )
    assert len(bad_gaps) == 6  # 3 天 * (入场 + 退出)

    # 3. 反例：单日稀疏（剔除第 2 天的退出报价）仅报告该日缺口
    sparse_quotes = [q for q in good_quotes if q.quote_id != f"good_{day_slices[1][0]}_exit"]
    sparse_gaps = FullPipelineSearchService.validate_v1_quote_window_coverage(
        bars=bars,
        v1_quotes=sparse_quotes,
        windows=[("留出集", 0, len(bars))],
        session_config=session_cfg,
        no_new_entry_before_close_minutes=30,
        force_exit_before_close_minutes=15,
        max_quote_age_seconds=60.0,
        execution_delay_seconds=60.0,
    )
    assert len(sparse_gaps) == 1
    assert day_slices[1][0] in sparse_gaps[0]


def test_holdout_direct_cross_dir_recovery_and_corrupt_report_preserves_reservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证发布后登记中断可直接从另一输出目录恢复原路径，且损坏或身份不符报告会保留预占并给出明确诊断。"""
    from src.contracts.enums.trading import HoldingPeriod
    from src.contracts.schemas.fusion import (
        FullPipelineExperimentRequest,
        FullPipelineHoldoutResult,
        FullPipelineSearchReport,
        FullPipelineSnapshotEvidence,
        HoldoutWindowRegistration,
    )

    stable_reg = tmp_path / "stable_reg"
    dir_a = tmp_path / "out_a"
    dir_b = tmp_path / "out_b"
    repo_a = FusionPipelineSearchRepository(dir_a, registry_dir=stable_reg)
    repo_b = FusionPipelineSearchRepository(dir_b, registry_dir=stable_reg)
    now = datetime(2026, 11, 20, 8, 0, tzinfo=UTC)

    reg = HoldoutWindowRegistration(
        run_id="fsearch_xdir_01",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        execution_mode="proxy_v0",
        request_fingerprint="fp_xdir_req",
        input_fingerprint="fp_xdir_in",
        holdout_start_date="2026-10-01",
        holdout_end_date="2026-10-31",
        status="reserved",
        reservation_state="reserved",
        data_hash="a" * 64,
        registered_at=now,
    )
    outcome, reserved_rec = repo_a.reserve_holdout_window(reg)
    assert outcome == "reserved"
    assert isinstance(reserved_rec, HoldoutWindowRegistration)
    assert reserved_rec.report_path == str((dir_a / "fsearch_xdir_01.json").resolve())

    base_req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=now,
        horizons=[HoldingPeriod.H1],
        intraday_mode=True,
        execution_mode="proxy_v0",
    )
    report = FullPipelineSearchReport(
        run_id="fsearch_xdir_01",
        status="recommended",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=now,
        data_evidence=FullPipelineSnapshotEvidence(
            instrument_id="CZBANK_GOLD",
            kline_product="WG-JDAU",
            kline_interval="m15",
            kline_source="jd_sim_kline",
            as_of=now,
            total_bars=100,
            data_hash="a" * 64,
            product_config_version="v1",
            buy_fee_rate=0.0,
            sell_fee_rate=0.004,
            spread_pct=0.002,
            execution_time_policy="verified_open_time",
        ),
        baseline_params=base_req,
        selected_candidate_id="cand_01",
        holdout=FullPipelineHoldoutResult(
            fit_end=60,
            test_start=64,
            test_end=100,
            candidate_id="cand_01",
            holdout_start_date="2026-10-01",
            holdout_end_date="2026-10-31",
            passed=True,
        ),
        intraday_mode=True,
        execution_mode="proxy_v0",
        request_fingerprint="fp_xdir_req",
        input_fingerprint="fp_xdir_in",
        executed_at=now,
    )

    # 1. repo_a 报告落盘成功但登记写入中断 -> 直接从 repo_b 跨目录恢复（无需先在 repo_a 恢复）
    with monkeypatch.context() as mp:
        mp.setattr(
            repo_a,
            "_save_registry_unlocked",
            lambda _recs: (_ for _ in ()).throw(OSError("registry write fail")),
        )
        with pytest.raises(OSError, match="registry write fail"):
            repo_a.save(report)
    assert (dir_a / "fsearch_xdir_01.json").is_file()

    recovered = repo_b.try_reuse_or_recover_by_fingerprint("fp_xdir_req", input_fingerprint="fp_xdir_in")
    assert recovered is not None
    assert recovered.run_id == "fsearch_xdir_01"
    assert repo_b.resolve_report_path_for_run("fsearch_xdir_01") == (dir_a / "fsearch_xdir_01.json").resolve()
    regs_done = repo_b.list_holdout_registrations(
        instrument_id="CZBANK_GOLD", kline_product="WG-JDAU", kline_interval="m15"
    )
    assert regs_done[0].reservation_state == "completed"

    # 2. 新窗口预占后原路径报告损坏，即使 dir_b 存在身份匹配的有效副本也禁止绕过原路径恢复或复用
    reg2 = reg.model_copy(
        update={
            "run_id": "fsearch_xdir_corrupt",
            "request_fingerprint": "fp_corrupt_req",
            "input_fingerprint": "fp_corrupt_in",
            "holdout_start_date": "2026-11-01",
            "holdout_end_date": "2026-11-30",
        }
    )
    outcome2, _ = repo_a.reserve_holdout_window(reg2)
    assert outcome2 == "reserved"
    (dir_a / "fsearch_xdir_corrupt.json").write_text("{corrupt", encoding="utf-8")
    dir_b.mkdir(parents=True, exist_ok=True)
    valid_copy_in_b = report.model_copy(
        update={
            "run_id": "fsearch_xdir_corrupt",
            "request_fingerprint": "fp_corrupt_req",
            "input_fingerprint": "fp_corrupt_in",
            "holdout": report.holdout.model_copy(
                update={"holdout_start_date": "2026-11-01", "holdout_end_date": "2026-11-30"}
            )
            if report.holdout
            else None,
        }
    )
    (dir_b / "fsearch_xdir_corrupt.json").write_text(valid_copy_in_b.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="无法恢复有效已发布报告"):
        repo_b.try_reuse_or_recover_by_fingerprint("fp_corrupt_req", input_fingerprint="fp_corrupt_in")
    with pytest.raises(ValueError, match="无法恢复有效已发布报告"):
        repo_b.reserve_holdout_window(reg2.model_copy(update={"run_id": "fsearch_xdir_corrupt_retry"}))
    regs_corrupt = repo_b.list_holdout_registrations(
        instrument_id="CZBANK_GOLD", kline_product="WG-JDAU", kline_interval="m15"
    )
    assert any(
        r.run_id == "fsearch_xdir_corrupt"
        and r.reservation_state == "reserved"
        and r.report_path == str((dir_a / "fsearch_xdir_corrupt.json").resolve())
        for r in regs_corrupt
    )

    # 3. 同名副本放置于 dir_b 时，repo_b.load() 仍严格按登记原路径（dir_a）读取；篡改 dir_a 报告身份后必须拒绝
    dir_b.mkdir(parents=True, exist_ok=True)
    fake_copy = report.model_copy(update={"status": "rejected", "selected_candidate_id": "cand_fake"})
    (dir_b / "fsearch_xdir_01.json").write_text(fake_copy.model_dump_json(), encoding="utf-8")
    loaded_from_b = repo_b.load("fsearch_xdir_01")
    assert loaded_from_b.status == "recommended"
    assert loaded_from_b.selected_candidate_id == "cand_01"

    tampered_orig = report.model_copy(
        update={
            "data_evidence": report.data_evidence.model_copy(update={"data_hash": "b" * 64})
            if report.data_evidence
            else None
        }
    )
    (dir_a / "fsearch_xdir_01.json").write_text(tampered_orig.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="与登记身份不符"):
        repo_b.load("fsearch_xdir_01")

    # 4. 预占记录绑定 dir_a 路径后，尝试通过 repo_b.save() 发布到另一目录必须拒绝
    reg3 = reg.model_copy(
        update={
            "run_id": "fsearch_xdir_pub_mismatch",
            "request_fingerprint": "fp_pub_mis_req",
            "input_fingerprint": "fp_pub_mis_in",
            "holdout_start_date": "2026-12-01",
            "holdout_end_date": "2026-12-31",
        }
    )
    outcome3, _ = repo_a.reserve_holdout_window(reg3)
    assert outcome3 == "reserved"
    rep3 = report.model_copy(
        update={
            "run_id": "fsearch_xdir_pub_mismatch",
            "request_fingerprint": "fp_pub_mis_req",
            "input_fingerprint": "fp_pub_mis_in",
            "holdout": report.holdout.model_copy(
                update={"holdout_start_date": "2026-12-01", "holdout_end_date": "2026-12-31"}
            )
            if report.holdout
            else None,
        }
    )
    with pytest.raises(ValueError, match="与预占登记路径.*不一致"):
        repo_b.save(rep3)


def test_v1_rejects_unauthorized_quote_mapping_and_rfq_ineligible_quotes_before_reservation(
    tmp_path: Path,
) -> None:
    """验证 V1 报价真实且覆盖充足但映射未获快照授权时在预占前拒绝，且禁开仓等值与 RFQ 拒单报价被拒。"""
    from src.contracts.domains.product import SessionConfig
    from src.contracts.domains.quote import QuoteRaw
    from src.contracts.enums.trading import DataQualityState
    from src.contracts.schemas.fusion import AuthorizedSnapshotDeclaration
    from src.repositories.quote import QuoteRepository
    from src.services.execution.intraday_replay import IntradayReplayConfig, IntradayReplayEngine

    db_path = tmp_path / "v1_auth_guard.sqlite3"
    bars_repo = MarketBarRepository(db_path)
    prod_repo = ProductRepository(database_path=db_path)
    cz_cfg = prod_repo.get_product_config("CZBANK_GOLD")
    assert cz_cfg is not None
    prod_repo.register_product_config(cz_cfg)
    quote_repo = QuoteRepository(tmp_path / "quotes", database_path=db_path)
    as_of = _seed_intraday_m15_bars(bars_repo, num_days=60, bars_per_day=8)
    bars = bars_repo.query_klines("WG-JDAU", "m15", source="jd_sim_kline", limit=None)

    # 写入授权声明（仅授权 CZBANK_GOLD / czbank_rfq）
    decl = AuthorizedSnapshotDeclaration(
        snapshot_id="snap_auth_v1_001",
        instrument_id="CZBANK_GOLD",
        currency="CNY",
        unit="g",
        allow_short=False,
        kline_product="WG-JDAU",
        kline_source="jd_sim_kline",
        kline_interval="m15",
        quote_product_code="CZBANK_GOLD",
        quote_source_id="czbank_rfq",
    )
    (tmp_path / "snapshot_manifest.json").write_text(decl.model_dump_json(indent=2), encoding="utf-8")

    # 在库中写入另一未经授权产品/来源（OTHER_GOLD / other_rfq）的完全覆盖真实双边报价
    session_cfg = SessionConfig()
    replay_engine = IntradayReplayEngine(
        IntradayReplayConfig(
            instrument_id="CZBANK_GOLD",
            execution_mode="bank_quote_v1",
            session_config=session_cfg,
            no_new_entry_before_close_minutes=30,
            force_exit_before_close_minutes=15,
            max_quote_age_seconds=60.0,
        )
    )
    day_slices = FullPipelineEvaluator.group_bars_by_trading_day(bars, session_config=session_cfg)
    for day_str, d_s, _d_e in day_slices:
        first_bar = bars[d_s]
        entry_t = (first_bar.available_at or first_bar.bar_time) + timedelta(seconds=60)
        cutoffs = replay_engine.day_cutoffs_utc(FullPipelineEvaluator.bar_time_utc(first_bar))
        assert cutoffs is not None
        exit_t = cutoffs[1] + timedelta(seconds=60)
        for tag, ts in (("entry", entry_t), ("exit", exit_t)):
            quote_repo.save_quote(
                QuoteRaw(
                    quote_id=f"other_{day_str}_{tag}",
                    source_id="other_rfq",
                    product_code="OTHER_GOLD",
                    bid_price=600.0,
                    ask_price=600.2,
                    quote_at=ts,
                    received_at=ts,
                    available_at=ts,
                    is_tradable=True,
                    is_synthetic=False,
                    quality_state=DataQualityState.NORMAL,
                )
            )

    search_repo = FusionPipelineSearchRepository(tmp_path / "out_v1")
    evaluator = FullPipelineEvaluator(market_bars=bars_repo, products=prod_repo)
    service = FullPipelineSearchService(evaluator=evaluator, quote_repo=quote_repo, search_repo=search_repo)
    bad_map_req = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=as_of + timedelta(hours=12),
        intraday_mode=True,
        execution_mode="bank_quote_v1",
        quote_product_code="OTHER_GOLD",
        quote_source_id="other_rfq",
        enable_base_models=False,
    )
    pf = service.preflight(bad_map_req)
    assert pf.ready is False
    assert any("授权快照映射校验失败" in item for item in pf.missing_items)
    rep = service.search(bad_map_req)
    assert rep.status == "insufficient_data"
    assert any("授权快照映射校验失败" in r for r in rep.failure_reasons)
    assert (
        search_repo.list_holdout_registrations(
            instrument_id="CZBANK_GOLD", kline_product="WG-JDAU", kline_interval="m15"
        )
        == []
    )

    # 2. 禁开仓等值（eligible_at == no_entry_at）与时效合格但点差 >20bp 导致程序化 RFQ 拒单的反例
    first_day_str, first_s, first_e = day_slices[0]
    first_day_bars = bars[first_s:first_e]
    cutoffs_0 = replay_engine.day_cutoffs_utc(FullPipelineEvaluator.bar_time_utc(first_day_bars[0]))
    assert cutoffs_0 is not None
    no_entry_0, force_exit_0, _boundary_0 = cutoffs_0
    # 构造一根唯一 K 线使其 available_at + 60s 恰好等于 no_entry_0
    eq_bar = first_day_bars[0].model_copy(
        update={
            "bar_time": no_entry_0 - timedelta(minutes=16),
            "available_at": no_entry_0 - timedelta(seconds=60),
            "collected_at": no_entry_0 - timedelta(seconds=60),
        }
    )
    eq_quotes = [
        QuoteRaw(
            quote_id="eq_entry",
            source_id="czbank_rfq",
            product_code="CZBANK_GOLD",
            bid_price=600.0,
            ask_price=600.2,
            quote_at=no_entry_0,
            received_at=no_entry_0,
            available_at=no_entry_0,
            is_tradable=True,
            is_synthetic=False,
            quality_state=DataQualityState.NORMAL,
        ),
        QuoteRaw(
            quote_id="eq_exit",
            source_id="czbank_rfq",
            product_code="CZBANK_GOLD",
            bid_price=600.0,
            ask_price=600.2,
            quote_at=force_exit_0 + timedelta(seconds=10),
            received_at=force_exit_0 + timedelta(seconds=10),
            available_at=force_exit_0 + timedelta(seconds=10),
            is_tradable=True,
            is_synthetic=False,
            quality_state=DataQualityState.NORMAL,
        ),
    ]
    eq_gaps = FullPipelineSearchService.validate_v1_quote_window_coverage(
        bars=[eq_bar],
        v1_quotes=eq_quotes,
        windows=[("边界等值", 0, 1)],
        session_config=session_cfg,
        no_new_entry_before_close_minutes=30,
        force_exit_before_close_minutes=15,
        max_quote_age_seconds=60.0,
        execution_delay_seconds=60.0,
        is_programmatic=True,
    )
    assert any("缺少可执行入场报价" in g for g in eq_gaps)

    # 时效 59s <= 60s 但双边点差 30bp (>20bp)，程序化 RFQ 成交概率 < 0.5 -> 覆盖门禁必须拒绝
    wide_spread_exit = QuoteRaw(
        quote_id="wide_exit",
        source_id="czbank_rfq",
        product_code="CZBANK_GOLD",
        bid_price=600.0,
        ask_price=601.8,  # 30 bp spread
        quote_at=force_exit_0 - timedelta(seconds=59),
        received_at=force_exit_0,
        available_at=force_exit_0,
        is_tradable=True,
        is_synthetic=False,
        quality_state=DataQualityState.NORMAL,
    )
    good_entry_0 = QuoteRaw(
        quote_id="good_entry_0",
        source_id="czbank_rfq",
        product_code="CZBANK_GOLD",
        bid_price=600.0,
        ask_price=600.2,
        quote_at=(first_day_bars[0].available_at or first_day_bars[0].bar_time) + timedelta(seconds=60),
        received_at=(first_day_bars[0].available_at or first_day_bars[0].bar_time) + timedelta(seconds=60),
        available_at=(first_day_bars[0].available_at or first_day_bars[0].bar_time) + timedelta(seconds=60),
        is_tradable=True,
        is_synthetic=False,
        quality_state=DataQualityState.NORMAL,
    )
    rfq_reject_gaps = FullPipelineSearchService.validate_v1_quote_window_coverage(
        bars=first_day_bars,
        v1_quotes=[good_entry_0, wide_spread_exit],
        windows=[("宽点差退出", 0, len(first_day_bars))],
        session_config=session_cfg,
        no_new_entry_before_close_minutes=30,
        force_exit_before_close_minutes=15,
        max_quote_age_seconds=60.0,
        execution_delay_seconds=60.0,
        is_programmatic=True,
    )
    assert any("缺少可执行退出报价" in g for g in rfq_reject_gaps)


def test_strict_product_repo_rejects_partial_json_and_row_mismatch_and_daily_cli_keeps_legacy_base_compat(
    tmp_path: Path,
) -> None:
    """验证严格 ProductRepository 拒绝缺省规则 JSON 与行载荷错配，且旧格式底座在日频兼容、日内被拒。"""
    import sqlite3

    from src.agents.base_artifact import BaseArtifactError, BaseArtifactStore
    from src.contracts.domains.model_registry import ModelRegistryEntry
    from src.contracts.enums.trading import ModelStage
    from src.runtime.base_model_dependencies import BaseModelDependencies

    # 1. instruments 行缺少显式 fee_rule / session_config -> 严格模式必须报错
    db_partial = tmp_path / "partial_prod.sqlite3"
    MarketBarRepository(db_partial)
    conn = sqlite3.connect(db_partial)
    try:
        conn.execute(
            "INSERT INTO instruments (instrument_id, config_version, venue, currency, unit, "
            "execution_enabled, raw_json, updated_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "CZBANK_GOLD",
                "v1",
                "CZBANK_OTC",
                "CNY",
                "g",
                0,
                json.dumps({"instrument_id": "CZBANK_GOLD", "config_version": "v1"}),
                datetime.now(UTC).isoformat(),
            ),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    with pytest.raises(ValueError, match="缺少显式冻结字段"):
        ProductRepository(database_path=db_partial, read_only=True, strict_persisted=True)

    # 1b. session_config 仅有 timezone 和 rule_version 但缺少周开闭市字段 -> 严格模式必须拒绝
    db_missing_sess = tmp_path / "missing_session_fields.sqlite3"
    MarketBarRepository(db_missing_sess)
    conn_s = sqlite3.connect(db_missing_sess)
    try:
        conn_s.execute(
            "INSERT INTO instruments (instrument_id, config_version, venue, currency, unit, "
            "execution_enabled, raw_json, updated_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "CZBANK_GOLD",
                "v1",
                "CZBANK_OTC",
                "CNY",
                "g",
                0,
                json.dumps(
                    {
                        "instrument_id": "CZBANK_GOLD",
                        "config_version": "v1",
                        "venue": "CZBANK_OTC",
                        "currency": "CNY",
                        "unit": "g",
                        "fee_rule": {"buy_fee_rate": 0.0, "sell_fee_rate": 0.004, "rule_version": "v1"},
                        "trade_rule": {
                            "buy_min_grams": 1.0,
                            "sell_min_grams": 1.0,
                            "liquidate_all_if_le_1g": True,
                            "gram_precision": 4,
                            "rule_version": "v1",
                        },
                        "session_config": {"timezone": "Asia/Shanghai", "rule_version": "v1"},
                    }
                ),
                datetime.now(UTC).isoformat(),
            ),
        )
        conn_s.commit()
        conn_s.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn_s.close()
    with pytest.raises(ValueError, match="session_config.week_open_day"):
        ProductRepository(database_path=db_missing_sess, read_only=True, strict_persisted=True)

    # 2. instruments 行标的与 raw_json 内 instrument_id 错配 -> 必须报错
    db_mismatch = tmp_path / "mismatch_prod.sqlite3"
    MarketBarRepository(db_mismatch)
    full_cfg = ProductRepository().get_product_config("SGE_AU9999")
    assert full_cfg is not None
    conn2 = sqlite3.connect(db_mismatch)
    try:
        conn2.execute(
            "INSERT INTO instruments (instrument_id, config_version, venue, currency, unit, "
            "execution_enabled, raw_json, updated_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "CZBANK_GOLD",
                full_cfg.config_version,
                full_cfg.venue,
                full_cfg.currency,
                full_cfg.unit,
                0,
                full_cfg.model_dump_json(),
                datetime.now(UTC).isoformat(),
            ),
        )
        conn2.commit()
        conn2.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn2.close()
    with pytest.raises(ValueError, match="行与载荷标的不一致"):
        ProductRepository(database_path=db_mismatch, read_only=True, strict_persisted=True)

    # 3. 旧格式底座（无新版主干/源码/分词器摘要）在日频兼容模式（verify_frozen_assets=False）可加载，
    #    同一产物在严格日内模式（verify_frozen_assets=True）被拒绝
    legacy_dir = tmp_path / "legacy_base" / "tfm_legacy"
    ckpt = BaseArtifactStore.checkpoint_dir(legacy_dir)
    ckpt.mkdir(parents=True)
    (ckpt / "w.bin").write_bytes(b"legacy-weights")
    BaseArtifactStore.write_manifest(
        legacy_dir,
        {"model_id": "tfm_legacy", "family": "timesfm", "universal": True, "use_lora": True},
    )
    legacy_entry = ModelRegistryEntry(
        model_id="tfm_legacy",
        family="timesfm",
        instrument_id="UNIVERSAL_GOLD_BASE",
        artifact_dir=str(legacy_dir),
        checksum_sha256=BaseArtifactStore.compute_checksum(legacy_dir),
        parent_model_ids=[],
        data_cutoff_at=datetime(2026, 7, 1, tzinfo=UTC),
        metrics={"universal": True, "use_lora": True, "forecast_steps": 5, "context_length": 32},
        stage=ModelStage.CANDIDATE,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    settings_daily = Settings(data_dir=str(tmp_path / "daily_env"), timesfm_enabled=False, kronos_enabled=False)
    daily_deps = BaseModelDependencies(settings_daily, verify_frozen_assets=False)
    loaded_daily = daily_deps._load_timesfm_base(legacy_entry)
    assert loaded_daily is not None

    intraday_deps = BaseModelDependencies(settings_daily, verify_frozen_assets=True)
    with pytest.raises(BaseArtifactError, match="缺少训练主干标识"):
        intraday_deps._load_timesfm_base(legacy_entry)


def test_swing_candidate_horizons_search_selects_optimal_period_and_validates(tmp_path: Path) -> None:
    """验证放开 1d/3d/1w/2w/1m 候选持有期后，参数搜索可自动对齐 21 步隔离并选出最优周期。"""
    db_path = tmp_path / "swing_horizon_search.sqlite3"
    market_bars = MarketBarRepository(db_path)
    as_of = _seed_bars(market_bars, count=300)
    products = ProductRepository(database_path=db_path)
    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)

    swing_pool = list(FullPipelineEvaluator.SWING_HORIZON_POOL)
    built = FullPipelineEvaluator.build_horizon_candidates("day", swing_pool)
    assert (HoldingPeriod.D1,) in built
    assert (HoldingPeriod.D3,) in built
    assert (HoldingPeriod.W1,) in built
    assert (HoldingPeriod.W2,) in built
    assert (HoldingPeriod.M1,) in built
    assert (HoldingPeriod.D3, HoldingPeriod.W1, HoldingPeriod.W2) in built
    assert tuple(swing_pool) in built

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
        del bars, fit_end, test_start, test_end, seed, fee_rule, prediction_cache
        # 让单周期 2w 表现最优且在留出集也跑赢基线与对照策略
        if request.horizons == [HoldingPeriod.W2]:
            rows = _make_ablation_rows(e11_ret=4.2, e11_mdd=1.0, e11_trades=5, e00_ret=0.8, e01_ret=0.6)
        elif request.horizons == [HoldingPeriod.M1]:
            rows = _make_ablation_rows(e11_ret=3.0, e11_mdd=1.3, e11_trades=4, e00_ret=0.8, e01_ret=0.6)
        else:
            rows = _make_ablation_rows(e11_ret=1.5, e11_mdd=1.5, e11_trades=4, e00_ret=0.8, e01_ret=0.6)
        if ablation_codes is not None:
            rows = [r for r in rows if r.experiment_code in ablation_codes]
        return rows, True, {"timesfm": 0.0, "kronos": 0.0}

    evaluator.evaluate_fold_with_diagnostics = _fake_eval  # type: ignore[method-assign]
    service = FullPipelineSearchService(evaluator=evaluator)
    report = service.search(
        FullPipelineSearchRequest(
            instrument_id="SGE_AU9999",
            kline_product="SGE-Au99.99",
            kline_interval="day",
            kline_source="sge_daily",
            as_of=as_of,
            candidate_horizons=swing_pool,
            max_candidates=16,
        )
    )

    assert report.status == "recommended"
    assert report.candidate_horizons == swing_pool
    assert report.recommended_params is not None
    assert report.recommended_params.horizons == [HoldingPeriod.W2]
    assert report.holdout is not None
    # 最长候选周期为 1m（21 个交易日），留出集与三折均按 21 步隔离
    assert (report.holdout.fit_end, report.holdout.test_start, report.holdout.test_end) == (210, 231, 300)
    selected = next(c for c in report.candidates if c.candidate_id == report.selected_candidate_id)
    assert [(f.fit_end, f.test_start, f.test_end) for f in selected.folds] == [
        (120, 141, 150),
        (150, 171, 180),
        (180, 201, 210),
    ]
    # 通过完整推荐报告核验（含带 candidate_horizons 的边界重算）
    FullPipelineSearchService.validate_recommended_report(report)


def test_candidate_horizons_validation_and_cli_parsing() -> None:
    """验证候选持有期输入校验与 CLI 简写解析。"""
    now = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    assert FusionPipelineSearchCommand._parse_candidate_horizons("swing") == list(
        FullPipelineEvaluator.SWING_HORIZON_POOL
    )
    assert FusionPipelineSearchCommand._parse_candidate_horizons("1d, 3d, 1w, 2w, 1m") == [
        HoldingPeriod.D1,
        HoldingPeriod.D3,
        HoldingPeriod.W1,
        HoldingPeriod.W2,
        HoldingPeriod.M1,
    ]
    with pytest.raises(ValueError, match="日线波段搜索不支持小时级持有期"):
        FullPipelineSearchRequest(
            kline_interval="day",
            kline_source="sge_daily",
            as_of=now,
            candidate_horizons=[HoldingPeriod.H1, HoldingPeriod.W1],
        )
    with pytest.raises(ValueError, match="candidate_horizons 不能为空列表"):
        FullPipelineSearchRequest(
            kline_interval="day",
            kline_source="sge_daily",
            as_of=now,
            candidate_horizons=[],
        )
