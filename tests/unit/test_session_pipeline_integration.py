"""四盘型主流程集成、重叠去重、多周期隔离、通用底座复用与诊断测试。"""

from __future__ import annotations

import json
from collections.abc import MutableMapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest

from src.apps.clis.fusion_pipeline_search import FusionPipelineSearchCommand
from src.configs.settings import Settings
from src.contracts.domains.event import MacroCalendarEvent, NewsEvent
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.model_registry import ModelRegistryEntry
from src.contracts.domains.product import FeeRule, SessionConfig, TradeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import (
    DataQualityState,
    HoldingPeriod,
    ModelStage,
    SessionFactorAblation,
    SessionMode,
)
from src.contracts.exceptions import BaseModelUnavailableError
from src.contracts.schemas.fusion import (
    AblationMetricRow,
    FullPipelineExperimentRequest,
    FullPipelineSearchRequest,
    FullPipelineSnapshotEvidence,
)
from src.contracts.schemas.universal_base import SeriesTrainingLineage
from src.repositories.market_bar import MarketBarRepository
from src.repositories.product import ProductRepository
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.base_model_factors import (
    BaseFactorSpec,
    BaseModelFactorService,
    SelectedBaseModels,
)
from src.services.prediction.full_pipeline_evaluator import (
    FoldPredictionCacheEntry,
    FullPipelineEvaluator,
    StrictSnapshotBundle,
)
from src.services.prediction.full_pipeline_search import FullPipelineSearchService
from src.services.prediction.universal_base_trainer import UniversalBaseTrainer
from src.services.risk.news_risk import NewsRiskEngine


def _make_bar(
    ts: datetime,
    price: float = 600.0,
    *,
    interval: str = "m60",
    source: Literal["dukascopy_bid"] = "dukascopy_bid",
    open_price: float | None = None,
) -> KLineBar:
    """构造带严格可用时间（PIT）的测试 K 线。"""
    op = open_price if open_price is not None else price
    return KLineBar(
        product_code="WG-XAUUSD",
        interval=interval,
        source=source,
        bar_time=ts,
        trade_date=ts.date().isoformat(),
        available_at=ts,
        collected_at=ts,
        open_price=op,
        high_price=max(op, price) + 1.0,
        low_price=min(op, price) - 1.0,
        close_price=price,
        volume=100.0,
        turnover=price * 100.0,
    )


def _make_quote(ts: datetime, bid: float = 600.0, ask: float = 601.2, *, is_synthetic: bool = False) -> QuoteRaw:
    """构造测试银行双边报价记录。"""
    return QuoteRaw(
        quote_id=f"q_{int(ts.timestamp())}",
        source_id="czbank_live",
        bid_price=bid,
        ask_price=ask,
        quote_at=ts,
        received_at=ts,
        available_at=ts,
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
        is_synthetic=is_synthetic,
    )


def _make_pred(exp_ret: float, _as_of: datetime) -> ModelPrediction:
    """构造单周期模型预测对象。"""
    return ModelPrediction(
        horizon=HoldingPeriod.D1,
        expected_net_return=exp_ret,
        net_return_lcb=exp_ret - 0.001,
        win_probability=0.6 if exp_ret > 0 else 0.4,
        uncertainty=0.001,
    )


def _make_base_models(cutoff: datetime, root: Path | None = None) -> SelectedBaseModels:
    """构造指定训练截止时间的通用底座选型对。"""
    now = datetime(2025, 1, 1, tzinfo=UTC)
    tfm_dir = root / "timesfm_v1" if root is not None else Path("/tmp/timesfm_v1")
    kr_dir = root / "kronos_v1" if root is not None else Path("/tmp/kronos_v1")
    if root is not None:
        (tfm_dir / "checkpoint").mkdir(parents=True, exist_ok=True)
        (kr_dir / "checkpoint").mkdir(parents=True, exist_ok=True)
    tfm = ModelRegistryEntry(
        model_id="timesfm_lora_universal_v1",
        family="timesfm",
        instrument_id="ALL",
        artifact_dir=str(tfm_dir),
        checksum_sha256="a" * 64,
        data_cutoff_at=cutoff,
        calibrated_until=cutoff,
        metrics={"forecast_steps": 5, "context_length": 64},
        stage=ModelStage.CANDIDATE,
        created_at=now,
        updated_at=now,
    )
    kr = ModelRegistryEntry(
        model_id="kronos_lora_universal_v1",
        family="kronos",
        instrument_id="ALL",
        artifact_dir=str(kr_dir),
        checksum_sha256="b" * 64,
        data_cutoff_at=cutoff,
        calibrated_until=cutoff,
        metrics={"forecast_steps": 5, "context_length": 64},
        stage=ModelStage.CANDIDATE,
        created_at=now,
        updated_at=now,
    )
    return SelectedBaseModels(
        timesfm=tfm,
        kronos=kr,
        timesfm_manifest={
            "intervals": ["m15", "m60", "day"],
            "products": ["WG-XAUUSD"],
            "session_coverage": {"asia": 0.33, "europe": 0.35, "us": 0.36, "eu_us_overlap": 0.16},
        },
        kronos_manifest={
            "intervals": ["m15", "m60", "day"],
            "products": ["WG-XAUUSD"],
            "session_coverage": {"asia": 0.33, "europe": 0.35, "us": 0.36, "eu_us_overlap": 0.16},
        },
    )


def test_single_session_entry_filtering_and_unified_exit() -> None:
    """单盘模式仅在选定盘段产生入场信号，平仓信号在非本盘时段保持统一可执行。"""
    # 2025-05-05 为周一（夏令时）：
    # 02:00 UTC -> 亚盘；09:00 UTC -> 欧盘；13:00 UTC -> 欧盘/美盘重叠；18:00 UTC -> 仅美盘
    stamps = [
        datetime(2025, 5, 5, 2, 0, tzinfo=UTC),
        datetime(2025, 5, 5, 9, 0, tzinfo=UTC),
        datetime(2025, 5, 5, 13, 0, tzinfo=UTC),
        datetime(2025, 5, 5, 18, 0, tzinfo=UTC),
        datetime(2025, 5, 5, 19, 0, tzinfo=UTC),
    ]
    bars = [_make_bar(ts, price=600.0 + idx * 2.0) for idx, ts in enumerate(stamps)]
    base_feats: list[dict[str, float | None]] = [{"return_3d": 0.01, "return_1d": 0.005} for _ in bars]
    # 第 0 根（亚盘）强多，第 1 根（欧盘）强多，第 2 根（重叠）强空（应触发平仓），第 3 根（美盘）强多
    preds = [
        {HoldingPeriod.D1: _make_pred(0.02, stamps[0])},
        {HoldingPeriod.D1: _make_pred(0.02, stamps[1])},
        {HoldingPeriod.D1: _make_pred(-0.02, stamps[2])},
        {HoldingPeriod.D1: _make_pred(0.02, stamps[3])},
        {HoldingPeriod.D1: _make_pred(0.0, stamps[4])},
    ]

    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.003)

    # 亚盘模式：02:00 允许买入，13:00（欧盘/美盘重叠）仍允许卖出平仓，18:00 美盘买入被抑制
    asia_req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m60",
        kline_source="dukascopy_bid",
        as_of=stamps[-1],
        horizons=[HoldingPeriod.D1],
        enable_hmm=False,
        enable_base_models=False,
        cooldown_seconds=0.0,
        session_mode=SessionMode.ASIA,
    )
    asia_logs: dict[str, list[dict[str, Any]]] = {"E11": []}
    FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=preds,
        request=asia_req,
        fee_rule=fee_rule,
        test_start=0,
        test_end=len(bars),
        strict_open_time=False,
        ablation_codes=("E11",),
        execution_logs=asia_logs,
    )
    buys = [ev for ev in asia_logs["E11"] if ev["action"] == "BUY"]
    sells = [ev for ev in asia_logs["E11"] if ev["action"] == "SELL"]
    assert len(buys) == 1
    assert buys[0]["signal_idx"] == 0
    assert len(sells) == 1
    assert sells[0]["signal_idx"] == 2  # 欧盘/美盘重叠段仍正常平仓

    # 美盘模式：亚盘和纯欧盘买入被屏蔽，仅在美盘允许买入
    us_req = asia_req.model_copy(update={"session_mode": SessionMode.US})
    us_logs: dict[str, list[dict[str, Any]]] = {"E11": []}
    FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=preds,
        request=us_req,
        fee_rule=fee_rule,
        test_start=0,
        test_end=len(bars),
        strict_open_time=False,
        ablation_codes=("E11",),
        execution_logs=us_logs,
    )
    us_buys = [ev for ev in us_logs["E11"] if ev["action"] == "BUY"]
    assert len(us_buys) == 1
    assert us_buys[0]["signal_idx"] == 3


def test_fused_mode_deduplicates_overlap_timestamps_and_reports_diagnostics() -> None:
    """融合模式在欧盘/美盘重叠段对重复决策时点严格去重，并正确标注执行验证状态。"""
    t_asia = datetime(2025, 5, 5, 3, 0, tzinfo=UTC)
    t_overlap = datetime(2025, 5, 5, 13, 0, tzinfo=UTC)
    t_next_day = datetime(2025, 5, 6, 3, 0, tzinfo=UTC)  # 跨 14 小时形成跳空
    # 故意构造重复的重叠时点记录验证去重逻辑
    bars = [
        _make_bar(t_asia, price=600.0),
        _make_bar(t_overlap, price=602.0),
        _make_bar(t_overlap, price=602.0),
        _make_bar(t_next_day, price=610.0, open_price=609.0),
    ]

    # 代理价模式（无银行双边报价）：所有盘段 execution_verified 必须为 False
    diag_proxy = FullPipelineEvaluator.compute_session_diagnostics(
        bars=bars,
        session_mode=SessionMode.FUSED,
        spread_pct=0.002,
        execution_mode="proxy_v0",
        quotes=None,
    )
    assert diag_proxy.total_bars == 4
    assert diag_proxy.unique_decision_timestamps == 3
    assert diag_proxy.duplicate_overlap_timestamps_removed == 1
    assert diag_proxy.allowed_entry_timestamps == 3
    assert diag_proxy.execution_verified is False
    assert set(diag_proxy.unverified_sessions) == {"asia", "europe", "us", "eu_us_overlap"}
    by_bucket = {row.bucket: row for row in diag_proxy.by_session}
    assert by_bucket["eu_us_overlap"].sample_count == 2
    assert by_bucket["eu_us_overlap"].decision_count == 1
    assert by_bucket["asia"].overnight_gap_count == 1
    assert by_bucket["asia"].max_abs_overnight_gap_pct > 1.0

    # V1 银行双边报价模式仅覆盖亚盘：亚盘 execution_verified=True，其余盘段为 False
    asia_quotes = [_make_quote(t_asia), _make_quote(t_next_day)]
    diag_v1_asia = FullPipelineEvaluator.compute_session_diagnostics(
        bars=bars,
        session_mode=SessionMode.ASIA,
        spread_pct=0.002,
        execution_mode="bank_quote_v1",
        quotes=asia_quotes,
    )
    assert diag_v1_asia.execution_verified is True
    assert diag_v1_asia.unverified_sessions == []
    diag_v1_fused = FullPipelineEvaluator.compute_session_diagnostics(
        bars=bars,
        session_mode=SessionMode.FUSED,
        spread_pct=0.002,
        execution_mode="bank_quote_v1",
        quotes=asia_quotes,
    )
    assert diag_v1_fused.execution_verified is False
    assert "europe" in diag_v1_fused.unverified_sessions
    assert "us" in diag_v1_fused.unverified_sessions
    assert "eu_us_overlap" in diag_v1_fused.unverified_sessions


def test_multi_horizon_purge_covers_longest_candidate_horizon() -> None:
    """多周期隔离步数必须覆盖最长候选持有期（最高 1m / 21 交易日），杜绝跨折标签泄漏。"""
    # 构造 120 个交易日、每日 24 根 m60 K 线（共 2880 根）
    bars: list[KLineBar] = []
    start = datetime(2025, 1, 2, 0, 0, tzinfo=UTC)
    day_cursor = start
    days_added = 0
    while days_added < 120:
        if day_cursor.weekday() < 5:
            for hour in range(24):
                ts = day_cursor + timedelta(hours=hour)
                bars.append(_make_bar(ts, price=600.0 + days_added * 0.1, interval="m60"))
            days_added += 1
        day_cursor += timedelta(days=1)

    short_purge = FullPipelineEvaluator.intraday_purge_steps(
        kline_interval="m60",
        horizons=[HoldingPeriod.H1, HoldingPeriod.H4],
    )
    swing_purge = FullPipelineEvaluator.intraday_purge_steps(
        kline_interval="m60",
        horizons=[HoldingPeriod.D1, HoldingPeriod.W1, HoldingPeriod.M1],
    )
    assert swing_purge >= FullPipelineEvaluator.horizon_steps(HoldingPeriod.M1, "m60")
    assert swing_purge > short_purge * 10

    folds, holdout, total_days = FullPipelineEvaluator.compute_intraday_splits(
        bars=bars,
        kline_interval="m60",
        horizons=[HoldingPeriod.D1, HoldingPeriod.W1, HoldingPeriod.M1],
    )
    assert total_days == 120
    # 留出集起点与训练截止之间必须严格满足 1m 隔离步长
    h_fit_end, h_test_start, h_test_end, _, _ = holdout
    assert h_test_end == len(bars)
    assert h_test_start - h_fit_end >= swing_purge
    # 所有有效折同样满足 1m 隔离步长
    for fit_end, test_start, test_end, val_days in folds:
        if val_days > 0:
            assert test_start - fit_end >= swing_purge
            assert test_end > test_start


def test_universal_base_session_coverage_and_fold_pit_verification() -> None:
    """通用底座训练血缘记录分盘覆盖率，且按验证折起点严格拦截未来截止底座。"""
    bars = [
        _make_bar(datetime(2025, 5, 5, 2, 0, tzinfo=UTC)),  # 亚盘
        _make_bar(datetime(2025, 5, 5, 9, 0, tzinfo=UTC)),  # 欧盘
        _make_bar(datetime(2025, 5, 5, 13, 0, tzinfo=UTC)),  # 欧盘+美盘重叠
        _make_bar(datetime(2025, 5, 5, 18, 0, tzinfo=UTC)),  # 美盘
    ]
    cov = UniversalBaseTrainer._compute_session_coverage(bars)
    assert cov == {"asia": 0.25, "europe": 0.5, "us": 0.5, "eu_us_overlap": 0.25}

    agg = UniversalBaseTrainer._aggregate_session_coverage(
        [
            SeriesTrainingLineage(
                family="timesfm",
                product="WG-XAUUSD",
                interval="m15",
                bar_count=100,
                sample_count=10,
                session_coverage=cov,
            ),
            SeriesTrainingLineage(
                family="timesfm",
                product="WG-XAUUSD",
                interval="m60",
                bar_count=100,
                sample_count=10,
                session_coverage={"asia": 0.5, "europe": 0.5, "us": 0.5, "eu_us_overlap": 0.25},
            ),
        ]
    )
    assert agg["asia"] == pytest.approx(0.375, abs=1e-4)
    assert agg["eu_us_overlap"] == pytest.approx(0.25, abs=1e-4)

    # 校验按折 PIT 截止门禁：data_cutoff_at < fold_val_start 通过，>= 抛出异常
    models = _make_base_models(cutoff=datetime(2024, 12, 31, 23, 59, tzinfo=UTC))
    FullPipelineEvaluator.verify_base_models_pit_for_fold(models, datetime(2025, 1, 2, 0, 0, tzinfo=UTC))
    with pytest.raises(BaseModelUnavailableError, match="PIT"):
        FullPipelineEvaluator.verify_base_models_pit_for_fold(models, datetime(2024, 12, 31, 23, 59, tzinfo=UTC))


def test_search_four_modes_reuses_single_frozen_base_and_cache(tmp_path: Path) -> None:
    """四盘型独立搜索在同一折内复用完全相同的冻结通用底座版本与锚点缓存。"""
    bars = [
        _make_bar(datetime(2025, 1, 2, 0, 0, tzinfo=UTC) + timedelta(days=i), price=600.0 + i * 0.5, interval="day")
        for i in range(180)
    ]
    as_of = FullPipelineEvaluator.bar_available_at_utc(bars[-1])
    snapshot = StrictSnapshotBundle(
        bars=bars,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.003),
        evidence=FullPipelineSnapshotEvidence(
            instrument_id="CZBANK_GOLD",
            kline_product="WG-XAUUSD",
            kline_interval="day",
            kline_source="dukascopy_bid",
            as_of=as_of,
            total_bars=len(bars),
            first_bar_time=FullPipelineEvaluator.bar_time_utc(bars[0]),
            last_bar_time=FullPipelineEvaluator.bar_time_utc(bars[-1]),
            data_hash=FullPipelineEvaluator.compute_bars_hash(bars, include_exec_open_time=False),
            product_config_version="test_v1",
            buy_fee_rate=0.0,
            sell_fee_rate=0.003,
            spread_pct=0.002,
        ),
        trade_rule=TradeRule(),
        session_config=SessionConfig(),
    )

    frozen_models = _make_base_models(cutoff=datetime(2024, 12, 31, 23, 59, tzinfo=UTC), root=tmp_path)
    seen_model_ids: set[tuple[str, str]] = set()
    seen_cache_ids: set[int] = set()
    seen_modes: set[SessionMode | None] = set()

    class _StubEvaluator:
        has_base_model_services = True

        def load_strict_snapshot(self, **kwargs: Any) -> StrictSnapshotBundle:
            return snapshot

        def select_frozen_base_models(self, **kwargs: Any) -> SelectedBaseModels:
            return frozen_models

        def evaluate_fold_with_diagnostics(
            self,
            bars_arg: Any,
            req: FullPipelineExperimentRequest,
            *,
            fit_end: int,
            test_start: int,
            test_end: int,
            seed: int = 42,
            fee_rule: Any = None,
            prediction_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] | None = None,
            ablation_codes: Any = None,
            frozen_base_models: SelectedBaseModels | None = None,
            base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] | None = None,
            **kwargs: Any,
        ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
            seen_modes.add(req.session_mode)
            if frozen_base_models is not None:
                seen_model_ids.add((frozen_base_models.timesfm.model_id, frozen_base_models.kronos.model_id))
            if base_factor_cache is not None:
                seen_cache_ids.add(id(base_factor_cache))
            # 为融合模式返回更高收益，其余盘型返回小幅正收益
            e11_ret = 4.5 if req.session_mode == SessionMode.FUSED else 2.0
            rows = [
                AblationMetricRow(
                    experiment_code="E00",
                    name="买入持有",
                    backend="buy_and_hold",
                    total_net_return_pct=1.0,
                    sharpe_ratio=0.5,
                    max_drawdown_pct=3.0,
                    win_rate=1.0,
                    trade_count=1,
                    fee_drag_pct=0.2,
                ),
                AblationMetricRow(
                    experiment_code="E01",
                    name="动量基线",
                    backend="tabular_baseline",
                    total_net_return_pct=0.8,
                    sharpe_ratio=0.4,
                    max_drawdown_pct=2.5,
                    win_rate=0.5,
                    trade_count=5,
                    fee_drag_pct=0.3,
                ),
                AblationMetricRow(
                    experiment_code="E11",
                    name="完整主流程",
                    backend="full_pipeline",
                    total_net_return_pct=e11_ret if not req.enable_hmm else 1.5,
                    realized_net_pnl_cny=round((e11_ret if not req.enable_hmm else 1.5) * 1000.0, 2),
                    sharpe_ratio=1.2,
                    max_drawdown_pct=1.2,
                    win_rate=0.65,
                    trade_count=6,
                    fee_drag_pct=0.25,
                ),
            ]
            if ablation_codes is not None:
                rows = [r for r in rows if r.experiment_code in ablation_codes]
            return rows, True, {"timesfm": 1.0, "kronos": 1.0, "hmm": 1.0, "tabular": 1.0}

    service = FullPipelineSearchService(evaluator=_StubEvaluator())  # type: ignore[arg-type]
    req = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="day",
        kline_source="dukascopy_bid",
        as_of=as_of,
        max_candidates=2,
        candidate_horizons=[HoldingPeriod.D1, HoldingPeriod.D3],
        enable_base_models=True,
    )
    multi = service.search_four_modes(req)
    assert set(multi.modes.keys()) == {"asia", "europe", "us", "fused"}
    assert seen_modes == {SessionMode.ASIA, SessionMode.EUROPE, SessionMode.US, SessionMode.FUSED}
    assert seen_model_ids == {("timesfm_lora_universal_v1", "kronos_lora_universal_v1")}
    # 四种盘型共享完全同一个 base_factor_cache 对象
    assert len(seen_cache_ids) == 1
    assert multi.frozen_base_models is not None
    assert multi.frozen_base_models.timesfm_session_coverage["eu_us_overlap"] == 0.16
    assert multi.best_mode == SessionMode.FUSED
    for mode_key, rep in multi.modes.items():
        assert rep.session_mode == SessionMode(mode_key)
        assert rep.session_diagnostics is not None
        assert rep.session_diagnostics.execution_verified is False


def test_cli_parser_supports_session_mode_ablation_and_all_modes() -> None:
    """命令行解析器支持四种盘型参数、因子消融控制、基差开关与全四盘联合搜索。"""
    parser = FusionPipelineSearchCommand.build_parser()
    args = parser.parse_args(
        [
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-XAUUSD",
            "--kline-interval",
            "m15",
            "--kline-source",
            "dukascopy_bid",
            "--as-of",
            "2026-10-19T23:45:00Z",
            "--candidate-horizons",
            "swing",
            "--session-mode",
            "fused",
            "--session-ablation",
            "cross_session_factors",
            "--no-basis-factors",
            "--all-session-modes",
            "--enable-base-models",
        ]
    )
    assert args.session_mode == "fused"
    assert args.session_ablation == "cross_session_factors"
    assert args.no_basis_factors is True
    assert args.all_session_modes is True
    assert args.enable_base_models is True
    assert FusionPipelineSearchCommand._parse_candidate_horizons(args.candidate_horizons) == [
        HoldingPeriod.D1,
        HoldingPeriod.D3,
        HoldingPeriod.W1,
        HoldingPeriod.W2,
        HoldingPeriod.M1,
    ]


@pytest.mark.parametrize("mode_str", ["asia", "europe", "us", "fused"])
def test_cli_parser_accepts_each_four_session_mode_and_rejects_invalid(mode_str: str) -> None:
    """命令行解析器应逐一接受 asia/europe/us/fused 四种盘型并拒绝非法盘型值。"""
    parser = FusionPipelineSearchCommand.build_parser()
    parsed = parser.parse_args(
        [
            "--kline-source",
            "dukascopy_bid",
            "--as-of",
            "2026-10-19T23:45:00Z",
            "--session-mode",
            mode_str,
        ]
    )
    assert parsed.session_mode == mode_str

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--kline-source",
                "dukascopy_bid",
                "--as-of",
                "2026-10-19T23:45:00Z",
                "--session-mode",
                "invalid_session",
            ]
        )


def test_cli_run_single_and_all_session_modes_persists_isolated_reports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI 运行单盘与 --all-session-modes 应输出完整 JSON 并将报告原子写入隔离输出目录。"""
    env_kw: dict[str, object] = {"_env_file": None}
    settings = Settings(
        data_dir=str(tmp_path),
        timesfm_enabled=False,
        kronos_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
        **env_kw,  # type: ignore[arg-type]
    )
    mb = MarketBarRepository(settings.database_path)
    bars = [
        _make_bar(datetime(2025, 1, 2, 0, 0, tzinfo=UTC) + timedelta(days=i), price=600.0 + i * 0.4, interval="day")
        for i in range(180)
    ]
    mb.save_klines(bars)
    as_of = FullPipelineEvaluator.bar_available_at_utc(bars[-1])

    def _stub_eval(
        self: FullPipelineEvaluator,
        bars_arg: Any,
        req: FullPipelineExperimentRequest,
        *,
        fit_end: int,
        test_start: int,
        test_end: int,
        seed: int = 42,
        fee_rule: Any = None,
        prediction_cache: Any = None,
        ablation_codes: Any = None,
        frozen_base_models: Any = None,
        base_factor_cache: Any = None,
        **kwargs: Any,
    ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
        del self, bars_arg, fit_end, test_start, test_end, seed, fee_rule, prediction_cache
        del frozen_base_models, base_factor_cache, kwargs
        e11_ret = 3.2 if req.session_mode == SessionMode.FUSED else 1.8
        rows = [
            AblationMetricRow(
                experiment_code="E00",
                name="买入持有",
                backend="buy_and_hold",
                total_net_return_pct=0.5,
                sharpe_ratio=0.4,
                max_drawdown_pct=2.5,
                win_rate=1.0,
                trade_count=1,
                fee_drag_pct=0.2,
            ),
            AblationMetricRow(
                experiment_code="E01",
                name="动量基线",
                backend="tabular_baseline",
                total_net_return_pct=0.6,
                sharpe_ratio=0.4,
                max_drawdown_pct=2.2,
                win_rate=0.5,
                trade_count=4,
                fee_drag_pct=0.25,
            ),
            AblationMetricRow(
                experiment_code="E11",
                name="完整主流程",
                backend="full_pipeline",
                total_net_return_pct=e11_ret if not req.enable_hmm else 0.9,
                realized_net_pnl_cny=round((e11_ret if not req.enable_hmm else 0.9) * 1000.0, 2),
                sharpe_ratio=1.1,
                max_drawdown_pct=1.4,
                win_rate=0.65,
                trade_count=6,
                fee_drag_pct=0.25,
            ),
        ]
        if ablation_codes is not None:
            rows = [r for r in rows if r.experiment_code in ablation_codes]
        return rows, True, {"timesfm": 0.0, "kronos": 0.0, "hmm": 1.0, "tabular": 1.0}

    monkeypatch.setattr(FullPipelineEvaluator, "evaluate_fold_with_diagnostics", _stub_eval)
    out_dir = tmp_path / "reports"

    # 1. 单盘模式 CLI 运行（asia）
    rc_single = FusionPipelineSearchCommand.run(
        [
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-XAUUSD",
            "--kline-interval",
            "day",
            "--kline-source",
            "dukascopy_bid",
            "--as-of",
            as_of.isoformat(),
            "--session-mode",
            "asia",
            "--session-ablation",
            "asia_factors",
            "--max-candidates",
            "2",
            "--output-dir",
            str(out_dir),
        ],
        settings=settings,
    )
    assert rc_single == 0
    single_payload = json.loads(capsys.readouterr().out)
    assert single_payload["session_mode"] == "asia"
    assert single_payload["session_ablation"] == "asia_factors"
    assert Path(single_payload["report_path"]).is_file()

    # 2. 全四盘联合搜索 CLI 运行（--all-session-modes）
    rc_all = FusionPipelineSearchCommand.run(
        [
            "--instrument-id",
            "CZBANK_GOLD",
            "--kline-product",
            "WG-XAUUSD",
            "--kline-interval",
            "day",
            "--kline-source",
            "dukascopy_bid",
            "--as-of",
            as_of.isoformat(),
            "--all-session-modes",
            "--max-candidates",
            "2",
            "--output-dir",
            str(out_dir),
        ],
        settings=settings,
    )
    assert rc_all == 0
    all_payload = json.loads(capsys.readouterr().out)
    assert set(all_payload["modes"].keys()) == {"asia", "europe", "us", "fused"}
    assert all_payload["best_mode"] == "fused"
    for mode_info in all_payload["modes"].values():
        assert Path(mode_info["report_path"]).is_file()


def test_search_four_modes_independent_freezing_and_single_holdout_per_mode() -> None:
    """四种盘型独立选出并冻结各自最优持有期与参数，留出集每盘仅验收一次且失败绝不补选。"""
    bars = [
        _make_bar(datetime(2025, 1, 2, 0, 0, tzinfo=UTC) + timedelta(days=i), price=600.0 + i * 0.5, interval="day")
        for i in range(200)
    ]
    as_of = FullPipelineEvaluator.bar_available_at_utc(bars[-1])
    snapshot = StrictSnapshotBundle(
        bars=bars,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        evidence=FullPipelineSnapshotEvidence(
            instrument_id="CZBANK_GOLD",
            kline_product="WG-XAUUSD",
            kline_interval="day",
            kline_source="dukascopy_bid",
            as_of=as_of,
            total_bars=len(bars),
            first_bar_time=FullPipelineEvaluator.bar_time_utc(bars[0]),
            last_bar_time=FullPipelineEvaluator.bar_time_utc(bars[-1]),
            data_hash=FullPipelineEvaluator.compute_bars_hash(bars, include_exec_open_time=False),
            product_config_version="test_v1",
            buy_fee_rate=0.0,
            sell_fee_rate=0.004,
            spread_pct=0.002,
        ),
        trade_rule=TradeRule(),
        session_config=SessionConfig(),
    )

    # 每种盘型设定不同的最优验证期持有周期，且故意令 europe 在留出集失败以验证单次验收不补选
    preferred_horizon_by_mode: dict[SessionMode, tuple[HoldingPeriod, ...]] = {
        SessionMode.ASIA: (HoldingPeriod.D1,),
        SessionMode.EUROPE: (HoldingPeriod.D3,),
        SessionMode.US: (HoldingPeriod.W1,),
        SessionMode.FUSED: (HoldingPeriod.D1, HoldingPeriod.D3, HoldingPeriod.W1),
    }
    holdout_non_stress_calls_by_mode: dict[SessionMode, int] = dict.fromkeys(SessionMode, 0)
    holdout_stress_calls_by_mode: dict[SessionMode, int] = dict.fromkeys(SessionMode, 0)
    holdout_fit_end = int(len(bars) * 0.70)

    class _IndependentStubEvaluator:
        has_base_model_services = False

        def load_strict_snapshot(self, **kwargs: Any) -> StrictSnapshotBundle:
            return snapshot

        def evaluate_fold_with_diagnostics(
            self,
            bars_arg: Any,
            req: FullPipelineExperimentRequest,
            *,
            fit_end: int,
            test_start: int,
            test_end: int,
            seed: int = 42,
            fee_rule: Any = None,
            prediction_cache: Any = None,
            ablation_codes: Any = None,
            frozen_base_models: Any = None,
            base_factor_cache: Any = None,
            **kwargs: Any,
        ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
            del bars_arg, test_start, test_end, seed, fee_rule, prediction_cache
            del frozen_base_models, base_factor_cache
            mode = req.session_mode
            assert mode is not None
            horizons_key = tuple(req.horizons)
            is_preferred = horizons_key == preferred_horizon_by_mode[mode]
            if fit_end == holdout_fit_end:
                is_stress = "stress_spread_multiplier" in kwargs
                if is_stress:
                    holdout_stress_calls_by_mode[mode] += 1
                else:
                    holdout_non_stress_calls_by_mode[mode] += 1
                # europe 首选在留出集表现低于基线（应直接 rejected 且不补选）
                if mode == SessionMode.EUROPE and is_preferred:
                    e11_ret = 0.2
                elif not is_preferred:
                    e11_ret = 1.0
                else:
                    e11_ret = 4.0 if mode == SessionMode.FUSED else 2.5
            else:
                if is_preferred:
                    e11_ret = 5.5 if mode == SessionMode.FUSED else 5.0
                else:
                    e11_ret = 1.2
            rows = [
                AblationMetricRow(
                    experiment_code="E00",
                    name="买入持有",
                    backend="buy_and_hold",
                    total_net_return_pct=0.6,
                    sharpe_ratio=0.4,
                    max_drawdown_pct=2.5,
                    win_rate=1.0,
                    trade_count=1,
                    fee_drag_pct=0.2,
                ),
                AblationMetricRow(
                    experiment_code="E01",
                    name="动量基线",
                    backend="tabular_baseline",
                    total_net_return_pct=0.8,
                    sharpe_ratio=0.5,
                    max_drawdown_pct=2.2,
                    win_rate=0.5,
                    trade_count=5,
                    fee_drag_pct=0.25,
                ),
                AblationMetricRow(
                    experiment_code="E11",
                    name="完整主流程",
                    backend="full_pipeline",
                    total_net_return_pct=e11_ret,
                    realized_net_pnl_cny=round(e11_ret * 1000.0, 2),
                    sharpe_ratio=1.2,
                    max_drawdown_pct=1.3,
                    win_rate=0.65,
                    trade_count=6,
                    fee_drag_pct=0.25,
                ),
            ]
            if ablation_codes is not None:
                rows = [r for r in rows if r.experiment_code in ablation_codes]
            return rows, True, {"timesfm": 0.0, "kronos": 0.0, "hmm": 1.0, "tabular": 1.0}

    service = FullPipelineSearchService(evaluator=_IndependentStubEvaluator())  # type: ignore[arg-type]
    req = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="day",
        kline_source="dukascopy_bid",
        as_of=as_of,
        max_candidates=24,
        candidate_horizons=[HoldingPeriod.D1, HoldingPeriod.D3, HoldingPeriod.W1],
        enable_base_models=False,
    )
    multi = service.search_four_modes(req)

    # 每种盘型留出集严格仅评估 2 次主验收（冻结首选 + 基线）与 4 次压力测试（2 场景 × 2），
    # 绝不因 europe 失败而补选
    for mode in SessionMode:
        assert holdout_non_stress_calls_by_mode[mode] == 2
        assert holdout_stress_calls_by_mode[mode] == 4
        rep = multi.modes[mode.value]
        assert rep.selected_candidate_id is not None
        selected = next(c for c in rep.candidates if c.candidate_id == rep.selected_candidate_id)
        assert tuple(selected.params.horizons) == preferred_horizon_by_mode[mode]
        if mode == SessionMode.EUROPE:
            assert rep.status == "rejected"
            assert rep.recommended_params is None
        else:
            assert rep.status == "recommended"
            assert rep.recommended_params is not None
            assert tuple(rep.recommended_params.horizons) == preferred_horizon_by_mode[mode]

    assert multi.best_mode == SessionMode.FUSED


def test_fused_mode_evaluate_ablation_signals_deduplicates_overlap_decision_ts() -> None:
    """融合模式在欧盘/美盘重叠段出现重复决策时点时，策略评估只处理一次，杜绝重复开仓。"""
    t_overlap = datetime(2025, 5, 5, 13, 0, tzinfo=UTC)
    t_exit = datetime(2025, 5, 5, 18, 0, tzinfo=UTC)
    t_after = datetime(2025, 5, 5, 19, 0, tzinfo=UTC)
    # 连续两条完全相同的重叠时段决策时点均给出强多信号
    bars = [
        _make_bar(t_overlap, price=600.0),
        _make_bar(t_overlap, price=600.0),
        _make_bar(t_exit, price=610.0),
        _make_bar(t_after, price=610.0),
    ]
    base_feats: list[dict[str, float | None]] = [{"return_3d": 0.01, "return_1d": 0.005} for _ in bars]
    preds = [
        {HoldingPeriod.D1: _make_pred(0.02, t_overlap)},
        {HoldingPeriod.D1: _make_pred(0.02, t_overlap)},
        {HoldingPeriod.D1: _make_pred(-0.02, t_exit)},
        {HoldingPeriod.D1: _make_pred(0.0, t_after)},
    ]
    req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m60",
        kline_source="dukascopy_bid",
        as_of=t_after,
        horizons=[HoldingPeriod.D1],
        enable_hmm=False,
        enable_base_models=False,
        cooldown_seconds=0.0,
        session_mode=SessionMode.FUSED,
    )
    logs: dict[str, list[dict[str, Any]]] = {"E11": []}
    FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=preds,
        request=req,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        test_start=0,
        test_end=len(bars),
        strict_open_time=False,
        ablation_codes=("E11",),
        execution_logs=logs,
    )
    buys = [ev for ev in logs["E11"] if ev["action"] == "BUY"]
    assert len(buys) == 1
    assert buys[0]["signal_idx"] == 0


def test_attach_base_factors_reuses_cache_across_four_modes_toggle_and_pit_guard(tmp_path: Path) -> None:
    """同一折内四种盘型复用底座因子缓存仅推理一次；开关与按折 PIT 截止门禁严格生效。"""
    db_path = tmp_path / "base_reuse.sqlite3"
    mb = MarketBarRepository(db_path)
    bars = [
        _make_bar(datetime(2025, 1, 6, 0, 0, tzinfo=UTC) + timedelta(hours=i), price=600.0 + i * 0.2) for i in range(40)
    ]
    mb.save_klines(bars)
    frozen_models = _make_base_models(cutoff=datetime(2024, 12, 31, 23, 59, tzinfo=UTC), root=tmp_path)

    inference_calls = 0

    class _CountingBaseFactorService:
        """记录底座实际推理次数的可控底座因子服务桩。"""

        def compute(
            self,
            bars_arg: Sequence[KLineBar],
            *,
            models: SelectedBaseModels,
            spec: BaseFactorSpec,
            interval: str,
            start_idx: int,
            end_idx: int | None = None,
            cache: MutableMapping[Any, dict[str, float | None]] | None = None,
            use_prefix_cache_key: bool = False,
            base_factor_group: str = "both_bases",
        ) -> list[dict[str, float | None]]:
            nonlocal inference_calls
            del models, spec, interval, use_prefix_cache_key, base_factor_group
            stop = len(bars_arg) if end_idx is None else min(end_idx, len(bars_arg))
            rows: list[dict[str, float | None]] = [{} for _ in range(len(bars_arg))]
            for idx in range(start_idx, stop):
                if cache is not None and idx in cache:
                    rows[idx] = dict(cache[idx])
                else:
                    inference_calls += 1
                    row: dict[str, float | None] = {
                        "timesfm_ret": 0.005,
                        "timesfm_iqr": 0.002,
                        "kronos_ret": 0.004,
                        "kronos_iqr": 0.003,
                    }
                    rows[idx] = row
                    if cache is not None:
                        cache[idx] = dict(row)
            return rows

    evaluator = FullPipelineEvaluator(
        market_bars=mb,
        products=ProductRepository(database_path=db_path),
        base_selector=object(),  # type: ignore[arg-type]
        base_factor_service=_CountingBaseFactorService(),  # type: ignore[arg-type]
    )

    shared_cache: dict[int, dict[str, float | None]] = {}
    fold_val_start = bars[20].bar_time
    outputs_by_mode: dict[SessionMode, list[dict[str, float | None]]] = {}

    # 1. 四种盘型在同一折内共享同一冻结底座与缓存：仅首次产生推理调用，后三盘 100% 命中缓存
    for mode in SessionMode:
        feats: list[dict[str, float | None]] = [{"return_1d": 0.001} for _ in bars]
        req = FullPipelineExperimentRequest(
            evaluation_mode="research",
            instrument_id="CZBANK_GOLD",
            kline_product="WG-XAUUSD",
            kline_interval="m60",
            kline_source="dukascopy_bid",
            as_of=bars[-1].bar_time,
            horizons=[HoldingPeriod.D1],
            enable_base_models=True,
            base_factor_group="both_bases",
            session_mode=mode,
        )
        res = evaluator.attach_base_factors(
            bars,
            feats,
            req,
            train_start_idx=10,
            end_idx=30,
            frozen_models=frozen_models,
            factor_cache=shared_cache,
            fold_val_start=fold_val_start,
        )
        assert res is not None
        outputs_by_mode[mode] = feats

    assert inference_calls == 20  # 仅首次评估 [10, 30) 共 20 根，其余 3 种盘型零重复推理
    for mode in (SessionMode.EUROPE, SessionMode.US, SessionMode.FUSED):
        assert outputs_by_mode[mode] == outputs_by_mode[SessionMode.ASIA]
        assert outputs_by_mode[mode][15]["timesfm_ret"] == 0.005
        assert outputs_by_mode[mode][15]["kronos_ret"] == 0.004

    # 2. 底座开关关闭（enable_base_models=False）：零调用且不注入底座列
    feats_off: list[dict[str, float | None]] = [{"return_1d": 0.001} for _ in bars]
    req_off = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m60",
        kline_source="dukascopy_bid",
        as_of=bars[-1].bar_time,
        horizons=[HoldingPeriod.D1],
        enable_base_models=False,
        base_factor_group="both_bases",
        session_mode=SessionMode.FUSED,
    )
    assert (
        evaluator.attach_base_factors(
            bars,
            feats_off,
            req_off,
            train_start_idx=10,
            end_idx=30,
            frozen_models=frozen_models,
            factor_cache=shared_cache,
            fold_val_start=fold_val_start,
        )
        is None
    )
    assert "timesfm_ret" not in feats_off[15]
    assert "kronos_ret" not in feats_off[15]

    # 3. 单底座消融组（timesfm_only）：仅保留 TimesFM 列并剔除 Kronos 列
    feats_tfm: list[dict[str, float | None]] = [{"return_1d": 0.001} for _ in bars]
    req_tfm = req_off.model_copy(update={"enable_base_models": True, "base_factor_group": "timesfm_only"})
    evaluator.attach_base_factors(
        bars,
        feats_tfm,
        req_tfm,
        train_start_idx=10,
        end_idx=30,
        frozen_models=frozen_models,
        factor_cache=shared_cache,
        fold_val_start=fold_val_start,
    )
    assert feats_tfm[15]["timesfm_ret"] == 0.005
    assert "kronos_ret" not in feats_tfm[15]
    assert inference_calls == 20  # 依然复用共享缓存，零额外推理

    # 4. PIT 截止门禁：底座截止时间晚于/等于验证折起点或缺失 data_cutoff_at 时严格拒绝
    leaking_models = _make_base_models(cutoff=fold_val_start, root=tmp_path)
    with pytest.raises(BaseModelUnavailableError, match="PIT"):
        evaluator.attach_base_factors(
            bars,
            [{"return_1d": 0.001} for _ in bars],
            req_tfm,
            train_start_idx=10,
            end_idx=30,
            frozen_models=leaking_models,
            factor_cache=shared_cache,
            fold_val_start=fold_val_start,
        )
    missing_cutoff = SelectedBaseModels(
        timesfm=frozen_models.timesfm.model_copy(update={"data_cutoff_at": None}),
        kronos=frozen_models.kronos,
        timesfm_manifest=frozen_models.timesfm_manifest,
        kronos_manifest=frozen_models.kronos_manifest,
    )
    with pytest.raises(BaseModelUnavailableError, match="data_cutoff_at"):
        FullPipelineEvaluator.verify_base_models_pit_for_fold(missing_cutoff, fold_val_start)


def test_m15_multi_horizon_purge_covers_21_trading_days_and_rejects_under_purged_fold(tmp_path: Path) -> None:
    """m15 高频波段 1m（21 交易日）全局隔离步数必须 >= 2016 根，且不足隔离步数时评估器严格拒绝。"""
    purge_m15 = FullPipelineEvaluator.intraday_purge_steps(
        kline_interval="m15",
        horizons=FullPipelineEvaluator.SWING_HORIZON_POOL,
    )
    assert purge_m15 >= 21 * 96
    assert purge_m15 >= FullPipelineEvaluator.horizon_steps(HoldingPeriod.M1, "m15")

    db_path = tmp_path / "m15_purge.sqlite3"
    mb = MarketBarRepository(db_path)
    start = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
    bars = [
        _make_bar(start + timedelta(minutes=15 * i), price=600.0 + (i % 20) * 0.1, interval="m15") for i in range(250)
    ]
    mb.save_klines(bars)
    evaluator = FullPipelineEvaluator(market_bars=mb, products=ProductRepository(database_path=db_path))
    req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m15",
        kline_source="dukascopy_bid",
        as_of=bars[-1].bar_time + timedelta(minutes=15),
        horizons=[HoldingPeriod.M1],
        enable_hmm=False,
        enable_base_models=False,
        base_factor_group="tabular_only",
        session_mode=SessionMode.FUSED,
    )
    with pytest.raises(ValueError, match="隔离期不足"):
        evaluator.evaluate_fold_with_diagnostics(
            bars,
            req,
            fit_end=100,
            test_start=200,  # 仅 100 根 < 2016 根
            test_end=250,
            seed=42,
        )


def test_session_mode_weekend_macro_risk_controls_fee_stress_and_reproducibility() -> None:
    """盘型链路下周末/宏观/新闻风控拦截开仓但不阻断平仓，费用压力单调劣化且四盘搜索完全可复现。"""
    # 1. 周末窗口 + 宏观锁仓 + 新闻风险拦截开仓，允许正常平仓
    t0 = datetime(2026, 3, 5, 16, 0, tzinfo=UTC)
    t_weekend = datetime(2026, 3, 6, 16, 0, tzinfo=UTC)  # 周六 00:00 CST，处于周末风险窗口
    t_macro = datetime(2026, 3, 9, 2, 0, tzinfo=UTC)  # 周一 10:00 CST（亚盘）
    t_news = datetime(2026, 3, 10, 2, 0, tzinfo=UTC)  # 周二 10:00 CST（亚盘）
    t_ok_buy = datetime(2026, 3, 11, 2, 0, tzinfo=UTC)  # 周三 10:00 CST（亚盘）
    t_ok_sell = datetime(2026, 3, 12, 13, 0, tzinfo=UTC)  # 周四 13:00 UTC（欧美重叠，允许平仓）
    stamps = [t0, t_weekend, t_macro, t_news, t_ok_buy, t_ok_sell]
    prices = [600.0, 600.0, 600.0, 600.0, 600.0, 620.0]
    bars = [_make_bar(ts, price=p) for ts, p in zip(stamps, prices, strict=True)]

    cal = SessionCalendar(SessionConfig())
    news = NewsRiskEngine(severity_threshold=0.7, confidence_threshold=0.6)
    news.register_macro_event(
        MacroCalendarEvent(
            event_id="cpi_session_test",
            event_name="US CPI",
            scheduled_at=t_macro + timedelta(minutes=20),
            lock_window_hours_before=2.0,
            lock_window_hours_after=2.0,
        )
    )
    news.ingest_news(
        NewsEvent(
            event_id="geo_session_test",
            source="test_feed",
            title="突发宏观地缘风险",
            content="触发风险事件锁仓",
            event_type="GEOPOLITICAL",
            published_at=t_news - timedelta(hours=1),
            available_at=t_news - timedelta(minutes=30),
            severity=0.92,
            confidence=0.88,
        )
    )

    signals = [1, 1, 1, 1, -1, 0]
    exec_log: list[dict[str, Any]] = []
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)
    sink_base: dict[str, Any] = {}
    ret_base, _, _, _, trades_base, fee_base, blocked = FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=signals,
        fee_rule=fee_rule,
        spread_pct=0.002,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=0.60,
        instrument_id="CZBANK_GOLD",
        strict_open_time=False,
        session_calendar=cal,
        news_engine=news,
        execution_log=exec_log,
        metrics_sink=sink_base,
    )
    reasons = [ev["reason"] for ev in exec_log if ev["action"] == "BLOCKED"]
    assert "WEEKEND_RISK_WINDOW" in reasons
    assert "EVENT_LOCK" in reasons
    assert "NEWS_RISK_ACTIVE" in reasons
    assert blocked == 3
    assert trades_base == 1
    assert sink_base["fee_cost_cny"] > 0.0

    # 2. 成本恶化压力测试（点差 2.0x + 额外 10bp 滑点）：费用与滑点严格放大、扣费净收益严格下降
    sink_stress: dict[str, Any] = {}
    ret_stress, _, _, _, trades_stress, fee_stress, _ = FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=signals,
        fee_rule=fee_rule,
        spread_pct=0.002,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=0.60,
        instrument_id="CZBANK_GOLD",
        strict_open_time=False,
        session_calendar=cal,
        news_engine=news,
        spread_multiplier=2.0,
        extra_slippage_bps=10.0,
        metrics_sink=sink_stress,
    )
    assert trades_stress == trades_base
    assert fee_stress > fee_base
    assert sink_stress["slippage_cost_cny"] > sink_base["slippage_cost_cny"]
    assert ret_stress < ret_base

    # 3. 确定性复现：相同输入与 seed=42 下两次四盘搜索产出完全一致的排序、冻结参数与留出指标
    day_bars = [
        _make_bar(datetime(2025, 1, 2, 0, 0, tzinfo=UTC) + timedelta(days=i), price=600.0 + i * 0.3, interval="day")
        for i in range(180)
    ]
    as_of = FullPipelineEvaluator.bar_available_at_utc(day_bars[-1])
    snapshot = StrictSnapshotBundle(
        bars=day_bars,
        fee_rule=fee_rule,
        evidence=FullPipelineSnapshotEvidence(
            instrument_id="CZBANK_GOLD",
            kline_product="WG-XAUUSD",
            kline_interval="day",
            kline_source="dukascopy_bid",
            as_of=as_of,
            total_bars=len(day_bars),
            first_bar_time=FullPipelineEvaluator.bar_time_utc(day_bars[0]),
            last_bar_time=FullPipelineEvaluator.bar_time_utc(day_bars[-1]),
            data_hash=FullPipelineEvaluator.compute_bars_hash(day_bars, include_exec_open_time=False),
            product_config_version="test_v1",
            buy_fee_rate=0.0,
            sell_fee_rate=0.004,
            spread_pct=0.002,
        ),
        trade_rule=TradeRule(),
        session_config=SessionConfig(),
    )

    class _DeterministicStubEvaluator:
        has_base_model_services = False

        def load_strict_snapshot(self, **kwargs: Any) -> StrictSnapshotBundle:
            return snapshot

        def evaluate_fold_with_diagnostics(
            self,
            bars_arg: Any,
            req: FullPipelineExperimentRequest,
            *,
            fit_end: int,
            test_start: int,
            test_end: int,
            seed: int = 42,
            fee_rule: Any = None,
            prediction_cache: Any = None,
            ablation_codes: Any = None,
            frozen_base_models: Any = None,
            base_factor_cache: Any = None,
            **kwargs: Any,
        ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
            del bars_arg, fit_end, test_start, test_end, fee_rule, prediction_cache
            del frozen_base_models, base_factor_cache, kwargs
            mode_offset = {
                SessionMode.ASIA: 1.5,
                SessionMode.EUROPE: 2.0,
                SessionMode.US: 2.5,
                SessionMode.FUSED: 3.5,
            }[req.session_mode or SessionMode.FUSED]
            e11_ret = mode_offset + (0.01 * seed) - (0.5 if req.enable_hmm else 0.0)
            rows = [
                AblationMetricRow(
                    experiment_code="E00",
                    name="买入持有",
                    backend="buy_and_hold",
                    total_net_return_pct=0.5,
                    sharpe_ratio=0.4,
                    max_drawdown_pct=2.0,
                    win_rate=1.0,
                    trade_count=1,
                    fee_drag_pct=0.2,
                ),
                AblationMetricRow(
                    experiment_code="E01",
                    name="动量基线",
                    backend="tabular_baseline",
                    total_net_return_pct=0.7,
                    sharpe_ratio=0.5,
                    max_drawdown_pct=2.0,
                    win_rate=0.5,
                    trade_count=4,
                    fee_drag_pct=0.25,
                ),
                AblationMetricRow(
                    experiment_code="E11",
                    name="完整主流程",
                    backend="full_pipeline",
                    total_net_return_pct=e11_ret,
                    realized_net_pnl_cny=round(e11_ret * 1000.0, 2),
                    sharpe_ratio=1.1,
                    max_drawdown_pct=1.2,
                    win_rate=0.65,
                    trade_count=5,
                    fee_drag_pct=0.25,
                ),
            ]
            if ablation_codes is not None:
                rows = [r for r in rows if r.experiment_code in ablation_codes]
            return rows, True, {"timesfm": 0.0, "kronos": 0.0, "hmm": 1.0, "tabular": 1.0}

    service = FullPipelineSearchService(evaluator=_DeterministicStubEvaluator())  # type: ignore[arg-type]
    search_req = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="day",
        kline_source="dukascopy_bid",
        as_of=as_of,
        max_candidates=4,
        candidate_horizons=[HoldingPeriod.D1, HoldingPeriod.D3],
        seed=42,
        enable_base_models=False,
    )
    run_a = service.search_four_modes(search_req)
    run_b = service.search_four_modes(search_req)
    assert run_a.best_mode == run_b.best_mode == SessionMode.FUSED
    for mode_key in ("asia", "europe", "us", "fused"):
        rep_a = run_a.modes[mode_key]
        rep_b = run_b.modes[mode_key]
        assert rep_a.status == rep_b.status
        assert rep_a.selected_candidate_id == rep_b.selected_candidate_id
        assert (rep_a.recommended_params.model_dump() if rep_a.recommended_params else None) == (
            rep_b.recommended_params.model_dump() if rep_b.recommended_params else None
        )
        assert (rep_a.holdout.model_dump() if rep_a.holdout else None) == (
            rep_b.holdout.model_dump() if rep_b.holdout else None
        )
