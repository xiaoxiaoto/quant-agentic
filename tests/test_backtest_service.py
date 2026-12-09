"""回测编排服务单元测试。"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState
from src.repositories.quote import QuoteRepository
from src.services.decision.decision_engine import DecisionEngine
from src.services.execution.backtest_service import BacktestService
from src.services.prediction.feature_engine import FeatureEngine
from src.services.prediction.predictor import ModelPredictor
from src.services.risk.risk_engine import RiskEngine


def _make_quotes(count: int = 12, start_price: float = 600.0) -> list[QuoteRaw]:
    base = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
    quotes: list[QuoteRaw] = []
    for idx in range(count):
        ts = base + timedelta(hours=idx)
        bid = round(start_price + idx * 1.5, 4)
        ask = round(bid + 0.3, 4)
        quotes.append(
            QuoteRaw(
                quote_id=f"bt_q_{idx}",
                source_id="test_bank",
                bid_price=bid,
                ask_price=ask,
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                is_tradable=True,
                quality_state=DataQualityState.NORMAL,
                product_code="GOLD_ACCUMULATION",
            )
        )
    return quotes


def _build_service(tmp_path: Path) -> tuple[BacktestService, QuoteRepository]:
    fee_rule = FeeRule()
    repo = QuoteRepository(storage_dir=tmp_path)
    service = BacktestService(
        quotes=repo,
        feature_engine=FeatureEngine(),
        predictor=ModelPredictor(fee_rule=fee_rule),
        decision_engine=DecisionEngine(fee_rule=fee_rule),
        risk_engine=RiskEngine(fee_rule=fee_rule),
        fee_rule=fee_rule,
    )
    return service, repo


def test_backtest_from_repository(tmp_path: Path) -> None:
    service, repo = _build_service(tmp_path)
    quotes = _make_quotes(15)
    for item in quotes:
        repo.save_quote(item)

    summary = service.run(
        product_code="GOLD_ACCUMULATION",
        start_time=quotes[0].quote_at,
        end_time=quotes[-1].quote_at,
        initial_cash=50000.0,
        trade_grams_per_order=2.0,
    )

    assert summary.product_code == "GOLD_ACCUMULATION"
    assert summary.quote_count == 15
    assert summary.shadow_report.initial_cash == 50000.0
    assert len(summary.baseline_report.metrics) == 3
    assert summary.excess_return_vs_buy_and_hold is not None
    assert summary.excess_return_vs_dca is not None


def test_backtest_from_jsonl_file_and_empty_repo(tmp_path: Path) -> None:
    service, _ = _build_service(tmp_path)
    empty = service.run(product_code="GOLD_ACCUMULATION")
    assert empty.quote_count == 0
    assert empty.shadow_report.final_equity == 100000.0

    quotes = _make_quotes(8)
    jsonl_path = tmp_path / "offline_quotes.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(q.model_dump(mode="json"), ensure_ascii=False) for q in quotes) + "\n",
        encoding="utf-8",
    )
    summary = service.run(quotes_file=jsonl_path, product_code="GOLD_ACCUMULATION")
    assert summary.quote_count == 8

    with pytest.raises(FileNotFoundError):
        service.run(quotes_file=tmp_path / "missing.jsonl")

    # 传入目录路径或非法时间区间应抛出 ValueError 而非 IsADirectoryError 或静默空结果
    subdir = tmp_path / "models"
    subdir.mkdir()
    with pytest.raises(ValueError, match="不是有效文件"):
        service.run(quotes_file=subdir)

    with pytest.raises(ValueError, match="起始时间不得晚于结束时间"):
        service.run(
            quotes_file=jsonl_path,
            product_code="GOLD_ACCUMULATION",
            start_time=quotes[-1].quote_at,
            end_time=quotes[0].quote_at,
        )


def test_backtest_gating_news_isolation_and_oos_warmup(tmp_path: Path) -> None:
    """验证回测可关闭 LCB 门禁、隔离实时新闻风控，并在未指定起始时间时自动从校准截止后回放。"""
    from src.contracts.domains.event import NewsEvent
    from src.contracts.domains.feature import FeatureSet, ModelPrediction
    from src.contracts.enums.trading import HoldingPeriod
    from src.contracts.schemas.qlib import QlibBacktestRequest, QlibTrainRequest
    from src.services.risk.news_risk import NewsRiskEngine

    assert QlibTrainRequest().lgb_reg_alpha == 0.0
    assert QlibTrainRequest().lgb_reg_lambda == 5.0
    assert QlibBacktestRequest().lgb_reg_alpha == 0.0
    assert QlibBacktestRequest().lgb_reg_lambda == 5.0

    quotes = _make_quotes(12)
    calibrated_until = quotes[4].quote_at

    class _CalibratedStubModel:
        def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
            if features.as_of <= calibrated_until:
                raise ValueError("推理时间必须晚于模型校准标签结束时间")
            return ModelPrediction(
                horizon=horizon,
                expected_net_return=0.008,
                net_return_lcb=-0.012,
                win_probability=0.72,
                uncertainty=0.02,
            )

        def get_model_info(self) -> dict[str, object]:
            return {
                "model_version": "stub_v1",
                "horizons": {"1w": {"calibrated_until": calibrated_until.isoformat()}},
            }

    fee_rule = FeeRule()
    repo = QuoteRepository(storage_dir=tmp_path)
    for item in quotes:
        repo.save_quote(item)

    news_engine = NewsRiskEngine()
    news_engine.ingest_news(
        NewsEvent(
            event_id="news_block_test",
            source="test",
            title="突发高危风险事件",
            content="市场突发剧烈波动",
            published_at=quotes[5].quote_at,
            available_at=quotes[5].quote_at,
            event_type="MARKET",
            severity=0.95,
            confidence=0.95,
            risk_flags=["NEWS_RISK_MARKET_TEST"],
        )
    )

    service = BacktestService(
        quotes=repo,
        feature_engine=FeatureEngine(),
        predictor=ModelPredictor(fee_rule=fee_rule, model=_CalibratedStubModel()),
        decision_engine=DecisionEngine(fee_rule=fee_rule, news_engine=news_engine),
        risk_engine=RiskEngine(fee_rule=fee_rule),
        fee_rule=fee_rule,
    )

    # 严格 LCB 门禁 + 实时新闻拦截 -> 0 笔成交
    strict_summary = service.run(
        product_code="GOLD_ACCUMULATION",
        use_lcb_gate=True,
        apply_news_risk=True,
    )
    assert strict_summary.quote_count == 7
    assert strict_summary.shadow_report.total_trades == 0

    # 仅传 edge_threshold（未显式传 use_lcb_gate）时应继承默认开启的 LCB 门禁，不应静默关闭
    edge_only_summary = service.run(
        product_code="GOLD_ACCUMULATION",
        edge_threshold=0.001,
    )
    assert edge_only_summary.quote_count == 7
    assert edge_only_summary.shadow_report.total_trades == 0

    # 回测显式关闭 LCB 门禁并隔离实时新闻风控 -> 正常产生交易，且自动跳过校准前 5 条行情
    relaxed_summary = service.run(
        product_code="GOLD_ACCUMULATION",
        edge_threshold=0.001,
        use_lcb_gate=False,
        apply_news_risk=False,
    )
    assert relaxed_summary.quote_count == 7
    assert relaxed_summary.shadow_report.total_trades > 0

    # 显式传入早于或等于校准截止时间的起点 -> 拒绝样本内回测
    with pytest.raises(ValueError, match="样本内回测"):
        service.run(
            product_code="GOLD_ACCUMULATION",
            start_time=calibrated_until,
        )
    with pytest.raises(ValueError, match="样本内回测"):
        service.run(
            product_code="GOLD_ACCUMULATION",
            start_time=quotes[0].quote_at.replace(tzinfo=None),
        )

    # 显式传入晚于校准截止时间的起点 -> 正常执行
    explicit_oos_summary = service.run(
        product_code="GOLD_ACCUMULATION",
        start_time=quotes[5].quote_at,
    )
    assert explicit_oos_summary.quote_count == 7

    # 自动切分后无样本外行情（如 end_time <= calibrated_until） -> 显式报错而非静默返回空报告
    with pytest.raises(ValueError, match="样本外区间内无有效行情数据"):
        service.run(
            product_code="GOLD_ACCUMULATION",
            end_time=calibrated_until,
        )


def test_backtest_enforces_fusion_calibration_cutoff(tmp_path: Path) -> None:
    from src.contracts.domains.feature import FeatureSet, ModelPrediction
    from src.contracts.enums.trading import HoldingPeriod

    cutoff = datetime(2026, 1, 1, tzinfo=UTC)

    class _FusionModel:
        def get_model_info(self) -> dict[str, object]:
            return {"backend": "fusion", "horizons": ["1d", "1w"], "calibrated_until": cutoff.isoformat()}

        def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
            raise AssertionError("校准截止前不得调用模型推理")

    service = BacktestService(
        quotes=QuoteRepository(storage_dir=tmp_path),
        feature_engine=FeatureEngine(),
        predictor=ModelPredictor(model=_FusionModel()),
        decision_engine=DecisionEngine(),
        risk_engine=RiskEngine(),
        fee_rule=FeeRule(),
    )
    with pytest.raises(ValueError, match="样本内回测"):
        service.run(start_time=cutoff)
    with pytest.raises(ValueError, match="样本外区间内无有效行情数据"):
        service.run(end_time=cutoff)


def test_warmup_adapter_normalizes_mixed_naive_and_aware_timestamps() -> None:
    """验证预热特征流适配器在混用 naive 与 aware 时间戳时不会触发 TypeError。"""
    from src.contracts.enums.trading import HoldingPeriod
    from src.services.prediction.feature_engine import WarmupFeatureEngine

    base_naive = datetime(2026, 1, 1, 9, 0)
    base_aware = datetime(2026, 1, 1, 9, 5, tzinfo=UTC)
    mixed_quotes = [
        QuoteRaw(
            quote_id="mixed_q_1",
            source_id="test_bank",
            bid_price=600.0,
            ask_price=600.3,
            quote_at=base_aware,
            received_at=base_naive + timedelta(minutes=6),
            available_at=base_naive + timedelta(minutes=10),
            is_tradable=True,
            quality_state=DataQualityState.NORMAL,
            product_code="GOLD_ACCUMULATION",
        ),
        QuoteRaw(
            quote_id="mixed_q_2",
            source_id="test_bank",
            bid_price=601.0,
            ask_price=601.3,
            quote_at=base_aware + timedelta(hours=1),
            received_at=base_naive + timedelta(hours=1, minutes=1),
            available_at=None,
            is_tradable=True,
            quality_state=DataQualityState.NORMAL,
            product_code="GOLD_ACCUMULATION",
        ),
    ]

    adapter = WarmupFeatureEngine(FeatureEngine(), mixed_quotes)
    stream = adapter.create_stream()
    follow_up = QuoteRaw(
        quote_id="mixed_q_3",
        source_id="test_bank",
        bid_price=602.0,
        ask_price=602.3,
        quote_at=base_aware + timedelta(hours=2),
        received_at=base_aware + timedelta(hours=2),
        available_at=base_aware + timedelta(hours=2),
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
        product_code="GOLD_ACCUMULATION",
    )
    features_by_horizon = stream.push_and_extract(
        follow_up,
        as_of=follow_up.quote_at,
        horizons=(HoldingPeriod.W1,),
    )
    assert features_by_horizon[HoldingPeriod.W1].as_of == follow_up.quote_at

    # naive quote_at 与 aware received_at 混用同样不应触发 TypeError
    naive_quote = QuoteRaw(
        quote_id="mixed_q_naive",
        source_id="test_bank",
        bid_price=600.5,
        ask_price=600.8,
        quote_at=base_naive,
        received_at=base_aware,
        available_at=None,
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
        product_code="GOLD_ACCUMULATION",
    )
    FeatureEngine().with_warmup([naive_quote]).create_stream()


def test_oos_warmup_bounds_repo_lookback_and_skips_feature_extraction(tmp_path: Path) -> None:
    """验证样本外自动切分按回看窗口限制仓储加载与预热切片，且预热阶段跳过特征与对象构建。"""
    from src.contracts.domains.feature import FeatureSet, ModelPrediction
    from src.contracts.enums.trading import HoldingPeriod

    calibrated_until = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    old_quote = QuoteRaw(
        quote_id="old_q",
        source_id="test_bank",
        bid_price=580.0,
        ask_price=580.3,
        quote_at=calibrated_until - timedelta(days=30),
        received_at=calibrated_until - timedelta(days=30),
        available_at=calibrated_until - timedelta(days=30),
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
        product_code="GOLD_ACCUMULATION",
    )
    in_window_warmup = QuoteRaw(
        quote_id="warmup_q",
        source_id="test_bank",
        bid_price=600.0,
        ask_price=600.3,
        quote_at=calibrated_until - timedelta(days=3),
        received_at=calibrated_until - timedelta(days=3),
        available_at=calibrated_until - timedelta(days=3),
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
        product_code="GOLD_ACCUMULATION",
    )
    oos_quote = QuoteRaw(
        quote_id="oos_q",
        source_id="test_bank",
        bid_price=612.0,
        ask_price=612.3,
        quote_at=calibrated_until + timedelta(hours=2),
        received_at=calibrated_until + timedelta(hours=2),
        available_at=calibrated_until + timedelta(hours=2),
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
        product_code="GOLD_ACCUMULATION",
    )

    class _CountingCalendar:
        def __init__(self) -> None:
            self.calls = 0

        def get_hours_until_weekend_close(self, _dt: datetime) -> float:
            self.calls += 1
            return 24.0

        def is_in_weekend_risk_window(self, _dt: datetime) -> bool:
            self.calls += 1
            return False

        def is_trading_time(self, _dt: datetime) -> bool:
            self.calls += 1
            return True

        def trading_hours_per_week(self) -> float:
            return 120.0

    class _CountingNewsEngine:
        def __init__(self) -> None:
            self.calls = 0

        def get_active_risk_flags(self, _as_of: datetime) -> list[str]:
            self.calls += 1
            return []

    calendar = _CountingCalendar()
    news_engine = _CountingNewsEngine()
    engine = FeatureEngine(calendar=calendar, news_engine=news_engine)  # type: ignore[arg-type]

    # 预热与 horizons=() 均不应触发日历/新闻风控计算
    stream = engine.create_stream()
    stream.warmup([old_quote, in_window_warmup])
    assert stream.push_and_extract(in_window_warmup, as_of=in_window_warmup.quote_at, horizons=()) == {}
    assert calendar.calls == 0
    assert news_engine.calls == 0

    # 正式提取特征时能够复用预热行情并触发计算
    extracted = stream.push_and_extract(oos_quote, as_of=oos_quote.quote_at, horizons=(HoldingPeriod.W1,))
    assert extracted[HoldingPeriod.W1].return_3d is not None
    assert calendar.calls > 0
    assert news_engine.calls == 1

    # 验证 BacktestService 按 oos_warmup_lookback 限制仓储查询起点与预热切片
    recorded_starts: list[datetime] = []
    repo = QuoteRepository(storage_dir=tmp_path)
    for item in (old_quote, in_window_warmup, oos_quote):
        repo.save_quote(item)

    orig_iter_replay = repo.iter_replay

    def _spy_iter_replay(
        *,
        start_time: datetime,
        end_time: datetime,
        product_code: str = "GOLD_ACCUMULATION",
        exclude_synthetic: bool = False,
    ):
        recorded_starts.append(start_time)
        return orig_iter_replay(
            start_time=start_time, end_time=end_time, product_code=product_code, exclude_synthetic=exclude_synthetic
        )

    repo.iter_replay = _spy_iter_replay  # type: ignore[method-assign]

    class _StubCalibratedModel:
        def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
            return ModelPrediction(
                horizon=horizon,
                expected_net_return=0.005,
                net_return_lcb=0.001,
                win_probability=0.65,
                uncertainty=0.01,
            )

        def get_model_info(self) -> dict[str, object]:
            return {
                "model_version": "stub_v2",
                "horizons": {"1w": {"calibrated_until": calibrated_until.isoformat()}},
            }

    fee_rule = FeeRule()
    captured_warmup: list[tuple[QuoteRaw, ...]] = []
    base_engine = FeatureEngine()
    orig_with_warmup = base_engine.with_warmup

    def _spy_with_warmup(warmup_quotes):
        captured_warmup.append(tuple(warmup_quotes))
        return orig_with_warmup(warmup_quotes)

    base_engine.with_warmup = _spy_with_warmup  # type: ignore[method-assign]

    service = BacktestService(
        quotes=repo,
        feature_engine=base_engine,
        predictor=ModelPredictor(fee_rule=fee_rule, model=_StubCalibratedModel()),
        decision_engine=DecisionEngine(fee_rule=fee_rule),
        risk_engine=RiskEngine(fee_rule=fee_rule),
        fee_rule=fee_rule,
        oos_warmup_lookback=timedelta(days=14),
    )

    summary = service.run(product_code="GOLD_ACCUMULATION")
    assert summary.quote_count == 1
    assert recorded_starts == [calibrated_until - timedelta(days=14)]
    assert len(captured_warmup) == 1
    assert [q.quote_id for q in captured_warmup[0]] == ["warmup_q"]

    # end_time 早于预热起点时，仍应抛出统一的样本外无数据错误而非起止时间错误
    with pytest.raises(ValueError, match="样本外区间内无有效行情数据"):
        service.run(
            product_code="GOLD_ACCUMULATION",
            end_time=calibrated_until - timedelta(days=20),
        )
