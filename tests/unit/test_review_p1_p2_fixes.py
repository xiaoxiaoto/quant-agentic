"""深度审查 8 项 P1 与 4 项 P2 修复的端到端回归测试。"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from src.agents.fusion import FusionModelAgent
from src.agents.hmm import HMMRegimeAgent
from src.agents.timesfm import TimesFMAgent
from src.configs.settings import Settings
from src.contracts.domains.feature import FactorSnapshot, NetReturnModelProtocol
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, HoldingPeriod, ModelStage
from src.contracts.schemas.fusion import FullPipelineExperimentRequest
from src.repositories.factor_store import FactorStoreRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.runtime.dependencies import RuntimeDependencies
from src.services.prediction.feature_engine import FeatureEngine
from src.services.prediction.full_pipeline_experiment import FullPipelineExperimentService
from src.services.prediction.fusion_factors import FusionFactorBuilder
from src.services.prediction.fusion_training import FusionTrainingService
from src.services.prediction.model_registry_service import ModelRegistryService
from src.services.prediction.predictor import ModelPredictor


def _make_sample_dataset(seed: int = 42, n: int = 40) -> tuple[list[str], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    names = ["return_1d", "return_3d", "return_1w", "realized_volatility", "price_ma10_dev", "spread_pct"]
    x = rng.normal(0.0, 0.01, size=(n, len(names)))
    y = 0.5 * x[:, 0] + 0.3 * x[:, 1] + rng.normal(0.0, 0.001, size=n)
    return names, x, y


def test_p1_1_factor_snapshot_separates_factor_and_label_availability(tmp_path: Path) -> None:
    """P1 #1：入场前、入场后、退出行情可用后三次查询，因子与净收益标签各自在正确时点可见。"""
    store = FactorStoreRepository(tmp_path / "pit.sqlite3")
    t_entry = datetime(2026, 6, 1, 16, 0, tzinfo=UTC)
    t_exit = t_entry + timedelta(days=5)

    snap = FactorSnapshot(
        instrument_id="CZBANK_GOLD",
        bar_freq="day",
        as_of=t_entry,
        available_at=t_entry,
        horizon=HoldingPeriod.W1,
        model_version="run_1",
        is_oof=True,
        factors={"return_1d": 0.005, "spread_pct": 0.002},
        label_net_return=0.0123,
        label_available_at=t_exit,
    )
    store.upsert_snapshot(snap)

    # 1. 入场前：因子与标签均不可见
    before = store.get_latest_as_of(
        instrument_id="CZBANK_GOLD",
        as_of=t_entry - timedelta(minutes=1),
        bar_freq="day",
        horizon=HoldingPeriod.W1,
        model_version="run_1",
        is_oof=True,
    )
    assert before is None

    # 2. 入场后但退出前：因子可见，未来净收益标签必须隐藏
    at_entry = store.get_latest_as_of(
        instrument_id="CZBANK_GOLD",
        as_of=t_entry,
        bar_freq="day",
        horizon=HoldingPeriod.W1,
        model_version="run_1",
        is_oof=True,
    )
    assert at_entry is not None
    assert at_entry.factors["return_1d"] == 0.005
    assert at_entry.label_net_return is None
    assert at_entry.label_available_at is None
    assert "label_net_return" not in at_entry.factors

    # 3. 退出行情可用后：因子与净收益标签同时可见
    after_exit = store.get_latest_as_of(
        instrument_id="CZBANK_GOLD",
        as_of=t_exit,
        bar_freq="day",
        horizon=HoldingPeriod.W1,
        model_version="run_1",
        is_oof=True,
    )
    assert after_exit is not None
    assert after_exit.label_net_return == pytest.approx(0.0123)
    assert after_exit.label_available_at == t_exit


def test_p1_2_rolling_oof_hmm_is_invariant_to_future_mutations() -> None:
    """P1 #2：保留前缀观测并修改后续观测后，早期已产出的折外 HMM 状态保持完全一致。"""
    rng = np.random.default_rng(7)
    obs_a = rng.normal(0.0, 0.01, size=(120, 2))
    obs_a[:, 1] = np.abs(obs_a[:, 1]) + 0.002

    obs_b = obs_a.copy()
    # 修改后半段观测，不得影响早于修改点的折外状态
    obs_b[65:, 0] += 0.25
    obs_b[65:, 1] *= 8.0

    start_a, states_a = FullPipelineExperimentService._generate_oof_hmm_states(obs_a, split_idx=90, n_states=3, seed=42)
    start_b, states_b = FullPipelineExperimentService._generate_oof_hmm_states(obs_b, split_idx=90, n_states=3, seed=42)
    assert start_a == start_b

    # 首个验证折位于修改点 65 之前，所有状态必须逐项一致
    early_indices = [idx for idx in sorted(states_a) if idx < 50]
    assert early_indices
    for idx in early_indices:
        assert states_a[idx] == states_b[idx]


def test_p1_3_fusion_training_purges_labels_crossing_calibration_boundary(tmp_path: Path) -> None:
    """P1 #3：多持有期训练按各自标签成熟时刻剔除跨入校准窗口的边界样本。"""
    names, x, y = _make_sample_dataset(seed=11, n=48)
    t0 = datetime(2026, 1, 1, 16, 0, tzinfo=UTC)
    sample_times = [t0 + timedelta(days=i) for i in range(48)]
    d1_avail = [ts + timedelta(days=1) for ts in sample_times]
    w1_avail = [ts + timedelta(days=5) for ts in sample_times]

    out_dir = tmp_path / "fusion_purged"
    FusionModelAgent.train_and_export(
        output_dir=out_dir,
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y), HoldingPeriod.W1: (x, y)},
        sample_timestamps_by_horizon={
            HoldingPeriod.D1: (sample_times, d1_avail),
            HoldingPeriod.W1: (sample_times, w1_avail),
        },
        num_boost_round=15,
    )
    manifest = json.loads((out_dir / FusionModelAgent.MANIFEST_NAME).read_text(encoding="utf-8"))
    split_idx = int(48 * 0.75)  # 36
    assert manifest["horizons"]["1d"]["purged_train_samples"] == 0  # 第 35 条成熟于第 36 天 <= cal_start
    assert manifest["horizons"]["1w"]["purged_train_samples"] == 4  # 第 32..35 条成熟于第 37..40 天 > 第 36 天
    assert manifest["horizons"]["1w"]["train_samples"] == split_idx - 4


def test_p1_4_simulation_executes_at_next_available_open_with_gap() -> None:
    """P1 #4：收盘后延迟发布且次日开盘跳空时，按 available_at 后的首个可执行报价成交并准确核算净收益。"""
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    bars = [
        # Bar 0: 收盘 100，收盘后 16:00 才可用
        KLineBar(
            product_code="CMBC-JCJ",
            interval="day",
            source="jd_public_kline",
            bar_time=t0,
            trade_date="2026-06-01",
            open_price=100.0,
            high_price=101.0,
            low_price=99.0,
            close_price=100.0,
            collected_at=t0 + timedelta(hours=7),
            available_at=t0 + timedelta(hours=7),
        ),
        # Bar 1: 次日 09:00 开盘向上跳空至 110，收盘 112，可用时刻 16:00
        KLineBar(
            product_code="CMBC-JCJ",
            interval="day",
            source="jd_public_kline",
            bar_time=t0 + timedelta(days=1),
            trade_date="2026-06-02",
            open_price=110.0,
            high_price=113.0,
            low_price=109.0,
            close_price=112.0,
            collected_at=t0 + timedelta(days=1, hours=7),
            available_at=t0 + timedelta(days=1, hours=7),
        ),
        # Bar 2: 第三日 09:00 开盘 121，收盘 121
        KLineBar(
            product_code="CMBC-JCJ",
            interval="day",
            source="jd_public_kline",
            bar_time=t0 + timedelta(days=2),
            trade_date="2026-06-03",
            open_price=121.0,
            high_price=122.0,
            low_price=120.0,
            close_price=121.0,
            collected_at=t0 + timedelta(days=2, hours=7),
            available_at=t0 + timedelta(days=2, hours=7),
        ),
    ]
    log: list[dict[str, Any]] = []
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.0)
    ret_pct, *_ = FullPipelineExperimentService._simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=[1, -1, 0],
        fee_rule=fee_rule,
        spread_pct=0.0,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=1.0,
        instrument_id="CZBANK_GOLD",
        proposed_position_pct=1.0,
        execution_log=log,
    )
    assert len(log) == 2
    assert log[0]["action"] == "BUY"
    assert log[0]["exec_time"] == t0 + timedelta(days=1)
    assert log[0]["exec_price"] == pytest.approx(110.0)
    assert log[1]["action"] == "SELL"
    assert log[1]["exec_time"] == t0 + timedelta(days=2)
    assert log[1]["exec_price"] == pytest.approx(121.0)
    # 以 110 买入、121 卖出，满仓净收益精确为 +10%（而非同柱收盘 100 买入的 +21%）
    assert ret_pct == pytest.approx(10.0, abs=1e-4)


def test_p1_5_online_and_experiment_feature_parity_and_degradation(tmp_path: Path) -> None:
    """P1 #5：同一历史时点、同一融合模型通过线上决策入口与实验入口推理，因子、缺失掩码与预测完全一致。"""
    t0 = datetime(2026, 5, 1, 9, 0, tzinfo=UTC)
    prices = [600.0 + i * 0.8 + math.sin(i * 0.4) * 2.0 for i in range(30)]
    timestamps = [t0 + timedelta(days=i) for i in range(30)]
    spread_pct = 0.002
    half_spread = spread_pct / 2.0

    # 构造线上报价序列（bid = price，ask 按点差构造）
    quotes: list[QuoteRaw] = []
    for idx, (ts, price) in enumerate(zip(timestamps, prices, strict=True)):
        # 使 (ask - bid) / mid 精确等于 spread_pct
        ask = price * (1.0 + half_spread) / (1.0 - half_spread)
        quotes.append(
            QuoteRaw(
                quote_id=f"q_{idx}",
                source_id="cmbc_test",
                product_code="GOLD_ACCUMULATION",
                bid_price=price,
                ask_price=ask,
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                is_tradable=True,
                quality_state=DataQualityState.NORMAL,
            )
        )

    # 拟合共享 HMM 模型
    hmm_obs = FusionFactorBuilder.build_hmm_observations(timestamps, prices)
    hmm = HMMRegimeAgent(n_states=3, seed=42).fit(hmm_obs)
    hmm_states = hmm.filter_causal(hmm_obs)

    # 离线实验侧按共享构建器计算最后一个时点的因子
    last_mid = (quotes[-1].bid_price + quotes[-1].ask_price) / 2.0
    actual_spread_pct = round((quotes[-1].ask_price - quotes[-1].bid_price) / last_mid, 6)
    exp_factors = FusionFactorBuilder.build_point_factors(
        timestamps=timestamps,
        prices=prices,
        spread_pct=actual_spread_pct,
        intl_ref_cny=610.0,
        mid_price=last_mid,
        timesfm_forecast_return=None,
        kronos_stats=None,
        hmm_state=hmm_states[-1],
        hmm_n_states=3,
    )

    # 线上 FeatureEngine 提取特征
    feature_engine = FeatureEngine(timesfm_agent=TimesFMAgent(is_enabled=False), hmm_agent=hmm)
    online_feats = feature_engine.extract_features(quotes, intl_ref_cny=610.0, as_of=timestamps[-1])

    # 逐列核对因子值与缺失掩码完全一致
    assert set(online_feats.fusion_factors.keys()) == set(exp_factors.keys())
    for key, exp_val in exp_factors.items():
        online_val = online_feats.fusion_factors[key]
        if exp_val is None:
            assert online_val is None, f"字段 {key} 缺失掩码不一致"
        else:
            assert online_val == pytest.approx(exp_val, abs=1e-6), f"字段 {key} 值不一致"

    # 训练融合模型并对比线上预测入口与实验预测入口输出
    feature_names = sorted(exp_factors.keys())
    rng = np.random.default_rng(19)
    x_train = rng.normal(0.0, 0.01, size=(32, len(feature_names)))
    y_train = rng.normal(0.001, 0.005, size=32)
    out_dir = tmp_path / "fusion_parity"
    FusionModelAgent.train_and_export(
        output_dir=out_dir,
        instrument_id="CZBANK_GOLD",
        feature_names=feature_names,
        samples_by_horizon={HoldingPeriod.W1: (x_train, y_train)},
        num_boost_round=15,
    )
    fusion = FusionModelAgent(out_dir, verify_checksum=True)
    predictor = ModelPredictor(model=fusion)

    pred_online = predictor.predict(online_feats, HoldingPeriod.W1)
    pred_exp = fusion.predict_from_factors(exp_factors, HoldingPeriod.W1)
    assert pred_online == pred_exp
    # 上游 TimesFM/Kronos 缺失时自动触发显式降级标签
    assert "DEGRADED_TIMESFM" in pred_online.feature_importance
    assert "DEGRADED_KRONOS" in pred_online.feature_importance
    assert "DEGRADED_HMM" not in pred_online.feature_importance

    # 单独测试 HMM 缺失降级
    feature_engine.set_hmm_agent(None)
    feats_no_hmm = feature_engine.extract_features(quotes, intl_ref_cny=610.0, as_of=timestamps[-1])
    pred_no_hmm = predictor.predict(feats_no_hmm, HoldingPeriod.W1)
    assert math.isfinite(pred_no_hmm.expected_net_return)
    assert "DEGRADED_HMM" in pred_no_hmm.feature_importance


def test_p1_6_and_p1_7_instrument_routing_and_startup_champion_restore(tmp_path: Path) -> None:
    """P1 #6 & #7：多标的晋升互不串台，且重启构造 RuntimeDependencies 后自动恢复主标的 Champion。"""
    settings = Settings(
        data_dir=str(tmp_path),
        timesfm_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
        market_bars_enabled=False,
        news_sync_enabled=False,
        jd_holdings_sync_enabled=False,
        jd_proactive_auth_enabled=False,
    )
    runtime = RuntimeDependencies(settings)
    names, x, y = _make_sample_dataset(seed=21)

    # 1. 训练并晋升 CZBANK_GOLD（支持 1d、1w）
    _, cz_entry = runtime.fusion_training.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y), HoldingPeriod.W1: (x, y)},
        num_boost_round=15,
    )
    runtime.model_registry.promote(cz_entry.model_id)

    # 2. 训练并晋升 SGE_AU9999（仅 4h、1d），不得替换 CZBANK_GOLD 主预测器
    _, sge_entry = runtime.fusion_training.train_and_register_fusion(
        instrument_id="SGE_AU9999",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.H4: (x, y), HoldingPeriod.D1: (x, y)},
        num_boost_round=15,
    )
    runtime.model_registry.promote(sge_entry.model_id)

    # 3. 核实主积存金入口仍为 CZBANK_GOLD 模型且支持 1w
    assert runtime.model is not None
    assert runtime.model.get_model_info()["model_id"] == cz_entry.model_id
    assert runtime.get_predictor_for_instrument("SGE_AU9999") is not None
    assert runtime.get_predictor_for_instrument("SGE_AU9999").get_model_info()["model_id"] == sge_entry.model_id  # type: ignore[union-attr]

    # 4. 缺少 1w 持有期的 CZBANK_GOLD 模型禁止晋升
    _, bad_cz = runtime.fusion_training.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        num_boost_round=15,
    )
    with pytest.raises(ValueError, match="1w"):
        runtime.model_registry.promote(bad_cz.model_id)

    # 5. P1 #7：模拟服务重启，用同一数据库重新构造 RuntimeDependencies，校验自动恢复 Champion
    restarted = RuntimeDependencies(settings)
    assert restarted.model is not None
    assert restarted.model.get_model_info()["model_id"] == cz_entry.model_id
    assert restarted.get_predictor_for_instrument("SGE_AU9999") is not None
    assert restarted.get_predictor_for_instrument("SGE_AU9999").get_model_info()["model_id"] == sge_entry.model_id  # type: ignore[union-attr]

    # 真实预测返回的版本与注册表 Champion 一致
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    quote = QuoteRaw(
        quote_id="q0",
        source_id="cmbc",
        product_code="GOLD_ACCUMULATION",
        bid_price=600.0,
        ask_price=601.2,
        quote_at=t0,
        received_at=t0,
        available_at=t0,
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
    )
    feats = restarted.features.extract_features([quote], as_of=t0)
    pred = restarted.predictor.predict(feats, HoldingPeriod.W1)
    assert pred.model_version == cz_entry.model_id


def test_p1_8_artifact_path_boundary_validation(tmp_path: Path) -> None:
    """P1 #8：非法路径标的编码被拒绝且不生成任何越界目录或文件，合法标的写入独立安全目录。"""
    db_path = tmp_path / "path_guard.sqlite3"
    models_root = tmp_path / "models"
    trainer = FusionTrainingService(
        factor_store=FactorStoreRepository(db_path),
        registry=ModelRegistryRepository(db_path),
        models_root=models_root,
    )
    obs = np.random.default_rng(3).normal(0.0, 0.01, size=(24, 2)).tolist()
    names, x, y = _make_sample_dataset(seed=3, n=24)

    for bad_id in ("../escape", "a/b", r"a\b", "foo..bar", ""):
        with pytest.raises(ValidationError):
            FullPipelineExperimentRequest(instrument_id=bad_id)
        with pytest.raises(ValueError, match="非法标的编码"):
            trainer.train_and_register_hmm(instrument_id=bad_id, observations=obs, n_states=2)
        with pytest.raises(ValueError, match="非法标的编码"):
            trainer.train_and_register_fusion(
                instrument_id=bad_id,
                feature_names=names,
                samples_by_horizon={HoldingPeriod.D1: (x, y)},
                num_boost_round=10,
            )

    # 拒绝后不得在临时根目录外部或 models 根目录创建任何产物
    assert not (tmp_path / "escape").exists()
    assert not models_root.exists()

    # 合法标的产物严格位于 models_root 下，且目录名独立于业务标的编码
    _, hmm_entry = trainer.train_and_register_hmm(instrument_id="CZBANK_GOLD", observations=obs, n_states=2)
    assert Path(hmm_entry.artifact_dir).resolve().is_relative_to(models_root.resolve())
    assert hmm_entry.instrument_id == "CZBANK_GOLD"


def test_p2_9_idempotent_promote_preserves_rollback_target(tmp_path: Path) -> None:
    """P2 #9：依次晋升 A、B 后再次晋升 B，A 仍保持 ROLLBACK 且可执行回滚。"""
    db_path = tmp_path / "idem.sqlite3"
    registry = ModelRegistryRepository(db_path)
    trainer = FusionTrainingService(
        factor_store=FactorStoreRepository(db_path),
        registry=registry,
        models_root=tmp_path / "models",
    )
    names, x, y = _make_sample_dataset(seed=5)
    _, a = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        num_boost_round=15,
    )
    _, b = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        num_boost_round=15,
    )
    service = ModelRegistryService(registry)
    service.promote(a.model_id)
    service.promote(b.model_id)
    # 重复晋升已生效的 B
    service.promote(b.model_id)

    assert registry.get(a.model_id).stage == ModelStage.ROLLBACK  # type: ignore[union-attr]
    assert registry.get(b.model_id).stage == ModelStage.CHAMPION  # type: ignore[union-attr]

    rb = service.rollback("fusion_lgb", "CZBANK_GOLD")
    assert rb["model_id"] == a.model_id
    assert rb["stage"] == ModelStage.CHAMPION.value


def test_p2_10_sqlite_commit_failure_does_not_mutate_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2 #10：SQLite 提交 promote/rollback 失败时，运行期预测器、HMM 与数据库均保持原版本一致。"""
    db_path = tmp_path / "atomic.sqlite3"
    registry = ModelRegistryRepository(db_path)
    trainer = FusionTrainingService(
        factor_store=FactorStoreRepository(db_path),
        registry=registry,
        models_root=tmp_path / "models",
    )
    names, x, y = _make_sample_dataset(seed=9)
    _, v1 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        num_boost_round=15,
    )
    _, v2 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        num_boost_round=15,
    )

    active: list[NetReturnModelProtocol] = []
    service = ModelRegistryService(registry, on_swap_predictor=active.append)
    service.promote(v1.model_id)
    assert len(active) == 1
    assert active[-1].get_model_info()["model_id"] == v1.model_id

    # 注入 promote 持久化异常
    orig_promote = registry.promote

    def _fail_promote(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("sqlite busy")

    monkeypatch.setattr(registry, "promote", _fail_promote)
    with pytest.raises(RuntimeError, match="sqlite busy"):
        service.promote(v2.model_id)
    assert len(active) == 1
    assert active[-1].get_model_info()["model_id"] == v1.model_id
    assert registry.get_champion("fusion_lgb", "CZBANK_GOLD").model_id == v1.model_id  # type: ignore[union-attr]

    # 恢复 promote 晋升 v2，再注入 rollback 持久化异常
    monkeypatch.setattr(registry, "promote", orig_promote)
    service.promote(v2.model_id)
    assert active[-1].get_model_info()["model_id"] == v2.model_id

    def _fail_rollback(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("disk full")

    monkeypatch.setattr(registry, "rollback", _fail_rollback)
    with pytest.raises(RuntimeError, match="disk full"):
        service.rollback("fusion_lgb", "CZBANK_GOLD")
    assert active[-1].get_model_info()["model_id"] == v2.model_id
    assert registry.get_champion("fusion_lgb", "CZBANK_GOLD").model_id == v2.model_id  # type: ignore[union-attr]


def test_publish_failure_restores_first_promote_rollback_chain_and_surfaces_comp_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证首次晋升、已有回滚链晋升与回滚在发布失败时精确恢复阶段与时间戳，补偿失败时显式报错。"""
    db_path = tmp_path / "publish_comp.sqlite3"
    registry = ModelRegistryRepository(db_path)
    trainer = FusionTrainingService(
        factor_store=FactorStoreRepository(db_path),
        registry=registry,
        models_root=tmp_path / "models",
    )
    names, x, y = _make_sample_dataset(seed=13)
    _, v0 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    _, v1 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    _, v2 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )

    should_fail = {"flag": True}
    mounted: dict[str, NetReturnModelProtocol | None] = {"model": None}

    def _swap(model: NetReturnModelProtocol) -> None:
        if should_fail["flag"]:
            raise RuntimeError("runtime swap boom")
        mounted["model"] = model

    def _capture(_family: Any, _inst: str) -> NetReturnModelProtocol | None:
        return mounted["model"]

    def _restore(_family: Any, _inst: str, snap: NetReturnModelProtocol | None) -> None:
        mounted["model"] = snap

    service = ModelRegistryService(
        registry,
        on_swap_predictor=_swap,
        capture_runtime_state=_capture,
        restore_runtime_state=_restore,
    )

    # 1. 首次晋升发布失败：v0 回到 CANDIDATE 且时间戳恢复
    v0_before = registry.get(v0.model_id)
    assert v0_before is not None
    with pytest.raises(RuntimeError, match="runtime swap boom"):
        service.promote(v0.model_id)
    v0_after = registry.get(v0.model_id)
    assert v0_after is not None
    assert v0_after.stage == ModelStage.CANDIDATE
    assert v0_after.updated_at == v0_before.updated_at
    assert mounted["model"] is None

    # 2. 建立 v0=ROLLBACK, v1=CHAMPION 的回滚链，再令晋升 v2 在发布阶段失败
    should_fail["flag"] = False
    service.promote(v0.model_id)
    service.promote(v1.model_id)
    v0_chain = registry.get(v0.model_id)
    v1_chain = registry.get(v1.model_id)
    v2_chain = registry.get(v2.model_id)
    assert v0_chain is not None
    assert v1_chain is not None
    assert v2_chain is not None

    should_fail["flag"] = True
    with pytest.raises(RuntimeError, match="runtime swap boom"):
        service.promote(v2.model_id)
    assert registry.get(v0.model_id).stage == ModelStage.ROLLBACK  # type: ignore[union-attr]
    assert registry.get(v0.model_id).updated_at == v0_chain.updated_at  # type: ignore[union-attr]
    assert registry.get(v1.model_id).stage == ModelStage.CHAMPION  # type: ignore[union-attr]
    assert registry.get(v1.model_id).updated_at == v1_chain.updated_at  # type: ignore[union-attr]
    assert registry.get(v2.model_id).stage == ModelStage.CANDIDATE  # type: ignore[union-attr]
    assert registry.get(v2.model_id).updated_at == v2_chain.updated_at  # type: ignore[union-attr]
    assert mounted["model"] is not None
    assert mounted["model"].get_model_info()["model_id"] == v1.model_id

    # 3. 回滚发布失败：v0 仍为 ROLLBACK，v1 仍为 CHAMPION
    with pytest.raises(RuntimeError, match="runtime swap boom"):
        service.rollback("fusion_lgb", "CZBANK_GOLD")
    assert registry.get(v0.model_id).stage == ModelStage.ROLLBACK  # type: ignore[union-attr]
    assert registry.get(v1.model_id).stage == ModelStage.CHAMPION  # type: ignore[union-attr]

    # 4. 补偿恢复本身失败时显式报错且状态核对呈现真实差异
    def _fail_restore(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("comp db lock")

    monkeypatch.setattr(registry, "restore_stage_states", _fail_restore)
    with pytest.raises(RuntimeError, match="补偿恢复失败"):
        service.promote(v2.model_id)
    status = service.verify_active_version(family="fusion_lgb", instrument_id="CZBANK_GOLD")
    assert status["status"] == "mismatch"
    assert status["target_model_id"] == v2.model_id
    assert status["active_model_id"] == v1.model_id


def test_cross_container_interleaved_promote_and_rollback_compensation(tmp_path: Path) -> None:
    """验证跨容器并发交错晋升/回滚时，事务内原子快照补偿不丢失已提交 Champion 且拒绝覆盖后发提交。"""
    import threading

    db_path = tmp_path / "cross_comp.sqlite3"
    repo_a = ModelRegistryRepository(db_path)
    repo_b = ModelRegistryRepository(db_path)
    trainer = FusionTrainingService(
        factor_store=FactorStoreRepository(db_path),
        registry=repo_a,
        models_root=tmp_path / "models",
    )
    names, x, y = _make_sample_dataset(seed=29)
    _, v1 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    _, v2 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    _, v3 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )

    # 1. A 预加载完成后暂停，B 先将 v2 晋升为 Champion；A 继续提交后发布失败，补偿须恢复 v2 为 Champion
    a_prepared = threading.Event()
    b_committed = threading.Event()

    def _validate_a(_entry: Any, _loaded: Any) -> None:
        a_prepared.set()
        b_committed.wait(timeout=5.0)

    def _fail_swap(_model: NetReturnModelProtocol) -> None:
        raise RuntimeError("swap_a_failed")

    svc_a = ModelRegistryService(repo_a, on_validate_entry=_validate_a, on_swap_predictor=_fail_swap)
    svc_b = ModelRegistryService(repo_b)

    errors: list[Exception] = []

    def _run_a() -> None:
        try:
            svc_a.promote(v1.model_id)
        except Exception as exc:
            errors.append(exc)

    thread_a = threading.Thread(target=_run_a)
    thread_a.start()
    assert a_prepared.wait(timeout=5.0)
    svc_b.promote(v2.model_id)
    b_committed.set()
    thread_a.join(timeout=5.0)

    assert len(errors) == 1
    assert "swap_a_failed" in str(errors[0])
    champ = repo_a.get_champion("fusion_lgb", "CZBANK_GOLD")
    assert champ is not None
    assert champ.model_id == v2.model_id
    assert repo_a.get(v1.model_id).stage == ModelStage.CANDIDATE  # type: ignore[union-attr]

    # 2. A 提交后、补偿前 B 并发提交 v3，A 补偿必须检测到并发变更并显式报错，不得覆盖 v3
    def _interleave_on_swap(_model: NetReturnModelProtocol) -> None:
        svc_b.promote(v3.model_id)
        raise RuntimeError("swap_after_concurrent_commit")

    svc_a2 = ModelRegistryService(repo_a, on_swap_predictor=_interleave_on_swap)
    with pytest.raises(RuntimeError, match="补偿恢复失败"):
        svc_a2.promote(v1.model_id)
    champ_after = repo_a.get_champion("fusion_lgb", "CZBANK_GOLD")
    assert champ_after is not None
    assert champ_after.model_id == v3.model_id


def test_dual_alias_rollback_compensation_and_many_candidates_do_not_hide_rollback(tmp_path: Path) -> None:
    """验证存量别名双 Rollback 下发布失败可正常补偿，且大量 Candidate 不会挤出有效 Rollback。"""
    db_path = tmp_path / "dual_alias_rb.sqlite3"
    repo = ModelRegistryRepository(db_path)
    trainer = FusionTrainingService(
        factor_store=FactorStoreRepository(db_path),
        registry=repo,
        models_root=tmp_path / "models",
    )
    names, x, y = _make_sample_dataset(seed=37)
    _, rb_legacy = trainer.train_and_register_fusion(
        instrument_id="GOLD_ACCUMULATION",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    _, rb_canon = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    _, champ = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )

    t1 = datetime(2026, 6, 1, 1, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 1, 2, 0, tzinfo=UTC)
    t3 = datetime(2026, 6, 1, 3, 0, tzinfo=UTC)
    repo.register(rb_legacy.model_copy(update={"stage": ModelStage.ROLLBACK, "updated_at": t1}))
    repo.register(rb_canon.model_copy(update={"stage": ModelStage.ROLLBACK, "updated_at": t2}))
    repo.register(champ.model_copy(update={"stage": ModelStage.CHAMPION, "updated_at": t3}))

    # 额外写入 25 条更新的 Candidate，验证不会被前 20 条上限挤出有效 Rollback
    for i in range(25):
        repo.register(
            rb_canon.model_copy(
                update={
                    "model_id": f"fusion_extra_cand_{i}",
                    "stage": ModelStage.CANDIDATE,
                    "updated_at": t3 + timedelta(minutes=i + 1),
                }
            )
        )

    def _aliases(inst: str) -> tuple[str, ...]:
        return ("CZBANK_GOLD", "GOLD_ACCUMULATION") if inst in {"CZBANK_GOLD", "GOLD_ACCUMULATION"} else (inst,)

    should_fail = {"flag": True}

    def _swap(_model: NetReturnModelProtocol) -> None:
        if should_fail["flag"]:
            raise RuntimeError("rb_publish_boom")

    svc = ModelRegistryService(
        repo,
        normalize_instrument_id=lambda inst: "CZBANK_GOLD" if inst == "GOLD_ACCUMULATION" else inst,
        resolve_instrument_aliases=_aliases,
        on_swap_predictor=_swap,
    )

    # 发布失败时，存量别名中未选中的 rb_legacy 不得阻断补偿
    with pytest.raises(RuntimeError, match="rb_publish_boom"):
        svc.rollback("fusion_lgb", "CZBANK_GOLD")
    assert repo.get(champ.model_id).stage == ModelStage.CHAMPION  # type: ignore[union-attr]
    assert repo.get(rb_canon.model_id).stage == ModelStage.ROLLBACK  # type: ignore[union-attr]
    assert repo.get(rb_legacy.model_id).stage == ModelStage.ROLLBACK  # type: ignore[union-attr]

    # 发布恢复后，尽管存在 25 条更新的 Candidate，仍可准确回滚到 rb_canon
    should_fail["flag"] = False
    res = svc.rollback("fusion_lgb", "CZBANK_GOLD")
    assert res["model_id"] == rb_canon.model_id
    assert res["stage"] == ModelStage.CHAMPION.value


def test_p2_11_factor_store_cross_instance_freshness_and_historical_pit(tmp_path: Path) -> None:
    """P2 #11：多仓储实例共享同一 SQLite 库时，实例 B 写入第二天后实例 A 立即可见，且历史截止仍返回第一天。"""
    db_path = tmp_path / "shared_factors.sqlite3"
    store_a = FactorStoreRepository(db_path)
    store_b = FactorStoreRepository(db_path)
    day1 = datetime(2026, 6, 1, 16, 0, tzinfo=UTC)
    day2 = datetime(2026, 6, 2, 16, 0, tzinfo=UTC)

    store_a.upsert_snapshot(
        FactorSnapshot(
            instrument_id="CZBANK_GOLD",
            bar_freq="day",
            as_of=day1,
            available_at=day1,
            horizon=HoldingPeriod.D1,
            model_version="v1",
            is_oof=False,
            factors={"return_1d": 0.01},
        )
    )
    first_read = store_a.get_latest_as_of(
        instrument_id="CZBANK_GOLD",
        as_of=day2,
        bar_freq="day",
        horizon=HoldingPeriod.D1,
        model_version="v1",
        is_oof=False,
    )
    assert first_read is not None
    assert first_read.as_of == day1

    # 另一实例 B 写入第二天
    store_b.upsert_snapshot(
        FactorSnapshot(
            instrument_id="CZBANK_GOLD",
            bar_freq="day",
            as_of=day2,
            available_at=day2,
            horizon=HoldingPeriod.D1,
            model_version="v1",
            is_oof=False,
            factors={"return_1d": 0.02},
        )
    )
    # 实例 A 在 day2 截止时刻必须读到第二天
    a_day2 = store_a.get_latest_as_of(
        instrument_id="CZBANK_GOLD",
        as_of=day2,
        bar_freq="day",
        horizon=HoldingPeriod.D1,
        model_version="v1",
        is_oof=False,
    )
    assert a_day2 is not None
    assert a_day2.as_of == day2
    assert a_day2.factors["return_1d"] == 0.02

    # 历史截止时刻 day1 仍严格返回第一天
    a_day1 = store_a.get_latest_as_of(
        instrument_id="CZBANK_GOLD",
        as_of=day1,
        bar_freq="day",
        horizon=HoldingPeriod.D1,
        model_version="v1",
        is_oof=False,
    )
    assert a_day1 is not None
    assert a_day1.as_of == day1
    assert a_day1.factors["return_1d"] == 0.01


def test_p2_12_e11_gates_enforce_portfolio_exposure_and_cooldown() -> None:
    """P2 #12：验证 E11 组合敞口超限与平仓冷却期重入均被真实拦截，并与 E09 产生差异。"""
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    bars = [
        KLineBar(
            product_code="CMBC-JCJ",
            interval="day",
            source="jd_public_kline",
            bar_time=t0 + timedelta(days=i),
            trade_date=(t0 + timedelta(days=i)).strftime("%Y-%m-%d"),
            open_price=100.0 + i,
            high_price=101.0 + i,
            low_price=99.0 + i,
            close_price=100.5 + i,
            collected_at=t0 + timedelta(days=i, hours=7),
            available_at=t0 + timedelta(days=i, hours=7),
        )
        for i in range(6)
    ]
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.0)

    # 场景 1：其他标的已占用 40,000 元敞口，原始意图 50,000 元，总敞口 90% > 60% 上限
    log_e09: list[dict[str, Any]] = []
    log_e11_exp: list[dict[str, Any]] = []
    FullPipelineExperimentService._simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=[1, 0, -1, 0, 0, 0],
        fee_rule=fee_rule,
        spread_pct=0.0,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=0.60,
        instrument_id="CZBANK_GOLD",
        proposed_position_pct=0.50,
        other_instruments_exposure_cny=40000.0,
        execution_log=log_e09,
    )
    *_, blocked_exp = FullPipelineExperimentService._simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=[1, 0, -1, 0, 0, 0],
        fee_rule=fee_rule,
        spread_pct=0.0,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.60,
        instrument_id="CZBANK_GOLD",
        proposed_position_pct=0.50,
        other_instruments_exposure_cny=40000.0,
        execution_log=log_e11_exp,
    )
    assert any(item["action"] == "BUY" for item in log_e09)
    assert blocked_exp >= 1
    assert any(item["action"] == "BLOCKED" and "EXPOSURE" in str(item["reason"]) for item in log_e11_exp)

    # 场景 2：平仓后冷却期内（冷却 2 天，次日立即再开仓）被状态机拦截
    log_e11_cool: list[dict[str, Any]] = []
    *_, blocked_cool = FullPipelineExperimentService._simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=[1, -1, 1, 0, -1, 0],
        fee_rule=fee_rule,
        spread_pct=0.0,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.80,
        instrument_id="CZBANK_GOLD",
        cooldown_seconds=2 * 86400.0,
        proposed_position_pct=0.50,
        execution_log=log_e11_cool,
    )
    assert blocked_cool >= 1
    assert any(item["action"] == "BLOCKED" and "COOLDOWN" in str(item["reason"]) for item in log_e11_cool)
