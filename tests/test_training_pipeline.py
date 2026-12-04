"""PIT 训练样本构建、Walk-Forward 样本外滚动验证与 LightGBM 训练闭环测试。"""

import errno
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from main import app
from src.agents.lightgbm import LightGBMAgent
from src.apps.clis.train import ModelTrainCommand
from src.configs.settings import Settings
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.reference_quote import ReferenceQuote
from src.contracts.enums.trading import DataQualityState, HoldingPeriod
from src.contracts.schemas.model import TrainingPipelineRequest
from src.repositories.reference_quote import ReferenceQuoteRepository
from src.runtime.dependencies import RuntimeDependencies


def _runtime(tmp_path: Path) -> RuntimeDependencies:
    return RuntimeDependencies(
        Settings(
            data_dir=str(tmp_path),
            timesfm_enabled=False,
            news_enabled=False,
            live_quotes_enabled=False,
        )
    )


def _seed_oscillating_quotes(runtime: RuntimeDependencies, count: int = 160) -> None:
    """生成带周期性涨跌的小时级双边报价，确保盈亏样本均衡。"""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    for i in range(count):
        ts = base + timedelta(hours=i)
        mid = 600.0 + 22.0 * math.sin(i / 6.0) + 0.08 * i
        runtime.quotes.save_quote(
            QuoteRaw(
                quote_id=f"q_train_{i:04d}",
                source_id="bank_hist",
                product_code="GOLD_ACCUMULATION",
                bid_price=round(mid - 0.3, 4),
                ask_price=round(mid + 0.3, 4),
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                is_tradable=True,
                quality_state=DataQualityState.NORMAL,
            )
        )


def test_training_pipeline_end_to_end_walk_forward_and_export(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    _seed_oscillating_quotes(runtime, count=180)

    samples_path = tmp_path / "out" / "pit_samples.jsonl"
    model_dir = tmp_path / "models" / "lgbm_v1"

    report = runtime.training_pipeline.run_pipeline(
        TrainingPipelineRequest(
            product_code="GOLD_ACCUMULATION",
            horizons=[HoldingPeriod.H1],
            n_splits=2,
            num_boost_round=15,
            confidence_level=0.85,
            export_samples_path=str(samples_path),
            output_model_dir=str(model_dir),
        )
    )

    assert report.source_mode == "quotes"
    assert report.sample_counts["1h"] >= 150
    assert samples_path.is_file()
    assert len(samples_path.read_text(encoding="utf-8").strip().splitlines()) == report.sample_counts["1h"]

    # Walk-Forward 样本外验证应产出有效折次与汇总指标
    folds = report.walk_forward_folds["1h"]
    assert len(folds) >= 1
    assert "1h" in report.oos_summary
    assert 0.0 <= report.oos_summary["1h"]["avg_directional_accuracy"] <= 1.0
    assert 0.0 <= report.oos_summary["1h"]["avg_lcb_coverage"] <= 1.0

    # 最终产出的 LightGBM 模型必须可正常加载并推理
    assert report.trained_model_info is not None
    loaded = LightGBMAgent(model_dir)
    assert loaded.get_model_info()["model_version"] == "lightgbm_v1"


def test_training_pipeline_from_reference_quotes_api_and_cli(tmp_path: Path) -> None:
    db_path = tmp_path / "quant-agentic.sqlite3"
    ref_repo = ReferenceQuoteRepository(tmp_path / "references", database_path=db_path)
    base = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    for i in range(160):
        ts = base + timedelta(hours=i)
        price = 750.0 + 30.0 * math.sin(i / 3.0)
        ref_repo.save(
            ReferenceQuote(
                quote_id=f"ref_t_{i:04d}",
                product_code="CMBC-JCJ",
                price=round(price, 4),
                unit="CNY/g",
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                payload_hash=f"{i + 1:064x}",
            )
        )

    runtime = _runtime(tmp_path)
    app.state.runtime = runtime
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/models/train",
            json={
                "reference_product_code": "CMBC-JCJ",
                "spread_pct": 0.002,
                "horizons": ["1h"],
                "n_splits": 2,
                "num_boost_round": 12,
                "confidence_level": 0.85,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["source_mode"] == "reference"
        assert body["product_code"] == "CMBC-JCJ"
        assert body["sample_counts"]["1h"] >= 120
        assert len(body["walk_forward_folds"]["1h"]) >= 1
        assert body["model_output_dir"] is not None
        assert "/models/lightgbm/v" in body["model_output_dir"]

        # 再次调用不传 output_model_dir 时自动生成新的版本目录，不会冲突
        resp2 = client.post(
            "/api/v1/models/train",
            json={
                "reference_product_code": "CMBC-JCJ",
                "spread_pct": 0.002,
                "horizons": ["1h"],
                "n_splits": 2,
                "num_boost_round": 12,
                "confidence_level": 0.85,
            },
        )
        assert resp2.status_code == 200
        body2 = resp2.json()
        assert body2["model_output_dir"] is not None
        assert body2["model_output_dir"] != body["model_output_dir"]
    finally:
        app.state.runtime = None

    # CLI 入口端到端验证
    code = ModelTrainCommand.run(
        ["--ref-product", "CMBC-JCJ", "--horizons", "1h", "--splits", "2", "--rounds", "12", "--confidence", "0.85"],
        settings=Settings(
            data_dir=str(tmp_path),
            timesfm_enabled=False,
            news_enabled=False,
            live_quotes_enabled=False,
        ),
    )
    assert code == 0


def test_lightgbm_staged_workflow_endpoints(tmp_path: Path) -> None:
    """验证 LightGBM 分阶段工作流端点：samples -> validate -> train 完整透传 samples_path。"""
    db_path = tmp_path / "quant-agentic.sqlite3"
    ref_repo = ReferenceQuoteRepository(tmp_path / "references", database_path=db_path)
    base = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    for i in range(160):
        ts = base + timedelta(hours=i)
        price = 750.0 + 30.0 * math.sin(i / 3.0)
        ref_repo.save(
            ReferenceQuote(
                quote_id=f"ref_stage_{i:04d}",
                product_code="CMBC-JCJ",
                price=round(price, 4),
                unit="CNY/g",
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                payload_hash=f"{i + 1000:064x}",
            )
        )

    runtime = _runtime(tmp_path)
    app.state.runtime = runtime
    try:
        client = TestClient(app)
        # 1. 构建并导出 PIT 样本
        samples_resp = client.post(
            "/api/v1/models/lightgbm/samples",
            json={
                "reference_product_code": "CMBC-JCJ",
                "spread_pct": 0.002,
                "horizons": ["1h"],
            },
        )
        assert samples_resp.status_code == 200
        samples_body = samples_resp.json()
        assert samples_body["source_mode"] == "reference"
        assert samples_body["sample_counts"]["1h"] >= 120
        samples_path = samples_body["samples_output_path"]
        assert Path(samples_path).is_file()

        # 2. 复用上游 samples_path 执行 Walk-Forward 验证
        validate_resp = client.post(
            "/api/v1/models/lightgbm/validate",
            json={
                "samples_path": samples_path,
                "horizons": ["1h"],
                "n_splits": 2,
                "num_boost_round": 12,
                "confidence_level": 0.85,
            },
        )
        assert validate_resp.status_code == 200
        validate_body = validate_resp.json()
        assert validate_body["source_mode"] == "jsonl"
        assert validate_body["product_code"] == "CMBC-JCJ"
        assert validate_body["sample_counts"]["1h"] == samples_body["sample_counts"]["1h"]
        assert len(validate_body["walk_forward_folds"]["1h"]) >= 1

        # 3. 复用上游 samples_path 训练并导出最终 LightGBM 产物
        train_resp = client.post(
            "/api/v1/models/lightgbm/train",
            json={
                "samples_path": samples_path,
                "horizons": ["1h"],
                "num_boost_round": 12,
                "confidence_level": 0.85,
                "output_model_dir": "models/lightgbm/workflow_v1",
            },
        )
        assert train_resp.status_code == 200
        train_body = train_resp.json()
        assert train_body["source_mode"] == "jsonl"
        assert train_body["product_code"] == "CMBC-JCJ"
        assert train_body["trained_model_info"]["model_version"] == "lightgbm_v1"
        loaded = LightGBMAgent(train_body["model_output_dir"])
        assert loaded.get_model_info()["model_version"] == "lightgbm_v1"

        # 4. 不传 samples_path 时自动回退实时构建
        fallback_validate = client.post(
            "/api/v1/models/lightgbm/validate",
            json={
                "reference_product_code": "CMBC-JCJ",
                "horizons": ["1h"],
                "n_splits": 2,
                "num_boost_round": 12,
                "confidence_level": 0.85,
            },
        )
        assert fallback_validate.status_code == 200
        assert fallback_validate.json()["source_mode"] == "reference"

        # 5. 回测接口传入 model_dir 加载指定 LightGBM 产物（无效目录/损坏清单返回 400，纯空白返回 422）
        bad_bt = client.post("/api/v1/backtest/run", json={"model_dir": "references"})
        assert bad_bt.status_code == 400
        assert str(tmp_path) not in bad_bt.json()["detail"]
        missing_bt = client.post("/api/v1/backtest/run", json={"model_dir": "models/not_exists"})
        assert missing_bt.status_code == 400
        assert str(tmp_path) not in missing_bt.json()["detail"]
        assert "not_exists" in missing_bt.json()["detail"]
        blank_bt = client.post("/api/v1/backtest/run", json={"model_dir": "   "})
        assert blank_bt.status_code == 422

        corrupt_dir = tmp_path / "models" / "corrupt_lgb"
        corrupt_dir.mkdir(parents=True, exist_ok=True)
        (corrupt_dir / "manifest.json").write_text('{"version": "lightgbm_v1", "features": []}', encoding="utf-8")
        corrupt_bt = client.post("/api/v1/backtest/run", json={"model_dir": "models/corrupt_lgb"})
        assert corrupt_bt.status_code == 400

        # 6. 写入校准边界后的报价，验证有效单周期 LightGBM 产物通过持有期回退映射完成回测
        for j in range(8):
            bt_ts = base + timedelta(hours=200 + j)
            mid = 760.0 + j * 1.5
            runtime.quotes.save_quote(
                QuoteRaw(
                    quote_id=f"bt_quote_{j:04d}",
                    source_id="TEST",
                    product_code="GOLD_ACCUMULATION",
                    bid_price=round(mid * 0.999, 4),
                    ask_price=round(mid * 1.001, 4),
                    quote_at=bt_ts,
                    received_at=bt_ts,
                    available_at=bt_ts,
                    is_tradable=True,
                    is_synthetic=False,
                    quality_state=DataQualityState.NORMAL,
                )
            )
        mismatched = client.post(
            "/api/v1/backtest/run",
            json={"model_dir": train_body["model_output_dir"], "product_code": "GOLD_ACCUMULATION"},
        )
        assert mismatched.status_code == 400
        assert "回测标的与训练标的不一致" in mismatched.json()["detail"]

        missing_reference = client.post("/api/v1/backtest/run", json={"model_dir": train_body["model_output_dir"]})
        assert missing_reference.status_code == 400
        for j in range(8):
            ts = base + timedelta(hours=200 + j)
            ref_repo.save(
                ReferenceQuote(
                    quote_id=f"ref_oos_{j}",
                    product_code="CMBC-JCJ",
                    price=750.0 + j,
                    unit="CNY/g",
                    quote_at=ts,
                    received_at=ts,
                    available_at=ts,
                    payload_hash=f"{j + 2000:064x}",
                )
            )
        valid_bt = client.post("/api/v1/backtest/run", json={"model_dir": train_body["model_output_dir"]})
        assert valid_bt.status_code == 200, valid_bt.text
        assert valid_bt.json()["product_code"] == "CMBC-JCJ"
        assert valid_bt.json()["quote_count"] == 8
        assert valid_bt.json()["is_proxy_cost_backtest"] is True
        cross_bt = client.post(
            "/api/v1/backtest/run",
            json={
                "model_dir": train_body["model_output_dir"],
                "product_code": "GOLD_ACCUMULATION",
                "allow_cross_source": True,
            },
        )
        assert cross_bt.status_code == 200, cross_bt.text
        assert cross_bt.json()["product_code"] == "GOLD_ACCUMULATION"

        # 7. 回测并发锁被占用时应返回 409
        assert runtime.backtest_lock.acquire(blocking=False)
        try:
            locked_bt = client.post("/api/v1/backtest/run", json={"model_dir": train_body["model_output_dir"]})
            assert locked_bt.status_code == 409
        finally:
            runtime.backtest_lock.release()
    finally:
        app.state.runtime = None


def test_lightgbm_staged_workflow_security_and_error_boundaries(tmp_path: Path) -> None:
    """验证 LightGBM 分阶段端点的路径边界、并发锁、损坏 JSONL 与空样本过滤行为。"""
    runtime = _runtime(tmp_path)
    app.state.runtime = runtime
    try:
        client = TestClient(app)

        # 路径穿越与非法后缀均应返回 400
        assert (
            client.post(
                "/api/v1/models/lightgbm/samples",
                json={"export_samples_path": "../escape.jsonl", "horizons": ["1h"]},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/models/lightgbm/validate",
                json={"samples_path": "exports/not_jsonl.txt", "horizons": ["1h"]},
            ).status_code
            == 400
        )

        # 输出模型目录指向数据根目录或系统保留目录应返回 400
        bad_file = tmp_path / "exports" / "empty.jsonl"
        bad_file.parent.mkdir(parents=True, exist_ok=True)
        bad_file.write_text("", encoding="utf-8")
        assert (
            client.post(
                "/api/v1/models/lightgbm/train",
                json={"samples_path": "exports/empty.jsonl", "horizons": ["1h"], "output_model_dir": "."},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/models/lightgbm/train",
                json={"samples_path": "exports/empty.jsonl", "horizons": ["1h"], "output_model_dir": "references"},
            ).status_code
            == 400
        )

        # 空样本文件在 validate 与 train 均显式返回 400
        assert (
            client.post(
                "/api/v1/models/lightgbm/validate",
                json={"samples_path": "exports/empty.jsonl", "horizons": ["1h"]},
            ).status_code
            == 400
        )

        # 损坏 JSONL 返回脱敏中文提示（含行号）
        broken_file = tmp_path / "exports" / "broken.jsonl"
        broken_file.write_text('{"bad": 1}\n', encoding="utf-8")
        broken_resp = client.post(
            "/api/v1/models/lightgbm/validate",
            json={"samples_path": "exports/broken.jsonl", "horizons": ["1h"]},
        )
        assert broken_resp.status_code == 400
        assert "第 1 行" in broken_resp.json()["detail"]

        # 显式传入空 horizons 列表时 load_samples_jsonl 返回空列表而非全量
        assert runtime.training_pipeline.load_samples_jsonl(broken_file, horizons=[]) == []

        # 训练锁被占用时 3 个分阶段端点均返回 409
        assert runtime.training_lock.acquire(blocking=False)
        try:
            for endpoint, body in [
                ("/api/v1/models/lightgbm/samples", {"horizons": ["1h"]}),
                ("/api/v1/models/lightgbm/validate", {"horizons": ["1h"]}),
                ("/api/v1/models/lightgbm/train", {"horizons": ["1h"]}),
            ]:
                resp = client.post(endpoint, json=body)
                assert resp.status_code == 409
        finally:
            runtime.training_lock.release()
    finally:
        app.state.runtime = None


def test_training_pipeline_supports_international_gold_reference_quotes(tmp_path: Path) -> None:
    """参考行情模式下国际黄金（USD/oz）可正常构造 PIT 样本且不混算人民币基差。"""
    db_path = tmp_path / "quant-agentic.sqlite3"
    ref_repo = ReferenceQuoteRepository(tmp_path / "references", database_path=db_path)
    base = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    for i in range(40):
        ts = base + timedelta(hours=i)
        price = 2850.0 + 12.0 * math.sin(i / 4.0) + 0.5 * i
        ref_repo.save(
            ReferenceQuote(
                quote_id=f"xau_ref_{i:04d}",
                product_code="WG-XAUUSD",
                unit="USD/oz",
                price=round(price, 4),
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                payload_hash=f"{i + 1:064x}",
                quality_state=DataQualityState.NORMAL,
            )
        )

    runtime = _runtime(tmp_path)
    samples, source_mode, effective_code = runtime.training_pipeline.build_samples(
        reference_product_code="WG-XAUUSD",
        horizons=[HoldingPeriod.H1],
    )
    assert source_mode == "reference"
    assert effective_code == "WG-XAUUSD"
    assert len(samples) > 10
    assert all(sample.features.quote_id.startswith("train_ref_WG-XAUUSD_") for sample in samples)


def test_model_training_routes_map_oserror_to_500_without_leaking_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证训练与样本端点遇到 OSError 时返回 HTTP 500 且不泄露宿主机路径或底层错误详情。"""
    runtime = _runtime(tmp_path)
    secret_path = "/srv/internal/secret/model.bin"

    def _raise_os_error(*args: object, **kwargs: object) -> object:
        raise PermissionError(errno.EACCES, "Permission denied", secret_path)

    monkeypatch.setattr(runtime.training_pipeline, "run_pipeline", _raise_os_error)
    monkeypatch.setattr(runtime.training_pipeline, "build_and_export_samples", _raise_os_error)
    monkeypatch.setattr(runtime.training_pipeline, "validate_samples", _raise_os_error)
    monkeypatch.setattr(runtime.training_pipeline, "train_model", _raise_os_error)

    app.state.runtime = runtime
    try:
        client = TestClient(app)
        cases = [
            ("/api/v1/models/train", {"horizons": ["1h"]}),
            ("/api/v1/models/lightgbm/samples", {"horizons": ["1h"]}),
            ("/api/v1/models/lightgbm/validate", {"horizons": ["1h"]}),
            ("/api/v1/models/lightgbm/train", {"horizons": ["1h"]}),
        ]
        for endpoint, body in cases:
            resp = client.post(endpoint, json=body)
            assert resp.status_code == 500
            detail = resp.json()["detail"]
            assert detail == "模型文件读写失败，请检查服务端存储状态"
            assert secret_path not in detail
            assert "Permission denied" not in detail
    finally:
        app.state.runtime = None


def test_load_reference_quotes_normalizes_naive_time_bounds(tmp_path: Path) -> None:
    """验证 load_reference_quotes 传入 naive 起止时间时不会触发时区比较异常并正确执行 PIT 截断。"""
    db_path = tmp_path / "quant-agentic.sqlite3"
    ref_repo = ReferenceQuoteRepository(tmp_path / "references", database_path=db_path)
    t0 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
    t1 = datetime(2026, 2, 1, 11, 0, tzinfo=UTC)
    t2 = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)

    ref_repo.save(
        ReferenceQuote(
            quote_id="ref_pit_ok",
            product_code="WG-XAUUSD",
            unit="USD/oz",
            price=2860.0,
            quote_at=t0,
            received_at=t0,
            available_at=t0,
            payload_hash=f"{1:064x}",
            quality_state=DataQualityState.NORMAL,
        )
    )
    # quote_at 早于 end_time，但 available_at 晚于 end_time，应被 PIT 截断过滤
    ref_repo.save(
        ReferenceQuote(
            quote_id="ref_pit_late",
            product_code="WG-XAUUSD",
            unit="USD/oz",
            price=2865.0,
            quote_at=t1,
            received_at=t1,
            available_at=t2,
            payload_hash=f"{2:064x}",
            quality_state=DataQualityState.NORMAL,
        )
    )

    runtime = _runtime(tmp_path)
    quotes = runtime.training_pipeline.load_reference_quotes(
        "WG-XAUUSD",
        spread_pct=0.002,
        start_time=datetime(2026, 2, 1, 9, 30),
        end_time=datetime(2026, 2, 1, 11, 30),
    )
    assert len(quotes) == 1
    assert quotes[0].quote_id.endswith("ref_pit_ok")


def test_training_pipeline_uses_injected_default_product_code(tmp_path: Path) -> None:
    """验证未显式传入 product_code 时由 TrainingPipelineService 内部统一回退到配置的默认品种。"""
    custom_code = "CUSTOM_GOLD_PRODUCT"
    runtime = RuntimeDependencies(
        Settings(
            data_dir=str(tmp_path),
            default_product_code=custom_code,
            timesfm_enabled=False,
            news_enabled=False,
            live_quotes_enabled=False,
        )
    )
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    for i in range(12):
        ts = base + timedelta(hours=i)
        mid = 620.0 + 5.0 * math.sin(i / 2.0)
        runtime.quotes.save_quote(
            QuoteRaw(
                quote_id=f"q_custom_{i:04d}",
                source_id="bank_hist",
                product_code=custom_code,
                bid_price=round(mid - 0.2, 4),
                ask_price=round(mid + 0.2, 4),
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                is_tradable=True,
                quality_state=DataQualityState.NORMAL,
            )
        )

    # 直接调用服务不传 product_code 时，应命中注入的 default_product_code
    samples, source_mode, effective_code = runtime.training_pipeline.build_samples(horizons=[HoldingPeriod.H1])
    assert source_mode == "quotes"
    assert effective_code == custom_code
    assert len(samples) >= 8

    # 经由路由层不传 product_code 导出样本时，也应由服务内部回退到配置默认值
    app.state.runtime = runtime
    try:
        client = TestClient(app)
        resp = client.post("/api/v1/models/lightgbm/samples", json={"horizons": ["1h"]})
        assert resp.status_code == 200
        body = resp.json()
        assert body["source_mode"] == "quotes"
        assert body["product_code"] == custom_code
        assert body["sample_counts"]["1h"] == len(samples)
    finally:
        app.state.runtime = None


def test_training_pipeline_rfq_slippage_delay_calendar_and_stats(tmp_path: Path) -> None:
    """验证训练样本构建复用 RFQ 延迟/滑点/账本舍入并统计日历与过期剔除原因。"""
    runtime = _runtime(tmp_path)
    # 使用覆盖工作日交易时段的小时报价（2026-01-05 周一 01:00 UTC = 09:00 BJT 起）
    base = datetime(2026, 1, 5, 1, 0, tzinfo=UTC)
    for i in range(40):
        ts = base + timedelta(hours=i)
        mid = 605.0 + 10.0 * math.sin(i / 2.0)
        runtime.quotes.save_quote(
            QuoteRaw(
                quote_id=f"q_rfq_{i:04d}",
                source_id="bank_hist",
                product_code="GOLD_ACCUMULATION",
                bid_price=round(mid - 0.2, 4),
                ask_price=round(mid + 0.2, 4),
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                is_tradable=i != 15,
                quality_state=DataQualityState.NORMAL,
            )
        )

    samples, source_mode, _ = runtime.training_pipeline.build_samples(
        product_code="GOLD_ACCUMULATION",
        horizons=[HoldingPeriod.H1],
        execution_delay_seconds=0.0,
        standard_trade_grams=2.0,
        enforce_session_calendar=True,
    )
    assert source_mode == "quotes"
    assert len(samples) > 0
    stats = runtime.training_pipeline.last_sample_build_stats
    assert stats["standard_trade_grams"] == 2.0
    assert stats["enforce_session_calendar"] is True
    rejected = stats["rejected_by_reason"]
    assert isinstance(rejected, dict)
    assert rejected.get("ENTRY_QUOTE_NOT_TRADABLE", 0) >= 1
    for item in samples:
        assert item.label_end_at > item.features.as_of
        assert runtime.calendar.is_trading_time(item.features.as_of)
        assert runtime.calendar.is_trading_time(item.label_end_at)
