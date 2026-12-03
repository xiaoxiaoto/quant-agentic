"""Stage 2 独立 LoRA 落盘/校验与同快照统一基线对照单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import torch

from src.agents._lora import LoRAAdapter
from src.contracts.domains.gold_unified import IndependentLabelRecord, UnifiedFeatureSnapshot
from src.contracts.enums.trading import HoldingPeriod
from src.services.gold_unified.baseline_comparator import (
    CandidateForecastPoint,
    GoldUnifiedBaselineComparator,
)


class _ToyBackbone(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(8, 8)
        self.v_proj = torch.nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.v_proj(torch.relu(self.q_proj(x)))


def test_lora_standalone_save_load_checksum_and_base_binding(tmp_path: Path) -> None:
    """独立保存 LoRA 权重后在新底座上加载须得到完全一致的前向输出，且能拦截篡改与底座错配。"""
    torch.manual_seed(7)
    base1 = _ToyBackbone()
    base2 = _ToyBackbone()
    base2.load_state_dict(base1.state_dict())

    adapter = LoRAAdapter.apply(
        [base1],
        torch_mod=torch,
        target_names=("q_proj", "v_proj"),
        rank=4,
        alpha=8.0,
        dropout=0.0,
    )
    with torch.no_grad():
        for param in adapter.lora_parameters():
            param.fill_(0.25)

    x = torch.randn(3, 8)
    expected_out = base1(x).detach()

    adapter_dir = tmp_path / "lora_v1"
    cfg = adapter.save_adapter(adapter_dir, torch_mod=torch, base_checkpoint_sha256="base_sha_abc")
    assert cfg["adapted_layers"] == 2
    assert (adapter_dir / "lora_config.json").is_file()

    # 正确底座指纹加载应复现完全一致的输出
    loaded = LoRAAdapter.load_and_apply(
        [base2],
        adapter_dir,
        torch_mod=torch,
        expected_base_sha256="base_sha_abc",
        verify_checksum=True,
    )
    assert torch.allclose(base2(x), expected_out, atol=1e-6)
    loaded.restore(merge=False)

    # 底座指纹不匹配应拒绝加载
    with pytest.raises(ValueError, match="底座指纹不匹配"):
        LoRAAdapter.load_and_apply(
            [base2],
            adapter_dir,
            torch_mod=torch,
            expected_base_sha256="wrong_base_sha",
        )

    # 权重文件被篡改应触发 SHA256 校验失败
    weights_path = adapter_dir / str(cfg["weights_file"])
    weights_path.write_bytes(weights_path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA256 完整性校验失败"):
        LoRAAdapter.load_and_apply([base2], adapter_dir, torch_mod=torch, verify_checksum=True)


def test_unified_baseline_comparator_ranks_candidates_on_same_holdout() -> None:
    """同快照、同留出窗口上公平对比动量、Kronos 与 TimesFM 候选并输出分组指标。"""
    base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    features: list[UnifiedFeatureSnapshot] = []
    labels: list[IndependentLabelRecord] = []
    for i in range(20):
        dec = base + timedelta(days=i)
        true_ret = 0.01 if i % 2 == 0 else -0.008
        features.append(
            UnifiedFeatureSnapshot(
                snapshot_key=f"XAUUSD|{dec.isoformat()}|v1",
                instrument_id="XAUUSD",
                decision_at=dec,
                feature_version="v1",
                available_at=dec,
                features={"target_ret_1": true_ret * 0.8, "target_ret_5": true_ret * 0.5, "target_vol_20": 0.006},
            )
        )
        labels.append(
            IndependentLabelRecord(
                instrument_id="XAUUSD",
                decision_at=dec,
                horizon=HoldingPeriod.D1,
                label_version="v1",
                net_return=true_ret,
                downside_risk=-0.01,
                label_mature_at=dec + timedelta(days=1),
                valid=True,
            )
        )

    def _oracle_timesfm(snap: UnifiedFeatureSnapshot, _h: HoldingPeriod) -> CandidateForecastPoint:
        est = float(snap.features.get("target_ret_1") or 0.0) / 0.8
        return CandidateForecastPoint(
            expected_return=est,
            q10_return=est - 0.002,
            q50_return=est,
            q90_return=est + 0.002,
        )

    report = GoldUnifiedBaselineComparator.evaluate_candidates(
        snapshot_id="snap_test",
        features=features,
        labels=labels,
        holdout_start_at=base + timedelta(days=10),
        predictors={
            "momentum": GoldUnifiedBaselineComparator.momentum_predictor,
            "timesfm_candidate": _oracle_timesfm,
        },
    )
    assert report.recommended_candidate == "timesfm_candidate"
    assert len(report.candidates) == 2
    by_name = {c.candidate_name: c for c in report.candidates}
    assert by_name["timesfm_candidate"].total_samples == 10
    assert by_name["timesfm_candidate"].overall_mae < by_name["momentum"].overall_mae
