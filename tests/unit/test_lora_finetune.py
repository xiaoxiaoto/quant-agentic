"""验证纯 PyTorch LoRA 适配器及 TimesFM / Kronos 的 LoRA 微调与合并保存流程。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from src.agents._lora import LoRAAdapter
from src.agents.kronos import KronosAgent
from src.agents.timesfm import TimesFMAgent
from src.contracts.exceptions import KronosTrainingError, TimesFMTrainingError


class _ToyBlock(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.other = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.other(self.q_proj(x) + self.v_proj(x))


def test_lora_adapter_inject_backward_merge_and_restore() -> None:
    """验证 LoRA 注入后仅低秩矩阵可训练、合并后前向输出一致且还原无损。"""
    torch.manual_seed(0)
    block = _ToyBlock(dim=8)
    orig_q_weight = block.q_proj.weight.detach().clone()

    adapter = LoRAAdapter.apply(
        [block],
        torch_mod=torch,
        target_names=("q_proj", "v_proj"),
        rank=2,
        alpha=4.0,
        dropout=0.0,
    )
    assert adapter.adapted_count == 2
    assert not isinstance(block.q_proj, nn.Linear)
    assert isinstance(block.other, nn.Linear)
    assert block.q_proj.base_linear.weight.requires_grad is False

    x = torch.randn(3, 8)
    y0 = block(x)
    # 初始 lora_b 为全零，输出应与原始基座一致
    q_wrapper: Any = block.q_proj
    v_wrapper: Any = block.v_proj
    with torch.no_grad():
        expected0 = block.other(
            nn.functional.linear(x, orig_q_weight, q_wrapper.base_linear.bias) + v_wrapper.base_linear(x)
        )
    assert torch.allclose(y0, expected0, atol=1e-6)

    # 执行一步反向传播并更新 LoRA 参数
    opt = torch.optim.SGD(adapter.lora_parameters(), lr=0.1)
    loss = (block(x) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    with torch.no_grad():
        lora_out = block(x).clone()

    # merged_for_save 内部应恢复为标准 nn.Linear 且前向输出与 LoRA 态一致
    with adapter.merged_for_save():
        assert isinstance(block.q_proj, nn.Linear)
        assert isinstance(block.v_proj, nn.Linear)
        with torch.no_grad():
            merged_out = block(x).clone()
        assert torch.allclose(lora_out, merged_out, atol=1e-5)

    # 退出 merged_for_save 后恢复 LoRA 态，基座权重未被永久修改
    assert not isinstance(block.q_proj, nn.Linear)
    assert torch.equal(block.q_proj.base_linear.weight, orig_q_weight)

    # restore(merge=True) 永久合并并还原标准 nn.Linear
    adapter.restore(merge=True)
    assert isinstance(block.q_proj, nn.Linear)
    assert isinstance(block.v_proj, nn.Linear)
    with torch.no_grad():
        final_out = block(x)
    assert torch.allclose(lora_out, final_out, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_lora_merged_for_save_is_lossless_across_rounds_in_low_precision(dtype: torch.dtype) -> None:
    """验证低精度权重经多轮 merged_for_save 与 restore(merge=False) 后基座权重严格无损。"""
    torch.manual_seed(42)
    block = _ToyBlock(dim=8).to(dtype=dtype)
    with torch.no_grad():
        block.q_proj.weight.mul_(10.0)
        block.v_proj.weight.mul_(10.0)
    orig_q_weight = block.q_proj.weight.detach().clone()
    orig_v_weight = block.v_proj.weight.detach().clone()

    adapter = LoRAAdapter.apply(
        [block],
        torch_mod=torch,
        target_names=("q_proj", "v_proj"),
        rank=2,
        alpha=4.0,
        dropout=0.0,
    )
    q_wrapper: Any = block.q_proj
    v_wrapper: Any = block.v_proj
    with torch.no_grad():
        q_wrapper.lora_b.fill_(1e-2)
        v_wrapper.lora_b.fill_(-1e-2)

    for _ in range(5):
        with adapter.merged_for_save():
            assert isinstance(block.q_proj, nn.Linear)
            assert isinstance(block.v_proj, nn.Linear)
        assert not isinstance(block.q_proj, nn.Linear)
        assert torch.equal(q_wrapper.base_linear.weight, orig_q_weight)
        assert torch.equal(v_wrapper.base_linear.weight, orig_v_weight)

    adapter.restore(merge=False)
    assert isinstance(block.q_proj, nn.Linear)
    assert isinstance(block.v_proj, nn.Linear)
    assert torch.equal(block.q_proj.weight, orig_q_weight)
    assert torch.equal(block.v_proj.weight, orig_v_weight)


def test_timesfm_finetune_backbone_with_lora(tmp_path: Path) -> None:
    """验证 TimesFMAgent.finetune_backbone 启用 LoRA 时可完成微调、合并并保存标准权重。"""

    class _FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.query_proj = nn.Linear(4, 4)
            self.out_proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out_proj(self.query_proj(x))

    class _FakeTimesFMModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_stack = SimpleNamespace(layers=nn.ModuleList([_FakeLayer(), _FakeLayer()]))
            self.output_head = nn.Linear(4, 3)
            self.quantiles = [0.1, 0.5, 0.9]
            self.use_iterative_cpm_revin = True
            self.saved_dirs: list[str] = []

            def _raw_decode(
                model_self: Any,
                *,
                target: torch.Tensor,
                horizon: int,
                past_only_covariates: Any = None,
                past_future_covariates: Any = None,
            ) -> torch.Tensor:
                del past_only_covariates, past_future_covariates
                h = target[:, 0, -4:]
                for layer in model_self.transformer_stack.layers:
                    h = layer(h)
                delta = model_self.output_head(h).unsqueeze(1).repeat(1, horizon, 1)
                base = target[:, 0, -1:].unsqueeze(-1)
                return (base + delta * 0.01).unsqueeze(1)

            def _wrapped_decode(*args: Any, **kwargs: Any) -> Any:
                return _raw_decode(*args, **kwargs)

            _wrapped_decode.__wrapped__ = _raw_decode  # type: ignore[attr-defined]
            self.decode = _wrapped_decode

        def save_pretrained(self, path: str) -> None:
            assert isinstance(self.transformer_stack.layers[0].query_proj, nn.Linear)
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "model.safetensors").write_bytes(b"ok")
            self.saved_dirs.append(path)

    model = _FakeTimesFMModel()
    agent = TimesFMAgent(is_enabled=True, evaluator=SimpleNamespace(model=model, device="cpu"))
    contexts = [np.linspace(100.0, 105.0, 8, dtype=np.float32) for _ in range(4)]
    targets = [np.linspace(105.5, 106.5, 2, dtype=np.float32) for _ in range(4)]

    summary = agent.finetune_backbone(
        contexts=contexts,
        targets=targets,
        steps=2,
        checkpoint_dir=tmp_path / "tfm_lora",
        epochs=1,
        learning_rate=1e-3,
        batch_size=2,
        use_lora=True,
        lora_rank=2,
        lora_alpha=4.0,
        lora_dropout=0.0,
    )
    assert summary.enabled is True
    assert summary.use_lora is True
    assert summary.lora_rank == 2
    assert summary.lora_alpha == 4.0
    assert summary.lora_adapted_layers == 4
    assert summary.checkpoint_saved is True
    assert (tmp_path / "tfm_lora" / "model.safetensors").is_file()

    with pytest.raises(TimesFMTrainingError, match="未匹配到可注入 LoRA"):
        agent.finetune_backbone(
            contexts=contexts,
            targets=targets,
            steps=2,
            checkpoint_dir=tmp_path / "tfm_lora_fail",
            epochs=1,
            use_lora=True,
            lora_target_modules=["nonexistent_layer"],
        )
    assert all(not p.requires_grad for p in model.parameters())
    assert model.training is False
    assert model.use_iterative_cpm_revin is True

    original_quantiles = model.quantiles
    model.quantiles = None  # type: ignore[assignment]
    try:
        with pytest.raises(TypeError):
            agent.finetune_backbone(
                contexts=contexts,
                targets=targets,
                steps=2,
                checkpoint_dir=tmp_path / "tfm_lora_setup_fail",
                epochs=1,
                use_lora=True,
                lora_rank=2,
                lora_alpha=4.0,
                lora_dropout=0.0,
            )
    finally:
        model.quantiles = original_quantiles
    assert isinstance(model.transformer_stack.layers[0].query_proj, nn.Linear)
    assert all(not p.requires_grad for p in model.parameters())
    assert model.training is False
    assert model.use_iterative_cpm_revin is True


def test_kronos_finetune_with_lora(tmp_path: Path) -> None:
    """验证 KronosAgent.finetune 启用 LoRA 时仅训练低秩参数，保存时合并，结束后还原。"""

    class _FakeHead(nn.Module):
        def compute_loss(
            self, pred: torch.Tensor, _b: torch.Tensor, _c: torch.Tensor, _d: torch.Tensor
        ) -> tuple[Any, ...]:
            return (pred.pow(2).mean(), None, None)

    class _FakeKronosModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.v_proj = nn.Linear(4, 4)
            self.head = _FakeHead()
            self.saved_linear_types: list[bool] = []

        def forward(
            self, coarse: torch.Tensor, fine: torch.Tensor, stamps: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del fine, stamps
            out = self.q_proj(coarse) + self.v_proj(coarse)
            return out, out

        def save_pretrained(self, path: str) -> None:
            self.saved_linear_types.append(isinstance(self.q_proj, nn.Linear) and isinstance(self.v_proj, nn.Linear))
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "model.safetensors").write_bytes(b"kronos_lora")

    class _FakeTokenizer:
        def encode(self, tensor: torch.Tensor, half: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
            del half
            feat = tensor[..., :4].to(dtype=torch.float32)
            return feat, feat

    model = _FakeKronosModel()
    agent = KronosAgent(is_enabled=True)
    agent._torch = torch
    agent._predictor = SimpleNamespace(model=model, tokenizer=_FakeTokenizer(), device="cpu")
    agent._time_features = lambda series: SimpleNamespace(to_numpy=lambda: np.zeros((len(series), 1), dtype=np.float32))

    base = datetime(2026, 1, 1, tzinfo=UTC)
    sample = (
        [[500.0 + i, 501.0 + i, 499.0 + i, 500.5 + i, 10.0, 5000.0] for i in range(6)],
        [base + timedelta(days=i) for i in range(6)],
    )
    summary = agent.finetune(
        [sample, sample],
        [sample],
        output=tmp_path / "kronos_lora",
        pred_steps=1,
        epochs=1,
        lr=1e-2,
        batch_size=2,
        use_lora=True,
        lora_rank=2,
        lora_alpha=4.0,
        lora_dropout=0.0,
    )
    assert summary.enabled is True
    assert summary.use_lora is True
    assert summary.lora_rank == 2
    assert summary.lora_alpha == 4.0
    assert summary.sample_count == 2
    assert summary.best_val_loss is not None
    assert summary.checkpoint_saved is True
    assert model.saved_linear_types == [True]
    assert isinstance(model.q_proj, nn.Linear)
    assert summary.lora_adapted_layers == 2
    assert summary.trainable_params < summary.total_params
    assert (tmp_path / "kronos_lora" / "model.safetensors").is_file()

    with pytest.raises(KronosTrainingError, match="未匹配到可注入 LoRA"):
        agent.finetune(
            [sample],
            [sample],
            output=tmp_path / "kronos_lora_fail",
            pred_steps=1,
            epochs=1,
            use_lora=True,
            lora_target_modules=["missing_layer"],
        )
    # 未匹配到目标层异常后，模型参数必须恢复可训练且层结构保持原始 nn.Linear
    assert all(param.requires_grad for param in model.parameters())
    assert isinstance(model.q_proj, nn.Linear)
    assert isinstance(model.v_proj, nn.Linear)


def test_kronos_finetune_lora_error_paths_restore_model_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 KronosAgent.finetune 在 LoRA 配置无效、未匹配层或优化器构造失败后能完整还原模型状态。"""

    class _FakeHead(nn.Module):
        def compute_loss(
            self, pred: torch.Tensor, _b: torch.Tensor, _c: torch.Tensor, _d: torch.Tensor
        ) -> tuple[Any, ...]:
            return (pred.pow(2).mean(), None, None)

    class _FakeKronosModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.v_proj = nn.Linear(4, 4)
            self.head = _FakeHead()

        def forward(
            self, coarse: torch.Tensor, fine: torch.Tensor, stamps: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del fine, stamps
            out = self.q_proj(coarse) + self.v_proj(coarse)
            return out, out

        def save_pretrained(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "model.safetensors").write_bytes(b"kronos_full")

    class _FakeTokenizer:
        def encode(self, tensor: torch.Tensor, half: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
            del half
            feat = tensor[..., :4].to(dtype=torch.float32)
            return feat, feat

    model = _FakeKronosModel()
    agent = KronosAgent(is_enabled=True)
    agent._torch = torch
    agent._predictor = SimpleNamespace(model=model, tokenizer=_FakeTokenizer(), device="cpu")
    agent._time_features = lambda series: SimpleNamespace(to_numpy=lambda: np.zeros((len(series), 1), dtype=np.float32))

    base = datetime(2026, 1, 1, tzinfo=UTC)
    sample = (
        [[500.0 + i, 501.0 + i, 499.0 + i, 500.5 + i, 10.0, 5000.0] for i in range(6)],
        [base + timedelta(days=i) for i in range(6)],
    )

    # 1. LoRAAdapter.apply 抛出 ValueError（目标列表仅含空白）
    with pytest.raises(KronosTrainingError, match="Kronos LoRA 配置无效"):
        agent.finetune(
            [sample],
            [sample],
            output=tmp_path / "kronos_lora_invalid_targets",
            pred_steps=1,
            epochs=1,
            use_lora=True,
            lora_target_modules=["   "],
        )
    assert all(param.requires_grad for param in model.parameters())
    assert isinstance(model.q_proj, nn.Linear)
    assert isinstance(model.v_proj, nn.Linear)

    # 2. adapter.adapted_count == 0 抛出 KronosTrainingError
    with pytest.raises(KronosTrainingError, match="未匹配到可注入 LoRA"):
        agent.finetune(
            [sample],
            [sample],
            output=tmp_path / "kronos_lora_no_match",
            pred_steps=1,
            epochs=1,
            use_lora=True,
            lora_target_modules=["nonexistent_layer"],
        )
    assert all(param.requires_grad for param in model.parameters())
    assert isinstance(model.q_proj, nn.Linear)
    assert isinstance(model.v_proj, nn.Linear)

    # 3. LoRAAdapter.apply 成功后、训练开始前（如 AdamW 构造）抛出异常
    def _broken_adamw(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("boom during AdamW init")

    monkeypatch.setattr(torch.optim, "AdamW", _broken_adamw)
    with pytest.raises(RuntimeError, match="boom during AdamW init"):
        agent.finetune(
            [sample],
            [sample],
            output=tmp_path / "kronos_lora_adamw_fail",
            pred_steps=1,
            epochs=1,
            use_lora=True,
            lora_rank=2,
            lora_alpha=4.0,
            lora_dropout=0.0,
        )
    assert all(param.requires_grad for param in model.parameters())
    assert isinstance(model.q_proj, nn.Linear)
    assert isinstance(model.v_proj, nn.Linear)

    # 4. 恢复正常 AdamW 后，同一实例继续执行非 LoRA 全参微调应正常完成反向传播
    monkeypatch.undo()
    summary = agent.finetune(
        [sample, sample],
        [sample],
        output=tmp_path / "kronos_full_after_errors",
        pred_steps=1,
        epochs=1,
        lr=1e-2,
        batch_size=2,
        use_lora=False,
    )
    assert summary.enabled is True
    assert summary.use_lora is False
    assert summary.checkpoint_saved is True
    assert summary.trainable_params == summary.total_params
    assert all(param.requires_grad for param in model.parameters())


def test_kronos_finetune_lora_seed_reproducibility_and_rng_isolation(tmp_path: Path) -> None:
    """验证 KronosAgent.finetune 在相同 seed 下 LoRA 微调结果完全可复现且不污染全局 PyTorch RNG。"""

    class _FakeHead(nn.Module):
        def compute_loss(
            self, pred: torch.Tensor, _b: torch.Tensor, _c: torch.Tensor, _d: torch.Tensor
        ) -> tuple[Any, ...]:
            return (pred.pow(2).mean(), None, None)

    class _FakeKronosModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.v_proj = nn.Linear(4, 4)
            self.head = _FakeHead()
            self.last_saved_weights: dict[str, torch.Tensor] = {}

        def forward(
            self, coarse: torch.Tensor, fine: torch.Tensor, stamps: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del fine, stamps
            out = self.q_proj(coarse) + self.v_proj(coarse)
            return out, out

        def save_pretrained(self, path: str) -> None:
            self.last_saved_weights = {
                "q_proj": self.q_proj.weight.detach().clone(),
                "v_proj": self.v_proj.weight.detach().clone(),
            }
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "model.safetensors").write_bytes(b"kronos_lora")

    class _FakeTokenizer:
        def encode(self, tensor: torch.Tensor, half: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
            del half
            feat = tensor[..., :4].to(dtype=torch.float32)
            return feat, feat

    torch.manual_seed(12345)
    model = _FakeKronosModel()
    initial_q = model.q_proj.weight.detach().clone()
    agent = KronosAgent(is_enabled=True)
    agent._torch = torch
    agent._predictor = SimpleNamespace(model=model, tokenizer=_FakeTokenizer(), device="cpu")
    agent._time_features = lambda series: SimpleNamespace(to_numpy=lambda: np.zeros((len(series), 1), dtype=np.float32))

    base = datetime(2026, 1, 1, tzinfo=UTC)
    samples = [
        (
            [[500.0 + i + k, 501.0 + i + k, 499.0 + i + k, 500.5 + i + k, 10.0, 5000.0] for i in range(6)],
            [base + timedelta(days=i + k) for i in range(6)],
        )
        for k in range(4)
    ]

    rng_before_first = torch.get_rng_state().clone()
    summary_first = agent.finetune(
        samples,
        samples[:2],
        output=tmp_path / "run_1",
        pred_steps=1,
        epochs=2,
        lr=5e-2,
        batch_size=2,
        seed=77,
        use_lora=True,
        lora_rank=2,
        lora_alpha=4.0,
        lora_dropout=0.1,
    )
    assert torch.equal(torch.get_rng_state(), rng_before_first)
    weights_first = {k: v.clone() for k, v in model.last_saved_weights.items()}
    assert not torch.equal(weights_first["q_proj"], initial_q)

    # 主动扰动全局 RNG 状态后，使用相同 seed 再次微调应得到完全一致的权重与验证损失
    torch.manual_seed(99999)
    _ = torch.randn(32)
    rng_before_second = torch.get_rng_state().clone()
    summary_second = agent.finetune(
        samples,
        samples[:2],
        output=tmp_path / "run_2",
        pred_steps=1,
        epochs=2,
        lr=5e-2,
        batch_size=2,
        seed=77,
        use_lora=True,
        lora_rank=2,
        lora_alpha=4.0,
        lora_dropout=0.1,
    )
    assert torch.equal(torch.get_rng_state(), rng_before_second)
    weights_second = {k: v.clone() for k, v in model.last_saved_weights.items()}

    assert summary_first.best_val_loss == summary_second.best_val_loss
    assert torch.equal(weights_first["q_proj"], weights_second["q_proj"])
    assert torch.equal(weights_first["v_proj"], weights_second["v_proj"])

    # 不同 seed 应产生不同的 LoRA 初始化与微调结果
    agent.finetune(
        samples,
        samples[:2],
        output=tmp_path / "run_3",
        pred_steps=1,
        epochs=2,
        lr=5e-2,
        batch_size=2,
        seed=78,
        use_lora=True,
        lora_rank=2,
        lora_alpha=4.0,
        lora_dropout=0.1,
    )
    assert not torch.equal(weights_first["q_proj"], model.last_saved_weights["q_proj"])
