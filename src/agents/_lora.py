"""轻量级纯 PyTorch LoRA 低秩适配器，支持按层名注入、安全合并保存与无损还原。"""

from __future__ import annotations

import math
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any


class LoRAAdapter:
    """管理注入到目标 PyTorch 模型中的低秩适配层生命周期。"""

    def __init__(self, entries: list[tuple[Any, str, Any]]) -> None:
        self._entries = entries
        self._restored = False

    @staticmethod
    def _build_lora_linear_class(torch_mod: Any) -> type[Any]:
        """基于当前 torch 模块动态构造 LoRALinear 包装类，避免模块导入期强依赖 torch。"""
        nn = torch_mod.nn
        functional = nn.functional

        class _LoRALinear(nn.Module):
            """在冻结的 nn.Linear 上叠加低秩增量 (B @ A) * (alpha / rank)。"""

            def __init__(self, base_linear: Any, *, rank: int, alpha: float, dropout: float) -> None:
                super().__init__()
                self.base_linear = base_linear
                self.rank = rank
                self.alpha = alpha
                self.scaling = alpha / float(rank)
                self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else None

                weight = base_linear.weight
                weight.requires_grad_(False)
                if base_linear.bias is not None:
                    base_linear.bias.requires_grad_(False)

                device = weight.device
                dtype = weight.dtype if weight.is_floating_point() else torch_mod.float32
                self.lora_a = nn.Parameter(torch_mod.empty((rank, base_linear.in_features), device=device, dtype=dtype))
                self.lora_b = nn.Parameter(
                    torch_mod.zeros((base_linear.out_features, rank), device=device, dtype=dtype)
                )
                nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

            def _delta_weight(self) -> Any:
                return (self.lora_b @ self.lora_a).to(dtype=self.base_linear.weight.dtype) * self.scaling

            def forward(self, inputs: Any) -> Any:
                base_out = self.base_linear(inputs)
                dropped = self.dropout(inputs) if self.dropout is not None else inputs
                lora_hidden = functional.linear(dropped.to(dtype=self.lora_a.dtype), self.lora_a)
                lora_out = functional.linear(lora_hidden, self.lora_b) * self.scaling
                return base_out + lora_out.to(dtype=base_out.dtype)

            def clone_base_weight(self) -> Any:
                with torch_mod.no_grad():
                    return self.base_linear.weight.data.detach().clone()

            def merge_into_base(self) -> None:
                with torch_mod.no_grad():
                    self.base_linear.weight.data.add_(self._delta_weight())

            def restore_base_weight(self, original_weight: Any) -> None:
                with torch_mod.no_grad():
                    self.base_linear.weight.data.copy_(original_weight)

        return _LoRALinear

    @classmethod
    def apply(
        cls,
        roots: Sequence[Any],
        *,
        torch_mod: Any,
        target_names: Sequence[str],
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> LoRAAdapter:
        """向指定根模块下名称匹配的 nn.Linear 层注入 LoRA 适配器。"""
        if rank <= 0:
            raise ValueError("LoRA 秩（rank）必须为正整数")
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("LoRA 缩放系数（alpha）必须为有限正数")
        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError("LoRA Dropout 必须在 [0, 1) 范围内")
        targets = {name.strip() for name in target_names if name and name.strip()}
        if not targets:
            raise ValueError("LoRA 目标线性层列表不能为空")

        nn = torch_mod.nn
        lora_cls = cls._build_lora_linear_class(torch_mod)
        entries: list[tuple[Any, str, Any]] = []
        seen_ids: set[int] = set()

        for root in roots:
            if not hasattr(root, "named_modules"):
                continue
            for full_name, module in list(root.named_modules()):
                if not full_name or not isinstance(module, nn.Linear):
                    continue
                if id(module) in seen_ids:
                    continue
                leaf_name = full_name.rsplit(".", 1)[-1]
                if leaf_name not in targets:
                    continue
                parent = root
                parts = full_name.split(".")
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                attr_name = parts[-1]
                wrapper = lora_cls(module, rank=rank, alpha=alpha, dropout=dropout)
                setattr(parent, attr_name, wrapper)
                seen_ids.add(id(module))
                entries.append((parent, attr_name, wrapper))

        return cls(entries)

    @property
    def adapted_count(self) -> int:
        """返回成功注入 LoRA 的线性层数量。"""
        return len(self._entries)

    def lora_parameters(self) -> list[Any]:
        """返回所有可训练的 LoRA 低秩矩阵参数列表。"""
        params: list[Any] = []
        for _, _, wrapper in self._entries:
            params.append(wrapper.lora_a)
            params.append(wrapper.lora_b)
        return params

    @contextmanager
    def merged_for_save(self) -> Generator[None, None, None]:
        """临时将 LoRA 增量合并回原始 nn.Linear 以便标准 save_pretrained 落盘，退出后自动恢复。"""
        if self._restored:
            yield
            return
        merged_entries: list[tuple[Any, str, Any, Any]] = []
        try:
            for parent, attr_name, wrapper in self._entries:
                original_weight = wrapper.clone_base_weight()
                merged_entries.append((parent, attr_name, wrapper, original_weight))
                wrapper.merge_into_base()
                setattr(parent, attr_name, wrapper.base_linear)
            yield
        finally:
            for parent, attr_name, wrapper, original_weight in reversed(merged_entries):
                wrapper.restore_base_weight(original_weight)
                setattr(parent, attr_name, wrapper)

    def restore(self, *, merge: bool = False) -> None:
        """将所有 LoRA 包装层还原为原始 nn.Linear；merge=True 时保留合并后的权重。"""
        if self._restored:
            return
        for parent, attr_name, wrapper in self._entries:
            if merge:
                wrapper.merge_into_base()
            setattr(parent, attr_name, wrapper.base_linear)
        self._restored = True
