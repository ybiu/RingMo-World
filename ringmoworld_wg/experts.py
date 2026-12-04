"""
Regime-specific LoRA experts and grouped expert dispatch.

Method.tex: "Each expert is realized as a dedicated LoRA adapter that operates
on the frozen backbone and is conditioned on WR-Model features, so that the
three experts share the same generative backbone and the same spatiotemporal
prior, while specializing in the dynamic regime they are routed to."

Each expert is fine-tuned for 3,000 steps (DODB: 5,000 steps). Only the LoRA
adapters and the WR-conditioning modules are trainable; the backbone stays
frozen.

This module provides:

* ``LoRALayer``        -- a single low-rank adapter around a frozen ``nn.Linear``
* ``MultiExpertLoRA``  -- three experts sharing one frozen base, switchable
* ``inject_lora_experts`` -- attach the three experts to a backbone's Linear layers
* ``ExpertRouterExecutor`` -- run one batch per regime and reassemble the output
* ``count_trainable``  -- parameter accounting

Pure PyTorch; no ``peft`` dependency.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn

from .router import REGIMES, Regime, group_by_regime

__all__ = [
    "LoRALayer",
    "MultiExpertLoRA",
    "inject_lora_experts",
    "ExpertRouterExecutor",
    "count_trainable",
]

# -- rank and scaling of the released adapters
DEFAULT_LORA_RANK = 128
DEFAULT_LORA_ALPHA = 64


class LoRALayer(nn.Module):
    """
    Low-rank adapter: ``y = base(x) + scaling * B(A(dropout(x)))``.

    ``B`` is zero-initialised so the adapter starts as an exact identity, i.e.
    training begins from the frozen backbone's behaviour.
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int = DEFAULT_LORA_RANK,
        alpha: Optional[float] = DEFAULT_LORA_ALPHA,
        dropout: float = 0.0,
        name: str = "",
    ):
        super().__init__()
        self.name = name
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.r = int(r)
        self.scaling = float(alpha if alpha is not None else r) / float(r)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout)
        self._merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self._merged:
            return out
        delta = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return out + self.scaling * delta

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the LoRA delta into the frozen base weight (inference speed-up)."""
        if self._merged:
            return
        self.base.weight.add_(self.scaling * (self.lora_B @ self.lora_A))
        self._merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self._merged:
            return
        self.base.weight.sub_(self.scaling * (self.lora_B @ self.lora_A))
        self._merged = False


class MultiExpertLoRA(nn.Module):
    """
    Three regime experts sharing a single frozen base layer.

    The active expert is selected with :meth:`set_active`; the default
    (:data:`Regime.SOSB`) is used until routing assigns another one.
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int = DEFAULT_LORA_RANK,
        alpha: Optional[float] = DEFAULT_LORA_ALPHA,
        dropout: float = 0.0,
        experts: Sequence[Regime] = REGIMES,
        name: str = "",
    ):
        super().__init__()
        self.name = name
        self.experts = nn.ModuleDict(
            {e.value: LoRALayer(base, r=r, alpha=alpha, dropout=dropout, name=f"{name}.{e.value}") for e in experts}
        )
        self._active: Regime = experts[0]

    @property
    def active(self) -> Regime:
        return self._active

    def set_active(self, regime: Regime) -> None:
        self._active = Regime(regime)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.experts[self._active.value](x)

    def expert(self, regime: Regime) -> LoRALayer:
        return self.experts[Regime(regime).value]


def inject_lora_experts(
    model: nn.Module,
    target_suffixes: Iterable[str] = ("to_q", "to_k", "to_v", "to_out"),
    r: int = DEFAULT_LORA_RANK,
    alpha: Optional[float] = DEFAULT_LORA_ALPHA,
    dropout: float = 0.0,
) -> List[MultiExpertLoRA]:
    """
    Replace matching ``nn.Linear`` children of ``model`` with three-expert LoRA
    wrappers (in place). Returns the list of injected wrappers.

    ``target_suffixes`` matches the *last* dotted component of a module name, so
    DiT attention projections (``...to_q``, ``...to_k``, ``...to_v``,
    ``...to_out.0``) are covered by ``to_out`` too.
    """
    suffixes = tuple(target_suffixes)
    injected: List[MultiExpertLoRA] = []

    def _replace(parent: nn.Module, child_name: str) -> None:
        child = getattr(parent, child_name)
        if not isinstance(child, nn.Linear):
            return
        if not any(child_name == s or child_name.startswith(s) for s in suffixes):
            return
        wrapper = MultiExpertLoRA(child, r=r, alpha=alpha, dropout=dropout, name=child_name)
        setattr(parent, child_name, wrapper)
        injected.append(wrapper)

    for module_name, module in list(model.named_modules()):
        for child_name in list(dict(module.named_children()).keys()):
            _replace(module, child_name)

    return injected


class ExpertRouterExecutor:
    """
    Serve a batch whose samples belong to different regimes.

    Because a single forward pass can only have one expert active, samples are
    grouped by regime, the model is run once per non-empty group, and the pieces
    are written back into the original order.
    """

    def __init__(self, experts: Sequence[MultiExpertLoRA]):
        self.experts = list(experts)

    def set_active(self, regime: Regime) -> None:
        for e in self.experts:
            e.set_active(regime)

    @torch.no_grad()
    def run_batched(self, regimes: Sequence[Regime], fn) -> torch.Tensor:
        """
        ``fn(batch_indices) -> tensor`` for the current active expert; ``regimes``
        has one entry per batch element. Returns a tensor in the original order.
        """
        groups = group_by_regime(regimes)
        out: Optional[torch.Tensor] = None
        for regime, idx in groups.items():
            self.set_active(regime)
            piece = fn(idx)
            if out is None:
                out = torch.empty(len(regimes), *piece.shape[1:], dtype=piece.dtype, device=piece.device)
            out[idx] = piece
        if out is None:  # pragma: no cover - empty batch
            raise ValueError("empty batch")
        return out


def count_trainable(module: nn.Module, only_lora: bool = True) -> Dict[str, int]:
    """Report trainable / total parameter counts (LoRA-only by default)."""
    stats = {"trainable": 0, "total": 0, "lora": 0}
    for name, p in module.named_parameters():
        stats["total"] += p.numel()
        if p.requires_grad:
            stats["trainable"] += p.numel()
        if "lora_A" in name or "lora_B" in name:
            stats["lora"] += p.numel()
    return stats
