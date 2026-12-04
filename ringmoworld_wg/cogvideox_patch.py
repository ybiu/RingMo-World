"""
CogVideoX-Fun integration hooks for the WG-Model.

Two things are wired here:

1. **WR feature conditioning** -- project the WR-Model representation tokens
   ``Z_wr`` into the backbone hidden size and fuse them with the text prompt
   embeddings as *additional conditioning tokens*. This is the
   "feature-conditioning pathway" of Method.tex and is the piece the earlier
   ``codex_prompt_feature_fusion_patch.py`` sketch was aiming at; here it is
   actually implemented (and shape-safe).

2. **Expert routing** -- attach the three regime-specific LoRA experts to the
   frozen DiT backbone and select the active expert per sample using the
   motion-index router.

Nothing here trains; it provides the structure plus caller entry points so a
training script can freeze the backbone, keep LoRA + conditioning trainable,
and route by regime.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from .experts import DEFAULT_LORA_ALPHA, DEFAULT_LORA_RANK, MultiExpertLoRA, inject_lora_experts
from .router import REGIMES, Regime

__all__ = ["WRFeatureConditioner", "fuse_prompt_and_features", "RouteConfig", "install_expert_routing"]


class WRFeatureConditioner(nn.Module):
    """
    Projects WR-Model representation tokens to the backbone hidden size and
    prepends them to the prompt sequence.

    ``Z_wr`` may be ``(B, N, C)`` tokenised already, or ``(B, C, F, H, W)`` in
    which case the spatial/temporal axes are flattened into tokens.
    """

    def __init__(self, wr_feature_dim: int, hidden_size: int, num_prefix: int = 0):
        super().__init__()
        self.num_prefix = num_prefix
        self.proj = nn.Linear(wr_feature_dim, hidden_size, bias=False)
        # Per-dimension layer scale, zero-init so the injected conditioning
        # starts as an exact no-op and the frozen backbone behaviour is preserved.
        self.scale = nn.Parameter(torch.zeros(hidden_size))

    def tokenise(self, z_wr: torch.Tensor) -> torch.Tensor:
        if z_wr.dim() == 3:                       # (B, N, C)
            return z_wr
        if z_wr.dim() == 5:                       # (B, C, F, H, W)
            b, c, f, h, w = z_wr.shape
            return z_wr.permute(0, 2, 3, 4, 1).reshape(b, f * h * w, c)
        raise ValueError(f"Unsupported Z_wr shape: {tuple(z_wr.shape)}")

    def forward(self, z_wr: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenise(z_wr)
        tokens = self.proj(tokens.to(self.proj.weight.dtype))
        return tokens * self.scale


def fuse_prompt_and_features(
    prompt_embeds: torch.Tensor,
    conditioner: Optional[WRFeatureConditioner] = None,
    z_wr: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Concatenate WR conditioning tokens after the text prompt tokens.

    Returns ``prompt_embeds`` unchanged when no WR features are supplied, so the
    call site can stay unconditioned without branching.
    """
    if conditioner is None or z_wr is None:
        return prompt_embeds
    cond = conditioner(z_wr).to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)
    return torch.cat([prompt_embeds, cond], dim=1)


class RouteConfig:
    """Bundle of routing settings for a WG-Model training / inference run."""

    def __init__(
        self,
        lora_rank: int = DEFAULT_LORA_RANK,
        lora_alpha: Optional[float] = DEFAULT_LORA_ALPHA,
        lora_dropout: float = 0.0,
        motion_threshold: float = 0.7,
        ref_px: float = 10.0,
        target_suffixes: Sequence[str] = ("to_q", "to_k", "to_v", "to_out"),
    ):
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.motion_threshold = motion_threshold
        self.ref_px = ref_px
        self.target_suffixes = tuple(target_suffixes)


def install_expert_routing(model: nn.Module, cfg: Optional[RouteConfig] = None) -> List[MultiExpertLoRA]:
    """
    Freeze ``model`` and inject the three regime-aware LoRA experts into its
    attention projections. Returns the injected wrappers.
    """
    cfg = cfg or RouteConfig()
    for p in model.parameters():
        p.requires_grad_(False)

    experts = inject_lora_experts(
        model,
        target_suffixes=cfg.target_suffixes,
        r=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
    )
    trainable = [p for e in experts for p in e.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(
            "No LoRA experts were injected. Check `target_suffixes` against the "
            "backbone's attention module names (CogVideoX uses e.g. 'to_q', 'to_k', "
            "'to_v', 'to_out.0')."
        )
    return experts
