# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Spatiotemporally decoupled self-attention of the WR-Model encoder.

Implements the formulation of RingMo-World, Method section "Spatiotemporally
Decoupled Self-Attention". The input is embedded into
``Z_0 in R^{B x (T*N) x D}`` and passed through ``L`` stacked blocks, each of
which applies, with residual connections at every step:

    Z_s^l = Z^{l-1} + MHA_S( LN( Z^{l-1} ) )                   (spatial)
    Z_t^l = Z_s^l   + MHA_T( LN( Z_s^l ) )                     (temporal)
    Z^l   = Z_t^l   + MLP( LN( Z_t^l ) )

``MHA_S`` attends within each frame over the ``N`` spatial tokens, ``MHA_T``
attends across the ``T`` frames at each spatial position. Decoupling is used
only in the encoder; the predictor keeps standard self-attention, since it
operates on a much shorter token sequence.

Inside the encoder the frames are folded into the batch axis, so the blocks
consume ``[B*T, N, D]`` and reshape internally for the temporal stage.

Two pre-training stages select which parts run and which are updated:

* stage 1 -- the temporal MHA modules are bypassed, so learning is driven
  entirely by intra-frame spatial structure.
* stage 2 -- the spatial attention and the MLP layers are frozen, and only the
  temporal attention, the hypergraph correlation module and the predictor are
  updated.
"""

import torch
import torch.nn as nn


class DecoupledBlock(nn.Module):
    """One transformer block with factorised spatial and temporal attention.

    :param dim: token feature dimension.
    :param num_heads: attention heads, shared by both stages.
    :param mlp_ratio: hidden width of the MLP relative to ``dim``.
    :param bypass_temporal: skip the temporal stage so that ``Z_t^l = Z_s^l``.
        This is the stage-1 configuration.
    """

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        bypass_temporal=False,
    ):
        super().__init__()
        # -- imported here because vision_transformer imports this module
        from src.models.vision_transformer import Attention, MLP, DropPath

        # -- spatial stage
        self.norm_s = norm_layer(dim)
        self.attn_s = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop)
        # -- temporal stage
        self.norm_t = norm_layer(dim)
        self.attn_t = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop)
        # -- MLP
        self.norm_m = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.bypass_temporal = bool(bypass_temporal)

    def forward(self, x, num_frames=1, return_attention=False):
        """Run the block.

        :param x: tensor of shape ``[B*T, N, D]`` with the frames folded into the
            batch axis, which is the layout the encoder produces when a clip is
            embedded frame by frame.
        :param num_frames: ``T``, the number of frames folded into the batch axis.
        :param return_attention: return the spatial attention map instead of the
            features, mirroring :class:`src.models.vision_transformer.Block`.
        """
        BT, N, D = x.shape
        T = int(num_frames)
        if T > 1 and BT % T != 0:
            raise ValueError(
                'num_frames=%d does not divide the batch axis of size %d; the '
                'frames must be folded into the batch axis as [B*T, N, D]'
                % (T, BT))
        if T < 1:
            T = 1
        B = BT // T

        # -- spatial stage: attend within each frame over N tokens
        ys, attn = self.attn_s(self.norm_s(x))
        if return_attention:
            return attn
        xs = x + self.drop_path(ys)

        # -- temporal stage: attend across T frames at each spatial position
        if not self.bypass_temporal and T > 1:
            xt = xs.reshape(B, T, N, D).permute(0, 2, 1, 3).reshape(B * N, T, D)
            yt, _ = self.attn_t(self.norm_t(xt))
            xt = xt + self.drop_path(yt)
            xs = xt.reshape(B, N, T, D).permute(0, 2, 1, 3).reshape(BT, N, D)

        # -- MLP
        x = xs + self.drop_path(self.mlp(self.norm_m(xs)))
        return x

    def freeze_spatial(self):
        """Freeze the spatial attention and the MLP (stage-2 configuration)."""
        for module in (self.attn_s, self.mlp, self.norm_s, self.norm_m):
            for p in module.parameters():
                p.requires_grad_(False)

    def freeze_temporal(self):
        """Freeze the temporal attention."""
        for module in (self.attn_t, self.norm_t):
            for p in module.parameters():
                p.requires_grad_(False)


def build_decoupled_blocks(
    dim,
    num_heads,
    depth,
    mlp_ratio=4.0,
    qkv_bias=False,
    qk_scale=None,
    drop=0.0,
    attn_drop=0.0,
    drop_path_rate=0.0,
    act_layer=nn.GELU,
    norm_layer=nn.LayerNorm,
    bypass_temporal=False,
):
    """Build a stack of :class:`DecoupledBlock` with stochastic-depth decay."""
    from src.models.vision_transformer import DropPath  # noqa: F401  (cycle guard)

    dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
    return nn.ModuleList([
        DecoupledBlock(
            dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
            qk_scale=qk_scale, drop=drop, attn_drop=attn_drop, drop_path=dpr[i],
            act_layer=act_layer, norm_layer=norm_layer, bypass_temporal=bypass_temporal)
        for i in range(depth)])
