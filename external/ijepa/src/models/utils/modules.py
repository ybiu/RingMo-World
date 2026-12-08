# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.,
        proj_drop=0.,
        use_sdpa=True
    ):
        super().__init__()
        if dim % num_heads:
            raise ValueError('Attention dimension must be divisible by num_heads')
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa

    def forward(self, x, mask=None, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, num_heads, N, D]

        if self.use_sdpa:
            q = q * (self.scale * q.size(-1) ** 0.5)
            x = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0)
            attn = None
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, num_heads, N, N]
            if attn_mask is not None:
                attn = attn.masked_fill(~attn_mask, float('-inf'))
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.,
        qkv_bias=False,
        qk_scale=None,
        drop=0.,
        attn_drop=0.,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        grid_size=None,
        grid_depth=None,
        use_sdpa=True,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            use_sdpa=use_sdpa)

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop)

    def forward(self, x, return_attention=False, mask=None):
        y, attn = self.attn(self.norm1(x), mask=mask)
        if return_attention:
            return attn
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x


class STBlock(Block):
    """Independent spatial and temporal attention with pre-normalized residuals."""

    def __init__(self, dim, num_heads, grid_size=None, **kwargs):
        super().__init__(dim, num_heads, grid_size=grid_size, **kwargs)
        if grid_size is None or grid_size < 1:
            raise ValueError('STBlock requires a positive spatial grid size')
        self.spatial_tokens = grid_size * grid_size
        norm_layer = kwargs.get('norm_layer', nn.LayerNorm)
        self.norm_temporal = norm_layer(dim)
        self.bypass_temporal = False
        self.attn2 = Attention(
            dim, num_heads=num_heads,
            qkv_bias=kwargs.get('qkv_bias', False),
            qk_scale=kwargs.get('qk_scale'),
            attn_drop=kwargs.get('attn_drop', 0.),
            proj_drop=kwargs.get('drop', 0.),
            use_sdpa=kwargs.get('use_sdpa', True))

    def set_stage(self, stage):
        """Configure the encoder block for one of the two pre-training stages."""
        if stage not in (1, 2):
            raise ValueError(f'stage must be 1 or 2, got {stage!r}')
        self.bypass_temporal = stage == 1
        spatial_trainable = stage == 1
        for module in (self.attn, self.mlp, self.norm1, self.norm2):
            module.requires_grad_(spatial_trainable)
        for module in (self.attn2, self.norm_temporal):
            module.requires_grad_(True)

    @staticmethod
    def _group_attention(x, group_ids, attention):
        """Pack nonempty groups, attend within each group, then restore token order."""
        batch, count, channels = x.shape
        # Include the batch index in the key so samples never share a group.
        stride = group_ids.max() + 1
        keys = group_ids + torch.arange(batch, device=x.device).unsqueeze(1) * stride
        _, inverse, counts = torch.unique(
            keys.reshape(-1), sorted=True, return_inverse=True, return_counts=True)
        order = inverse.argsort()
        sorted_groups = inverse[order]
        starts = counts.cumsum(0) - counts
        slots = torch.arange(batch * count, device=x.device) - starts[sorted_groups]
        width = int(counts.max().item())
        packed_indices = sorted_groups * width + slots
        packed = x.new_zeros((counts.numel() * width, channels)).index_copy(
            0, packed_indices, x.reshape(-1, channels)[order])
        valid = torch.zeros(counts.numel() * width, dtype=torch.bool, device=x.device)
        valid[packed_indices] = True
        valid = valid.reshape(counts.numel(), width)
        # Every allocated group contains a real key; padded queries are discarded.
        values, weights = attention(
            packed.reshape(counts.numel(), width, channels),
            attn_mask=valid[:, None, None, :])
        sorted_values = values.reshape(-1, channels)[packed_indices]
        restored = values.new_zeros((batch * count, channels)).index_copy(0, order, sorted_values)
        return restored.reshape(batch, count, channels), weights

    def forward(self, x, return_attention=False, mask=None, spatial_tokens=None):
        original_shape = x.shape
        if x.ndim == 4:
            x = x.flatten(1, 2)
            spatial_tokens = original_shape[2]
        if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError('STBlock requires a nonempty [batch, tokens, dim] tensor')
        batch, count, _ = x.shape
        spatial_tokens = self.spatial_tokens if spatial_tokens is None else spatial_tokens
        if not isinstance(spatial_tokens, int) or spatial_tokens < 1:
            raise ValueError('spatial_tokens must be a positive integer')
        if mask is None:
            mask = torch.arange(count, device=x.device).expand(batch, -1)
        if mask.shape != (batch, count) or mask.device != x.device:
            raise ValueError('Token indices must match the batch, sequence and device')
        if mask.dtype not in (torch.int32, torch.int64) or (mask < 0).any():
            raise ValueError('Token indices must be nonnegative integers')
        frames = torch.div(mask, spatial_tokens, rounding_mode='floor')
        locations = mask.remainder(spatial_tokens)
        spatial, weights = self._group_attention(self.norm1(x), frames, self.attn)
        if return_attention:
            return weights
        x = x + spatial
        if not self.bypass_temporal:
            temporal, _ = self._group_attention(self.norm_temporal(x), locations, self.attn2)
            x = x + temporal
        x = x + self.mlp(self.norm2(x))
        return x.reshape(original_shape)


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=12,
        qkv_bias=False,
        use_sdpa=True
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, int(dim*2), bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_sdpa = use_sdpa

    def forward(self, q, x):
        B, n, C = q.shape
        q = self.q(q).reshape(B, n, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        B, N, C = x.shape
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (batch_size, num_heads, seq_len, feature_dim_per_head)

        if self.use_sdpa:
            with torch.backends.cuda.sdp_kernel():
                q = F.scaled_dot_product_attention(q, k, v)
        else:
            xattn = (q @ k.transpose(-2, -1)) * self.scale
            xattn = xattn.softmax(dim=-1)  # (batch_size, num_heads, query_len, seq_len)
            q = (xattn @ v)

        q = q.transpose(1, 2).reshape(B, n, C)
        q = self.proj(q)

        return q


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.,
        qkv_bias=False,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.xattn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer)

    def forward(self, q, x):
        y = self.xattn(q, self.norm1(x))
        q = q + y
        q = q + self.mlp(self.norm2(q))
        return q
