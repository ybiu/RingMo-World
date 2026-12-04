# -*- coding: utf-8 -*-
"""推理侧 I-JEPA 条件注入 —— 复现 `train_lora.py` 训练时的 prompt_embeds 构造方式。

训练侧（`train_lora.py`）把 T5 文本嵌入截到 3072 维，与 pad 到 226 token 的
I-JEPA 特征沿最后一维拼接，得到 `[B, 226, 4096]` 的 `prompt_embeds`。
推理侧的上游 `encode_prompt(max_sequence_length=226)` 产出的是纯文本 4096 维嵌入，
形状相同，因此必须用本模块显式注入才能与训练一致。

用法
----
    from ijepa_cond import build_prompt_embeds
    prompt_embeds = build_prompt_embeds(
        text_features,            # encode_prompt 的输出 [B, 226, 4096]
        jepa_feat,                # [196, 1024] 或 [T, 196, 1024]
        frame_index=8 * group,    # 取第几帧的特征
    )

两个容易写错的点
----------------
1. **逐样本取帧用 `[arange(Bv), _start]`，不是 `[:, _start]`** —— 后者是叉乘，
   会得到 `[Bv, Bv, 196, 1024]`。
2. **特征 pad 到 226 是硬编码的**，与 `--tokenizer_max_length` 无关；
   文本侧 token 数必须同为 226，否则 `torch.cat(dim=-1)` 会因 token 数不等报错。

meta 键名
---------
`dataset_image_video.py` 先读 `jepa_path` 再回退 `vjepa_path`，兼容既有清单。
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# 与训练侧一致的常量。注意：训练侧**没有**具名常量，是 `train_lora.py` L1612/L1614 直接硬编码的
# `F.pad(..., 30)` 与 `text_features[:, :, :3072]`；这里只是把它们显式化，便于核对。
TEXT_DIM = 3072        # T5 4096 维截断到 3072
IJEPA_DIM = 1024       # vit_large embed_dim
TOTAL_DIM = 4096       # TEXT_DIM + IJEPA_DIM
N_TOKENS = 226         # max_sequence_length
IJEPA_TOKENS = 196     # 448/16=28 → 28×28=784 → 2×2 池化 → 14×14
PAD_TOKENS = N_TOKENS - IJEPA_TOKENS   # 30

NEG_MODES = ("zeros", "same", "text-only")


def load_ijepa_feature(path: str, frame: int = 0) -> np.ndarray:
    """读 `tools/extract_ijepa.py` 产出的 npy，取指定帧。

    `frame` = **条件帧在源视频里的下标**，对应训练侧的 `start_idx`
    （`dataset_image_video.py` L277 随机取 clip 起点，训练侧 `train_lora.py` L1605
    按它逐样本取帧）。推理侧的对应关系：

    - `run_prediction.py` L301 传 `frame=8 * group` —— 176 i2v512 协议里
      group g 的 4 个条件帧是 `8g+1 … 8g+4`（0-indexed 起点 = `8g`）。
    - `run_months.py` L172 用默认 `frame=0` —— 插帧的条件是**单张锚点图**，
      其特征数组只有 1 帧，取 0 即可。

    返回形状 [196, 1024]。
    """
    arr = np.load(path)
    if arr.ndim == 3:                      # [T, 196, 1024]
        if frame >= arr.shape[0]:
            raise ValueError("frame %d 超出特征帧数 %d：%s" % (frame, arr.shape[0], path))
        arr = arr[frame]
    if arr.shape != (IJEPA_TOKENS, IJEPA_DIM):
        raise ValueError(
            "ijepa 特征形状应为 (%d, %d)，实际 %s：%s\n"
            "请确认 extract_ijepa.py 的 --crop-size 448 --pool 2"
            % (IJEPA_TOKENS, IJEPA_DIM, tuple(arr.shape), path))
    return arr


def _prep_ijepa(feat: np.ndarray, batch: int, device, dtype) -> torch.Tensor:
    """[196,1024] → [B,226,1024]，尾部 pad 30 个零 token（与训练侧 F.pad 一致）。"""
    t = torch.from_numpy(np.ascontiguousarray(feat)).to(device=device, dtype=torch.float32)
    t = t.unsqueeze(0).expand(batch, -1, -1)                  # [B,196,1024]
    t = F.pad(t, (0, 0, 0, PAD_TOKENS), "constant", 0)        # [B,226,1024]
    return t.to(dtype=dtype)


def splice_ijepa(
    text_embeds: torch.Tensor,
    neg_text_embeds: Optional[torch.Tensor],
    ijepa_feat: np.ndarray,
    neg_mode: str = "zeros",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """对**已算好**的纯文本嵌入做 I-JEPA 拼接（不重新跑 T5）。

    适用于 prompt 在整个 run 里只编码一次、之后把 T5 移出 GPU 的场景
    （`run_prediction.py` main L295-298 就是这样做的）——此时再调
    `pipe.encode_prompt` 会把 input_ids 送到 cuda 而 T5 权重在 CPU，触发 device 不匹配。

    参数
    ----
    text_embeds : [B, 226, 4096] 纯文本嵌入（positive）
    neg_text_embeds : [B, 226, 4096] 纯文本嵌入（negative）或 None
    ijepa_feat : [196, 1024]
    """
    if neg_mode not in NEG_MODES:
        raise ValueError("neg_mode 必须是 %s 之一，收到 %r" % (NEG_MODES, neg_mode))
    if text_embeds.shape[1] != N_TOKENS:
        raise RuntimeError(
            "T5 嵌入 token 数是 %d，期望 %d；训练侧与推理侧必须一致"
            % (text_embeds.shape[1], N_TOKENS))
    if text_embeds.shape[2] != TOTAL_DIM:
        raise RuntimeError("T5 嵌入维度是 %d，期望 %d" % (text_embeds.shape[2], TOTAL_DIM))

    batch = text_embeds.shape[0]
    vj = _prep_ijepa(ijepa_feat, batch, text_embeds.device, text_embeds.dtype)
    pos = torch.cat([text_embeds[:, :, :TEXT_DIM], vj], dim=-1)
    if pos.shape[-1] != TOTAL_DIM:
        raise RuntimeError("拼接后维度 %d != %d" % (pos.shape[-1], TOTAL_DIM))

    if neg_text_embeds is None:
        return pos, None
    if neg_mode == "text-only":
        neg = neg_text_embeds
    elif neg_mode == "same":
        neg = torch.cat([neg_text_embeds[:, :, :TEXT_DIM], vj], dim=-1)
    else:  # zeros
        neg = torch.cat([neg_text_embeds[:, :, :TEXT_DIM], torch.zeros_like(vj)], dim=-1)
    return pos, neg


def build_conditioned_embeds(
    pipe,
    prompt: str,
    negative_prompt: str,
    ijepa_feat: np.ndarray,
    neg_mode: str = "zeros",
    do_classifier_free_guidance: bool = True,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """构造与训练侧一致的 (prompt_embeds, negative_prompt_embeds)。

    参数
    ----
    pipe : CogVideoX_Fun_Pipeline_Inpaint 或 CogVideoX_Fun_Pipeline
    ijepa_feat : [196, 1024] —— 条件帧（锚点）的 WR-Model 特征
    neg_mode : zeros | same | text-only
        zeros     —— negative 的 ijepa 部分填 0（视作无条件）【默认】
        same      —— negative 用与 positive 相同的 ijepa
        text-only —— negative 保持纯文本 4096（维度对但语义与训练分布不一致，仅作对照）

    返回
    ----
    prompt_embeds : [B, 226, 4096] = cat([T5[:, :, :3072], ijepa_padded], -1)
    negative_prompt_embeds : [B, 226, 4096] 或 None（不做 CFG 时）
    """
    if neg_mode not in NEG_MODES:
        raise ValueError("neg_mode 必须是 %s 之一，收到 %r" % (NEG_MODES, neg_mode))

    device = device or pipe._execution_device
    dtype = dtype or pipe.text_encoder.dtype

    # 纯文本 4096 维嵌入（等价于训练侧 tokenizer + text_encoder，见模块 docstring）
    text_embeds, neg_text_embeds = pipe.encode_prompt(
        prompt,
        negative_prompt,
        do_classifier_free_guidance=do_classifier_free_guidance,
        num_videos_per_prompt=1,
        device=device,
        dtype=dtype,
    )
    batch = text_embeds.shape[0]

    if text_embeds.shape[1] != N_TOKENS:
        raise RuntimeError(
            "T5 嵌入 token 数是 %d，期望 %d；训练侧与推理侧必须一致"
            % (text_embeds.shape[1], N_TOKENS))
    if text_embeds.shape[2] != TOTAL_DIM:
        raise RuntimeError(
            "T5 嵌入维度是 %d，期望 %d" % (text_embeds.shape[2], TOTAL_DIM))

    vj = _prep_ijepa(ijepa_feat, batch, device, dtype)          # [B,226,1024]
    pos = torch.cat([text_embeds[:, :, :TEXT_DIM], vj], dim=-1)  # [B,226,4096]
    if pos.shape[-1] != TOTAL_DIM:
        raise RuntimeError("拼接后维度 %d != %d" % (pos.shape[-1], TOTAL_DIM))

    if not do_classifier_free_guidance or neg_text_embeds is None:
        return pos, None

    if neg_mode == "text-only":
        neg = neg_text_embeds                                    # 纯文本 4096（对照用）
    elif neg_mode == "same":
        neg = torch.cat([neg_text_embeds[:, :, :TEXT_DIM], vj], dim=-1)
    else:  # zeros
        neg = torch.cat([neg_text_embeds[:, :, :TEXT_DIM],
                         torch.zeros_like(vj)], dim=-1)

    return pos, neg


def resolve_ijepa_path(explicit: Optional[str], anchor_stem: Optional[str],
                       feat_dir: Optional[str]) -> Optional[str]:
    """按「显式路径 > <feat_dir>/<anchor_stem>.npy」解析特征文件。

    返回 None 表示未启用 I-JEPA 条件（调用方应回退到纯文本路径）。
    """
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    if feat_dir and anchor_stem:
        p = os.path.join(feat_dir, anchor_stem + ".npy")
        return p if os.path.isfile(p) else None
    return None
