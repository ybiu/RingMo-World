# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
import os
import sys

import torch

import src.models.vision_transformer as vit
from src.utils.schedulers import (
    WarmupCosineSchedule,
    CosineWDSchedule)
from src.utils.tensors import trunc_normal_

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


# -- parameters introduced by the decoupled / hypergraph architecture; they are
#    expected to be absent when warm-starting from a plain I-JEPA checkpoint
_NEW_MODULE_KEYS = ('attn_t.', 'norm_t.', 'hypergraph_module.')


def _unwrap(model):
    """Return the bare module when a DDP wrapper was passed in."""
    return model.module if hasattr(model, 'module') else model


def remap_state_dict(state_dict, model):
    """Map plain ViT block keys onto the spatiotemporally decoupled blocks.

    A plain I-JEPA block has ``norm1 / attn / norm2``; a decoupled block has
    ``norm_s / attn_s / norm_m`` plus the new temporal stage. Without this
    remap, warm-starting stage 2 from a plain checkpoint would silently leave
    all spatial weights at random initialisation.
    """
    model = _unwrap(model)
    if any(k.startswith('module.') for k in state_dict):
        state_dict = {k[len('module.'):]: v for k, v in state_dict.items()}
    decoupled = bool(getattr(model, 'decoupled', False))
    plain = any(k.startswith('blocks.0.attn.') for k in state_dict)
    if not (decoupled and plain):
        return state_dict

    out = {}
    for key, value in state_dict.items():
        parts = key.split('.')
        # -- blocks.<layer>.<module>.<param>: the module name sits at index 2
        if len(parts) > 3 and parts[0] == 'blocks':
            b = 2
            if parts[b] == 'attn':
                parts[b] = 'attn_s'
            elif parts[b] == 'norm1':
                parts[b] = 'norm_s'
            elif parts[b] == 'norm2':
                parts[b] = 'norm_m'
        out['.'.join(parts)] = value
    return out


def _load_one(model, checkpoint, name, epoch):
    model = _unwrap(model)
    state = remap_state_dict(checkpoint, model)
    if any(k.startswith('module.') for k in state):
        state = {k[len('module.'):]: v for k, v in state.items()}
    expected = model.state_dict()
    shaped = [k for k, v in state.items()
              if k in expected and tuple(v.shape) != tuple(expected[k].shape)]
    if shaped:
        raise RuntimeError(
            '%s: %d tensors have a different shape than the model, e.g. %s'
            % (name, len(shaped), shaped[:3]))
    info = model.load_state_dict(state, strict=False)
    missing = list(info.missing_keys)
    unexpected = list(info.unexpected_keys)
    bad = [k for k in missing if not any(token in k for token in _NEW_MODULE_KEYS)]
    if bad:
        raise RuntimeError(
            '%s: %d checkpoint parameters could not be loaded, e.g. %s'
            % (name, len(bad), bad[:5]))
    if missing or unexpected:
        logger.warning('%s: epoch %s loaded with %d new-module missing and %d '
                       'unexpected keys', name, epoch, len(missing), len(unexpected))
    else:
        logger.info('%s: loaded all parameters from epoch %s', name, epoch)


def load_checkpoint(
    device,
    r_path,
    encoder,
    predictor,
    target_encoder,
    opt,
    scaler,
):
    """Resume from ``r_path``; a mismatch is reported instead of silently restarting.

    Optimizer state and epoch are restored only when every component loads
    cleanly. A missing file is the one recoverable case: it means "no resume
    available" and is reported as such.
    """
    if not os.path.exists(r_path):
        raise FileNotFoundError('checkpoint not found: %s' % r_path)
    checkpoint = torch.load(r_path, map_location=torch.device('cpu'), weights_only=False)
    epoch = int(checkpoint['epoch'])

    if encoder is not None:
        _load_one(encoder, checkpoint['encoder'], 'encoder', epoch)
    if predictor is not None:
        _load_one(predictor, checkpoint['predictor'], 'predictor', epoch)
    if target_encoder is not None:
        _load_one(target_encoder, checkpoint['target_encoder'], 'target_encoder', epoch)

    opt.load_state_dict(checkpoint['opt'])
    if scaler is not None and checkpoint.get('scaler') is not None:
        scaler.load_state_dict(checkpoint['scaler'])
    logger.info('loaded optimizers from epoch %s; read-path: %s', epoch, r_path)
    del checkpoint
    return encoder, predictor, target_encoder, opt, scaler, epoch


def init_model(
    device,
    patch_size=16,
    model_name='vit_base',
    crop_size=224,
    pred_depth=6,
    pred_emb_dim=384,
    decoupled=False,
    num_frames=1,
    hypergraph=False,
    hypergraph_k=8,
    hypergraph_chunk_size=4096,
):
    encoder = vit.__dict__[model_name](
        img_size=[crop_size],
        patch_size=patch_size,
        decoupled=decoupled,
        num_frames=num_frames,
        hypergraph=hypergraph,
        hypergraph_k=hypergraph_k,
        hypergraph_chunk_size=hypergraph_chunk_size)
    predictor = vit.__dict__['vit_predictor'](
        num_patches=encoder.patch_embed.num_patches,
        embed_dim=encoder.embed_dim,
        predictor_embed_dim=pred_emb_dim,
        depth=pred_depth,
        num_heads=encoder.num_heads)

    def init_weights(m):
        if isinstance(m, torch.nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)

    for m in encoder.modules():
        init_weights(m)

    for m in predictor.modules():
        init_weights(m)

    encoder.to(device)
    predictor.to(device)
    logger.info(encoder)
    return encoder, predictor


def init_opt(
    encoder,
    predictor,
    iterations_per_epoch,
    start_lr,
    ref_lr,
    warmup,
    num_epochs,
    wd=1e-6,
    final_wd=1e-6,
    final_lr=0.0,
    use_bfloat16=False,
    ipe_scale=1.25
):
    param_groups = [
        {
            'params': (p for n, p in encoder.named_parameters()
                       if ('bias' not in n) and (len(p.shape) != 1))
        }, {
            'params': (p for n, p in predictor.named_parameters()
                       if ('bias' not in n) and (len(p.shape) != 1))
        }, {
            'params': (p for n, p in encoder.named_parameters()
                       if ('bias' in n) or (len(p.shape) == 1)),
            'WD_exclude': True,
            'weight_decay': 0
        }, {
            'params': (p for n, p in predictor.named_parameters()
                       if ('bias' in n) or (len(p.shape) == 1)),
            'WD_exclude': True,
            'weight_decay': 0
        }
    ]

    logger.info('Using AdamW')
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=int(warmup*iterations_per_epoch),
        start_lr=start_lr,
        ref_lr=ref_lr,
        final_lr=final_lr,
        T_max=int(ipe_scale*num_epochs*iterations_per_epoch))
    wd_scheduler = CosineWDSchedule(
        optimizer,
        ref_wd=wd,
        final_wd=final_wd,
        T_max=int(ipe_scale*num_epochs*iterations_per_epoch))
    scaler = torch.cuda.amp.GradScaler() if use_bfloat16 else None
    return optimizer, scaler, scheduler, wd_scheduler

