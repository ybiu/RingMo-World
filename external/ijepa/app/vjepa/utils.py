# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
import sys


import torch

import src.models.vision_transformer as video_vit
import src.models.predictor as vit_pred
from src.models.utils.multimask import MultiMaskWrapper, PredictorMultiMaskWrapper
from src.utils.schedulers import (
    WarmupCosineSchedule,
    CosineWDSchedule)

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def validate_resume_config(checkpoint, model_config, data_config=None, mask_config=None):
    defaults = {
        'model_name': None, 'pred_depth': None, 'pred_embed_dim': None,
        'uniform_power': True, 'use_mask_tokens': True,
        'use_st_attention': False, 'use_hypergraph': False,
        'hypergraph_k': 6, 'hypergraph_scale': 0.1,
        'stage': None,
    }
    saved_model = checkpoint.get('model_config')
    if saved_model is None:
        raise ValueError('Checkpoint has no model configuration; cannot verify training resume')
    differences = [f'model.{key}' for key, default in defaults.items()
                   if saved_model.get(key, default) != model_config.get(key, default)]
    saved_data = checkpoint.get('data_config')
    if saved_data is not None and data_config is not None:
        for key in ('crop_size', 'patch_size', 'num_frames', 'tubelet_size'):
            default = 224 if key == 'crop_size' else None
            if saved_data.get(key, default) != data_config.get(key, default):
                differences.append(f'data.{key}')
    if mask_config is not None and checkpoint.get('mask_config') != mask_config:
        differences.append('mask_config')
    if differences:
        raise ValueError('Checkpoint configuration differs from this run: ' + ', '.join(differences))


def load_checkpoint(r_path, encoder, predictor, target_encoder, opt, scaler,
                    training_state=None, model_config=None, data_config=None, mask_config=None):
    checkpoint = torch.load(r_path, map_location='cpu', weights_only=False)
    if model_config is not None:
        validate_resume_config(checkpoint, model_config, data_config, mask_config)

    def restore(model, state):
        if hasattr(model, 'module'):
            model = model.module
        state = {key.removeprefix('module.'): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)

    restore(encoder, checkpoint['encoder'])
    restore(predictor, checkpoint['predictor'])
    if target_encoder is not None:
        restore(target_encoder, checkpoint['target_encoder'])
    opt.load_state_dict(checkpoint['opt'])
    if scaler is not None and checkpoint.get('scaler') is not None:
        scaler.load_state_dict(checkpoint['scaler'])
    if training_state is not None:
        for key in ('optimizer_steps', 'scheduler_steps'):
            if key in checkpoint:
                training_state[key] = checkpoint[key]
    epoch = checkpoint['epoch']
    logger.info(f'Loaded checkpoint {r_path} at epoch {epoch}')
    return encoder, predictor, target_encoder, opt, scaler, epoch


def load_weights(r_path, encoder, predictor, target_encoder):
    """Warm-start model weights without restoring optimizer or epoch state."""
    checkpoint = torch.load(r_path, map_location='cpu', weights_only=False)

    def restore(model, state):
        if hasattr(model, 'module'):
            model = model.module
        state = {key.removeprefix('module.'): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)

    restore(encoder, checkpoint['encoder'])
    restore(predictor, checkpoint['predictor'])
    if target_encoder is not None:
        restore(target_encoder, checkpoint['target_encoder'])
    logger.info(f'Initialized model weights from {r_path}')


def init_video_model(
    device,
    patch_size=16,
    num_frames=16,
    tubelet_size=2,
    model_name='vit_large',
    crop_size=224,
    pred_depth=6,
    pred_embed_dim=384,
    uniform_power=False,
    use_mask_tokens=False,
    num_mask_tokens=2,
    zero_init_mask_tokens=True,
    use_sdpa=False,
    use_st_attention=False,
    use_hypergraph=False,
    hypergraph_k=6,
    hypergraph_scale=0.1,
):
    if model_name not in video_vit.VIT_EMBED_DIMS:
        raise ValueError(f'Unknown encoder model: {model_name}')
    if min(patch_size, tubelet_size, num_frames, crop_size, pred_depth, pred_embed_dim) < 1:
        raise ValueError('Model dimensions must be positive')
    if crop_size % patch_size or (num_frames > 1 and num_frames % tubelet_size):
        raise ValueError('Crop size and frame count must be divisible by their patch sizes')
    if use_mask_tokens and num_mask_tokens < 1:
        raise ValueError('At least one mask token is required')
    encoder = video_vit.__dict__[model_name](
        img_size=crop_size,
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        uniform_power=uniform_power,
        use_sdpa=use_sdpa,
        use_st_attention=use_st_attention,
        use_hypergraph=use_hypergraph,
        hypergraph_k=hypergraph_k,
        hypergraph_scale=hypergraph_scale,
    )
    encoder = MultiMaskWrapper(encoder)
    predictor = vit_pred.__dict__['vit_predictor'](
        img_size=crop_size,
        use_mask_tokens=use_mask_tokens,
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        embed_dim=encoder.backbone.embed_dim,
        predictor_embed_dim=pred_embed_dim,
        depth=pred_depth,
        num_heads=encoder.backbone.num_heads,
        uniform_power=uniform_power,
        num_mask_tokens=num_mask_tokens,
        zero_init_mask_tokens=zero_init_mask_tokens,
        use_sdpa=use_sdpa,
        use_st_attention=False,
        # The predictor follows the standard JEPA transformer architecture.
        use_hypergraph=False,
        hypergraph_k=hypergraph_k,
        hypergraph_scale=hypergraph_scale,
    )
    predictor = PredictorMultiMaskWrapper(predictor)

    encoder.to(device)
    predictor.to(device)
    logger.info(encoder)
    logger.info(predictor)

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f'Encoder number of parameters: {count_parameters(encoder)}')
    logger.info(f'Predictor number of parameters: {count_parameters(predictor)}')

    return encoder, predictor


def init_split_model(*args, **kwargs):
    kwargs['use_st_attention'] = True
    return init_video_model(*args, **kwargs)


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
    mixed_precision=False,
    ipe_scale=1.25,
    betas=(0.9, 0.999),
    eps=1e-8,
    zero_init_bias_wd=True,
):
    param_groups = [
        {
            'params': (p for n, p in encoder.named_parameters()
                       if p.requires_grad and ('bias' not in n) and (len(p.shape) != 1))
        }, {
            'params': (p for n, p in predictor.named_parameters()
                       if p.requires_grad and ('bias' not in n) and (len(p.shape) != 1))
        }, {
            'params': (p for n, p in encoder.named_parameters()
                       if p.requires_grad and (('bias' in n) or (len(p.shape) == 1))),
            'WD_exclude': zero_init_bias_wd,
            'weight_decay': 0,
        }, {
            'params': (p for n, p in predictor.named_parameters()
                       if p.requires_grad and (('bias' in n) or (len(p.shape) == 1))),
            'WD_exclude': zero_init_bias_wd,
            'weight_decay': 0,
        },
    ]

    logger.info('Using AdamW')
    optimizer = torch.optim.AdamW(param_groups, betas=betas, eps=eps)
    scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=int(warmup * iterations_per_epoch),
        start_lr=start_lr,
        ref_lr=ref_lr,
        final_lr=final_lr,
        T_max=int(ipe_scale * num_epochs * iterations_per_epoch),
    )
    wd_scheduler = CosineWDSchedule(
        optimizer,
        ref_wd=wd,
        final_wd=final_wd,
        T_max=int(ipe_scale * num_epochs * iterations_per_epoch),
    )
    scaler = torch.cuda.amp.GradScaler() if mixed_precision else None
    return optimizer, scaler, scheduler, wd_scheduler
