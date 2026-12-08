# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import copy
import math
import os
import time
from contextlib import ExitStack, nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from src.datasets.data_manager import init_data
from src.masks.random_tube import MaskCollator as TubeMaskCollator
from src.masks.multiblock3d import MaskCollator as MB3DMaskCollator
from src.masks.progressive import ProgressiveMaskGenerator
from src.masks.utils import apply_masks
from src.utils.distributed import init_distributed, AllReduce
from src.utils.logging import CSVLogger, gpu_timer, get_logger, AverageMeter
from src.utils.tensors import repeat_interleave_batch
from app.vjepa.utils import load_checkpoint, load_weights, init_video_model, init_opt
from app.vjepa.transforms import make_transforms

logger = get_logger(__name__)


def _backbone(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def main(args, resume_preempt=False):
    cfgs_meta = args['meta']
    cfgs_model = args['model']
    cfgs_data = args['data']
    cfgs_data_aug = args['data_aug']
    cfgs_mask = args['mask']
    mask_type = cfgs_data.get('mask_type', 'multiblock3d')
    progressive_masks = mask_type == 'progressive'
    cfgs_opt = args['optimization']
    cfgs_loss = args['loss']
    cfgs_logging = args['logging']
    stage = cfgs_model.get('stage', cfgs_meta.get('stage'))
    if stage is not None:
        stage = int(stage)
        if stage not in (1, 2):
            raise ValueError('model.stage must be 1 or 2')

    seed = cfgs_meta.get('seed', 0)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    world_size, rank = init_distributed()
    device = torch.device('cuda', torch.cuda.current_device()) if torch.cuda.is_available() else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    dtype_name = cfgs_meta.get('dtype', 'float32').lower()
    dtypes = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}
    if dtype_name not in dtypes:
        raise ValueError(f'Unsupported training dtype: {dtype_name}')
    dtype = dtypes[dtype_name]
    mixed_precision = device.type == 'cuda' and dtype != torch.float32
    if mixed_precision and dtype == torch.bfloat16:
        bf16_supported = torch.tensor(int(torch.cuda.is_bf16_supported()), device=device)
        if world_size > 1:
            dist.all_reduce(bf16_supported, op=dist.ReduceOp.MIN)
        if not bf16_supported.item():
            dtype = torch.float16
            logger.warning('BF16 is unavailable on at least one GPU; using float16 with gradient scaling')

    batch_size = cfgs_data['batch_size']
    num_clips = cfgs_data['num_clips']
    num_frames = cfgs_data['num_frames']
    tubelet_size = cfgs_data['tubelet_size']
    crop_size = cfgs_data.get('crop_size', 224)
    patch_size = cfgs_data['patch_size']
    gradient_accumulation_steps = cfgs_opt.get('gradient_accumulation_steps', 1)
    num_epochs = cfgs_opt['epochs']
    warmup = cfgs_opt['warmup']
    ipe_scale = cfgs_opt.get('ipe_scale', 1.0)
    clip_grad = cfgs_opt.get('clip_grad')
    loss_exp = cfgs_loss['loss_exp']
    reg_coeff = cfgs_loss.get('reg_coeff', 0.0)
    if not isinstance(gradient_accumulation_steps, int) or gradient_accumulation_steps < 1:
        raise ValueError('gradient_accumulation_steps must be a positive integer')
    if batch_size < 1 or num_clips < 1 or num_epochs < 1 or ipe_scale <= 0:
        raise ValueError('Batch size, clip count, epochs and ipe_scale must be positive')
    if loss_exp <= 0:
        raise ValueError('loss_exp must be positive')
    if progressive_masks:
        if not isinstance(cfgs_mask, dict):
            raise ValueError('Progressive masking requires a mask configuration mapping')
        mask_parameters = {
            'min_ratio': cfgs_mask.get('min_ratio', 0.7),
            'max_ratio': cfgs_mask.get('max_ratio', 0.95),
            'power': cfgs_mask.get('power', 1.0),
        }
        unknown_mask_parameters = set(cfgs_mask) - set(mask_parameters)
        if unknown_mask_parameters:
            raise ValueError(f'Unknown progressive mask settings: {sorted(unknown_mask_parameters)}')
        num_mask_tokens = 1
    else:
        if not isinstance(cfgs_mask, list) or not cfgs_mask:
            raise ValueError('Legacy masking requires a nonempty list of mask configurations')
        mask_parameters = cfgs_mask
        num_mask_tokens = len(cfgs_mask)
    if min(crop_size, patch_size, num_frames, tubelet_size) < 1:
        raise ValueError('Spatial and temporal model dimensions must be positive')
    if crop_size % patch_size or num_frames % tubelet_size:
        raise ValueError('crop_size and num_frames must be divisible by patch_size and tubelet_size')

    folder = cfgs_logging['folder']
    tag = cfgs_logging['write_tag']
    os.makedirs(folder, exist_ok=True)
    latest_path = os.path.join(folder, f'{tag}-latest.pth.tar')
    load_model = cfgs_meta.get('load_checkpoint', False) or resume_preempt
    load_path = None
    init_checkpoint = cfgs_meta.get('init_checkpoint')
    if load_model and init_checkpoint:
        raise ValueError('Use either load_checkpoint for resume or init_checkpoint for warm-start')
    if stage == 2 and not load_model and not init_checkpoint:
        raise ValueError('Stage 2 requires meta.init_checkpoint pointing to the stage-1 checkpoint')
    if init_checkpoint:
        init_checkpoint = os.path.abspath(os.path.expanduser(init_checkpoint))
        if not os.path.isfile(init_checkpoint):
            raise FileNotFoundError(f'Warm-start checkpoint not found: {init_checkpoint}')
    if load_model:
        checkpoint_name = cfgs_meta.get('read_checkpoint')
        load_path = os.path.join(folder, checkpoint_name) if checkpoint_name else latest_path
        if not os.path.isfile(load_path):
            raise FileNotFoundError(f'Training checkpoint not found: {load_path}')

    csv_logger = CSVLogger(
        os.path.join(folder, f'{tag}_r{rank}.csv'),
        ('%d', 'epoch'), ('%d', 'itr'), ('%.5f', 'loss'),
        ('%.5f', 'loss-jepa'), ('%.5f', 'reg-loss'),
        ('%.5f', 'enc-grad-norm'), ('%.5f', 'pred-grad-norm'),
        ('%d', 'gpu-time(ms)'), ('%d', 'wall-time(ms)'),
        ('%s', 'mask-mode'), ('%.5f', 'mask-target-ratio'), ('%.5f', 'mask-actual-ratio'))

    encoder, predictor = init_video_model(
        device=device,
        model_name=cfgs_model['model_name'],
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        crop_size=crop_size,
        pred_depth=cfgs_model['pred_depth'],
        pred_embed_dim=cfgs_model['pred_embed_dim'],
        uniform_power=cfgs_model.get('uniform_power', True),
        use_mask_tokens=cfgs_model.get('use_mask_tokens', True),
        num_mask_tokens=num_mask_tokens,
        zero_init_mask_tokens=cfgs_model.get('zero_init_mask_tokens', True),
        use_sdpa=cfgs_meta.get('use_sdpa', False),
        use_st_attention=cfgs_model.get('use_st_attention', False),
        use_hypergraph=cfgs_model.get('use_hypergraph', False),
        hypergraph_k=cfgs_model.get('hypergraph_k', 6),
        hypergraph_scale=cfgs_model.get('hypergraph_scale', 0.1))
    if stage is not None:
        encoder.set_stage(stage)

    progressive_generator = None
    if progressive_masks:
        progressive_generator = ProgressiveMaskGenerator(
            crop_size=crop_size, patch_size=patch_size, num_frames=num_frames,
            tubelet_size=tubelet_size, seed=seed, **mask_parameters)
        mask_collator = None
    else:
        if mask_type == 'multiblock3d':
            collator_type = MB3DMaskCollator
        elif mask_type == 'random_tube':
            collator_type = TubeMaskCollator
        else:
            raise ValueError(f'Unsupported mask_type: {mask_type}')
        mask_collator = collator_type(
            crop_size=crop_size, num_frames=num_frames, patch_size=patch_size,
            tubelet_size=tubelet_size, cfgs_mask=cfgs_mask)
    transform = make_transforms(
        random_horizontal_flip=True,
        random_resize_aspect_ratio=cfgs_data_aug.get('random_resize_aspect_ratio', [3/4, 4/3]),
        random_resize_scale=cfgs_data_aug.get('random_resize_scale', [0.3, 1.0]),
        reprob=cfgs_data_aug.get('reprob', 0.0),
        auto_augment=cfgs_data_aug.get('auto_augment', False),
        motion_shift=cfgs_data_aug.get('motion_shift', False),
        crop_size=crop_size)
    dataset_paths = cfgs_data.get('datasets', [])
    datasets_weights = cfgs_data.get('datasets_weights')
    if not dataset_paths:
        raise ValueError('data.datasets must contain at least one dataset list')
    if datasets_weights is not None and len(datasets_weights) != len(dataset_paths):
        raise ValueError('Provide one dataset weight per dataset list')
    unsupervised_loader, unsupervised_sampler = init_data(
        data=cfgs_data.get('dataset_type', 'VideoDataset'),
        root_path=dataset_paths, batch_size=batch_size, training=True,
        clip_len=num_frames, frame_sample_rate=cfgs_data['sampling_rate'],
        filter_short_videos=cfgs_data.get('filter_short_videos', False),
        decode_one_clip=cfgs_data.get('decode_one_clip', True),
        duration=cfgs_data.get('clip_duration'), num_clips=num_clips,
        transform=transform, datasets_weights=datasets_weights,
        collator=mask_collator, num_workers=cfgs_data.get('num_workers', 1),
        world_size=world_size, pin_mem=cfgs_data.get('pin_mem', False), rank=rank,
        log_dir=folder if cfgs_data.get('log_resource_utilization', False) else None)
    data_length = len(unsupervised_loader)
    if data_length == 0:
        raise ValueError('The data loader has no full batches; reduce batch_size or add samples')
    ipe = cfgs_opt.get('ipe')
    if ipe is None:
        ipe = data_length
    if not isinstance(ipe, int) or ipe < 1:
        raise ValueError('optimization.ipe must be a positive integer or null')
    mask_config = {
        'type': mask_type, 'parameters': mask_parameters,
        'iterations_per_epoch': ipe, 'epochs': num_epochs, 'seed': seed,
    }
    total_mask_steps = num_epochs * ipe
    updates_per_epoch = math.ceil(ipe / gradient_accumulation_steps)
    schedule_steps = int(updates_per_epoch * num_epochs * ipe_scale)
    if schedule_steps < 1 or warmup < 0 or int(warmup * updates_per_epoch) >= schedule_steps:
        raise ValueError('The schedule must have at least one step after warmup')
    logger.info('rank %d/%d, %d microbatches and %d optimizer updates per epoch',
                rank, world_size, ipe, updates_per_epoch)

    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder, predictor=predictor,
        wd=float(cfgs_opt['weight_decay']), final_wd=float(cfgs_opt['final_weight_decay']),
        start_lr=cfgs_opt['start_lr'], ref_lr=cfgs_opt['lr'], final_lr=cfgs_opt['final_lr'],
        iterations_per_epoch=updates_per_epoch, warmup=warmup,
        num_epochs=num_epochs, ipe_scale=ipe_scale,
        mixed_precision=mixed_precision and dtype == torch.float16,
        betas=cfgs_opt.get('betas', (0.9, 0.999)), eps=cfgs_opt.get('eps', 1.e-8))
    if world_size > 1:
        device_ids = [device.index or 0] if device.type == 'cuda' else None
        encoder = DistributedDataParallel(encoder, device_ids=device_ids)
        predictor = DistributedDataParallel(predictor, device_ids=device_ids)
    # Copy after DDP broadcasts the online weights so every teacher starts identically.
    target_encoder = copy.deepcopy(_backbone(encoder))
    target_encoder.requires_grad_(False)
    target_encoder.eval()
    encoder.train()
    predictor.train()

    if init_checkpoint:
        load_weights(init_checkpoint, encoder, predictor, target_encoder)

    start_epoch = 0
    training_state = {}
    if load_model:
        encoder, predictor, target_encoder, _, _, start_epoch = load_checkpoint(
            r_path=load_path, encoder=encoder, predictor=predictor,
            target_encoder=target_encoder, opt=optimizer, scaler=scaler,
            training_state=training_state, model_config=cfgs_model, data_config=cfgs_data,
            mask_config=mask_config)
    optimizer_steps = training_state.get('optimizer_steps', start_epoch * updates_per_epoch)
    scheduler_steps = training_state.get('scheduler_steps', optimizer_steps)
    for _ in range(scheduler_steps):
        scheduler.step()
        wd_scheduler.step()
    if mask_collator is not None:
        for _ in range(start_epoch * ipe):
            mask_collator.step()
    ema_start, ema_end = cfgs_opt['ema']
    skip_batches = cfgs_meta.get('skip_batches', 0)
    save_every_freq = cfgs_meta.get('save_every_freq', -1)

    def save_checkpoint(epoch, path, loss):
        if rank != 0:
            return
        checkpoint = {
            'encoder': _backbone(encoder).state_dict(),
            'predictor': _backbone(predictor).state_dict(),
            'target_encoder': target_encoder.state_dict(),
            'opt': optimizer.state_dict(),
            'scaler': scaler.state_dict() if scaler is not None else None,
            'epoch': epoch, 'optimizer_steps': optimizer_steps,
            'scheduler_steps': scheduler_steps,
            'model_config': cfgs_model, 'mask_config': mask_config,
            'data_config': {'crop_size': crop_size, 'patch_size': patch_size,
                            'num_frames': num_frames, 'tubelet_size': tubelet_size},
            'loss': loss,
            'batch_size': batch_size, 'world_size': world_size, 'lr': cfgs_opt['lr']}
        temporary_path = path + '.tmp'
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)

    for epoch in range(start_epoch, num_epochs):
        unsupervised_sampler.set_epoch(epoch)
        loader = iter(unsupervised_loader)
        if epoch == start_epoch and skip_batches > 0:
            for _ in range(skip_batches):
                try:
                    next(loader)
                except StopIteration:
                    loader = iter(unsupervised_loader)
                    next(loader)
        loss_meter = AverageMeter()
        optimizer.zero_grad(set_to_none=True)
        for itr in range(ipe):
            itr_start_time = time.time()
            try:
                batch = next(loader)
            except StopIteration:
                loader = iter(unsupervised_loader)
                batch = next(loader)
            if progressive_masks:
                udata = batch
                masks_enc, masks_pred, mask_info = progressive_generator.generate(
                    batch_size=udata[0][0].shape[0], step=epoch * ipe + itr,
                    total_steps=total_mask_steps)
            else:
                udata, masks_enc, masks_pred = batch
                token_count = (num_frames // tubelet_size) * (crop_size // patch_size) ** 2
                actual_ratio = sum(m.shape[1] for m in masks_pred) / (len(masks_pred) * token_count)
                mask_info = {'mode': mask_type, 'target_ratio': -1.0, 'actual_ratio': actual_ratio}
            if len(masks_enc) != len(masks_pred) or not masks_enc:
                raise ValueError('Require a nonempty, aligned set of context and target masks')
            clips = torch.cat([clip.to(device, non_blocking=True) for clip in udata[0]], dim=0)
            masks_enc = [repeat_interleave_batch(m.to(device), batch_size, repeat=num_clips)
                         for m in masks_enc]
            masks_pred = [repeat_interleave_batch(m.to(device), batch_size, repeat=num_clips)
                          for m in masks_pred]
            group_start = (itr // gradient_accumulation_steps) * gradient_accumulation_steps
            group_size = min(gradient_accumulation_steps, ipe - group_start)
            should_update = (itr + 1) % gradient_accumulation_steps == 0 or itr + 1 == ipe

            def train_step():
                nonlocal optimizer_steps, scheduler_steps
                with ExitStack() as stack:
                    if world_size > 1 and not should_update:
                        stack.enter_context(encoder.no_sync())
                        stack.enter_context(predictor.no_sync())
                    autocast = torch.autocast(device_type=device.type, dtype=dtype) if mixed_precision else nullcontext()
                    with autocast:
                        with torch.no_grad():
                            h = target_encoder(clips)
                            h = F.layer_norm(h, (h.size(-1),))
                            h = apply_masks(h, masks_pred, concat=False)
                        z = encoder(clips, masks_enc)
                        z = predictor(z, h, masks_enc, masks_pred)
                        loss_jepa = sum((zi.float() - hi.float()).abs().pow(loss_exp).mean()
                                        / loss_exp for zi, hi in zip(z, h)) / len(h)
                        pstd = sum(torch.sqrt(zi.float().var(dim=1, unbiased=False) + 0.0001)
                                   for zi in z) / len(z)
                        loss_reg = F.relu(1.0 - pstd).mean()
                        loss = loss_jepa + reg_coeff * loss_reg
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError(f'Non-finite loss at epoch {epoch + 1}, iteration {itr}')
                    if scaler is not None:
                        scaler.scale(loss / group_size).backward()
                    else:
                        (loss / group_size).backward()
                enc_norm = pred_norm = 0.0
                if should_update:
                    new_lr = scheduler.step()
                    new_wd = wd_scheduler.step()
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    max_norm = clip_grad if clip_grad is not None else float('inf')
                    enc_norm = float(torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm))
                    pred_norm = float(torch.nn.utils.clip_grad_norm_(predictor.parameters(), max_norm))
                    if scaler is not None:
                        previous_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        updated = scaler.get_scale() >= previous_scale
                    else:
                        if not math.isfinite(enc_norm) or not math.isfinite(pred_norm):
                            raise FloatingPointError('Non-finite gradients')
                        optimizer.step()
                        updated = True
                    if updated:
                        momentum = ema_start + (ema_end - ema_start) * min(optimizer_steps / schedule_steps, 1.0)
                        with torch.no_grad():
                            for online, target in zip(_backbone(encoder).parameters(), target_encoder.parameters()):
                                target.mul_(momentum).add_(online.detach(), alpha=1.0 - momentum)
                        optimizer_steps += 1
                        scheduler_steps += 1
                    else:
                        scheduler._step -= 1
                        wd_scheduler._step -= 1
                        logger.warning('Skipped optimizer update due to non-finite scaled gradients')
                    optimizer.zero_grad(set_to_none=True)
                else:
                    new_lr = optimizer.param_groups[0]['lr']
                    new_wd = optimizer.param_groups[0]['weight_decay']
                return float(loss), float(loss_jepa), float(loss_reg), enc_norm, pred_norm, new_lr, new_wd

            result, gpu_time = gpu_timer(train_step, log_timings=should_update)
            loss, loss_jepa, loss_reg, enc_norm, pred_norm, new_lr, new_wd = result
            wall_time = (time.time() - itr_start_time) * 1000
            mean_loss = float(AllReduce.apply(torch.tensor(loss, device=device)))
            loss_meter.update(mean_loss)
            csv_logger.log(epoch + 1, itr, loss, loss_jepa, loss_reg,
                           enc_norm, pred_norm, gpu_time, wall_time,
                           mask_info['mode'], mask_info['target_ratio'], mask_info['actual_ratio'])
            if itr % 10 == 0 or itr + 1 == ipe:
                logger.info('[%d, %5d] loss %.4f | jepa %.4f reg %.4f | lr %.3e wd %.3e | updates %d | mask %s target %.3f actual %.3f',
                            epoch + 1, itr, loss_meter.avg, loss_jepa, loss_reg,
                            new_lr, new_wd, optimizer_steps, mask_info['mode'],
                            mask_info['target_ratio'], mask_info['actual_ratio'])
        save_checkpoint(epoch + 1, latest_path, loss_meter.avg)
        if save_every_freq > 0 and (epoch + 1) % save_every_freq == 0:
            save_checkpoint(epoch + 1, os.path.join(folder, f'{tag}-e{epoch + 1}.pth.tar'), loss_meter.avg)
        if world_size > 1:
            dist.barrier()
        logger.info('Epoch %d average loss %.4f', epoch + 1, loss_meter.avg)
