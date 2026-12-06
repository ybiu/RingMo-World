# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
# try:
#     # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
#     # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
#     # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
#     # --          TO EACH PROCESS
#     os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['SLURM_LOCALID']
#
# except Exception:
#     pass

# try:
#     local_rank = int(os.environ['LOCAL_RANK'])
#     os.environ['CUDA_VISIBLE_DEVICES'] = str(local_rank)
# except KeyError:
#     raise RuntimeError("LOCAL_RANK environment variable not set.")
# try:
#     rank = int(os.environ['RANK'])
#     local_rank = rank % torch.cuda.device_count()
#     os.environ['CUDA_VISIBLE_DEVICES'] = str(local_rank)
# except KeyError:
#     os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import copy
import logging
import sys
import yaml

import numpy as np

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.masks.multiblock import MaskCollator as MBMaskCollator
from src.masks.multimodal import ProgressiveMultiModalMaskCollator as PMMMaskCollator
from src.masks.utils import apply_masks
from src.utils.distributed import (
    init_distributed,
    AllReduce
)
from src.utils.logging import (
    CSVLogger,
    gpu_timer,
    grad_logger,
    AverageMeter)
from src.utils.tensors import repeat_interleave_batch
from src.datasets.imagenet1k import make_imagenet1k

from src.helper import (
    load_checkpoint,
    init_model,
    init_opt)
from src.transforms import make_transforms

# --
log_timings = True
log_freq = 10
checkpoint_freq = 1
# --

_GLOBAL_SEED = 0
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def main(args, resume_preempt=False):
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    use_bfloat16 = args['meta']['use_bfloat16']
    model_name = args['meta']['model_name']
    load_model = args['meta']['load_checkpoint'] or resume_preempt
    r_file = args['meta']['read_checkpoint']
    copy_data = args['meta']['copy_data']
    pred_depth = args['meta']['pred_depth']
    pred_emb_dim = args['meta']['pred_emb_dim']
    decoupled = args['meta'].get('decoupled', False)
    num_frames = args['meta'].get('num_frames', 1)
    hypergraph = args['meta'].get('hypergraph', False)
    hypergraph_k = args['meta'].get('hypergraph_k', 8)
    hypergraph_chunk_size = args['meta'].get('hypergraph_chunk_size', 4096)
    stage = args['meta'].get('stage', None)
    # if not torch.cuda.is_available():
    #     device = torch.device('cpu')
    # else:
    #     device = torch.device('cuda:0')
    #     torch.cuda.set_device(device)
    # world_size, rank = init_distributed()
    import torch.distributed as dist
    # 获取当前进程的 device
    local_rank = int(os.environ['LOCAL_RANK'])
    device = torch.device(f'cuda:{local_rank}')

    # 获取 world_size（总进程数）
    world_size = dist.get_world_size()
    # device = torch.device(f'cuda:{rank}')

    # -- DATA
    use_gaussian_blur = args['data']['use_gaussian_blur']
    use_horizontal_flip = args['data']['use_horizontal_flip']
    use_color_distortion = args['data']['use_color_distortion']
    color_jitter = args['data']['color_jitter_strength']
    # --
    batch_size = args['data']['batch_size']
    pin_mem = args['data']['pin_mem']
    num_workers = args['data']['num_workers']
    root_path = args['data']['root_path']
    image_folder = args['data']['image_folder']
    crop_size = args['data']['crop_size']
    crop_scale = args['data']['crop_scale']
    # --

    # -- MASK
    allow_overlap = args['mask']['allow_overlap']  # whether to allow overlap b/w context and target blocks
    patch_size = args['mask']['patch_size']  # patch-size for model training
    num_enc_masks = args['mask']['num_enc_masks']  # number of context blocks
    min_keep = args['mask']['min_keep']  # min number of patches in context block
    enc_mask_scale = args['mask']['enc_mask_scale']  # scale of context blocks
    num_pred_masks = args['mask']['num_pred_masks']  # number of target blocks
    pred_mask_scale = args['mask']['pred_mask_scale']  # scale of target blocks
    aspect_ratio = args['mask']['aspect_ratio']  # aspect ratio of target blocks
    # -- progressive multi-modal masking (Method, "Progressive Multi-modal Masking")
    progressive_masking = args['mask'].get('progressive', False)
    mask_m_min = args['mask'].get('m_min', 0.15)
    mask_m_max = args['mask'].get('m_max', 0.85)
    mask_p = args['mask'].get('p', 1.0)
    mask_modes = tuple(args['mask'].get('modes', ('tube', 'causal', 'intermediate')))
    # --

    # -- OPTIMIZATION
    ema = args['optimization']['ema']
    ipe_scale = args['optimization']['ipe_scale']  # scheduler scale factor (def: 1.0)
    wd = float(args['optimization']['weight_decay'])
    final_wd = float(args['optimization']['final_weight_decay'])
    num_epochs = args['optimization']['epochs']
    warmup = args['optimization']['warmup']
    start_lr = args['optimization']['start_lr']
    lr = args['optimization']['lr']
    final_lr = args['optimization']['final_lr']
    gradient_accumulation_steps = args['optimization']['gradient_accumulation_steps']

    # -- LOGGING
    folder = args['logging']['folder']
    tag = args['logging']['write_tag']

    dump = os.path.join(folder, 'params-ijepa.yaml')
    with open(dump, 'w') as f:
        yaml.dump(args, f)
    # ----------------------------------------------------------------------- #

    try:
        # mp.set_start_method('spawn')
        mp.set_start_method('forkserver', force=True)
    except Exception:
        pass

    # -- init torch distributed backend
    world_size, rank = init_distributed()
    logger.info(f'Initialized (rank/world-size) {rank}/{world_size}')
    if rank > 0:
        logger.setLevel(logging.ERROR)

    # -- log/checkpointing paths
    log_file = os.path.join(folder, f'{tag}_r{rank}.csv')
    save_path = os.path.join(folder, f'{tag}' + '-ep{epoch}.pth.tar')
    latest_path = os.path.join(folder, f'{tag}-latest.pth.tar')
    load_path = None
    if load_model:
        load_path = os.path.join(folder, r_file) if r_file is not None else latest_path

    # -- make csv_logger
    csv_logger = CSVLogger(log_file,
                           ('%d', 'epoch'),
                           ('%d', 'itr'),
                           ('%.5f', 'loss'),
                           ('%.5f', 'mask-A'),
                           ('%.5f', 'mask-B'),
                           ('%d', 'time (ms)'))

    # -- init model
    encoder, predictor = init_model(
        device=device,
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        model_name=model_name,
        decoupled=decoupled,
        num_frames=num_frames,
        hypergraph=hypergraph,
        hypergraph_k=hypergraph_k,
        hypergraph_chunk_size=hypergraph_chunk_size)
    if stage is not None and decoupled:
        encoder.set_stage(stage)
        logger.info(f'WR-Model stage {stage} selected')
    target_encoder = copy.deepcopy(encoder)

    # -- make data transforms
    if progressive_masking:
        mask_collator = PMMMaskCollator(
            input_size=crop_size,
            patch_size=patch_size,
            num_frames=num_frames,
            m_min=mask_m_min,
            m_max=mask_m_max,
            p=mask_p,
            total_steps=None,
            modes=mask_modes,
            min_keep=min_keep)
        logger.info('Progressive multi-modal masking enabled: modes=%s '
                    'm_min=%.3f m_max=%.3f p=%.2f', mask_modes, mask_m_min, mask_m_max, mask_p)
    else:
        mask_collator = MBMaskCollator(
            input_size=crop_size,
            patch_size=patch_size,
            pred_mask_scale=pred_mask_scale,
            enc_mask_scale=enc_mask_scale,
            aspect_ratio=aspect_ratio,
            nenc=num_enc_masks,
            npred=num_pred_masks,
            allow_overlap=allow_overlap,
            min_keep=min_keep)

    transform = make_transforms(
        crop_size=crop_size,
        crop_scale=crop_scale,
        gaussian_blur=use_gaussian_blur,
        horizontal_flip=use_horizontal_flip,
        color_distortion=use_color_distortion,
        color_jitter=color_jitter)

    # -- init data-loaders/samplers
    _, unsupervised_loader, unsupervised_sampler = make_imagenet1k(
        transform=transform,
        batch_size=batch_size,
        collator=mask_collator,
        pin_mem=pin_mem,
        training=True,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        copy_data=copy_data,
        drop_last=True,
        num_frames=num_frames,
        sample_stride=int(args['data'].get('sample_stride', 1)))
    ipe = len(unsupervised_loader)
    if progressive_masking:
        # -- T_max of the progressive schedule is only known once the loader
        #    length is available
        mask_collator.total_steps = int(ipe * num_epochs * ipe_scale)

    # -- init optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        iterations_per_epoch=ipe,
        warmup=warmup,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        use_bfloat16=use_bfloat16)
    encoder = DistributedDataParallel(encoder, static_graph=True)
    predictor = DistributedDataParallel(predictor, static_graph=True)
    target_encoder = DistributedDataParallel(target_encoder)
    for p in target_encoder.parameters():
        p.requires_grad = False

    # -- momentum schedule
    momentum_scheduler = (ema[0] + i * (ema[1] - ema[0]) / (ipe * num_epochs * ipe_scale)
                          for i in range(int(ipe * num_epochs * ipe_scale) + 1))

    start_epoch = 0
    # -- load training checkpoint
    if load_model:
        encoder, predictor, target_encoder, _, scaler, start_epoch = load_checkpoint(
            device=device,
            r_path=load_path,
            encoder=encoder,
            predictor=predictor,
            target_encoder=target_encoder,
            opt=optimizer,
            scaler=scaler)
        for _ in range(start_epoch * ipe):
            scheduler.step()
            wd_scheduler.step()
            next(momentum_scheduler)
            mask_collator.step()

    def save_checkpoint(epoch):
        save_dict = {
            'encoder': encoder.state_dict(),
            'predictor': predictor.state_dict(),
            'target_encoder': target_encoder.state_dict(),
            'opt': optimizer.state_dict(),
            'scaler': None if scaler is None else scaler.state_dict(),
            'epoch': epoch,
            'loss': loss_meter.avg,
            'batch_size': batch_size,
            'world_size': world_size,
            'lr': lr
        }
        if rank == 0:
            torch.save(save_dict, latest_path)
            #if epoch % checkpoint_freq == 0:
            torch.save(save_dict, save_path.format(epoch=f'{epoch}'))
            print(f"saved checkpoint at {save_path.format(epoch=f'{epoch}')}")

    # -- TRAINING LOOP
    for epoch in range(start_epoch, num_epochs):
        logger.info('Epoch %d' % (epoch + 1))

        # -- update distributed-data-loader epoch
        unsupervised_sampler.set_epoch(epoch)

        loss_meter = AverageMeter()
        maskA_meter = AverageMeter()
        maskB_meter = AverageMeter()
        time_meter = AverageMeter()

        optimizer.zero_grad()  # ADD FOR GRAD SUM
        for itr, batch in enumerate(unsupervised_loader):
            if progressive_masking:
                udata, masks_enc, masks_pred, frames_enc, frames_pred = batch
            else:
                udata, masks_enc, masks_pred = batch
                frames_enc = frames_pred = None

            def load_imgs():
                # -- unsupervised imgs
                imgs = udata[0].to(device, non_blocking=True)
                masks_1 = [u.to(device, non_blocking=True) for u in masks_enc]
                masks_2 = [u.to(device, non_blocking=True) for u in masks_pred]
                return (imgs, masks_1, masks_2)

            imgs, masks_enc, masks_pred = load_imgs()

            # -- the context and the target see different frame subsets under
            #    the frame-level masking modes
            if frames_enc is not None and imgs.dim() == 5:
                frames_enc = frames_enc.to(device, non_blocking=True)
                frames_pred = frames_pred.to(device, non_blocking=True)
                imgs_ctx = imgs.index_select(2, frames_enc)
                n_ctx = int(frames_enc.numel())
                if len(frames_pred) > 0:
                    imgs_tgt = imgs.index_select(2, frames_pred)
                    n_tgt = int(frames_pred.numel())
                else:
                    # -- tube has no held-out frames: the target is the same
                    #    frame set as the context, masked spatially
                    imgs_tgt = imgs_ctx
                    n_tgt = n_ctx
            else:
                imgs_ctx, imgs_tgt = imgs, imgs
                n_ctx = n_tgt = (imgs.shape[2] if imgs.dim() == 5 else 1)
                # -- a clip folds its T frames into the batch axis, so the masks
                #    applied outside the encoder are expanded over T as well
                if num_frames > 1 and imgs.dim() == 5:
                    masks_pred = [m.repeat_interleave(num_frames, dim=0) for m in masks_pred]
            maskA_meter.update(len(masks_enc[0][0]))
            maskB_meter.update(len(masks_pred[0][0]))

            def train_step():
                _new_lr = scheduler.step()
                _new_wd = wd_scheduler.step()

                # --

                def forward_target():
                    with torch.no_grad():
                        h = target_encoder(imgs_tgt, num_frames=n_tgt)
                        h = F.layer_norm(h, (h.size(-1),))  # normalize over feature-dim
                        B = len(h)
                        # -- the target encoder does not take masks, so the
                        #    target masks must be expanded over the held-out
                        #    frames here (the predictor expands them itself)
                        masks_tgt = masks_pred
                        if n_tgt > 1 and masks_pred[0].shape[0] * n_tgt == h.shape[0]:
                            masks_tgt = [m.repeat_interleave(n_tgt, dim=0)
                                         for m in masks_pred]
                        h = apply_masks(h, masks_tgt)
                        h = repeat_interleave_batch(h, B, repeat=len(masks_enc))
                        return h

                def forward_context():
                    z = encoder(imgs_ctx, masks_enc, num_frames=n_ctx)
                    z = predictor(z, masks_enc, masks_pred, num_frames=n_ctx)
                    return z

                def loss_fn(z, h):
                    loss = F.smooth_l1_loss(z, h)
                    loss = AllReduce.apply(loss)
                    return loss

                # Step 1. Forward
                with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bfloat16):
                    h = forward_target()
                    z = forward_context()
                    loss = loss_fn(z, h)

                #  Step 2. Backward & step
                if use_bfloat16:
                    scaler.scale(loss / gradient_accumulation_steps).backward()  # ADD FOR GRAD SUM
                    # scaler.step(optimizer)
                    # scaler.update()
                else:
                    (loss / gradient_accumulation_steps).backward()
                    # optimizer.step()                                                         # ADD FOR GRAD SUM
                if (itr + 1) % gradient_accumulation_steps == 0:
                    if use_bfloat16:
                        # scaler.unscale_(optimizer)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad()
                    grad_stats = grad_logger(encoder.named_parameters())
                    # optimizer.zero_grad()

                    # Step 3. momentum update of target encoder
                    with torch.no_grad():
                        m = next(momentum_scheduler)
                        for param_q, param_k in zip(encoder.parameters(), target_encoder.parameters()):
                            param_k.data.mul_(m).add_((1. - m) * param_q.detach().data)

                grad_stats = grad_logger(encoder.named_parameters())
                return float(loss), _new_lr, _new_wd, grad_stats

            if (itr + 1) % gradient_accumulation_steps == 0:
                (loss, _new_lr, _new_wd, grad_stats), etime = gpu_timer(train_step)
                loss_meter.update(loss)
                time_meter.update(etime)

                # -- Logging
                def log_stats():
                    csv_logger.log(epoch + 1, itr, loss, maskA_meter.val, maskB_meter.val, etime)
                    if (itr % log_freq == 0) or np.isnan(loss) or np.isinf(loss):
                        logger.info('[%d, %5d] loss: %.3f '
                                    'masks: %.1f %.1f '
                                    '[wd: %.2e] [lr: %.2e] '
                                    '[mem: %.2e] '
                                    '(%.1f ms)'
                                    % (epoch + 1, itr,
                                       loss_meter.avg,
                                       maskA_meter.avg,
                                       maskB_meter.avg,
                                       _new_wd,
                                       _new_lr,
                                       torch.cuda.max_memory_allocated() / 1024. ** 2,
                                       time_meter.avg))

                        if grad_stats is not None:
                            logger.info('[%d, %5d] grad_stats: [%.2e %.2e] (%.2e, %.2e)'
                                        % (epoch + 1, itr,
                                           grad_stats.first_layer,
                                           grad_stats.last_layer,
                                           grad_stats.min,
                                           grad_stats.max))

                log_stats()

                assert not np.isnan(loss), 'loss is nan'
            else:
                train_step()
        # -- Save Checkpoint after every epoch
        logger.info('avg. loss %.5f' % loss_meter.avg)
        save_checkpoint(epoch + 1)


if __name__ == "__main__":
    main()

