# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Progressive multi-modal masking for the WR-Model pre-training.

Implements the formulation of RingMo-World, Method section "Progressive
Multi-modal Masking".

Progressive masking schedules the difficulty of the prediction task over
training and is applied in both pre-training stages:

    m(t) = m_min + (m_max - m_min) * ( t / T_max ) ^ p

Multi-modal masking is introduced in the second stage. Three complementary
modes are uniformly sampled at each training step:

* ``tube``         -- masks a spatially contiguous region across all frames,
                      encouraging reconstruction of missing spatial detail
                      from temporal context.
* ``causal``       -- masks future frames while keeping past frames visible,
                      requiring the model to infer future dynamics from
                      history.
* ``intermediate`` -- masks selected intermediate frames, requiring the model
                      to interpolate missing content from the surrounding
                      frames.

The three modes target spatial reconstruction, future prediction, and frame
interpolation respectively.

The context and the target are expressed as (frame subset, patch indices) so
that frame-level modes fit the encoder, which folds the frames of a clip into
its batch axis. Every sample of a batch shares the same frame subset, so the
collated tensors keep a uniform length.
"""

import math
from multiprocessing import Value

import torch

from logging import getLogger

logger = getLogger()

MODES = ('tube', 'causal', 'intermediate')


def mask_ratio(step, total_steps, m_min, m_max, p=1.0):
    """Progressive masking ratio ``m(t)`` of the manuscript.

    :param step: current training step ``t``.
    :param total_steps: ``T_max``, the total number of training steps.
    :param m_min: minimum masking ratio.
    :param m_max: maximum masking ratio.
    :param p: progression rate exponent.
    :return: the masking ratio at ``step``, clamped to ``[m_min, m_max]``.
    """
    if total_steps <= 0:
        return float(m_max)
    progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
    return float(m_min + (m_max - m_min) * (progress ** p))


class ProgressiveMultiModalMaskCollator(object):
    """Collator producing context / target masks for spatiotemporal clips.

    The batch elements are clips shaped ``[C, T, H, W]``; single images shaped
    ``[C, H, W]`` are treated as one-frame clips.

    :param input_size: spatial size of a frame.
    :param patch_size: patch size of the encoder.
    :param num_frames: number of frames per clip.
    :param m_min: minimum masking ratio.
    :param m_max: maximum masking ratio.
    :param p: progression rate exponent of ``m(t)``.
    :param total_steps: ``T_max``; when ``None`` the ratio stays at ``m_min``.
    :param modes: masking modes to sample from. Stage 1 uses ``('tube',)``,
        stage 2 uses all three.
    :param min_keep: minimum number of patches kept in a context mask.
    """

    def __init__(
        self,
        input_size=(224, 224),
        patch_size=16,
        num_frames=1,
        m_min=0.15,
        m_max=0.85,
        p=1.0,
        total_steps=None,
        modes=MODES,
        min_keep=4,
    ):
        super().__init__()
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.patch_size = patch_size
        self.height = input_size[0] // patch_size
        self.width = input_size[1] // patch_size
        self.num_patches = self.height * self.width
        self.num_frames = int(num_frames)
        self.m_min = float(m_min)
        self.m_max = float(m_max)
        self.p = float(p)
        self.total_steps = total_steps
        self.modes = tuple(modes)
        self.min_keep = int(min_keep)
        if not self.modes:
            raise ValueError('at least one masking mode is required')
        for mode in self.modes:
            if mode not in MODES:
                raise ValueError(f'unknown masking mode {mode!r}')
        self._itr_counter = Value('i', -1)

    def step(self):
        """Advance the step counter and return the new value."""
        i = self._itr_counter
        with i.get_lock():
            i.value += 1
            v = i.value
        return v

    # ------------------------------------------------------------------ #
    # mode sampling
    # ------------------------------------------------------------------ #
    def sample_mode(self, generator):
        """Uniformly sample one masking mode."""
        idx = int(torch.randint(0, len(self.modes), (1,), generator=generator).item())
        return self.modes[idx]

    def _block(self, ratio, generator, aspect_ratio=(0.75, 1.5)):
        """Sample a spatially contiguous block covering about ``ratio`` of the frame.

        The block is grown from a random origin until it holds at least the
        requested number of patches, so the returned indices and their
        complement always partition the patch grid.
        """
        target = max(1, min(int(round(self.num_patches * ratio)), self.num_patches - 1))
        ar = aspect_ratio[0] + torch.rand(1, generator=generator).item() * (aspect_ratio[1] - aspect_ratio[0])
        h = max(1, min(int(round(math.sqrt(target * ar))), self.height))
        w = max(1, min(int(round(math.sqrt(target / ar))), self.width))
        # -- grow the block until it covers `target` patches
        while h * w < target and (h < self.height or w < self.width):
            if (w < self.width) and (h >= self.height or w <= h):
                w += 1
            else:
                h += 1
        top = int(torch.randint(0, self.height - h + 1, (1,), generator=generator).item())
        left = int(torch.randint(0, self.width - w + 1, (1,), generator=generator).item())
        mask = torch.zeros((self.height, self.width), dtype=torch.int32)
        mask[top:top + h, left:left + w] = 1
        # -- the rectangle is kept whole so the block stays contiguous
        return torch.nonzero(mask.flatten()).squeeze(-1)

    def _frame_subset(self, mode, ratio, generator):
        """Frames kept visible as context, and frames held out as targets."""
        T = self.num_frames
        if T <= 1:
            return list(range(T)), []
        if mode == 'causal':
            # -- keep the past visible, hold out the future
            n_future = max(1, min(int(round(T * ratio)), T - 1))
            split = T - n_future
            return list(range(split)), list(range(split, T))
        if mode == 'intermediate':
            # -- hold out interior frames, keep the first and the last
            n_mid = max(1, min(int(round(T * ratio)), T - 2)) if T > 2 else 0
            if n_mid == 0:
                return list(range(T)), []
            interior = list(range(1, T - 1))
            perm = torch.randperm(len(interior), generator=generator).tolist()
            held = sorted(interior[i] for i in perm[:n_mid])
            kept = [f for f in range(T) if f not in held]
            return kept, held
        # -- tube: every frame is visible, the mask is spatial
        return list(range(T)), []

    # ------------------------------------------------------------------ #
    # collate
    # ------------------------------------------------------------------ #
    def __call__(self, batch):
        """Build the context and target masks for one batch.

        :return: ``(collated_batch, masks_enc, masks_pred, frames_enc,
            frames_pred)`` where ``frames_enc`` / ``frames_pred`` are the frame
            indices the patch masks refer to.
        """
        collated = torch.utils.data.default_collate(batch)
        clips = collated[0] if isinstance(collated, (list, tuple)) else collated
        if clips.dim() == 4:
            # -- single images [B, C, H, W] become one-frame clips
            clips = clips.unsqueeze(2)
        seed = self.step()
        g = torch.Generator()
        g.manual_seed(seed)

        ratio = mask_ratio(seed, self.total_steps, self.m_min, self.m_max, self.p)
        mode = self.sample_mode(g)
        B = len(batch)

        frames_enc, frames_pred = self._frame_subset(mode, ratio, g)

        masks_enc, masks_pred = [], []
        for _ in range(B):
            if mode == 'tube':
                # -- the same spatial block on every frame, so the context keeps
                #    its complement and the target is the block itself
                block = self._block(ratio, g)
                complement = torch.ones(self.num_patches, dtype=torch.int32)
                complement[block] = 0
                ctx = torch.nonzero(complement).squeeze(-1)
                if len(ctx) < self.min_keep:
                    ctx = torch.arange(self.num_patches)
                masks_enc.append(ctx)
                masks_pred.append(block)
            else:
                # -- frame-level modes: the context sees every patch of the
                #    visible frames, the target is every patch of the held-out
                #    frames
                masks_enc.append(torch.arange(self.num_patches))
                masks_pred.append(torch.arange(self.num_patches))

        min_enc = min(len(m) for m in masks_enc)
        min_pred = min(len(m) for m in masks_pred)
        masks_enc = torch.stack([m[:min_enc] for m in masks_enc])
        masks_pred = torch.stack([m[:min_pred] for m in masks_pred])
        if mode == 'tube':
            # -- trimming would break the context / target partition, so keep the
            #    block of the smallest sample and re-derive its complement
            block = masks_pred[0]
            complement = torch.ones(self.num_patches, dtype=torch.int32)
            complement[block] = 0
            masks_enc = torch.stack([torch.nonzero(complement).squeeze(-1)] * B)

        frames_enc = torch.tensor(frames_enc, dtype=torch.long)
        frames_pred = torch.tensor(frames_pred, dtype=torch.long)
        logger.debug('mask mode=%s ratio=%.3f enc_frames=%s pred_frames=%s',
                     mode, ratio, frames_enc.tolist(), frames_pred.tolist())
        return [clips], [masks_enc], [masks_pred], frames_enc, frames_pred
