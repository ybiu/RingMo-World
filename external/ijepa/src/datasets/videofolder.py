# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Clip dataset for the second pre-training stage of the WR-Model.

``ImageFolder`` yields single images, so it cannot feed the frame-level
masking modes (``causal`` / ``intermediate``) of the progressive multi-modal
collator. This dataset yields ``[C, T, H, W]`` clips instead.

Two on-disk layouts are accepted under ``root``::

    root/<sequence>/frame_0000.jpg ...    # unpacked frames
    root/<sequence>.mp4 ...               # video files

All frames of one clip share the same random transform parameters (crop and
flip), otherwise a random crop would move the scene between frames and the
temporal attention would learn the augmentation instead of motion.
"""

import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

_IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
_VIDEO_EXT = ('.mp4', '.avi', '.mov', '.mkv', '.webm')


def _list_clips(root):
    """Return ``(kind, path)`` for each clip found directly below ``root``."""
    clips = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path):
            frames = sorted(
                os.path.join(path, f) for f in os.listdir(path)
                if f.lower().endswith(_IMAGE_EXT)
            )
            if frames:
                clips.append(('frames', frames))
        elif name.lower().endswith(_VIDEO_EXT):
            clips.append(('video', path))
    if not clips:
        raise RuntimeError(
            'no clips under %r; expected frame directories or video files' % root)
    return clips


class VideoFolder(Dataset):
    """Sample ``num_frames`` frames from each clip and apply a shared transform.

    :param root: directory containing frame directories or video files.
    :param num_frames: ``T`` of the returned clip.
    :param transform: callable applied to each PIL frame.
    :param sample_stride: gap between consecutive sampled frames. Frames are
        sampled from a random start so every epoch sees a different window.
    """

    def __init__(self, root, num_frames=8, transform=None, sample_stride=1):
        super().__init__()
        self.root = root
        self.num_frames = int(num_frames)
        if self.num_frames < 1:
            raise ValueError('num_frames must be >= 1')
        self.sample_stride = int(sample_stride)
        if self.sample_stride < 1:
            raise ValueError('sample_stride must be >= 1')
        self.transform = transform
        self.clips = _list_clips(root)

    def __len__(self):
        return len(self.clips)

    @staticmethod
    def _pick_indices(length, num_frames, stride):
        """Pick ``num_frames`` indices inside ``length`` without going out of range."""
        if length < 1:
            raise RuntimeError('empty clip')
        need = (num_frames - 1) * stride + 1
        if length >= need:
            start = int(torch.randint(0, length - need + 1, (1,)).item())
        else:
            # -- short clip: sample with replacement rather than failing the epoch
            start = 0
        return [min(length - 1, start + i * stride) for i in range(num_frames)]

    def _read_frames(self, kind, source):
        if kind == 'frames':
            indices = self._pick_indices(len(source), self.num_frames, self.sample_stride)
            return [Image.open(source[i]).convert('RGB') for i in indices]

        import av  # -- optional dependency, only needed for video input

        with av.open(source) as container:
            stream = container.streams.video[0]
            count = stream.frames
            # -- some containers do not report a frame count; decode all once
            if not count or count <= 0:
                frames = [Image.fromarray(f.to_ndarray(format='rgb24'))
                          for f in container.decode(video=0)]
                count = len(frames)
            else:
                indices = set(self._pick_indices(count, self.num_frames, self.sample_stride))
                frames = [None] * count
                for i, f in enumerate(container.decode(video=0)):
                    if i in indices:
                        frames[i] = Image.fromarray(f.to_ndarray(format='rgb24'))
                frames = [f for f in frames if f is not None]
        # -- decoding may deliver fewer frames than the header claims
        while len(frames) < self.num_frames:
            frames.append(frames[-1] if frames else Image.new('RGB', (16, 16)))
        return frames[:self.num_frames]

    def __getitem__(self, index):
        kind, source = self.clips[index]
        frames = self._read_frames(kind, source)
        if self.transform is None:
            return torch.stack([torch.from_numpy(np.asarray(f).transpose(2, 0, 1).copy())
                                for f in frames])

        # -- reset both RNGs per frame so all frames get the same crop/flip;
        #    fork_rng restores the worker's global state when we leave the block
        py_state = random.getstate()
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
        with torch.random.fork_rng(devices=[]):
            out = []
            for frame in frames:
                random.seed(seed)
                torch.manual_seed(seed)
                out.append(self.transform(frame))
        random.setstate(py_state)
        return torch.stack(out, dim=1)  # [C, T, H, W]
