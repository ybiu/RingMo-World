import math

import torch


class ProgressiveMaskGenerator:
    """Stateless curriculum masks, sampled once per training microbatch.

    Modes are selected uniformly. Spatial masks are constant over time;
    temporal masks cover complete tubelet slices. Integer rounding and the
    required context anchors can make actual_ratio differ from target_ratio.
    A one-step curriculum uses min_ratio.
    """

    MODES = ('tube', 'causal', 'intermediate')

    def __init__(self, crop_size, patch_size, num_frames, tubelet_size,
                 min_ratio=0.7, max_ratio=0.95, power=1.0, seed=0):
        def pair(value, name):
            values = (value, value) if isinstance(value, int) else value
            if not isinstance(values, (tuple, list)) or len(values) != 2:
                raise ValueError(f'{name} must be an integer or a pair of integers')
            if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in values):
                raise ValueError(f'{name} must contain positive integers')
            return values

        crop_h, crop_w = pair(crop_size, 'crop_size')
        patch_h, patch_w = pair(patch_size, 'patch_size')
        if crop_h % patch_h or crop_w % patch_w:
            raise ValueError('Crop dimensions must be divisible by patch dimensions')
        for name, value in (('num_frames', num_frames), ('tubelet_size', tubelet_size)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if num_frames % tubelet_size:
            raise ValueError('num_frames must be divisible by tubelet_size')
        if not all(math.isfinite(v) for v in (min_ratio, max_ratio, power)):
            raise ValueError('Curriculum parameters must be finite')
        if not 0 <= min_ratio <= max_ratio <= 1 or power <= 0:
            raise ValueError('Require 0 <= min_ratio <= max_ratio <= 1 and power > 0')
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError('seed must be an integer')

        self.height = crop_h // patch_h
        self.width = crop_w // patch_w
        self.duration = num_frames // tubelet_size
        self.spatial_tokens = self.height * self.width
        if self.duration < 3:
            raise ValueError('Three masking modes require at least three temporal tubelets')
        if self.spatial_tokens < 2:
            raise ValueError('Tube masking requires at least two spatial tokens')
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.power = float(power)
        self.seed = seed

    @staticmethod
    def _count(ratio, size, maximum):
        return min(maximum, max(1, int(math.floor(ratio * size + 0.5))))

    def _spatial_region(self, count, generator):
        # A compact rectangle with a partial last row is connected and has
        # exactly count cells; random transposition avoids a fixed orientation.
        transpose = bool(torch.randint(2, (), generator=generator).item())
        height, width = ((self.width, self.height) if transpose
                         else (self.height, self.width))
        aspect = 0.75 + torch.rand((), generator=generator).item() * (4 / 3 - 0.75)
        region_w = int(math.floor(math.sqrt(count * aspect) + 0.5))
        region_w = min(width, count, max(math.ceil(count / height), region_w))
        region_h = math.ceil(count / region_w)
        top = int(torch.randint(height - region_h + 1, (), generator=generator).item())
        left = int(torch.randint(width - region_w + 1, (), generator=generator).item())
        offsets = torch.arange(count)
        rows = top + torch.div(offsets, region_w, rounding_mode='floor')
        cols = left + offsets.remainder(region_w)
        region = torch.zeros((height, width), dtype=torch.bool)
        region[rows, cols] = True
        return region.t() if transpose else region

    def generate(self, batch_size, step, total_steps, mode=None):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if not isinstance(step, int) or isinstance(step, bool):
            raise ValueError('step must be an integer')
        if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps < 1:
            raise ValueError('total_steps must be a positive integer')
        if mode is not None and mode not in self.MODES:
            raise ValueError(f'Unknown masking mode: {mode}')

        step = min(max(step, 0), total_steps - 1)
        progress = step / max(total_steps - 1, 1)
        ratio = self.min_ratio + (self.max_ratio - self.min_ratio) * progress ** self.power
        generator = torch.Generator().manual_seed((self.seed + step) % (2 ** 63 - 1))
        sampled_mode = self.MODES[int(torch.randint(len(self.MODES), (), generator=generator).item())]
        mode = sampled_mode if mode is None else mode

        contexts, targets = [], []
        for _ in range(batch_size):
            if mode == 'tube':
                count = self._count(ratio, self.spatial_tokens, self.spatial_tokens - 1)
                target = self._spatial_region(count, generator).unsqueeze(0).expand(self.duration, -1, -1)
            else:
                maximum = self.duration - (2 if mode == 'intermediate' else 1)
                count = self._count(ratio, self.duration, maximum)
                start = (self.duration - count if mode == 'causal' else
                         int(torch.randint(1, self.duration - count, (), generator=generator).item()))
                target = torch.zeros((self.duration, self.height, self.width), dtype=torch.bool)
                target[start:start + count] = True
            target = target.reshape(-1)
            targets.append(torch.nonzero(target, as_tuple=False).flatten())
            contexts.append(torch.nonzero(~target, as_tuple=False).flatten())

        masks_enc = torch.stack(contexts)
        masks_pred = torch.stack(targets)
        info = {
            'mode': mode,
            'target_ratio': ratio,
            'actual_ratio': masks_pred.shape[1] / (self.duration * self.spatial_tokens),
        }
        return [masks_enc], [masks_pred], info
