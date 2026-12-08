# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import yaml


def resolve_visible_devices(devices):
    inherited = os.environ.get('CUDA_VISIBLE_DEVICES')
    available = None
    if inherited is not None:
        available = []
        for value in inherited.split(','):
            value = value.strip()
            if not value or value.startswith('-'):
                break
            available.append(value)
    resolved = []
    for device in devices:
        if device == 'cpu':
            resolved.append('')
            continue
        index = int(device.split(':')[1])
        if available is not None:
            if index >= len(available):
                raise ValueError(f'{device} is unavailable under CUDA_VISIBLE_DEVICES={inherited!r}')
            resolved.append(available[index])
        else:
            resolved.append(str(index))
    if len(set(resolved)) != len(resolved):
        raise ValueError('Each device must be listed only once')
    return resolved


def process_main(rank, fname, world_size, devices, visible_devices):
    device = devices[rank]
    os.environ['CUDA_VISIBLE_DEVICES'] = visible_devices[rank]
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['LOCAL_RANK'] = '0'
    from app.scaffold import main as app_main
    from src.utils.distributed import init_distributed
    import torch
    import torch.distributed as dist

    if device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError(f'CUDA device unavailable: {device}')

    with open(fname) as config_file:
        params = yaml.safe_load(config_file)
    folder = params['logging']['folder']
    os.makedirs(folder, exist_ok=True)
    if rank == 0:
        with open(os.path.join(folder, 'params-pretrain.yaml'), 'w') as config_file:
            yaml.safe_dump(params, config_file, sort_keys=False)
    try:
        init_distributed(rank_and_world_size=(rank, world_size))
        app_main(params['app'], args=params)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fname', default='configs/pretrain/vitb16_st_hypergraph.yaml',
                        help='training configuration')
    parser.add_argument('--devices', nargs='+', default=['cuda:0'],
                        help='local devices, e.g. cuda:0 cuda:1, or cpu')
    parser.add_argument('--port', type=int, default=37123, help='local distributed rendezvous port')
    args = parser.parse_args()
    for device in args.devices:
        if device != 'cpu' and not (device.startswith('cuda:') and device[5:].isdigit()):
            parser.error(f'Invalid device: {device}')
    if len(set(args.devices)) != len(args.devices):
        parser.error('Each device must be listed only once')
    if 'cpu' in args.devices and len(args.devices) != 1:
        parser.error('cpu cannot be mixed with CUDA devices')
    try:
        visible_devices = resolve_visible_devices(args.devices)
    except ValueError as exc:
        parser.error(str(exc))
    config_path = Path(args.fname).expanduser().resolve()
    if not config_path.is_file():
        parser.error(f'Configuration not found: {config_path}')
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(args.port)
    context = mp.get_context('spawn')
    processes = [context.Process(target=process_main,
                                args=(rank, str(config_path), len(args.devices), args.devices, visible_devices))
                 for rank in range(len(args.devices))]
    try:
        for process in processes:
            process.start()
        while any(process.is_alive() for process in processes):
            failed = [process for process in processes if process.exitcode not in (None, 0)]
            if failed:
                raise RuntimeError(f'Training worker exited with code {failed[0].exitcode}')
            time.sleep(0.1)
        failed = [process for process in processes if process.exitcode != 0]
        if failed:
            raise RuntimeError(f'Training worker exited with code {failed[0].exitcode}')
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join()


if __name__ == '__main__':
    main()
