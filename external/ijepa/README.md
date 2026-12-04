# I-JEPA / RingMoWorld representation training

This directory contains the representation-learning implementation used by the RingMoWorld experiments. It is kept as an external component because it has its own upstream license and dependency stack.

## Contents

- `src/models/vision_transformer.py` contains the ViT encoder and predictor modules.
- `src/train.py` is the distributed I-JEPA training entry point.
- `src/masks/` contains the block mask samplers.
- `src/datasets/` and `src/transforms.py` provide data loading and augmentation.
- `configs/ringmoworld_*.yaml` contains the RingMoWorld training configurations.
- `launch.py` and `pretrain*.sh` provide distributed launch templates.

## Running

Edit `root_path`, `logging.folder`, GPU count, node count, and rendezvous settings in the selected YAML and shell script. The copied templates use placeholders for machine-specific paths.

Training is launched with the provided distributed scripts after setting the dataset and output paths.

The full 6M or 8-GPU configurations require the original training dataset and a multi-GPU environment. Checkpoints and datasets are not included in this repository.



