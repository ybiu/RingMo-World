# I-JEPA / RingMoWorld representation training

This directory contains the representation-learning implementation used by the RingMoWorld experiments. It is kept as an external component because it has its own upstream license and dependency stack.

## Contents

- `src/models/vision_transformer.py` contains the ViT encoder and predictor modules.
- `src/models/decoupled_attention.py` contains the spatiotemporally decoupled self-attention blocks of the WR-Model encoder.
- `src/models/hypergraph.py` contains the hypergraph correlation module.
- `src/masks/multimodal.py` contains the progressive multi-modal mask collator.
- `src/datasets/videofolder.py` supplies multi-frame clips for stage 2.
- `src/train.py` is the distributed I-JEPA training entry point.
- `src/masks/` contains the block mask samplers.
- `src/datasets/` and `src/transforms.py` provide data loading and augmentation.
- `configs/ringmoworld_*.yaml` contains the RingMoWorld training configurations.
- `launch.py` and `pretrain*.sh` provide distributed launch templates.
- `tests/test_wr_modules.py` self-checks the decoupled attention and hypergraph modules.
- `tests/test_multimodal_masking.py` self-checks the progressive multi-modal masking.
- `tests/test_data_and_checkpoint.py` self-checks the clip data path and checkpoint compatibility.

## WR-Model encoder options

The encoder is selected through the `meta` section of a config:

| key | meaning |
|---|---|
| `decoupled` | use the spatiotemporally decoupled blocks (spatial MHA, temporal MHA, MLP) |
| `num_frames` | number of frames folded into the batch axis of a clip |
| `hypergraph` | append the hypergraph correlation module on top of the encoder output |
| `hypergraph_k` | nodes per hyperedge, i.e. `K` of the KNN search |
| `hypergraph_chunk_size` | query nodes handled at once when building the hyperedges |
| `stage` | `1` bypasses the temporal attention, `2` freezes the spatial attention and the MLP |

A clip is passed to the encoder as `[B, C, T, H, W]`; the frames are folded into the
batch axis so every frame is embedded identically, and the blocks reshape internally
for the temporal stage. With `num_frames: 1` the encoder is a plain ViT over single
images, which keeps the existing configurations unchanged.

## Progressive multi-modal masking

The `mask` section selects the masking strategy:

| key | meaning |
|---|---|
| `progressive` | enable the progressive multi-modal collator |
| `m_min`, `m_max` | bounds of the masking ratio `m(t)` |
| `p` | progression rate exponent of `m(t) = m_min + (m_max - m_min)·(t/T_max)^p` |
| `modes` | masking modes sampled uniformly at each step |

Three modes are available: `tube` masks a spatially contiguous region across all
frames, `causal` masks the future frames while keeping the past visible, and
`intermediate` masks interior frames so the content is interpolated from the
surrounding ones. Stage 1 uses `tube` alone; stage 2 uses all three. The collator
returns the context and target frame subsets, so frame-level modes fit the encoder,
which folds the frames of a clip into its batch axis.

`configs/ringmoworld_stage1_decoupled_8gpu.yaml` and
`configs/ringmoworld_stage2_decoupled_8gpu.yaml` are the two-stage pair: stage 1
learns spatial structure from static imagery with the temporal attention bypassed,
stage 2 freezes the spatial attention and the MLP and updates only the temporal
attention, the hypergraph correlation module and the predictor.

### Stage-2 clip data

`imagefolder` yields single images and therefore cannot serve the frame-level
modes (`causal`, `intermediate`). Stage 2 uses `image_folder: videofolder`, which
expects `root_path` to contain either unpacked frame directories or video files:

```
root_path/seq_0001/frame_0000.jpg ...   # frame directories
root_path/seq_0002.mp4 ...              # video files
```

`num_frames` must match `meta.num_frames`; the collator rejects a clip with a
different length instead of silently indexing beyond the time dimension. All
frames of a clip receive the same crop/flip parameters, so temporal attention
sees motion rather than augmentation. `data.sample_stride` controls the gap
between sampled frames.

### Checkpoint compatibility

`load_checkpoint` reports missing and ill-shaped tensors instead of silently
restarting from epoch 0. Plain I-JEPA block keys (`norm1`, `attn`, `norm2`) are
remapped onto the decoupled blocks (`norm_s`, `attn_s`, `norm_m`); the temporal
and hypergraph parameters remain newly initialised when absent from the warm
start. `tools/extract_ijepa.py` detects the architecture of a checkpoint and
refuses to extract features with a mismatched plain/decoupled encoder.

## Running

Edit `root_path`, `logging.folder`, GPU count, node count, and rendezvous settings in the selected YAML and shell script. The copied templates use placeholders for machine-specific paths.

Training is launched with the provided distributed scripts after setting the dataset and output paths.

The full 6M or 8-GPU configurations require the original training dataset and a multi-GPU environment. Checkpoints and datasets are not included in this repository.

Run the module self-check with:

```bash
python tests/test_wr_modules.py
python tests/test_multimodal_masking.py
python tests/test_data_and_checkpoint.py
```


