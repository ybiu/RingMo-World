# CogVideoX-Fun LoRA 训练代码（I-JEPA 条件注入 + 三专家 LoRA）

本目录是**叠加层（overlay）**，不是可独立运行的包：它必须覆盖到一个
**旧版 `cogvideox/` 布局**的 CogVideoX-Fun 检出上才能工作。

---

## 1. 上游版本

仓库里所有训练与推理脚本都 import `cogvideox.models.*` /
`cogvideox.pipeline.pipeline_cogvideox_inpaint` / `CogVideoX_Fun_Pipeline_Inpaint`，
并调用 `CogVideoXTransformer3DModel.from_pretrained_2d(...)`。这些只在**改名之前**的上游存在：

- `aigc-apps/VideoX-Fun` 的 `e1e7145c87`（2025-03-26）把 `cogvideox/` 改成了 `videox_fun/`；
- 改名后 `from_pretrained_2d` 已不存在，`create_network` 也把 `add_lora_in_attn_temporal`
  吞进 `**kwargs` 且不转发。

```bash
git clone https://github.com/aigc-apps/VideoX-Fun.git /path/to/VideoX-Fun
cd /path/to/VideoX-Fun
git checkout 6c39567168        # 2024-12-16，"Update V1.5"
```

## 2. 安装

```bash
COGVIDEOX_FUN_ROOT=/path/to/VideoX-Fun
cp -r external/cogvideox_fun_training/overlay/* "$COGVIDEOX_FUN_ROOT/"
```

| overlay 文件 | 覆盖的上游文件 | 说明 |
|---|---|---|
| `overlay/scripts/train_lora.py` | `scripts/train_lora.py` | 主训练脚本：I-JEPA 条件注入 + 三专家 LoRA + 按 `start_idx` 取条件帧 |
| `overlay/scripts/train_lora_raw.py` | `scripts/train_lora_raw.py` | 纯文本条件版（无 I-JEPA、无专家） |
| `overlay/cogvideox/utils/lora_experts.py` | 新增 | `MultiExpertLoRA` + `inspect_lora_checkpoint` |
| `overlay/cogvideox/data/dataset_image_video.py` | `cogvideox/data/dataset_image_video.py` | 读 `jepa_path`（回退 `vjepa_path`）的 `.npy`，透传 `regime` 与 `start_idx` |
| `overlay/cogvideox/data/dataset_image_video_raw.py` | 新增 | `train_lora_raw.py` 的 dataset 依赖 |
| `overlay/scripts/train_lora_yi_deepspeed_*.sh` | 新增 | 五个启动脚本，见第 5 节 |

`variants/` 下的历史版本仅供对照，不用于训练。

三个 diff 可独立审阅本 overlay 相对上游的改动：

| diff | 相对基准 | 内容 |
|---|---|---|
| `train_lora.vjepa.diff` | 上游 `6c39567168` | 全部改动（I-JEPA 条件 + 专家 + 修复） |
| `train_lora.experts.diff` | legacy vjepa align 版 | 只看「加专家」这一段 |
| `dataset.regime.diff` | 无 regime 透传的 dataset | dataset 新增的 `sample["regime"]` 两行 |

## 3. I-JEPA（WR-Model）条件注入

`overlay/scripts/train_lora.py`：

```python
_jepa_all = batch['jepa_values'].to(latents.device)      # [Bv, T, 196, 1024]
_start    = batch['start_idx'].to(_jepa_all.device)      # [Bv]，clip 首帧在源视频里的下标
if int(_start.max()) >= _jepa_all.shape[1]: raise ValueError(...)
_ar = torch.arange(_jepa_all.shape[0], device=_jepa_all.device)
jepa_features = _jepa_all[_ar, _start]                   # 逐样本取自己的条件帧 → [Bv, 196, 1024]
# tile（classifier-free guidance 复制）时按 text 的 batch 对齐
_bv, _bt = jepa_features.size(0), text_features.size(0)
if _bv != _bt:
    assert _bt % _bv == 0, f"batch 不一致: text {_bt} vs jepa {_bv}"
    jepa_features = jepa_features.repeat(_bt // _bv, 1, 1)
jepa_features = F.pad(jepa_features, (0, 0, 0, 30), "constant", 0)  # 196 → 226 token
jepa_features = jepa_features.to(dtype=torch.bfloat16)
text_features = text_features[:, :, :3072]              # T5 4096 维截到 3072
prompt_embeds = torch.cat([text_features, jepa_features], dim=-1)   # [B, 226, 4096]
```

要点：

- **逐样本取帧必须写 `[arange(Bv), _start]`**，不能写 `[:, _start]` —— 后者在 NumPy/PyTorch
  里是叉乘（shape `[Bv, Bv, 196, 1024]`），不是每条样本取自己那一帧。
- **特征被硬编码 pad 到 226 token**，与 `--tokenizer_max_length` 无关。文本侧 token 数必须同为 226，
  否则 `torch.cat(dim=-1)` 会因 token 数不等而 RuntimeError。该参数默认值即 226。
- 特征形状 `[T, 196, 1024]`：crop_size 448 / patch_size 16 = 28 → 28×28 = 784 → 2×2 平均池化
  → 14×14 = 196；1024 是 `vit_large` 的 embed_dim。

数据集侧（`overlay/cogvideox/data/dataset_image_video.py`）：

- 特征路径优先读 `jepa_path`，回退 `vjepa_path`（旧清单使用的键名）。
- 读 `.npy` 后把 `start_idx` 一并返回；collate 保留完整时间维，按 batch 内最大 T 补零后 stack，
  并逐样本校验 `start_idx < T_i`，越界直接报错。
- 特征必须覆盖 clip 可能取到的全部起始帧。用 `tools/extract_ijepa.py` 提取时不要限制
  `--max-frames`，否则长视频的 clip 起点会超出特征覆盖范围。

## 4. 三专家 LoRA（MultiExpertLoRA）

`overlay/cogvideox/utils/lora_experts.py`：把 N 个 `LoRAModule` 网络叠在同一批 Linear 上，
`set_active(i)` 把其余专家的 `multiplier` 置 0；`save_weights` / `load_weights` 用 `expertN.` 键前缀。

`overlay/scripts/train_lora.py` 里的三处：

| 位置 | 内容 |
|---|---|
| `--num_experts` | 默认 1；1 = 单一共享适配器，3 = SOSB/DOSB/DODB 各一 |
| `n_experts = max(1, int(args.num_experts))` | `>1` 时构造 `MultiExpertLoRA` |
| collate | 把 `regime` 字符串映射成 `{"SOSB":0,"DOSB":1,"DODB":2}` 的 tensor |
| 训练循环 | `torch.bincount(_reg).argmax()` → `set_active(min(k, n_experts-1))` |

训练侧按 batch 多数派分派专家；推理侧按 motion index 或目录名逐序列分派
（`scripts/inference/motion_router.py`、`scripts/inference/run_prediction.py`）。

## 5. 启动脚本

| 脚本 | 训练脚本 | 数据集 / meta | 输出 |
|---|---|---|---|
| `…_chinacity_0326.sh` | `train_lora_raw.py`（纯文本条件） | `datasets/chinacity_512/` + `meta_train_info.json` | `output_dir_chinacity_0326` |
| `…_chinacity_0326_jepa.sh` | `train_lora.py`（I-JEPA 条件） | `datasets/chinacity_512/` + `meta_train_info_with_jepa.json` | `output_dir_chinacity_0326` |
| `…_jepa.sh` | `train_lora.py` | `datasets/ERA_Dataset/` + `meta_train_info_with_jepa.json` | `output_dir_jepa` |
| `…_one.sh` | `train_lora.py` | 同上 | `output_dir_one` |
| `…_sat.sh` | `train_lora.py` | `datasets/OOTB_videos_v4/` + `meta_train_info_with_jepa.json` | `output_dir_sat_1220` |

共同点：`CogVideoX-Fun-V1.1-2b-InP`、`accelerate launch --use_deepspeed` +
`config/zero_stage2_config.json`、`--num_train_epochs=100 --checkpointing_steps=50
--mixed_precision=bf16 --gradient_checkpointing --low_vram --train_mode=inpaint`、
`--num_experts=3 --rank=256 --network_alpha=128`。

`jepa.sh` 与 `one.sh` 的差异：`train_batch_size` 2 vs 8、`learning_rate` 1e-04 vs 1e-05、
`--resume_from_checkpoint "latest"` vs 无。

**meta 必须带 `jepa_path`。** 设 `RINGMOWORLD_ROOT` 指向本仓库根时，脚本会在启动前跑
`tools/check_jepa_meta.py` 预检 meta 与特征形状；未设则跳过预检。

## 6. 推理侧 I-JEPA 条件

上游 `encode_prompt(max_sequence_length=226)` 产出的是纯文本 4096 维嵌入，而训练喂的是
3072 文本 + 1024 I-JEPA 的 4096 维 —— 形状相同，因此推理侧必须显式注入，见
`scripts/inference/ijepa_cond.py` 与 `scripts/inference/run_prediction.py --ijepa-feat-dir`。

## 7. LoRA 加载校验

`MultiExpertLoRA.load_weights` 用 `strict=False`，且单专家 ckpt 传给 `--num_experts 3`
时会静默加载 0 个键（`lora_up` 零初始化 ⇒ 输出严格等于基座）。因此
`scripts/inference/run_prediction.py` 在加载后会校验实际加载的键数与非零 `lora_up` 模块数，
并从 ckpt 的 `lora_down.weight.shape[0]` / `*.alpha` 反推 rank / alpha，显式传入不一致时直接报错。

## 8. 许可

overlay 文件基于 CogVideoX-Fun / VideoX-Fun（Alibaba PAI，Apache 2.0）修改。
