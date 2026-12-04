export MODEL_NAME="models/Diffusion_Transformer/CogVideoX-Fun-V1.1-2b-InP"
export DATASET_NAME="datasets/chinacity_512/"
export DATASET_META_NAME="datasets/chinacity_512/meta_train_info_with_jepa.json"
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

# ---------------------------------------------------------------------------
# 城市扩张 LoRA 训练（I-JEPA 条件 + 三专家）
#
#   scripts/train_lora.py           3072 文本 + 1024 I-JEPA 拼成 4096 维条件
#   meta_train_info_with_jepa.json  每条样本带 jepa_path
#   --tokenizer_max_length=226      文本侧 token 数必须与 I-JEPA 侧的 226 一致，
#                                   否则 torch.cat(dim=-1) 会因 token 数不等报错
#   --num_experts=3                 SOSB / DOSB / DODB 三个 LoRA 专家
#   --rank=256 --network_alpha=128
#
# 纯文本条件的对照版本见同目录 train_lora_yi_deepspeed_chinacity_0326.sh
# （走 train_lora_raw.py），两者训的是不同模型，不要混用权重与推理开关。
#
# 设 RINGMOWORLD_ROOT 指向本仓库根可在启动前预检 meta 与特征形状。
# ---------------------------------------------------------------------------

if [ -n "${RINGMOWORLD_ROOT:-}" ] && [ -f "$RINGMOWORLD_ROOT/tools/check_jepa_meta.py" ]; then
  python3 "$RINGMOWORLD_ROOT/tools/check_jepa_meta.py" \
      --meta "$DATASET_META_NAME" \
      --root "$DATASET_NAME" \
      --tokenizer-max-length 226 || exit 1
else
  echo "[提示] 未设置 RINGMOWORLD_ROOT，跳过 meta 预检。" >&2
fi

# When train model with multi machines, use "--config_file accelerate.yaml" instead of "--mixed_precision='bf16'".
accelerate launch --use_deepspeed --deepspeed_config_file config/zero_stage2_config.json --deepspeed_multinode_launcher standard scripts/train_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --image_sample_size=512 \
  --video_sample_size=256 \
  --token_sample_size=512 \
  --video_sample_stride=3 \
  --video_sample_n_frames=49 \
  --train_batch_size=8 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1e-04 \
  --seed=42 \
  --output_dir="output_dir_chinacity_0326" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=3e-2 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=0.05 \
  --random_hw_adapt \
  --training_with_video_token_length \
  --random_frame_crop \
  --enable_bucket \
  --use_deepspeed \
  --low_vram \
  --train_mode="inpaint" \
  --tokenizer_max_length=226 \
  --save_state \
  --resume_from_checkpoint="latest" \
  --num_experts=3 \
  --rank=256 \
  --network_alpha=128
