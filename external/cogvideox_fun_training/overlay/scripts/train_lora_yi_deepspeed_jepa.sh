export MODEL_NAME="models/Diffusion_Transformer/CogVideoX-Fun-V1.1-2b-InP"
export DATASET_NAME="datasets/ERA_Dataset/"
export DATASET_META_NAME="datasets/ERA_Dataset/meta_train_info_with_jepa.json"
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

# ---------------------------------------------------------------------------
# ERA LoRA 训练（I-JEPA 条件 + 三专家）
#
#   scripts/train_lora.py           3072 文本 + 1024 I-JEPA 拼成 4096 维条件
#   meta_train_info_with_jepa.json  每条样本带 jepa_path
#   --num_experts=3                 SOSB / DOSB / DODB 三个 LoRA 专家
#   --rank=256 --network_alpha=128
#
# 与 train_lora_yi_deepspeed_one.sh 的差异：train_batch_size 2 vs 8、
# learning_rate 1e-04 vs 1e-05、--resume_from_checkpoint "latest" vs 无。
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
  --image_sample_size=640 \
  --video_sample_size=256 \
  --token_sample_size=512 \
  --video_sample_stride=3 \
  --video_sample_n_frames=49 \
  --train_batch_size=2 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1e-04 \
  --seed=42 \
  --output_dir="output_dir_jepa" \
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
  --save_state \
  --resume_from_checkpoint="latest" \
  --num_experts=3 \
  --rank=256 \
  --network_alpha=128