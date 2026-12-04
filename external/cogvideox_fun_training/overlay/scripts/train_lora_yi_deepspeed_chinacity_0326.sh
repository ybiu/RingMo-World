export MODEL_NAME="models/Diffusion_Transformer/CogVideoX-Fun-V1.1-2b-InP"
export DATASET_NAME="datasets/chinacity_512/"
export DATASET_META_NAME="datasets/chinacity_512/meta_train_info.json"
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

# 纯文本条件的城市扩张 LoRA 训练（scripts/train_lora_raw.py，4096 维纯文本 prompt_embeds）。
# I-JEPA 条件版本见同目录 train_lora_yi_deepspeed_chinacity_0326_jepa.sh。

# When train model with multi machines, use "--config_file accelerate.yaml" instead of "--mixed_precision='bf16'".
accelerate launch --use_deepspeed --deepspeed_config_file config/zero_stage2_config.json --deepspeed_multinode_launcher standard scripts/train_lora_raw.py \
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
  --save_state \
  --resume_from_checkpoint="latest"