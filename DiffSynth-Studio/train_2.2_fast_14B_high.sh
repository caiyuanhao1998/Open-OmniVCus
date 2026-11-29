#!/usr/bin/env bash
(
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source examples/wanvideo/model_training/launch_14b.sh

wan_14b_launch train examples/wanvideo/model_training/train_vace_fast.py \
  --shard_model --expert high \
  --model_path models/OmniVCus/Wan2.2-OmniVCus-Fast-14B-high \
  --common_model_path models/OmniVCus/Wan2.1-OmniVCus-Fast-14B \
  --dataset_base_path ../VideoCus-Factory \
  --dataset_metadata_path ../VideoCus-Factory/T2V_data/train_csv/part_0_aug.csv \
  --learning_rate 1e-6 --gradient_accumulation_steps 1 --save_steps 64 --fp32_master_weights \
  --output_path models/train/Wan2.2-OmniVCus-Fast-14B-high \
  "$@"
)
