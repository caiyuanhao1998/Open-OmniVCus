#!/usr/bin/env bash
(
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source examples/wanvideo/model_training/launch_14b.sh

# depth -- all parts - 14B 2.2
wan_14b_launch infer examples/wanvideo/model_training/validate_full/Wan2.2-VACE-Fun-A14B_tensor_parallel_all.py \
  --ckpt_high models/OmniVCus/Wan2.2-OmniVCus-14B-high/epoch-0.safetensors \
  --ckpt_low  models/OmniVCus/Wan2.2-OmniVCus-14B-low/epoch-0.safetensors \
  --test_dir data/examples/omnivcus/depth/ \
  --num_frames 49 \
  --out_dir results_video/OmniVCus/depth/14B_2.2/ \
  --seed 0 \
  "$@"


# mask -- all parts - 14B 2.2
wan_14b_launch infer examples/wanvideo/model_training/validate_full/Wan2.2-VACE-Fun-A14B_tensor_parallel_all.py \
  --ckpt_high models/OmniVCus/Wan2.2-OmniVCus-14B-high/epoch-0.safetensors \
  --ckpt_low  models/OmniVCus/Wan2.2-OmniVCus-14B-low/epoch-0.safetensors \
  --test_dir data/examples/omnivcus/mask/ \
  --num_frames 49 \
  --out_dir results_video/OmniVCus/mask/14B_2.2/ \
  --seed 0 \
  "$@"
)
