#!/usr/bin/env bash
(
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source examples/wanvideo/model_training/launch_14b.sh

wan_14b_launch infer examples/wanvideo/model_training/validate_full/Wan-VACE-Fast-14B.py \
  --shard_model \
  --model_path models/OmniVCus/Wan2.1-OmniVCus-Fast-14B \
  --out_dir results_video/OmniVCus/14B_2.1_fast \
  "$@"
)
