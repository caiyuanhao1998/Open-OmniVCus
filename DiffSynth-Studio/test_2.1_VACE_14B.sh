#!/usr/bin/env bash
(
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source examples/wanvideo/model_training/launch_14b.sh


# Depth  -----  14B original
wan_14b_launch infer examples/wanvideo/model_training/validate_full/Wan2.1-VACE-14B_tensor_parallel.py \
  --input_txt data/examples/omnivcus/depth/33/33.txt \
  --ref_video data/examples/omnivcus/depth/33/33.mp4 \
  --ref_image data/examples/omnivcus/depth/33/33.png \
  --num_frames 49 \
  --out results_video/VACE/depth/14B_2.1/33.mp4 \
  --seed 0 \
  "$@"


# Mask  -----  14B original
wan_14b_launch infer examples/wanvideo/model_training/validate_full/Wan2.1-VACE-14B_tensor_parallel.py \
  --input_txt data/examples/omnivcus/mask/65/65.txt \
  --ref_video data/examples/omnivcus/mask/65/65.mp4 \
  --ref_image data/examples/omnivcus/mask/65/65.png \
  --num_frames 49 \
  --out results_video/VACE/mask/14B_2.1/65.mp4 \
  --seed 0 \
  "$@"
)
