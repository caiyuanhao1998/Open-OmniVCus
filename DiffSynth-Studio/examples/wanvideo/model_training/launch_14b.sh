wan_14b_launch() {
  local mode=$1
  shift
  local arg
  for arg in "$@"; do
    if [[ "$arg" == --shard_model ]]; then
      python "$@"
      return
    fi
  done
  if [[ "$mode" == train ]]; then
    accelerate launch --config_file examples/wanvideo/model_training/full/accelerate_config_14B.yaml "$@"
  else
    torchrun --standalone --nproc_per_node=8 "$@"
  fi
}
