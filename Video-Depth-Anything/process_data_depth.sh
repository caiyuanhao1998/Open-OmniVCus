#!/usr/bin/env bash

(
  PART_ID=0
  if [ "${1:-}" = "--part_id" ]; then
    PART_ID="$2"
  fi

  worker_pids=()
  for gpu in {0..7}; do
    python process_data_depth.py -G "$gpu" -N 8 -k "$((gpu + 1))" \
      --input_json "../VideoCus-Factory/T2V_data/json_files/part_${PART_ID}.json" \
      --video_root ../VideoCus-Factory/T2V_data/VIDGEN-1M_unzip \
      --save_root ../VideoCus-Factory/T2V_data/label &
    worker_pids+=("$!")
  done

  failed=0
  for gpu in "${!worker_pids[@]}"; do
    wait "${worker_pids[gpu]}" || {
      status=$?
      printf 'Part %s worker %d (GPU %d) failed with exit code %d.\n' \
        "$PART_ID" "$((gpu + 1))" "$gpu" "$status" >&2
      failed=1
    }
  done
  exit "$failed"
)
