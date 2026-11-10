#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# < 3 )); then
  echo 'Usage: bash run_deepspeed.sh GPU_IDS STAGE ZERO_STAGE [PREV_CHECKPOINT] [RESUME_FROM] [CONFIG]'
  exit 2
fi
gpu_ids=$1
stage=$2
zero_stage=$3
[[ "$stage" =~ ^[123]$ ]] || { echo 'Stage must be 1, 2 or 3'; exit 2; }
case "$zero_stage" in stage2|stage3|stage3_no_offload) ;; *) echo 'Invalid ZeRO stage'; exit 2;; esac
args=(--stage "$stage" --zero_stage "$zero_stage" --config "${6:-config/llm_avatar_rvq_config.yaml}")
[[ -z "${4:-}" ]] || args+=(--prev_checkpoint "$4")
[[ -z "${5:-}" ]] || args+=(--resume_from "$5")
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec deepspeed --include "localhost:$gpu_ids" train_deepspeed.py "${args[@]}"
