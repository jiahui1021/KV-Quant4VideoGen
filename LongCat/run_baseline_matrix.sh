#!/usr/bin/env bash
# LongCat baseline matrix: every method continues the same initial video.
#
#   CHECKPOINT_DIR=checkpoints/LongCat-Video INIT_VIDEO_PATH=results/longcat/init/0-0.mp4 \
#     PROMPT="A person walking through a sunlit forest" \
#     bash LongCat/run_baseline_matrix.sh
#
# Environment (default):
#   CHECKPOINT_DIR         required, the LongCat-Video checkpoint directory
#   INIT_VIDEO_PATH        required, the shared initial video (see README)
#   PROMPT                 prompt for continuation (uses run_long_t2v.py default if unset)
#   METHODS                methods to run (BF16 and the six baselines)
#   OUTPUT_ROOT            output root (results/longcat)
#   NUM_SEGMENTS           continuation segments (8)
#   NPROC_PER_NODE         GPUs for torchrun (1)
#   CONTEXT_PARALLEL_SIZE  context parallel size ($NPROC_PER_NODE)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

#########################################################
# Configuration
#########################################################
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to the LongCat checkpoint directory}"
: "${INIT_VIDEO_PATH:?Set INIT_VIDEO_PATH to the shared initial video}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/longcat}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
CONTEXT_PARALLEL_SIZE="${CONTEXT_PARALLEL_SIZE:-${NPROC_PER_NODE}}"
read -r -a METHODS <<< "${METHODS:-BF16 RTN_INT4 RTN_INT2 KIVI_INT4 KIVI_INT2 QUAROT_KV_INT4 QUAROT_KV_INT2}"

extra_args=()
[[ -n "${PROMPT:-}" ]] && extra_args+=(--prompt "${PROMPT}")

#########################################################
# Run methods
#########################################################
for method in "${METHODS[@]}"; do
  echo "===== LongCat ${method} ====="
  torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" LongCat/run_long_t2v.py \
    --workload 480p_long_gen \
    --context_parallel_size "${CONTEXT_PARALLEL_SIZE}" \
    --method "${method}" \
    --no_offload_kv_cache \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --init_video_path "${INIT_VIDEO_PATH}" \
    --num_segments "${NUM_SEGMENTS:-8}" \
    --output_dir "${OUTPUT_ROOT}/${method}" \
    ${extra_args[@]+"${extra_args[@]}"}
done
