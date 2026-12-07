#!/usr/bin/env bash
# Run a 717-frame (180 latent frames) Forcing-KV video on Self-Forcing and/or Causal-Forcing.
# Each run writes efficiency/compression_ratio_<prompt_index>.json.
#
#   bash Forcing-KV/scripts/run_sf_cf_717.sh
#   bash Forcing-KV/scripts/run_sf_cf_717.sh --only sf --prompt-index 0
#
# Environment (default):
#   FORCING_KV_PRETRAINED_ROOT  directory containing Wan2.1-T2V-1.3B/ (wan_models)
#   SF_CHECKPOINT_PATH          Self-Forcing checkpoint (checkpoints/self_forcing_dmd.pt)
#   CF_CHECKPOINT_PATH          Causal-Forcing checkpoint (checkpoints/causal_forcing/chunkwise/causal_forcing.pt)
#   OUTPUT_ROOT                 output root (results/forcing_kv/sf_cf_717)
#   ONLY                        sf, cf, or both (both)
#   PROMPT_INDEX, SEED, DRY_RUN=0, PYTHON_BIN
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
FORCING_KV_ROOT="${REPO_ROOT}/Forcing-KV"
cd "${REPO_ROOT}"

#########################################################
# Configuration
#########################################################
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || true)}"
PRETRAINED_ROOT="${FORCING_KV_PRETRAINED_ROOT:-${REPO_ROOT}/wan_models}"
SF_CHECKPOINT_PATH="${SF_CHECKPOINT_PATH:-${REPO_ROOT}/checkpoints/self_forcing_dmd.pt}"
CF_CHECKPOINT_PATH="${CF_CHECKPOINT_PATH:-${REPO_ROOT}/checkpoints/causal_forcing/chunkwise/causal_forcing.pt}"
SF_CONFIG_PATH="${SF_CONFIG_PATH:-${FORCING_KV_ROOT}/configs/forcing-kv/forcingkv_self_forcing_inference.yaml}"
CF_CONFIG_PATH="${CF_CONFIG_PATH:-${FORCING_KV_ROOT}/configs/forcing-kv/forcingkv_causal_forcing_inference.yaml}"
SF_PROMPTS_PATH="${SF_PROMPTS_PATH:-${FORCING_KV_ROOT}/prompts/example_prompts.txt}"
CF_PROMPTS_PATH="${CF_PROMPTS_PATH:-${FORCING_KV_ROOT}/prompts/example_prompts.txt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/results/forcing_kv/sf_cf_717}"
ONLY="${ONLY:-both}"
PROMPT_INDEX="${PROMPT_INDEX:-0}"
SEED="${SEED:-0}"
DRY_RUN="${DRY_RUN:-0}"

die() { printf 'Error: %s\n' "$*" >&2; exit 2; }
need_arg() { (( $# >= 2 )) || die "missing value for $1"; }

while (( $# )); do
  case "$1" in
    --only)         need_arg "$@"; ONLY="$2"; shift 2 ;;
    --output-root)  need_arg "$@"; OUTPUT_ROOT="$2"; shift 2 ;;
    --prompt-index) need_arg "$@"; PROMPT_INDEX="$2"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help)      sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)              die "unknown option: $1" ;;
  esac
done

case "${ONLY}" in sf|cf|both) ;; *) die "--only must be sf, cf, or both" ;; esac
[[ -n "${PYTHON_BIN}" ]] || die "python/python3 not found; set PYTHON_BIN"

if [[ -d "${PRETRAINED_ROOT}" ]]; then
  PRETRAINED_ROOT="$(cd "${PRETRAINED_ROOT}" && pwd -P)"
fi
MODEL_NAME="${PRETRAINED_ROOT}/Wan2.1-T2V-1.3B"

if (( ! DRY_RUN )); then
  [[ -d "${MODEL_NAME}" ]] || die "Wan2.1-T2V-1.3B not found under FORCING_KV_PRETRAINED_ROOT=${PRETRAINED_ROOT}"
  if [[ "${ONLY}" == sf || "${ONLY}" == both ]]; then
    [[ -f "${SF_CHECKPOINT_PATH}" ]] || die "SF_CHECKPOINT_PATH not found: ${SF_CHECKPOINT_PATH}"
    [[ -f "${SF_CONFIG_PATH}" ]]     || die "SF_CONFIG_PATH not found: ${SF_CONFIG_PATH}"
    [[ -f "${SF_PROMPTS_PATH}" ]]    || die "SF_PROMPTS_PATH not found: ${SF_PROMPTS_PATH}"
  fi
  if [[ "${ONLY}" == cf || "${ONLY}" == both ]]; then
    [[ -f "${CF_CHECKPOINT_PATH}" ]] || die "CF_CHECKPOINT_PATH not found: ${CF_CHECKPOINT_PATH}"
    [[ -f "${CF_CONFIG_PATH}" ]]     || die "CF_CONFIG_PATH not found: ${CF_CONFIG_PATH}"
    [[ -f "${CF_PROMPTS_PATH}" ]]    || die "CF_PROMPTS_PATH not found: ${CF_PROMPTS_PATH}"
  fi
  mkdir -p "${OUTPUT_ROOT}"
  OUTPUT_ROOT="$(cd "${OUTPUT_ROOT}" && pwd -P)"
fi

#########################################################
# Run selected workloads
#########################################################
run_one() {
  local label="$1" config="$2" checkpoint="$3" prompts="$4"
  local output="${OUTPUT_ROOT}/${label}"
  local report="${output}/efficiency/compression_ratio_${PROMPT_INDEX}.json"
  local py_path="${FORCING_KV_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  local -a cmd=(
    env
    "PYTHONPATH=${py_path}"
    "FORCING_KV_PRETRAINED_ROOT=${PRETRAINED_ROOT}"
    "${PYTHON_BIN}" "${FORCING_KV_ROOT}/inference.py"
    --config_path "${config}"
    --checkpoint_path "${checkpoint}"
    --model_name "${MODEL_NAME}"
    --data_path "${prompts}"
    --output_folder "${output}"
    --num_output_frames 180
    --local_attn_size 180
    --num_samples 1
    --seed "${SEED}"
    --prompt_index "${PROMPT_INDEX}"
    --no-profile
  )
  printf '[%s] $' "${label}"; printf ' %q' "${cmd[@]}"; printf '\n'
  (( DRY_RUN )) && return 0
  "${cmd[@]}"
  "${PYTHON_BIN}" "${FORCING_KV_ROOT}/tools/forcing_kv_compression_ratio.py" --report "${report}"
}

if [[ "${ONLY}" == sf || "${ONLY}" == both ]]; then
  run_one self_forcing "${SF_CONFIG_PATH}" "${SF_CHECKPOINT_PATH}" "${SF_PROMPTS_PATH}"
fi
if [[ "${ONLY}" == cf || "${ONLY}" == both ]]; then
  run_one causal_forcing "${CF_CONFIG_PATH}" "${CF_CHECKPOINT_PATH}" "${CF_PROMPTS_PATH}"
fi
