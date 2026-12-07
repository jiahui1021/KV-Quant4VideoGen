#!/usr/bin/env bash
# Self-Forcing paper efficiency & horizon launcher for RTN, KIVI, and QuaRot INT2/INT4.
#
#   bash Self-Forcing/scripts/paper_experiments/efficiency/run_efficiency.sh
#   METHODS="RTN_INT2 KIVI_INT2" MODE=efficiency bash Self-Forcing/scripts/paper_experiments/efficiency/run_efficiency.sh
#
# Environment (default):
#   METHODS              methods to run (six INT2/INT4 baselines)
#   MODE                 efficiency, horizon, or both (both)
#   FRAMES               pixel frames for efficiency runs, (frames+3)%12==0 (717)
#   HORIZON_FRAMES       max pixel frames for horizon bisection (3009)
#   MAX_PROMPTS          prompts per efficiency row (4)
#   OUTPUT_ROOT          output directory (results/self_forcing/efficiency)
#   CHECKPOINT_PATH      checkpoint (checkpoints/self_forcing_dmd.pt)
#   CONFIG_PATH          model config (Self-Forcing/third_party/Self-Forcing/configs/self_forcing_dmd.yaml)
#   DEFAULT_CONFIG_PATH  default config (Self-Forcing/third_party/Self-Forcing/configs/default_config.yaml)
#   PROMPT_PATH          prompts (Self-Forcing/prompts/moviegen_128.txt)
#   SEED, OVERWRITE=0, DRY_RUN=0, PYTHON_BIN
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."  # repository root: Wan weights load from wan_models/

#########################################################
# Configuration
#########################################################
PYTHON_BIN="${PYTHON_BIN:-python}"
MODE="${MODE:-${EFFICIENCY_MODE:-both}}"
FRAMES="${FRAMES:-717}"
HORIZON_FRAMES="${HORIZON_FRAMES:-3009}"
MAX_PROMPTS="${MAX_PROMPTS:-4}"
SEED="${SEED:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/self_forcing/efficiency}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-checkpoints/self_forcing_dmd.pt}"
CONFIG_PATH="${CONFIG_PATH:-Self-Forcing/third_party/Self-Forcing/configs/self_forcing_dmd.yaml}"
DEFAULT_CONFIG_PATH="${DEFAULT_CONFIG_PATH:-Self-Forcing/third_party/Self-Forcing/configs/default_config.yaml}"
PROMPT_PATH="${PROMPT_PATH:-Self-Forcing/prompts/moviegen_128.txt}"
ONLY="${ONLY:-}"
SKIP="${SKIP:-}"
OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"
read -r -a METHODS <<< "${METHODS:-RTN_INT2 RTN_INT4 KIVI_INT2 KIVI_INT4 QUAROT_KV_INT2 QUAROT_KV_INT4}"

die() { printf 'Error: %s\n' "$*" >&2; exit 2; }
need_arg() { (( $# >= 2 )) || die "missing value for $1"; }

while (( $# )); do
  case "$1" in
    --mode)           need_arg "$@"; MODE="$2"; shift 2 ;;
    --only)           need_arg "$@"; ONLY="$2"; shift 2 ;;
    --skip)           need_arg "$@"; SKIP="$2"; shift 2 ;;
    --output-root)    need_arg "$@"; OUTPUT_ROOT="$2"; shift 2 ;;
    --checkpoint)     need_arg "$@"; CHECKPOINT_PATH="$2"; shift 2 ;;
    --prompts)        need_arg "$@"; PROMPT_PATH="$2"; shift 2 ;;
    --config)         need_arg "$@"; CONFIG_PATH="$2"; shift 2 ;;
    --default-config) need_arg "$@"; DEFAULT_CONFIG_PATH="$2"; shift 2 ;;
    --frames)         need_arg "$@"; FRAMES="$2"; shift 2 ;;
    --horizon-frames) need_arg "$@"; HORIZON_FRAMES="$2"; shift 2 ;;
    --seed)           need_arg "$@"; SEED="$2"; shift 2 ;;
    --dry-run)        DRY_RUN=1; shift ;;
    --overwrite)      OVERWRITE=1; shift ;;
    -h|--help)        sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)                die "unknown option: $1" ;;
  esac
done

case "${MODE}" in efficiency|horizon|both) ;; *) die "MODE must be efficiency, horizon, or both" ;; esac
(( (FRAMES + 3) % 12 == 0 ))         || die "FRAMES must satisfy (FRAMES + 3) % 12 == 0"
(( (HORIZON_FRAMES + 3) % 12 == 0 )) || die "HORIZON_FRAMES must satisfy (HORIZON_FRAMES + 3) % 12 == 0"
LATENT_FRAMES=$(( (FRAMES + 3) / 4 ))

if (( ! DRY_RUN )); then
  [[ -f "${CHECKPOINT_PATH}" ]]     || die "checkpoint not found: ${CHECKPOINT_PATH}"
  [[ -f "${PROMPT_PATH}" ]]         || die "prompt file not found: ${PROMPT_PATH}"
  [[ -f "${CONFIG_PATH}" ]]         || die "config not found: ${CONFIG_PATH}"
  [[ -f "${DEFAULT_CONFIG_PATH}" ]] || die "default config not found: ${DEFAULT_CONFIG_PATH}"
  mkdir -p "${OUTPUT_ROOT}"
fi

selected() {
  [[ -n "${ONLY}" && ",${ONLY}," != *",$1,"* ]] && return 1
  [[ -n "${SKIP}" && ",${SKIP}," == *",$1,"* ]] && return 1
  return 0
}

run_cmd() {
  local label="$1"; shift
  printf '[%s] $' "${label}"; printf ' %q' "$@"; printf '\n'
  (( DRY_RUN )) && return 0
  "$@"
}

#########################################################
# 1. Efficiency benchmark
#########################################################
if [[ "${MODE}" == efficiency || "${MODE}" == both ]]; then
  for method in "${METHODS[@]}"; do
    selected "${method}" || continue
    out="${OUTPUT_ROOT}/${method}"
    [[ -f "${out}/efficiency.json" && "${OVERWRITE}" != 1 ]] && die "${method} already has efficiency.json (set OVERWRITE=1 or --overwrite)"
    run_cmd "${method}" "${PYTHON_BIN}" Self-Forcing/scripts/01_generate.py \
      --method "${method}" \
      --num-output-frames "${LATENT_FRAMES}" \
      --local-attn-size "${LATENT_FRAMES}" \
      --max-prompts "${MAX_PROMPTS}" \
      --seed "${SEED}" \
      --profile-quant-timing \
      --no-log-vram-trace \
      --config-path "${CONFIG_PATH}" \
      --default-config-path "${DEFAULT_CONFIG_PATH}" \
      --checkpoint-path "${CHECKPOINT_PATH}" \
      --prompt-path "${PROMPT_PATH}" \
      --results-root "${out}" \
      --efficiency-output "${out}/efficiency.json"
  done
fi

#########################################################
# 2. Max-horizon bisection
#########################################################
if [[ "${MODE}" == horizon || "${MODE}" == both ]]; then
  for method in "${METHODS[@]}"; do
    selected "${method}" || continue
    out="${OUTPUT_ROOT}/${method}"
    [[ -f "${out}/horizon.json" && "${OVERWRITE}" != 1 ]] && die "${method} already has horizon.json (set OVERWRITE=1 or --overwrite)"
    run_cmd "${method} horizon" \
      env PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
      "${PYTHON_BIN}" Self-Forcing/scripts/probe_horizon.py \
      --method "${method}" \
      --probe-frames "${HORIZON_FRAMES}" \
      --config-path "${CONFIG_PATH}" \
      --default-config-path "${DEFAULT_CONFIG_PATH}" \
      --checkpoint-path "${CHECKPOINT_PATH}" \
      --prompt-path "${PROMPT_PATH}" \
      --seed "${SEED}" \
      --output "${out}/horizon.json"
  done
fi
