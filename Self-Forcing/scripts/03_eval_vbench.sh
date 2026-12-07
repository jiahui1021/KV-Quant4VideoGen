#!/usr/bin/env bash
# Evaluate a generated Self-Forcing video directory with VBench.
#
#   bash Self-Forcing/scripts/03_eval_vbench.sh <METHOD> [VIDEOS_DIR] [PROMPT_FILE] [OUT_DIR] [FINAL_JSON]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/../results/self_forcing}"
METHOD="${1:?usage: 03_eval_vbench.sh <METHOD> [VIDEOS_DIR] [PROMPT_FILE] [OUT_DIR] [FINAL_JSON]}"
VIDEOS_DIR="${2:-${RUN_ROOT}/videos/${METHOD}}"
PROMPT_FILE="${3:-${ROOT_DIR}/prompts/moviegen_128.txt}"
OUT_DIR="${4:-${RUN_ROOT}/metrics/vbench_${METHOD}}"
FINAL_JSON="${5:-${RUN_ROOT}/metrics/vbench_${METHOD}.json}"
MASTER_PORT="${MASTER_PORT:-$((15000 + ($$ % 20000)))}"

VBENCH_EVAL="${ROOT_DIR}/third_party/VBench/evaluate.py"
if [[ ! -f "${VBENCH_EVAL}" ]]; then
  echo "VBench not found at ${VBENCH_EVAL}. Run: bash Self-Forcing/scripts/setup_vbench.sh" >&2
  exit 1
fi
if [[ ! -d "${VIDEOS_DIR}" ]]; then
  echo "Video directory not found: ${VIDEOS_DIR}" >&2
  exit 1
fi
VIDEOS_DIR="$(cd "${VIDEOS_DIR}" && pwd -P)"

mkdir -p "${OUT_DIR}" "$(dirname "${FINAL_JSON}")"
export MASTER_PORT
echo "Using MASTER_PORT=${MASTER_PORT}"

PROMPT_MAP_JSON="${OUT_DIR}/prompt_map.json"
"${PYTHON_BIN}" - "${VIDEOS_DIR}" "${PROMPT_FILE}" "${PROMPT_MAP_JSON}" <<'PY'
import json
import re
import sys
from pathlib import Path

videos_dir = Path(sys.argv[1]).resolve()
prompt_file = Path(sys.argv[2])
out_json = Path(sys.argv[3])

prompts = [x.rstrip("\n") for x in prompt_file.read_text(encoding="utf-8").splitlines()]
mapping = {}
for p in sorted(videos_dir.glob("prompt_*_seed_*.mp4")):
    m = re.search(r"prompt_(\d+)_seed_", p.name)
    if not m:
        continue
    idx = int(m.group(1))
    if idx < len(prompts):
        mapping[str(p)] = prompts[idx]
if not mapping:
    raise SystemExit(f"No matching prompt_*_seed_*.mp4 videos found in {videos_dir}")
out_json.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"prompt_map_size={len(mapping)}")
PY

"${PYTHON_BIN}" "${VBENCH_EVAL}" \
  --videos_path "${VIDEOS_DIR}" \
  --mode custom_input \
  --prompt_file "${PROMPT_MAP_JSON}" \
  --dimension background_consistency imaging_quality subject_consistency aesthetic_quality \
  --output_path "${OUT_DIR}"

"${PYTHON_BIN}" - "${OUT_DIR}" "${FINAL_JSON}" <<'PY'
import shutil
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
final_json = Path(sys.argv[2])
matches = sorted(out_dir.glob("*_eval_results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
if not matches:
    raise SystemExit(f"VBench produced no *_eval_results.json in {out_dir}")
shutil.copyfile(matches[0], final_json)
print(f"Saved {final_json}")
PY
