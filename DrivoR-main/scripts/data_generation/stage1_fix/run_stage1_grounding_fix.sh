#!/usr/bin/env bash
# Stage-1 grounding-label fix (CPU, single machine). Reads the merged stage-1 output, writes a NEW
# directory; nothing under BUNDLE is modified. Texts are unchanged.
#   LIMIT=200 OUTPUT=.../stage1_grounding_fix_trial bash $0     # trial on 200 scenes
#   bash $0                                                     # full run (add RESUME=1 to continue)
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_ROOT="${ENV_ROOT:-/mnt/zhaozc_workspace/envs/drivorpython}"
BUNDLE="${BUNDLE:-$REPO_ROOT/outputs/stage1_navtrain_8gpu_full}"
OUTPUT="${OUTPUT:-$REPO_ROOT/outputs/stage1_grounding_fix_v1}"
WORKERS="${WORKERS:-8}"
LIMIT="${LIMIT:-0}"
RESUME="${RESUME:-0}"
# Absolute paths: the script below runs from scripts/data_generation.
BUNDLE="$(realpath -m -- "$BUNDLE")"
OUTPUT="$(realpath -m -- "$OUTPUT")"
[[ -f "$BUNDLE/training_index.jsonl" && -f "$BUNDLE/scene_text.json" ]] || { echo "Not a merged stage-1 output: $BUNDLE" >&2; exit 1; }
set +u; source "$ENV_ROOT/bin/activate"; set -u
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
args=(--bundle "$BUNDLE" --output "$OUTPUT" --workers "$WORKERS" --limit "$LIMIT")
[[ "$RESUME" == 1 ]] && args+=(--resume)
cd "$REPO_ROOT/scripts/data_generation"
exec python stage1_fix/fix_stage1_grounding.py "${args[@]}"
