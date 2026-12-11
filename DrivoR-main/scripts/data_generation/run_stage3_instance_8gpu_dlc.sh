#!/usr/bin/env bash
# Stage-3 instance texts (planning-relevant items, GT-selected, Qwen-Drive colour/type, one label per sentence);
# adapted from run_stage2_focus_8gpu_dlc.sh.
#   pilot : bash $0      (defaults: 8 ranks x 15 scenes, one scene per log, train + test, audit sheets for all)
#   full  : SCENES_PER_RANK=0 ONE_SCENE_PER_LOG=0 RENDER_PER_RANK=20 DATA_SPLITS=train,val,test OUTPUT_DIR=... bash $0
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-run}"
if [[ $# -gt 1 || ! "$MODE" =~ ^(run|--dry-run)$ ]]; then
    echo "Usage: bash $0 [--dry-run]" >&2; exit 2
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"          # number of GPUs used
PROCS_PER_GPU="${PROCS_PER_GPU:-1}"            # independent batch-1 workers per GPU
SCENES_PER_RANK="${SCENES_PER_RANK:-15}"      # pilot: 8 x 15 = 120 scenes per split (navtest has ~18 logs per rank)
RENDER_PER_RANK="${RENDER_PER_RANK:-15}"
ONE_SCENE_PER_LOG="${ONE_SCENE_PER_LOG:-1}"    # 1: pilot diversity (one scene per log); 0: every scene
SEED="${SEED:-3407}"
DATA_SPLITS="${DATA_SPLITS:-train,test}"
DATA_ROOT="${DATA_ROOT:-/mnt/zhaozc_workspace/project/LQH/DrivoR-main-copy/dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/stage3_instance_pilot}"
QWEN_ENV_ROOT="${QWEN_ENV_ROOT:-/mnt/zhaozc_workspace/envs/mot_vega}"
DRIVOR_ENV_ROOT="${DRIVOR_ENV_ROOT:-/mnt/zhaozc_workspace/envs/drivorpython}"
TRAIN_METRIC_CACHE="${TRAIN_METRIC_CACHE:-/mnt/zhaozc_workspace/official_DrivoR_clean/data_runtime/official_metric_cache_navtrain_20261005/metric_cache}"
TEST_METRIC_CACHE="${TEST_METRIC_CACHE:-/mnt/zhaozc_workspace/official_DrivoR_clean/data_runtime/drivor_official_navtest_full_cache_20261007/metric_cache}"
PROMPT_FILE="$REPO_ROOT/scripts/data_generation/prompts/stage3_instance_attributes_v1.txt"
for value in "$SCENES_PER_RANK" "$RENDER_PER_RANK" "$SEED"; do
    [[ "$value" =~ ^[0-9]+$ ]] || { echo "Counts/seed must be nonnegative integers" >&2; exit 2; }
done
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ && "$PROCS_PER_GPU" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$ONE_SCENE_PER_LOG" =~ ^[01]$ ]] || { echo "ONE_SCENE_PER_LOG must be 0 or 1" >&2; exit 2; }
if [[ "$SCENES_PER_RANK" == 0 && "$ONE_SCENE_PER_LOG" == 1 ]]; then
    echo "SCENES_PER_RANK=0 (full shard) needs ONE_SCENE_PER_LOG=0" >&2; exit 2
fi
pilot_args=()
if [[ "$ONE_SCENE_PER_LOG" == 1 ]]; then pilot_args=(--one-scene-per-log); fi
WORLD_SIZE_TOTAL=$((NPROC_PER_NODE * PROCS_PER_GPU))
[[ "$DATA_SPLITS" =~ ^(train|val|test)(,(train|val|test))*$ ]] || { echo "Use DATA_SPLITS=train,val,test or a subset" >&2; exit 2; }
IFS=, read -r -a partitions <<< "$DATA_SPLITS"
for cache in "$TRAIN_METRIC_CACHE" "$TEST_METRIC_CACHE"; do
    [[ -d "$cache/metadata" ]] || { echo "Missing metric cache metadata: $cache" >&2; exit 1; }
done
cd "$REPO_ROOT"
if [[ "$MODE" != --dry-run ]]; then
    set +u
    source /usr/local/PPU_SDK/envsetup.sh
    source "$QWEN_ENV_ROOT/bin/activate"
    set -u
    export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
    export HF_HOME="${HF_HOME:-$REPO_ROOT/.cache/huggingface}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/drivor_stage3_instance_mpl}"
    export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$DATA_ROOT/maps}"
    export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
    mkdir -p "$HF_HOME"
    [[ -d "$NUPLAN_MAPS_ROOT" ]] || { echo "Missing nuPlan maps: $NUPLAN_MAPS_ROOT" >&2; exit 1; }
    "$QWEN_ENV_ROOT/bin/python" -c 'import sys,torch; n=int(sys.argv[1]); assert torch.cuda.is_available() and torch.cuda.device_count()>=n, f"Need {n} visible devices, found {torch.cuda.device_count()}"' "$NPROC_PER_NODE"
fi
for partition in "${partitions[@]}"; do
    command=("$QWEN_ENV_ROOT/bin/python" -m torch.distributed.run --standalone --nnodes=1
        "--nproc_per_node=$WORLD_SIZE_TOTAL" "--log-dir=$OUTPUT_DIR/$partition/launcher_logs" --tee=3
        scripts/data_generation/stage3_instance/worker.py --output "$OUTPUT_DIR" --partition "$partition"
        --data-root "$DATA_ROOT" --scenes "$SCENES_PER_RANK" --seed "$SEED" --gpus "$NPROC_PER_NODE"
        --prompt "$PROMPT_FILE" --train-metric-cache "$TRAIN_METRIC_CACHE" --test-metric-cache "$TEST_METRIC_CACHE"
        --render "$RENDER_PER_RANK" "${pilot_args[@]}"
        --drivor-python "$DRIVOR_ENV_ROOT/bin/python" --qwen-python "$QWEN_ENV_ROOT/bin/python")
    merge=("$DRIVOR_ENV_ROOT/bin/python" -B scripts/data_generation/stage3_instance/merge.py
        --output "$OUTPUT_DIR" --partition "$partition" --world-size "$WORLD_SIZE_TOTAL")
    if [[ "$MODE" == --dry-run ]]; then
        printf '%q ' "${command[@]}"; printf '\n'
        printf '%q ' "${merge[@]}"; printf '\n'
    else
        "${command[@]}"
        "${merge[@]}"
    fi
done
