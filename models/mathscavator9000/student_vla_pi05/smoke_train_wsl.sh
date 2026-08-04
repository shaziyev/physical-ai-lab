#!/usr/bin/env bash
# Run one real pi0.5 optimizer update through the final Phase-3 integration.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLAYGROUND="${PLAYGROUND:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "$PLAYGROUND/.." && pwd)/openpi}"
OPENPI_VENV="${OPENPI_VENV:-$HOME/.venvs/openpi-excavator}"
CONFIG_NAME="pi05_student_excavator_phase3_lora"
REPO_ID="${REPO_ID:-local/student_excavator_pi05_phase3_union525}"
ASSETS_BASE_DIR="${OPENPI_ASSETS_ROOT:-$OPENPI_ROOT/assets}"
ACCUM="${SMOKE_ACCUM:-4}"
MAX_BASELINE_VRAM_MIB="${MAX_BASELINE_VRAM_MIB:-4096}"
LOG_DIR="$PLAYGROUND/models/mathscavator9000/student_vla_pi05/logs"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/jax/openpi-excavator}"
export WANDB_MODE=disabled
export PYTHONPATH="$OPENPI_ROOT/src:$PLAYGROUND"
export OPENPI_GRAD_ACCUM="$ACCUM"
export OPENPI_DISABLE_CHECKPOINTS=1

[[ -x "$OPENPI_VENV/bin/python" ]] || {
    echo "Missing OpenPI Python environment: $OPENPI_VENV" >&2
    exit 2
}
[[ -f "$HF_LEROBOT_HOME/$REPO_ID/excavator_conversion.json" ]] || {
    echo "Missing converted Phase-3 dataset: $HF_LEROBOT_HOME/$REPO_ID" >&2
    exit 2
}
[[ -f "$ASSETS_BASE_DIR/$CONFIG_NAME/$REPO_ID/norm_stats.json" ]] || {
    echo "Missing Phase-3 normalization statistics under $ASSETS_BASE_DIR" >&2
    exit 2
}

GPU_USED_MIB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
GPU_TOTAL_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
(( GPU_TOTAL_MIB >= 30000 )) || {
    echo "pi0.5 LoRA needs a 32 GB-class GPU; detected ${GPU_TOTAL_MIB} MiB." >&2
    exit 3
}
if (( GPU_USED_MIB > MAX_BASELINE_VRAM_MIB )) && [[ "${ALLOW_HIGH_BASELINE_VRAM:-0}" != "1" ]]; then
    echo "GPU baseline ${GPU_USED_MIB} MiB exceeds the ${MAX_BASELINE_VRAM_MIB} MiB gate." >&2
    exit 4
fi

SMOKE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/physical-ai-lab-openpi-smoke.XXXXXX")"
cleanup() {
    case "$SMOKE_ROOT" in
        "${TMPDIR:-/tmp}"/physical-ai-lab-openpi-smoke.*)
            rm -rf -- "$SMOKE_ROOT"
            ;;
        *)
            echo "Refusing to remove unexpected smoke path: $SMOKE_ROOT" >&2
            ;;
    esac
}
trap cleanup EXIT

mkdir -p "$LOG_DIR"
TRAIN_LOG="$LOG_DIR/phase3_training_smoke.log"

echo "Phase-3 OpenPI training smoke"
echo "  config       $CONFIG_NAME"
echo "  dataset      $REPO_ID"
echo "  microbatch   1"
echo "  accumulation $ACCUM"
echo "  effective    $ACCUM"
echo "  checkpoints  disabled"

cd "$OPENPI_ROOT"
"$OPENPI_VENV/bin/python" \
    "$PLAYGROUND/models/mathscavator9000/student_vla_pi05/openpi_integration/train_accum.py" \
    "$CONFIG_NAME" \
    --exp-name phase3_training_smoke \
    --assets-base-dir "$ASSETS_BASE_DIR" \
    --checkpoint-base-dir "$SMOKE_ROOT/checkpoints" \
    --batch-size "$ACCUM" \
    --num-workers 0 \
    --num-train-steps 1 \
    --log-interval 1 \
    --overwrite 2>&1 | tee "$TRAIN_LOG"

grep -q "Step 0:" "$TRAIN_LOG" || {
    echo "Training process exited without completing optimizer step 0." >&2
    exit 5
}
echo "PASS: Phase-3 pi0.5 completed one accumulated optimizer update."
