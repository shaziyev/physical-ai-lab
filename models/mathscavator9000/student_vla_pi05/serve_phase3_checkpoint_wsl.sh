#!/usr/bin/env bash
# Serve one Phase 3 checkpoint. Resolves the step from the run directory first,
# then the _preserved directory -- step 17,000 only exists in the latter,
# because keep_period=5000 prunes it and it was copied out mid-run.
set -euo pipefail

if (( $# != 2 )); then
    echo "usage: serve_phase3_checkpoint_wsl.sh STEP PORT" >&2
    exit 2
fi

STEP="$1"
PORT="$2"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLAYGROUND="${PLAYGROUND:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "$PLAYGROUND/.." && pwd)/openpi}"
OPENPI_VENV="${OPENPI_VENV:-$HOME/.venvs/openpi-excavator}"
UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"
CONFIG_NAME="pi05_student_excavator_phase3_lora"
REPO_ID="local/student_excavator_pi05_phase3_union525"
EXP_NAME="student_phase3_union525_from_base"

LOCAL_DIR="$PLAYGROUND/models/mathscavator9000/student_vla_pi05/checkpoints/phase3_step_$STEP"
RUN_DIR="$OPENPI_ROOT/checkpoints/$CONFIG_NAME/$EXP_NAME/$STEP"
PRESERVED_DIR="$OPENPI_ROOT/checkpoints/$CONFIG_NAME/${EXP_NAME}_preserved/$STEP"

if [[ -f "$LOCAL_DIR/params/_METADATA" ]]; then
    CHECKPOINT_DIR="$LOCAL_DIR"
elif [[ -f "$RUN_DIR/_CHECKPOINT_METADATA" ]]; then
    CHECKPOINT_DIR="$RUN_DIR"
elif [[ -f "$PRESERVED_DIR/_CHECKPOINT_METADATA" ]]; then
    CHECKPOINT_DIR="$PRESERVED_DIR"
else
    echo "No deployable checkpoint for step $STEP in:" >&2
    echo "  $LOCAL_DIR" >&2
    echo "  $RUN_DIR" >&2
    echo "  $PRESERVED_DIR" >&2
    exit 2
fi
echo "serving step $STEP from $CHECKPOINT_DIR" >&2

export UV_PROJECT_ENVIRONMENT="$OPENPI_VENV"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/jax/openpi-excavator}"
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

cd "$OPENPI_ROOT"
exec "$UV_BIN" run --no-dev scripts/serve_policy.py \
    --port "$PORT" \
    policy:checkpoint \
    --policy.config "$CONFIG_NAME" \
    --policy.dir "$CHECKPOINT_DIR"
