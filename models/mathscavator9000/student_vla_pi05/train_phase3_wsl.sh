#!/usr/bin/env bash
# Phase 3: fresh pi0.5-base run on the 525-episode union with gradient
# accumulation.
#
# Runs the repository-owned accumulation entry point without modifying
# OpenPI's trainer.
#
# MICROBATCH is what fits on the card; EFFECTIVE_BATCH is what the optimizer
# sees. OPENPI_GRAD_ACCUM = EFFECTIVE_BATCH / MICROBATCH microbatches are
# backpropagated and summed before one update. The selected run used
# microbatch 1 because XLA reported about 17.9 GiB of activation memory.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLAYGROUND="${PLAYGROUND:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "$PLAYGROUND/.." && pwd)/openpi}"
OPENPI_VENV="${OPENPI_VENV:-$HOME/.venvs/openpi-excavator}"
UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"
CONFIG_NAME="pi05_student_excavator_phase3_lora"
REPO_ID="local/student_excavator_pi05_phase3_union525"
EXP_NAME="${EXP_NAME:-student_phase3_union525_from_base}"
MICROBATCH="${MICROBATCH:-1}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-4}"
TRAIN_FRAMES=125000
MAX_BASELINE_VRAM_MIB="${MAX_BASELINE_VRAM_MIB:-4096}"

if (( EFFECTIVE_BATCH % MICROBATCH != 0 )); then
    echo "EFFECTIVE_BATCH=$EFFECTIVE_BATCH must be divisible by MICROBATCH=$MICROBATCH" >&2
    exit 2
fi
ACCUM=$(( EFFECTIVE_BATCH / MICROBATCH ))
# Default to the config's own step count rather than recomputing it from
# EPOCHS. Deriving it here gave 19,531 while the config said 20,000, so the run
# would have stopped 469 steps short of the LR schedule's floor and never
# written the 20,000 checkpoint the retention grid expects.
STEPS="${STEPS:-20000}"
ACTUAL_EPOCHS=$(awk -v s="$STEPS" -v b="$EFFECTIVE_BATCH" -v f="$TRAIN_FRAMES" \
    'BEGIN{printf "%.2f", s*b/f}')

export UV_PROJECT_ENVIRONMENT="$OPENPI_VENV"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/jax/openpi-excavator}"
export WANDB_MODE=disabled
export PYTHONPATH="$PLAYGROUND:$OPENPI_ROOT/src"
export OPENPI_GRAD_ACCUM="$ACCUM"

# The converted dataset must be the 1:1 one. An earlier attempt duplicated the
# critical window into extra LeRobot episodes; training on that would silently
# change the epoch count and the emphasis.
MANIFEST="$HF_LEROBOT_HOME/$REPO_ID/excavator_conversion.json"
[[ -f "$MANIFEST" ]] || { echo "Missing converted dataset: $MANIFEST" >&2; exit 2; }
readarray -t CONTRACT < <(
    "$OPENPI_VENV/bin/python" - "$MANIFEST" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
print(m["num_source_episodes"])
print(m["num_converted_episodes"])
print(m["num_unique_frames"])
print(m["state_dim"])
print(m["weighted_to_unique_ratio"])
PY
)
[[ "${CONTRACT[0]}" == "500" && "${CONTRACT[1]}" == "500" ]] || {
    echo "Expected 500 source and 500 converted episodes, got ${CONTRACT[0]}/${CONTRACT[1]}" >&2
    exit 2
}
[[ "${CONTRACT[2]}" == "125000" && "${CONTRACT[3]}" == "21" ]] || {
    echo "Unexpected frame/state contract: ${CONTRACT[2]} frames, ${CONTRACT[3]}-D" >&2
    exit 2
}
[[ "${CONTRACT[4]}" == "1.0" ]] || {
    echo "Dataset is duplicated (ratio ${CONTRACT[4]}); expected 1:1" >&2
    exit 2
}

STATS="$OPENPI_ROOT/assets/$CONFIG_NAME/$REPO_ID/norm_stats.json"
[[ -f "$STATS" ]] || { echo "Missing norm stats: $STATS" >&2; exit 2; }

GPU_USED_MIB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
GPU_TOTAL_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
(( GPU_TOTAL_MIB >= 30000 )) || { echo "A 32 GB-class GPU is required; found ${GPU_TOTAL_MIB} MiB." >&2; exit 3; }
(( GPU_USED_MIB <= MAX_BASELINE_VRAM_MIB )) || {
    echo "GPU baseline ${GPU_USED_MIB} MiB exceeds the ${MAX_BASELINE_VRAM_MIB} MiB gate." >&2
    exit 4
}

CHECKPOINT_DIR="$OPENPI_ROOT/checkpoints/$CONFIG_NAME/$EXP_NAME"
if [[ -e "$CHECKPOINT_DIR" && "${ALLOW_RESUME:-0}" != "1" ]]; then
    echo "Checkpoint directory already exists: $CHECKPOINT_DIR" >&2
    echo "Set ALLOW_RESUME=1 to resume it." >&2
    exit 5
fi

cat <<EOF
Phase 3 training
  config            $CONFIG_NAME
  dataset           $REPO_ID  (500 episodes, 125,000 frames, 1:1)
  init              pi0.5 base (fresh, not a fine-tune chain)
  microbatch        $MICROBATCH
  grad accumulation $ACCUM
  effective batch   $EFFECTIVE_BATCH
  epochs            $ACTUAL_EPOCHS
  optimizer steps   $STEPS
  samples           $(( STEPS * EFFECTIVE_BATCH ))
  ema_decay         off (does not fit alongside accumulation)
EOF

cd "$OPENPI_ROOT"
exec "$UV_BIN" run --no-dev python "$PLAYGROUND/models/mathscavator9000/student_vla_pi05/openpi_integration/train_accum.py" \
    "$CONFIG_NAME" \
    --exp-name "$EXP_NAME" \
    --batch-size "$EFFECTIVE_BATCH" \
    --num-train-steps "$STEPS" \
    ${ALLOW_RESUME:+--resume}
