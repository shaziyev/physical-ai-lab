#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLAYGROUND="${PLAYGROUND:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
OPENPI_VENV="${OPENPI_VENV:-$HOME/.venvs/openpi-excavator}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}"

"$OPENPI_VENV/bin/python" \
    "$PLAYGROUND/models/mathscavator9000/student_vla_pi05/convert_clearance_to_lerobot.py" \
    --input \
    "$PLAYGROUND/datasets/mathscavator9000/work/multimodal_perception/student_vla_pi05_clearance_dagger100_rgb320x192_lidar64x512.hdf5" \
    --repo-id local/student_excavator_pi05_clearance_dagger100 \
    --split train
