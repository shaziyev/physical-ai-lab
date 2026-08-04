#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLAYGROUND="${PLAYGROUND:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "$PLAYGROUND/.." && pwd)/openpi}"
OPENPI_VENV="${OPENPI_VENV:-$HOME/.venvs/openpi-excavator}"
UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}"
export UV_PROJECT_ENVIRONMENT="$OPENPI_VENV"

cd "$OPENPI_ROOT"
"$UV_BIN" run --no-dev python \
    "$PLAYGROUND/models/mathscavator9000/student_vla_pi05/validate_openpi_pipeline.py" \
    --output "$PLAYGROUND/models/mathscavator9000/student_vla_pi05/eval/openpi_transform_smoke.json"
