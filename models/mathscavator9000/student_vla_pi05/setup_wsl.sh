#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLAYGROUND="${PLAYGROUND:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "$PLAYGROUND/.." && pwd)/openpi}"
OPENPI_VENV="${OPENPI_VENV:-$HOME/.venvs/openpi-excavator}"
UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"

python3 "$PLAYGROUND/models/mathscavator9000/student_vla_pi05/install_openpi_integration.py" \
    --openpi-root "$OPENPI_ROOT" \
    --overwrite-owned-files

cd "$OPENPI_ROOT"
export UV_PROJECT_ENVIRONMENT="$OPENPI_VENV"
export GIT_LFS_SKIP_SMUDGE=1
"$UV_BIN" sync --no-dev

"$OPENPI_VENV/bin/python" -c \
    'from openpi.training import config; print(config.get_config("pi05_student_excavator_phase3_lora").name)'
"$OPENPI_VENV/bin/python" -c \
    'import jax; print("JAX devices:", jax.devices())'
git rev-parse HEAD
echo "OpenPI Phase-3 excavator environment ready: $OPENPI_VENV"
