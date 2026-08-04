#!/usr/bin/env bash
# Drive the Phase 3 checkpoint screen from bash.
#
# Replaces the PowerShell orchestrator, which hung after the first checkpoint:
# the eval completed and wrote its JSON, but the loop never got past its
# Stop-Server step. Between $ErrorActionPreference=Stop, native-command stderr
# becoming terminating errors in PowerShell 5.1, and wsl.exe relay behaviour,
# it was not worth debugging when a plain loop does the same job.
#
# Server runs in WSL; Isaac runs on Windows via cmd.exe. Repository paths are
# resolved from this script and translated explicitly at the WSL boundary.
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
ISAAC="${ISAACLAB_BAT:-isaaclab.bat}"
ROOT_WINDOWS="$(cygpath -w "$ROOT")"
ROOT_WSL="$(MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu --exec wslpath -a "$ROOT_WINDOWS" | tr -d '\r')"
SERVER_SCRIPT="$ROOT_WSL/models/mathscavator9000/student_vla_pi05/serve_phase3_checkpoint_wsl.sh"
EVAL_DIR="$ROOT/models/mathscavator9000/student_vla_pi05/eval/phase3"
LOG_DIR="$ROOT/models/mathscavator9000/student_vla_pi05/logs/phase3_eval"
PORT=8000
N="${N:-20}"
HORIZON="${HORIZON:-8}"
SEED="${SEED:-211}"
STEPS="${STEPS:-10000 15000 17000 20000}"
# Output names carry no seed by default, so the original seed-211 screen keeps
# its filenames. Confirmation runs on a different scene seed must set TAG,
# otherwise they collide with those files and get skipped as "already done".
TAG="${TAG:-}"

mkdir -p "$EVAL_DIR" "$LOG_DIR"

stop_server() {
    MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- pkill -9 -f serve_policy.py >/dev/null 2>&1
    sleep 6
}

port_open() {
    python -c "
import socket, sys
s = socket.socket(); s.settimeout(2)
sys.exit(0 if s.connect_ex(('127.0.0.1', $PORT)) == 0 else 1)
" 2>/dev/null
}

for STEP in $STEPS; do
    OUT="$EVAL_DIR/phase3_ckpt${STEP}_h${HORIZON}_n${N}${TAG}.json"
    if [[ -f "$OUT" ]]; then
        echo "[screen] $STEP already evaluated, skipping"
        continue
    fi
    echo "[screen] === checkpoint $STEP === $(date +%H:%M:%S)"
    stop_server

    MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash \
        "$SERVER_SCRIPT" \
        "$STEP" "$PORT" > "$LOG_DIR/serve_$STEP$TAG.log" 2>&1 &
    SERVE_PID=$!

    DEADLINE=$(( SECONDS + 900 ))
    until port_open; do
        if (( SECONDS > DEADLINE )); then
            echo "[screen] $STEP: server never bound port $PORT" >&2
            break
        fi
        sleep 5
    done
    if ! port_open; then
        stop_server
        continue
    fi
    echo "[screen] $STEP: server up $(date +%H:%M:%S)"

    # MSYS_NO_PATHCONV is required here: without it Git Bash rewrites the /c
    # switch into a Windows path, cmd opens an interactive shell, runs nothing,
    # and exits 0 -- a silent no-op indistinguishable from success.
    MSYS_NO_PATHCONV=1 cmd.exe /c "$ISAAC" -p models\\mathscavator9000\\student_vla_pi05\\eval.py \
        --viz none --device cuda:0 --host 127.0.0.1 --port "$PORT" \
        --checkpoint_label "$STEP" --num_episodes "$N" \
        --execution_horizon "$HORIZON" --success_mass_kg 700 \
        --max_spillage_ratio 0.2 \
        --bed_xy_estimator models\\mathscavator9000\\student_vla_pi05\\artifacts\\bed_xy_estimator_v5_calibrated.pt \
        --seed "$SEED" --output "$(cygpath -w "$OUT")" \
        > "$LOG_DIR/eval_$STEP$TAG.log" 2>&1
    RC=$?
    stop_server

    if [[ -f "$OUT" ]]; then
        echo "[screen] $STEP: done rc=$RC $(date +%H:%M:%S)"
    else
        echo "[screen] $STEP: FAILED rc=$RC, no output" >&2
        tail -5 "$LOG_DIR/eval_$STEP$TAG.log" >&2
    fi
done
echo "[screen] all done $(date +%H:%M:%S)"
ls -1 "$EVAL_DIR"
