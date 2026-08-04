#!/usr/bin/env bash
# Record 10 HUD episodes from one Phase 3 checkpoint.
#
# Seed 211 is deliberate: the scene RNG is drawn per episode from a generator
# seeded once, so episodes 0-9 here are the same scenes as the first ten of the
# seed-211 n=20 screen. Every recorded episode therefore has an already-graded
# counterpart, and the burned-in verdict can be checked against that file.
#
# MSYS_NO_PATHCONV is required on the cmd.exe hop: without it Git Bash rewrites
# the /c switch into a Windows path, cmd opens an interactive shell, runs
# nothing, and exits 0 -- a silent no-op that looks like success.
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
ISAAC="${ISAACLAB_BAT:-isaaclab.bat}"
ROOT_WINDOWS="$(cygpath -w "$ROOT")"
ROOT_WSL="$(MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu --exec wslpath -a "$ROOT_WINDOWS" | tr -d '\r')"
SERVER_SCRIPT="$ROOT_WSL/models/mathscavator9000/student_vla_pi05/serve_phase3_checkpoint_wsl.sh"
STEP="${STEP:-17000}"
N="${N:-10}"
SEED="${SEED:-211}"
HORIZON="${HORIZON:-8}"
PORT="${PORT:-8000}"
VIDEO_DIR="$ROOT/models/mathscavator9000/student_vla_pi05/videos/phase3"
LOG_DIR="$ROOT/models/mathscavator9000/student_vla_pi05/logs/phase3_eval"
OUT="$ROOT/models/mathscavator9000/student_vla_pi05/eval/phase3/phase3_hud_ckpt${STEP}_n${N}.json"

mkdir -p "$VIDEO_DIR" "$LOG_DIR"

MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- pkill -9 -f serve_policy.py >/dev/null 2>&1
sleep 6

MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash \
    "$SERVER_SCRIPT" \
    "$STEP" "$PORT" > "$LOG_DIR/serve_hud_$STEP.log" 2>&1 &

port_open() {
    python -c "
import socket, sys
s = socket.socket(); s.settimeout(2)
sys.exit(0 if s.connect_ex(('127.0.0.1', $PORT)) == 0 else 1)
" 2>/dev/null
}

echo "[hud] waiting for policy server on $PORT"
DEADLINE=$(( SECONDS + 900 ))
until port_open; do
    if (( SECONDS > DEADLINE )); then
        echo "[hud] server never bound port $PORT" >&2
        exit 1
    fi
    sleep 5
done
echo "[hud] server up $(date +%H:%M:%S)"

MSYS_NO_PATHCONV=1 cmd.exe /c "$ISAAC" -p models\\mathscavator9000\\student_vla_pi05\\eval.py \
    --viz none --device cuda:0 --host 127.0.0.1 --port "$PORT" \
    --checkpoint_label "$STEP" --num_episodes "$N" \
    --execution_horizon "$HORIZON" --success_mass_kg 700 \
    --max_spillage_ratio 0.2 \
    --bed_xy_estimator models\\mathscavator9000\\student_vla_pi05\\artifacts\\bed_xy_estimator_v5_calibrated.pt \
    --seed "$SEED" --output "$(cygpath -w "$OUT")" \
    --video_dir "$(cygpath -w "$VIDEO_DIR")" \
    --video_width 1920 --video_height 1080 \
    --hud --hud_cam_width 1920 --hud_cam_height 1080 \
    --overwrite_videos \
    > "$LOG_DIR/hud_$STEP.log" 2>&1
RC=$?

MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- pkill -9 -f serve_policy.py >/dev/null 2>&1

echo "[hud] eval rc=$RC $(date +%H:%M:%S)"
if [[ ! -f "$OUT" ]]; then
    echo "[hud] FAILED: no summary written" >&2
    tail -25 "$LOG_DIR/hud_$STEP.log" >&2
    exit 1
fi
ls -la "$VIDEO_DIR/checkpoint_$STEP" 2>/dev/null
