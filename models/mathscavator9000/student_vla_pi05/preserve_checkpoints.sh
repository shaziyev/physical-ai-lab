#!/usr/bin/env bash
# Copy transient checkpoints out of the run directory before Orbax prunes them.
#
# The running config keeps only multiples of keep_period=5000 plus the final
# step, because `keep_steps` alone cannot retain a step that `save_interval`
# never writes -- retaining an off-interval step also needs `extra_save_steps`,
# which this run does not set. Intermediate checkpoints are still written every
# 1,000 steps and only pruned lazily when the next one lands, so anything on the
# 1,000 grid can be rescued while it exists.
#
# Requested 17,500 does not exist; 17,000 is the nearest written step.
#
# Waits for a checkpoint to finish writing (Orbax saves asynchronously) by
# requiring _CHECKPOINT_METADATA plus params/ and train_state/, then requiring
# the size to hold steady across two samples.
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLAYGROUND="${PLAYGROUND:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "$PLAYGROUND/.." && pwd)/openpi}"
RUN="${PRESERVE_RUN_DIR:-$OPENPI_ROOT/checkpoints/pi05_student_excavator_phase3_lora/student_phase3_union525_from_base}"
DEST="${PRESERVE_DEST_DIR:-$OPENPI_ROOT/checkpoints/pi05_student_excavator_phase3_lora/student_phase3_union525_from_base_preserved}"
STEPS="${PRESERVE_STEPS:-17000}"
POLL="${POLL_SECONDS:-30}"

mkdir -p "$DEST"

complete() {
    local d="$1"
    [[ -f "$d/_CHECKPOINT_METADATA" ]] || return 1
    [[ -d "$d/params" ]] || return 1
    [[ -d "$d/train_state" ]] || return 1
    # No in-flight temp dirs anywhere under the run.
    ! find "$RUN" -maxdepth 2 -name '*orbax-checkpoint-tmp*' | grep -q . || return 1
    return 0
}

settled() {
    local d="$1"
    local a b
    a="$(du -sb "$d" 2>/dev/null | cut -f1)"
    sleep 15
    b="$(du -sb "$d" 2>/dev/null | cut -f1)"
    [[ -n "$a" && "$a" == "$b" && "$a" != "0" ]]
}

for STEP in $STEPS; do
    SRC="$RUN/$STEP"
    OUT="$DEST/$STEP"
    if [[ -d "$OUT" ]]; then
        echo "[preserve] $STEP already preserved"
        continue
    fi
    echo "[preserve] waiting for $SRC"
    while true; do
        if [[ -d "$SRC" ]] && complete "$SRC" && settled "$SRC"; then
            break
        fi
        # If training has already moved past this step and pruned it, stop
        # waiting rather than block forever.
        LATEST="$(ls -1 "$RUN" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)"
        if [[ -n "$LATEST" ]] && (( LATEST > STEP )) && [[ ! -d "$SRC" ]]; then
            echo "[preserve] MISSED $STEP (latest on disk is $LATEST)" >&2
            break
        fi
        sleep "$POLL"
    done
    [[ -d "$SRC" ]] || continue

    echo "[preserve] copying $STEP ($(du -sh "$SRC" | cut -f1))"
    cp -r "$SRC" "$OUT.partial"
    if complete "$OUT.partial"; then
        mv "$OUT.partial" "$OUT"
        echo "[preserve] OK $STEP -> $OUT ($(du -sh "$OUT" | cut -f1))"
    else
        echo "[preserve] FAILED verification for $STEP" >&2
        rm -rf "$OUT.partial"
    fi
done
echo "[preserve] done: $(ls -1 "$DEST" 2>/dev/null | tr '\n' ' ')"
