#!/bin/bash
# Skill-5 repetitions for several checkpoints, side by side on one pod (PREREG-p2_af):
#
#   [SUITES="name ..."] [ANCHOR=stockfish:N] bash cloud/pod_reps.sh OUT_ROOT TAG CONFIG BLOCKS REPS name=ckpt [name=ckpt ...]
#
# ANCHOR is the opponent (default stockfish:5; PREREG-p2_ah also reads stockfish:8). Rows of another
# opponent go under another OUT_ROOT: a repetition's file name does not say whom it was played against.
#
# One task per (block 1..BLOCKS, name), queued block by block so every checkpoint is spread
# evenly over the pod's time:
#
#   scripts/eval_reps.py run --ckpt CKPT --config CONFIG --anchor ANCHOR --reps REPS \
#       --out-dir OUT_ROOT/NAME/TAG_bK --device cuda
#
# A repetition is one Python process (the search, one core), one Stockfish at fixed nodes and a
# share of the GPU, so tasks run P at a time: P = the pod's CPU count / 2, at least 1, at most the
# number of tasks (REPS_PARALLEL overrides). Fixed nodes and fixed simulations make a game's moves
# independent of how busy the pod is. eval_reps.py skips a repetition whose row is already in its
# file, so a rerun (a relaunched pod given the rows pulled so far) plays only what is missing.
#
# Then, for each name in SUITES, the mate-suite row (the guard): scripts/eval_ladder.py --anchors
# random --games 20 --role diagnostic --out OUT_ROOT/NAME/ladder.jsonl.
#
# Exit 0 only if every task did and left its REPS rows; a failed task is named in
# OUT_ROOT/logs/TAG.failed.
#
# For a dry run off the pod (never in a registered measurement): CHESS_ROOT (default /root/chess),
# PYTHON (default python3), REPS_DEVICE (default cuda), REPS_EXTRA (extra eval_reps arguments),
# STOCKFISH (default /usr/games/stockfish).
set -uo pipefail
ROOT=$1 TAG=$2 CFG=$3 BLOCKS=$4 REPS=$5
shift 5
cd "${CHESS_ROOT:-/root/chess}" || exit 2
PY=${PYTHON:-python3}
DEV=${REPS_DEVICE:-cuda}
# Named, not looked up: apt puts Stockfish in /usr/games, which a pod job's PATH need not hold, and
# an opponent that is not found is skipped without an error (opponents.stockfish_path): the task
# would end cleanly with nothing played.
SF=${STOCKFISH:-/usr/games/stockfish}
ANCHOR=${ANCHOR:-stockfish:5}
[[ "$ANCHOR" =~ ^stockfish:[0-9]+$ ]] || { echo "ANCHOR must be stockfish:N, got $ANCHOR" >&2; exit 2; }
[ -x "$SF" ] || { echo "no Stockfish at $SF" >&2; exit 2; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$ROOT/logs"
: > "$ROOT/logs/$TAG.failed"

declare -A CK
NAMES=()
for pair in "$@"; do
    name=${pair%%=*}
    CK[$name]=${pair#*=}
    NAMES+=("$name")
    [ -f "${CK[$name]}" ] || { echo "missing checkpoint for $name: ${CK[$name]}" >&2; exit 2; }
done

cpus=${RUNPOD_CPU_COUNT:-$(nproc)}
cpus=${cpus%.*}
tasks=$((BLOCKS * ${#NAMES[@]}))
P=${REPS_PARALLEL:-$((cpus / 2))}
[ "$P" -lt 1 ] && P=1
[ "$P" -gt "$tasks" ] && P=$tasks
echo "$(date -Is) pod_reps: $tasks tasks of $REPS reps against $ANCHOR, $P at a time ($cpus cpus); names ${NAMES[*]}"

run_task() { # NAME BLOCK
    local name=$1 b=$2 out="$ROOT/$1/${TAG}_b$2" log="$ROOT/logs/${TAG}_$1_b$2.log"
    mkdir -p "$out"
    # shellcheck disable=SC2086  # REPS_EXTRA is a list of words, on purpose
    if "$PY" scripts/eval_reps.py run --ckpt "${CK[$name]}" --config "$CFG" --anchor "$ANCHOR" \
        --reps "$REPS" --out-dir "$out" --device "$DEV" --stockfish "$SF" ${REPS_EXTRA:-} > "$log" 2>&1 &&
        [ "$(find "$out" -name 'reps_*_r*.jsonl' -size +0 | wc -l)" -ge "$REPS" ]; then
        echo "$(date -Is) done $name block $b"
    else
        echo "$name block $b" >> "$ROOT/logs/$TAG.failed"
        echo "$(date -Is) FAILED $name block $b (see $log)"
    fi
}

running=0
for b in $(seq 1 "$BLOCKS"); do
    for name in "${NAMES[@]}"; do
        if [ "$running" -ge "$P" ]; then
            wait -n
            running=$((running - 1))
        fi
        run_task "$name" "$b" &
        running=$((running + 1))
        sleep 2 # stagger the CUDA start-ups
    done
done
wait

for name in ${SUITES:-}; do
    out="$ROOT/$name/ladder.jsonl"
    if [ -s "$out" ]; then
        echo "$(date -Is) suite row of $name already there"
    elif "$PY" scripts/eval_ladder.py --ckpt "${CK[$name]}" --config "$CFG" --anchors random --games 20 \
        --role diagnostic --out "$out" --device "$DEV" > "$ROOT/logs/${TAG}_${name}_suite.log" 2>&1; then
        echo "$(date -Is) done suite row of $name"
    else
        echo "$name suite" >> "$ROOT/logs/$TAG.failed"
        echo "$(date -Is) FAILED suite row of $name"
    fi
done

if [ -s "$ROOT/logs/$TAG.failed" ]; then
    echo "$(date -Is) pod_reps: failures:"
    cat "$ROOT/logs/$TAG.failed"
    exit 1
fi
echo "$(date -Is) pod_reps: all $tasks tasks done"
