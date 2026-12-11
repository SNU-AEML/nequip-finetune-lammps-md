#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Label every sp_<T>K/sp/<i>/ folder with a VASP single point, one calculation per GPU at a time.
# Run it in the folder that holds the sp_<T>K/ folders (run_one_calc.sh must be next to this script).
# Usage: nohup ./submit_all.sh > submit.out 2>&1 &
# Settings (environment):
#   TEMPS="200K 300K 500K"   temperature folders to run (default: every sp_*K folder found)
#   N_CALC=600               calculations per temperature (folders 1..N_CALC)
#   GPUS="0 1 2 3 4 5 6 7"   GPU indices to use
#   DRY=1                    only print the queue size
# A calculation whose 'out' contains "General timing and accounting" is treated as finished and skipped,
# so the script can be restarted at any time.
set +e

WORKDIR=$(pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$WORKDIR"

# ---- settings ----
if [ -n "${TEMPS:-}" ]; then read -r -a TEMPS <<< "$TEMPS"; else TEMPS=(); for d in sp_*K; do [ -d "$d" ] && TEMPS+=("${d#sp_}"); done; fi
N_CALC=${N_CALC:-600}
read -r -a GPUS <<< "${GPUS:-0 1 2 3 4 5 6 7}"
N_GPU=${#GPUS[@]}

LOGDIR="$WORKDIR/logs"
mkdir -p "$LOGDIR"

# ---- queue: "sp_<T>/sp/<i>" ----
QUEUE=()
for T in "${TEMPS[@]}"; do
    for ((i=1; i<=N_CALC; i++)); do
        QUEUE+=("sp_${T}/sp/${i}")
    done
done

TOTAL=${#QUEUE[@]}
echo "[$(date)] Total calculations queued: $TOTAL"
echo "[$(date)] Using ${N_GPU} GPUs: ${GPUS[*]}"
[ "${DRY:-0}" = 1 ] && exit 0

declare -A GPU_PID
declare -A GPU_CALC

NEXT=0
DONE=0

# ---- put the next runnable calculation into the global NEXT_CALC ----
# (a global variable instead of capturing a subshell's stdout, to avoid races)
get_next_calc() {
    NEXT_CALC=""
    while [ $NEXT -lt $TOTAL ]; do
        local calc="${QUEUE[$NEXT]}"
        NEXT=$((NEXT + 1))

        if [ ! -d "$WORKDIR/$calc" ]; then
            echo "[$(date)] SKIP (not found): $calc"
            DONE=$((DONE + 1))
            continue
        fi
        if [ -f "$WORKDIR/${calc}/out" ] && grep -q "General timing and accounting" "$WORKDIR/${calc}/out" 2>/dev/null; then
            echo "[$(date)] SKIP (already done): $calc"
            DONE=$((DONE + 1))
            continue
        fi

        NEXT_CALC="$calc"
        return 0
    done
    return 1
}

launch_on_gpu() {
    local gpu=$1
    local calc=$2
    local logfile="$LOGDIR/gpu${gpu}.log"

    echo "[$(date)] [GPU $gpu] START $calc"
    echo "[$(date)] [GPU $gpu] START $calc" >> "$logfile"

    (
        export GPU_ID=$gpu
        bash "$HERE/run_one_calc.sh" "$WORKDIR/$calc" >> "$logfile" 2>&1
    ) &

    GPU_PID[$gpu]=$!
    GPU_CALC[$gpu]=$calc
}

# ---- initial launch (staggered) ----
for gpu in "${GPUS[@]}"; do
    if get_next_calc; then
        launch_on_gpu "$gpu" "$NEXT_CALC"
        sleep 5
    fi
done

# ---- main loop ----
while true; do
    any_running=0

    for gpu in "${GPUS[@]}"; do
        pid=${GPU_PID[$gpu]:-}
        if [ -z "$pid" ]; then
            continue
        fi

        if kill -0 "$pid" 2>/dev/null; then
            any_running=1
        else
            wait "$pid" 2>/dev/null
            ec=$?
            calc_finished=${GPU_CALC[$gpu]}
            DONE=$((DONE + 1))
            echo "[$(date)] [GPU $gpu] END   $calc_finished (exit=$ec)  [progress: $DONE/$TOTAL]"

            unset GPU_PID[$gpu]
            unset GPU_CALC[$gpu]

            if get_next_calc; then
                launch_on_gpu "$gpu" "$NEXT_CALC"
                any_running=1
            fi
        fi
    done

    [ $any_running -eq 0 ] && break
    sleep 5
done

echo "[$(date)] ALL DONE. completed=$DONE / total=$TOTAL"
