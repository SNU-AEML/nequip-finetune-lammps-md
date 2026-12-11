#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Start one MD per temperature, one per GPU: creates <T>K/ run folders, links the structure and the model,
# and launches run_md.sh in each. When there are more temperatures than GPUs, the rest wait for a free GPU.
#
# Usage:  TEMPS="300 400 500 600" GPUS="0 1 2 3" bash run_md_temps.sh structure.data model.nequip.lmp.pt
#         DRY=1 ...   only print what would be started
# Other settings are passed on to run_md.sh (NPROD, LMP, CONDA_SH, CONDA_ENV).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$(readlink -f "${1:?usage: run_md_temps.sh <structure.data> <model.nequip.lmp.pt>}")
MODEL=$(readlink -f "${2:?usage: run_md_temps.sh <structure.data> <model.nequip.lmp.pt>}")
read -r -a TEMPS <<< "${TEMPS:?set TEMPS, e.g. TEMPS=\"300 500 700\"}"
read -r -a GPUS <<< "${GPUS:-0}"

declare -A PID_OF_GPU
k=0
for T in "${TEMPS[@]}"; do
    d=${T}K
    if [ "${DRY:-0}" = 1 ]; then
        echo "DRY: T = $T K -> GPU ${GPUS[$((k % ${#GPUS[@]}))]}, folder $d"; k=$((k+1)); continue
    fi
    # wait for a free GPU
    while :; do
        GPU=""
        for g in "${GPUS[@]}"; do
            p=${PID_OF_GPU[$g]:-}
            if [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; then GPU=$g; break; fi
        done
        [ -n "$GPU" ] && break
        sleep 30
    done
    echo "[$(date '+%F %T')] T = $T K -> GPU $GPU, folder $d"
    mkdir -p "$d"
    ln -sf "$DATA" "$d/structure.data"
    ln -sf "$MODEL" "$d/model.nequip.lmp.pt"
    ( cd "$d" && GPU=$GPU T=$T bash "$HERE/run_md.sh" > run.out 2>&1 ) &
    PID_OF_GPU[$GPU]=$!
    sleep 5
done
[ "${DRY:-0}" = 1 ] || wait
echo "[$(date '+%F %T')] all temperatures finished"
