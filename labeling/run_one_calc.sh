#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# One VASP single-point calculation on one GPU.
# Usage: GPU_ID=<id> ./run_one_calc.sh <calc_dir>
# Settings (environment): VASP_BIN, NTH (OpenMP threads, default 1), GPUS_PER_NUMA (default 4: GPUs 0-3 -> node 0, 4-7 -> node 1)
set -e

CALCDIR=$1

if [ -z "$GPU_ID" ]; then
    echo "[ERROR] GPU_ID is not set"
    exit 1
fi

if [ -z "$CALCDIR" ] || [ ! -d "$CALCDIR" ]; then
    echo "[ERROR] bad CALCDIR: '$CALCDIR'"
    exit 1
fi

cd "$CALCDIR"

# ---- pin to one GPU ----
export CUDA_VISIBLE_DEVICES=$GPU_ID
export ACC_DEVICE_NUM=0
export ACC_DEVICE_TYPE=nvidia

# ---- NUMA node of the GPU (8-GPU server with 2 sockets: GPU 0-3 -> node 0, GPU 4-7 -> node 1) ----
NUMA_NODE=$(( GPU_ID / ${GPUS_PER_NUMA:-4} ))

# ---- CPU threads ----
export OMP_NUM_THREADS=${NTH:-1}
export MKL_NUM_THREADS=${NTH:-1}
export OPENBLAS_NUM_THREADS=1

# ---- UCX settings for stability ----
export UCX_MEMTYPE_CACHE=n
export UCX_RNDV_THRESH=1024

VASP_BIN=${VASP_BIN:-$HOME/vasp.6.5.1/bin/vasp_std}

echo "[$(date)] START in $(pwd)  | GPU=$GPU_ID NUMA=$NUMA_NODE"

# ---- bind CPU and memory to the socket of the GPU ----
numactl --cpunodebind=$NUMA_NODE --membind=$NUMA_NODE \
    mpirun -np 1 \
    --bind-to none \
    --map-by slot \
    --mca pml ob1 \
    --mca btl self \
    --mca btl_vader_single_copy_mechanism none \
    ${VASP_BIN} > out 2>&1

rm -f CHG CHGCAR WAVECAR

echo "[$(date)] DONE: $CALCDIR (GPU $GPU_ID NUMA $NUMA_NODE)"
