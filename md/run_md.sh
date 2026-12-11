#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# =============================================================
# Run one LAMMPS NequIP MD on one GPU (ML-IAP + KOKKOS).
#
# Usage (in a run folder that holds structure.data and model.nequip.lmp.pt, or links to them):
#   GPU=0 T=500 nohup bash run_md.sh > run.out 2>&1 &
#   tail -f run.out
# Settings (environment): GPU (default 0), T (K, default 500), NPROD (production steps, default 500000),
#   LMP (LAMMPS binary), INPUT (default: in.nvt.lammps next to this script),
#   CONDA_SH + CONDA_ENV (optional: conda environment that provides the NequIP/PyTorch libraries LAMMPS was built with)
# =============================================================
HERE=$(cd "$(dirname "$0")" && pwd)
GPU=${GPU:-0}; T=${T:-500}; NPROD=${NPROD:-500000}
LMP=${LMP:-$HOME/lammps/build-mliap/lmp}
INPUT=${INPUT:-$HERE/in.nvt.lammps}

# --- conda environment (needed when started with nohup) ---
if [ -n "${CONDA_SH:-}" ]; then source "$CONDA_SH"; conda activate "${CONDA_ENV:-nequip}"; fi

# --- GPU ---
export CUDA_VISIBLE_DEVICES=$GPU

# --- torch.compile cache: the first run compiles, later runs start much faster ---
export TORCHINDUCTOR_AUTOGRAD_CACHE=1
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor_lammps
mkdir -p $TORCHINDUCTOR_CACHE_DIR

# --- tolerance of the float32 consistency check (the model is used without TF32) ---
export NEQUIP_FLOAT32_MODEL_TOL=1e-2

# --- Run ---
#   -k on g 1     : KOKKOS on, 1 GPU
#   -sf kk        : KOKKOS suffix
#   -pk kokkos    : KOKKOS package settings
echo "==== LAMMPS NequIP MD START: $(date) ===="
echo "Working dir: $(pwd)"
echo "GPU:         $CUDA_VISIBLE_DEVICES   T = $T K   production steps = $NPROD"
echo "Cache dir:   $TORCHINDUCTOR_CACHE_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

$LMP -in "$INPUT" \
     -var T "$T" -var NPROD "$NPROD" \
     -k on g 1 \
     -sf kk \
     -pk kokkos newton on neigh half \
     -log log.lammps

echo ""
echo "==== LAMMPS NequIP MD END:   $(date) ===="
