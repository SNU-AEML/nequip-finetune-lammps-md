#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# =============================================================
# Continue (extend) the production stage of a LAMMPS NequIP MD run from its newest checkpoint.
#
# Usage (in the run folder):
#   GPU=0 T=500 NEXTRA=10000000 nohup bash run_md_restart.sh > run_restart.out 2>&1 &
# Settings (environment): GPU, T (must be the temperature of the original run), NEXTRA (additional steps),
#   LMP, INPUT (default: in.restart.lammps next to this script), CONDA_SH + CONDA_ENV (optional)
# =============================================================
HERE=$(cd "$(dirname "$0")" && pwd)
GPU=${GPU:-0}; T=${T:-500}; NEXTRA=${NEXTRA:-10000000}
LMP=${LMP:-$HOME/lammps/build-mliap/lmp}
INPUT=${INPUT:-$HERE/in.restart.lammps}

if [ -n "${CONDA_SH:-}" ]; then source "$CONDA_SH"; conda activate "${CONDA_ENV:-nequip}"; fi

export CUDA_VISIBLE_DEVICES=$GPU

export TORCHINDUCTOR_AUTOGRAD_CACHE=1
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor_lammps
mkdir -p $TORCHINDUCTOR_CACHE_DIR

export NEQUIP_FLOAT32_MODEL_TOL=1e-2

# --- less GPU memory fragmentation in long runs ---
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# --- pick the newer checkpoint (restart.A vs restart.B) ---
if [ ! -f restart.A ] && [ ! -f restart.B ]; then
    echo "ERROR: neither restart.A nor restart.B exists; cannot restart." >&2
    exit 1
fi
if [ -f restart.B ] && { [ ! -f restart.A ] || [ restart.B -nt restart.A ]; }; then
    NEWER=restart.B
else
    NEWER=restart.A
fi
ln -sf "$NEWER" restart.latest

echo "==== LAMMPS NequIP MD RESTART START: $(date) ===="
echo "Working dir:       $(pwd)"
echo "GPU:               $CUDA_VISIBLE_DEVICES   T = $T K   additional steps = $NEXTRA"
echo "Restart file used: $NEWER ($(stat -c %y "$NEWER" 2>/dev/null))"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

$LMP -in "$INPUT" \
     -var T "$T" -var NEXTRA "$NEXTRA" \
     -k on g 1 \
     -sf kk \
     -pk kokkos newton on neigh half \
     -log log.restart.lammps

echo ""
echo "==== LAMMPS NequIP MD RESTART END: $(date) ===="
