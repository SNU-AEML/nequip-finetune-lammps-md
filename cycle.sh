#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# =============================================================
# One refinement cycle of an MLIP:  MD with the current model -> sample frames -> DFT labels (VASP on GPUs)
#   -> training file -> fine-tune (NequIP) -> export for LAMMPS.  Repeat with the new model (ITER=2, 3, ...).
#
# Usage:   bash cycle.sh <stage>          stages: md | sample | label | collect | train | export | status
#          DRY=1 bash cycle.sh <stage>    print the commands only
# Each stage can be repeated; finished MD runs and finished VASP calculations are not redone by the tools.
#
# Settings (environment variables; defaults in brackets)
#   ITER [1]                 cycle number -> work folder iter_01, iter_02, ...
#   TEMPS ["300 500 700"]    MD temperatures (K)
#   GPUS ["0"]               GPU indices used for MD and for VASP
#   STRUCTURE [structure.data]         LAMMPS data file (tools/poscar_to_lammps.py)
#   MODEL [model.nequip.lmp.pt]        current model for MD (from the previous cycle or the base model)
#   NPROD [500000]           MD production steps per temperature
#   N_PER_T [600]            frames labelled per temperature
#   SKIP [1000]              trajectory frames discarded at the start
#   VASP_TEMPLATE [vasp_template]      folder with INCAR, KPOINTS, POTCAR for the single points
#   POOL []                  existing training file(s) to keep (space separated); new frames are added to them
#   CONFIG [configs/LAF_finetune_nequip.yaml]   NequIP config; it reads combined_training.extxyz in the train folder
#   PYTHON [python3]
# =============================================================
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
STAGE=${1:?usage: bash cycle.sh <md|sample|label|collect|train|export|status>}
ITER=${ITER:-1}; TEMPS=${TEMPS:-"300 500 700"}; GPUS=${GPUS:-"0"}
STRUCTURE=${STRUCTURE:-structure.data}; MODEL=${MODEL:-model.nequip.lmp.pt}
NPROD=${NPROD:-500000}; N_PER_T=${N_PER_T:-600}; SKIP=${SKIP:-1000}
VASP_TEMPLATE=${VASP_TEMPLATE:-vasp_template}; POOL=${POOL:-}
CONFIG=${CONFIG:-$HERE/configs/LAF_finetune_nequip.yaml}; PYTHON=${PYTHON:-python3}
W=$(printf 'iter_%02d' "$ITER")

run() { echo "+ $*"; [ "${DRY:-0}" = 1 ] || eval "$@"; }

case "$STAGE" in
  md)
    run "mkdir -p $W/md"
    run "(cd $W/md && TEMPS='$TEMPS' GPUS='$GPUS' NPROD=$NPROD bash '$HERE/md/run_md_temps.sh' '$(readlink -f "$STRUCTURE")' '$(readlink -f "$MODEL")')"
    ;;
  sample)
    for T in $TEMPS; do
      run "$PYTHON '$HERE/tools/sample_frames.py' $W/md/${T}K/traj.lammpstrj --out $W/label/sp_${T}K --n $N_PER_T --skip $SKIP --template '$VASP_TEMPLATE'"
    done
    ;;
  label)
    TK=""; for T in $TEMPS; do TK="$TK ${T}K"; done
    run "(cd $W/label && TEMPS='${TK# }' N_CALC=$N_PER_T GPUS='$GPUS' bash '$HERE/labeling/submit_all.sh')"
    ;;
  collect)
    run "(cd $W/label && $PYTHON '$HERE/tools/make_training_extxyz.py' ../new_frames.extxyz)"
    run "mkdir -p $W/train"
    run "cat $POOL $W/new_frames.extxyz > $W/train/combined_training.extxyz"
    run "grep -c Lattice $W/train/combined_training.extxyz"
    ;;
  train)
    run "cp '$CONFIG' $W/train/config.yaml"
    run "(cd $W/train && nequip-train -cp \"\$(pwd)\" -cn config.yaml)"
    ;;
  export)
    CKPT=$(ls -t $W/train/outputs/*/*/best.ckpt 2>/dev/null | head -1)
    [ -n "$CKPT" ] || [ "${DRY:-0}" = 1 ] || { echo "ERROR: no best.ckpt under $W/train/outputs"; exit 1; }
    run "nequip-prepare-lmp-mliap '${CKPT:-$W/train/outputs/<date>/<time>/best.ckpt}' $W/model.nequip.lmp.pt"
    echo "next cycle:  ITER=$((ITER+1)) MODEL=$W/model.nequip.lmp.pt POOL=$W/train/combined_training.extxyz bash cycle.sh md"
    ;;
  status)
    for T in $TEMPS; do
      d=$W/label/sp_${T}K/sp
      n_all=$(ls -d $d/*/ 2>/dev/null | wc -l)
      n_done=$(grep -l "General timing and accounting" $d/*/out 2>/dev/null | wc -l)
      echo "T = $T K: labelled $n_done / $n_all"
    done
    ;;
  *) echo "unknown stage: $STAGE"; exit 1 ;;
esac
