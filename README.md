# NequIP fine-tuning and LAMMPS MD workflow on NVIDIA H200 GPUs

Scripts and inputs for building a machine-learning interatomic potential (MLIP) for a battery material from DFT
data and using it for long molecular dynamics (MD):

```
 structure ──► MD with the current model ──► sample frames ──► DFT single points (VASP, one per GPU)
     ▲                 (LAMMPS + NequIP)                                  │
     │                                                                    ▼
 export model ◄── fine-tune NequIP from a foundation model ◄── training file (extxyz: energy, forces, stress)
     │
     └──► production MD ──► diffusion (MSD) and vibrations (VACF → VDOS)
```

Everything here was written for solid electrolytes (the example is the Li-Al-F system) on NVIDIA H200 GPUs
provided by the "Advanced GPU Utilization Support Program" (Ministry of Science and ICT, Korea).

## Contents

| Path | What it does |
|---|---|
| `configs/LAF_finetune_nequip.yaml` | NequIP fine-tuning config actually used for the Li-Al-F model (foundation model NequIP-OAM-L-0.1; paths replaced by placeholders) |
| `configs/metrics.csv` | Test-set errors of that run |
| `tools/poscar_to_lammps.py` | POSCAR → LAMMPS data file with a supercell and a fixed element/type order |
| `tools/sample_frames.py` | Picks evenly spaced frames from a LAMMPS trajectory and writes one VASP single-point folder per frame |
| `labeling/submit_all.sh`, `labeling/run_one_calc.sh` | Runs the single points, one calculation per GPU, with a restartable queue |
| `tools/make_training_extxyz.py` | Collects the VASP results (`vasprun.xml`) into one extended XYZ training file |
| `md/in.nvt.lammps`, `md/in.restart.lammps` | NVT MD through the LAMMPS ML-IAP interface: heating, equilibration, production, per-element MSD, on-the-fly VACF, restart/extension |
| `md/run_md.sh`, `md/run_md_restart.sh`, `md/run_md_temps.sh` | One MD per GPU; a temperature series spread over the GPUs |
| `analysis/msd_diffusion.py` | Diffusion coefficient and Nernst-Einstein conductivity from the MSD log |
| `analysis/vacf_to_vdos.py` | Vibrational density of states from the on-the-fly VACF |
| `cycle.sh` | Driver for one refinement cycle (MD → sample → label → collect → train → export) |
| `examples/dft_samples/` | Small samples of the DFT datasets released from this project (extended XYZ + tables, CC BY 4.0) |

## Software versions used

| Item | Version |
|---|---|
| NequIP | 0.17.1 (PyTorch 2.11.0, CUDA 12.8) |
| Foundation model | NequIP-OAM-L-0.1 |
| LAMMPS | development version of 30 Mar 2026, KOKKOS (CUDA) + ML-IAP |
| DFT | VASP 6.5.1 (OpenACC GPU build) |
| Python tools | ASE, NumPy |

NequIP, LAMMPS and the foundation model are not redistributed; install them from their own sources
(NequIP documentation: https://nequip.readthedocs.io). VASP requires a license.

## 1. Fine-tuning

The training file is an extended XYZ file whose frames carry `energy`, `forces` and `stress`.
`configs/LAF_finetune_nequip.yaml` is the resolved config of our Li-Al-F run:

| Setting | Value |
|---|---|
| Model | fine-tune of NequIP-OAM-L-0.1 with trainable per-type energy shifts |
| Data split | 80 % / 10 % / 10 % (train / validation / test), seed 456; 8,956 training structures |
| Loss | per-atom energy MSE (1), stratified Huber force loss (10), stress MSE (100) |
| Optimiser | AdamW, learning rate 1e-6, ReduceLROnPlateau (factor 0.8, patience 25), EMA 0.9995, batch size 16 |
| Stopping | early stopping on the validation metric (patience 30), at most 500 epochs |
| Hardware | 3 x NVIDIA H200 (DDP) |
| Result (test set) | energy RMSE 2.52 meV/atom, force RMSE 27.5 meV/Å |

```bash
# in a folder that holds config.yaml and combined_training.extxyz
nequip-train -cp "$(pwd)" -cn config.yaml                    # trains, then evaluates the test set
nequip-prepare-lmp-mliap outputs/<date>/<time>/best.ckpt model.nequip.lmp.pt     # model file for LAMMPS
```

Set the three `/path/to/NequIP-OAM-L-0.1.nequip.zip` entries of the config to your copy of the foundation model.

## 2. Molecular dynamics

```bash
python tools/poscar_to_lammps.py POSCAR --elements Li Al F --supercell 2 2 2 --out structure.data
GPU=0 T=500 nohup bash md/run_md.sh > run.out 2>&1 &                      # one run (500 ps production by default)
TEMPS="300 400 500 600" GPUS="0 1 2 3" bash md/run_md_temps.sh structure.data model.nequip.lmp.pt   # a series
GPU=0 T=500 NEXTRA=10000000 nohup bash md/run_md_restart.sh > run_restart.out 2>&1 &   # +10 ns from the last checkpoint
```

- `pair_style mliap unified model.nequip.lmp.pt 0` with KOKKOS on one GPU per run (`-k on g 1 -sf kk`).
- The inputs are written for three atom types (Li, Al, F); the lines to change for another system are marked `[ELEMENTS]`.
- Checkpoints alternate between `restart.A` and `restart.B` every 5 ps; the restart script continues from the newer one.
- In this project the same inputs were used for cells of 80 to 5,120 atoms and, with restarts, for trajectories
  longer than 200 ns.

### Diffusion and conductivity

`thermo_prod.dat` holds the per-element MSD (centre-of-mass motion removed).

```bash
python analysis/msd_diffusion.py 500K/thermo_prod.dat --column msd_Li --skip-ps 50 \
       --temp 500 --n-carrier <number of Li> --volume <cell volume in A^3>
```

It prints D (with a block-based uncertainty) and the Nernst-Einstein conductivity (Haven ratio 1). After a
restart the MSD column starts again from zero, so analyse one file at a time or compute the MSD from the unwrapped
trajectory.

### Vibrations: on-the-fly VACF → VDOS

The production stage accumulates the velocity autocorrelation function while the MD runs
(`compute vacf` + `fix ave/correlate`, lags up to 4.096 ps), for all atoms and for each element, so no velocity
trajectory has to be stored.

```bash
python analysis/vacf_to_vdos.py 500K/vacf_element.dat --dt-fs 1.0 --names Li Al F --out vdos_500K.csv
```

The script takes the last (longest-averaged) block, applies a Hann window and writes the normalised spectrum in THz
and cm⁻¹. The spectrum is the classical VDOS at the MD temperature; the frequency resolution follows from the lag
window (about 0.12 THz for 4.096 ps).

## 3. Refinement cycle (on-the-fly style)

A fine-tuned model is only reliable for configurations that resemble its training data. `cycle.sh` strings the
tools together so that the configurations the model itself visits in MD are labelled by DFT and fed back:

```bash
export TEMPS="300 500 700" GPUS="0 1 2 3" STRUCTURE=structure.data MODEL=model.nequip.lmp.pt
bash cycle.sh md        # MD at each temperature with the current model
bash cycle.sh sample    # N_PER_T evenly spaced frames per temperature -> iter_01/label/sp_<T>K/sp/<i>/
bash cycle.sh label     # VASP single points, one per GPU (restartable);  bash cycle.sh status  shows progress
bash cycle.sh collect   # vasprun.xml -> extxyz, added to the existing training pool (POOL=...)
bash cycle.sh train     # fine-tune from the foundation model on the enlarged pool
bash cycle.sh export    # model file for LAMMPS; prints the command line of the next cycle (ITER=2 ...)
```

`DRY=1 bash cycle.sh <stage>` prints the commands without running them.

- Sampling is stratified by temperature (the same number of frames at every temperature), which is how the
  training sets of this project were built (for example 600 frames at each of 10 temperatures, split 4,800/600/600).
- It is a driver for a manual loop, not an automatic uncertainty-driven active learner: after each cycle, check the
  test-set errors printed by `nequip-train` and the stability of the MD (temperature, energy and structure) before
  deciding on another cycle.
- `vasp_template/` must hold your INCAR, KPOINTS and POTCAR for the single points. `sample_frames.py` writes every
  POSCAR with the elements in alphabetical order and prints that order; the POTCAR must follow it.

## What has been tested

- `tools/`, `analysis/` and the `sample`, `collect` and `status` stages of `cycle.sh` were run on real VASP output
  and on synthetic trajectories (known diffusion coefficient and vibrational peaks are recovered).
- `labeling/` and `md/` are our production scripts and inputs with site-specific paths and values turned into
  variables; the `md`, `label`, `train` and `export` stages call VASP, LAMMPS and NequIP and need your installation.

## Data

The DFT data of this project (fluoride solid electrolytes, oxides, halide/oxyhalide/sulfide solid electrolytes and
cathode materials; 54,360 calculations, 1,290,096 frames) are registered on KISTI DataON (under review as of
December 2026). `examples/dft_samples/` contains small samples in the same format.

## Related repositories

- `vasp-gpu-h200-kubeflow`: building and running VASP 6 on H200 GPUs in a Kubeflow notebook cloud
- `vasp-gpu-phonon-qha`: phonon and quasi-harmonic pipeline with VASP on multiple GPUs

## Acknowledgment

This research was supported by the "Advanced GPU Utilization Support Program" funded by the Government of the
Republic of Korea (Ministry of Science and ICT).

## License

Code: Apache License 2.0 (see `LICENSE` and `NOTICE`). Data in `examples/dft_samples/`: CC BY 4.0.
