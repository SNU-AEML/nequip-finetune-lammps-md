#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Diffusion coefficient and Nernst-Einstein conductivity from the MSD column of thermo_prod.dat.

thermo_prod.dat is written by md/in.nvt.lammps (fix print): header "step time temp pe ke etot msd_Li ..."
with time in ps and MSD in A^2 (total 3D mean squared displacement, centre-of-mass motion removed).

    D     = slope(MSD vs t) / 6
    sigma = n q^2 D / (kB T),  n = N_carrier / V          (Haven ratio 1, i.e. uncorrelated ion motion)

The fit uses the part of the run after --skip-ps. The uncertainty is the standard error of the slopes fitted
separately in --blocks consecutive blocks.

Example
    python msd_diffusion.py 500K/thermo_prod.dat --column msd_Li --temp 500 --n-carrier 192 --volume 6300.5
"""
import argparse

import numpy as np

KB_J = 1.380649e-23        # J/K
E_C = 1.602176634e-19      # C


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().lstrip("#").split()
    data = np.loadtxt(path, skiprows=1, ndmin=2)
    return header, data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("thermo", help="thermo_prod.dat")
    ap.add_argument("--column", default="msd_Li", help="MSD column name (default msd_Li)")
    ap.add_argument("--skip-ps", type=float, default=0.0, help="time to discard at the start of the file (ps)")
    ap.add_argument("--blocks", type=int, default=5, help="number of blocks for the error estimate (default 5)")
    ap.add_argument("--temp", type=float, help="temperature (K), needed for the conductivity")
    ap.add_argument("--n-carrier", type=int, help="number of mobile ions in the cell")
    ap.add_argument("--volume", type=float, help="cell volume (A^3)")
    ap.add_argument("--charge", type=float, default=1.0, help="ion charge in units of e (default 1)")
    args = ap.parse_args()

    header, data = load(args.thermo)
    if args.column not in header:
        raise SystemExit(f"[ERROR] column {args.column} not in header: {' '.join(header)}")
    t = data[:, header.index("time")]
    msd = data[:, header.index(args.column)]
    t = t - t[0]
    keep = t >= args.skip_ps
    t, msd = t[keep], msd[keep]
    if len(t) < 10:
        raise SystemExit("[ERROR] fewer than 10 points left after --skip-ps")

    slope, intercept = np.polyfit(t, msd, 1)                 # A^2/ps
    d_cm2s = slope / 6.0 * 1e-4                              # 1 A^2/ps = 1e-4 cm^2/s

    slopes = []
    for tb, mb in zip(np.array_split(t, args.blocks), np.array_split(msd, args.blocks)):
        if len(tb) >= 5:
            slopes.append(np.polyfit(tb, mb, 1)[0])
    err = np.std(slopes, ddof=1) / np.sqrt(len(slopes)) / 6.0 * 1e-4 if len(slopes) > 1 else float("nan")

    print(f"file            : {args.thermo}")
    print(f"fit window      : {t[0]:.2f} - {t[-1]:.2f} ps ({len(t)} points), MSD {msd[0]:.3f} -> {msd[-1]:.3f} A^2")
    print(f"D ({args.column}) : {d_cm2s:.4e} cm^2/s   (+/- {err:.1e} from {len(slopes)} blocks)")
    if msd[-1] - msd[0] < 10.0:
        print("[note] MSD grew by less than 10 A^2 in the fit window: the diffusive regime may not be reached")

    if args.temp and args.n_carrier and args.volume:
        n = args.n_carrier / (args.volume * 1e-24)          # ions per cm^3
        sigma = n * (args.charge * E_C) ** 2 * d_cm2s / (KB_J * args.temp)   # S/cm
        print(f"sigma (N-E)     : {sigma:.4e} S/cm = {sigma * 1e3:.4f} mS/cm at {args.temp:.0f} K")
    else:
        print("(give --temp, --n-carrier and --volume for the Nernst-Einstein conductivity)")


if __name__ == "__main__":
    main()
