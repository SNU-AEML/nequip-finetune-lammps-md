#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Vibrational density of states (VDOS) from the velocity autocorrelation function written by LAMMPS.

Input : vacf_all.dat or vacf_element.dat from md/in.nvt.lammps (fix ave/correlate ... ave running).
        The file holds one block per output step; the last block (longest average) is used.
Output: CSV with the frequency axis (THz and cm^-1) and one VDOS column per VACF column,
        each normalised to unit area. VDOS(f) is the cosine transform of VACF(t)/VACF(0) with a Hann window.

Example
    python vacf_to_vdos.py 500K/vacf_element.dat --dt-fs 1.0 --names Li Al F --out vdos_500K.csv
"""
import argparse

import numpy as np

THZ_TO_CM1 = 33.35641


def read_last_block(path):
    """Return (lag_steps, values[n_lag, n_col]) of the last block of a fix ave/correlate file."""
    block, last = [], None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            if len(p) == 2:                      # "timestep n_lags" starts a new block
                if block:
                    last = block
                block = []
            else:                                # index timedelta ncount value...
                block.append([float(x) for x in p])
    if block:
        last = block
    if not last:
        raise SystemExit(f"[ERROR] no data block in {path}")
    a = np.array(last)
    ok = a[:, 2] > 0                             # lags that have at least one sample
    return a[ok, 1], a[ok, 3:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vacf", help="vacf_all.dat or vacf_element.dat")
    ap.add_argument("--dt-fs", type=float, default=1.0, help="MD timestep in fs (default 1.0)")
    ap.add_argument("--names", nargs="*", help="column names, e.g. Li Al F")
    ap.add_argument("--fmax-thz", type=float, default=40.0, help="highest frequency written (THz, default 40)")
    ap.add_argument("--out", default="vdos.csv")
    args = ap.parse_args()

    lag, val = read_last_block(args.vacf)
    t_ps = lag * args.dt_fs * 1e-3
    dt_ps = t_ps[1] - t_ps[0]
    n = len(t_ps)
    names = args.names if args.names and len(args.names) == val.shape[1] else [f"col{i+1}" for i in range(val.shape[1])]

    window = 0.5 * (1.0 + np.cos(np.pi * np.arange(n) / n))       # Hann window, 1 at t = 0
    freq = np.fft.rfftfreq(2 * n, d=dt_ps)                        # THz (1/ps), zero-padded to 2n
    sel = freq <= args.fmax_thz
    cols = []
    for j in range(val.shape[1]):
        c = val[:, j] / val[0, j] * window
        spec = np.fft.rfft(c, n=2 * n).real * dt_ps               # one-sided cosine transform
        spec = np.clip(spec, 0.0, None)
        f_sel, s_sel = freq[sel], spec[sel]
        area = float(np.sum(0.5 * (s_sel[1:] + s_sel[:-1]) * np.diff(f_sel)))   # trapezoid rule
        cols.append(spec[sel] / area if area > 0 else spec[sel])
        print(f"{names[j]:>6s}: peak at {freq[sel][np.argmax(cols[-1])]:.2f} THz")

    out = np.column_stack([freq[sel], freq[sel] * THZ_TO_CM1] + cols)
    np.savetxt(args.out, out, delimiter=",", header="freq_THz,freq_cm-1," + ",".join(f"vdos_{x}" for x in names), comments="")
    print(f"[DONE] {n} lags ({t_ps[-1]:.3f} ps), resolution {freq[1]:.3f} THz -> {args.out}")


if __name__ == "__main__":
    main()
