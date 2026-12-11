#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pick evenly spaced frames from a LAMMPS trajectory and write one VASP single-point folder per frame.

Input : a LAMMPS text dump written with  "dump ... custom N file id type element xu yu zu"
Output: <out>/sp/<i>/POSCAR  (i = 1..n), plus INCAR/KPOINTS/POTCAR copied from --template if given.

Examples
    python sample_frames.py 500K/traj.lammpstrj --out sp_500K --n 600 --skip 1000 --template vasp_template
    python sample_frames.py 500K/traj.lammpstrj --out sp_500K --n 600 --dry-run

Atoms are written sorted by element so that one POTCAR fits every folder; the element order is printed.
"""
import argparse
import shutil
from pathlib import Path

from ase.io import iread, write


def count_frames(path):
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("ITEM: TIMESTEP"):
                n += 1
    return n


def choose_indices(n_total, n_pick, skip):
    """n_pick indices spread evenly over [skip, n_total)."""
    avail = n_total - skip
    if avail <= 0:
        raise SystemExit(f"[ERROR] trajectory has {n_total} frames, nothing left after skipping {skip}")
    n_pick = min(n_pick, avail)
    if n_pick == 1:
        return [skip]
    step = (avail - 1) / (n_pick - 1)
    return sorted({skip + int(round(i * step)) for i in range(n_pick)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trajectory", help="LAMMPS text dump (id type element xu yu zu)")
    ap.add_argument("--out", required=True, help="output folder, e.g. sp_500K")
    ap.add_argument("--n", type=int, default=600, help="number of frames to pick (default 600)")
    ap.add_argument("--skip", type=int, default=0, help="frames to discard at the start (equilibration)")
    ap.add_argument("--template", help="folder with INCAR, KPOINTS and POTCAR to copy into every calculation folder")
    ap.add_argument("--start-id", type=int, default=1, help="number of the first calculation folder (default 1)")
    ap.add_argument("--dry-run", action="store_true", help="only report what would be written")
    args = ap.parse_args()

    n_total = count_frames(args.trajectory)
    picks = choose_indices(n_total, args.n, args.skip)
    print(f"[INFO] {args.trajectory}: {n_total} frames, picking {len(picks)} "
          f"(first {picks[0]}, last {picks[-1]}, after skipping {args.skip})")
    if args.dry_run:
        return

    out = Path(args.out) / "sp"
    template = Path(args.template) if args.template else None
    wanted = set(picks)
    k = args.start_id
    order = None
    for i, atoms in enumerate(iread(args.trajectory, format="lammps-dump-text")):
        if i not in wanted:
            continue
        atoms.wrap()
        d = out / str(k)
        d.mkdir(parents=True, exist_ok=True)
        write(str(d / "POSCAR"), atoms, format="vasp", direct=True, sort=True)
        if template is not None:
            for name in ("INCAR", "KPOINTS", "POTCAR"):
                src = template / name
                if src.is_file():
                    shutil.copy(src, d / name)
        if order is None:
            order = sorted(set(atoms.get_chemical_symbols()))
        k += 1
    print(f"[DONE] wrote {k - args.start_id} folders under {out}")
    print(f"[INFO] element order in every POSCAR (POTCAR must follow it): {' '.join(order or [])}")


if __name__ == "__main__":
    main()
