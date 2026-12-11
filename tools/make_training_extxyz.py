#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect VASP single-point results into one extended XYZ file for MLIP training.

Layout expected (the layout written by sample_frames.py):
    sp_<T>K/sp/<i>/vasprun.xml      e.g. sp_300K/sp/17/vasprun.xml

Each frame gets: positions, cell, forces (arrays), energy (eV, also stored as total_energy),
stress (3x3, ASE convention, eV/A^3), temperature_K (from the folder name) and sp_id.

Usage:  python make_training_extxyz.py [output.extxyz]      (run in the folder that holds sp_*K/)
"""
import re
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write


def extract_temperature_from_dirname(name: str):
    """Temperature from a folder name, e.g. sp_100K -> 100."""
    m = re.search(r"(\d+)\s*K", name, re.IGNORECASE)
    return int(m.group(1)) if m else None


def numeric_sort_key(path: Path):
    try:
        return (0, int(path.name))
    except ValueError:
        return (1, path.name)


def main():
    root = Path(".").resolve()
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "training_all.extxyz"

    # every temperature folder named sp_<T>K
    temp_dirs = sorted(
        [p for p in root.iterdir() if p.is_dir() and re.match(r"sp_\d+K$", p.name, re.IGNORECASE)],
        key=lambda p: (extract_temperature_from_dirname(p.name) or 0, p.name),
    )

    if not temp_dirs:
        print(f"[ERROR] no sp_*K folder found in {root}")
        sys.exit(1)

    n_ok = 0
    n_skip = 0

    with open(out_path, "w", encoding="utf-8") as fp:
        for tdir in temp_dirs:
            temperature_K = extract_temperature_from_dirname(tdir.name)
            sp_root = tdir / "sp"

            if not sp_root.is_dir():
                print(f"[skip] {tdir.name}: no sp/ folder")
                continue

            subdirs = sorted(
                [p for p in sp_root.iterdir() if p.is_dir()],
                key=numeric_sort_key,
            )

            for d in subdirs:
                xml_path = d / "vasprun.xml"
                if not xml_path.is_file():
                    print(f"[skip] {tdir.name}/{d.name}: no vasprun.xml")
                    n_skip += 1
                    continue

                try:
                    atoms = read(str(xml_path), index=-1)

                    energy = float(atoms.get_potential_energy())
                    forces = np.array(atoms.get_forces(), dtype=float)

                    try:
                        stress_matrix = np.array(atoms.get_stress(voigt=False), dtype=float)
                    except Exception:
                        stress_matrix = None

                    atoms.calc = None

                    atoms.arrays["forces"] = forces
                    atoms.info["energy"] = energy          # standard ASE key (read by NequIP by default)
                    atoms.info["total_energy"] = energy    # kept for older scripts
                    atoms.info["sp_id"] = int(d.name) if d.name.isdigit() else d.name
                    atoms.info["relpath"] = str(d.relative_to(root))
                    atoms.info["run_id"] = 1

                    if temperature_K is not None:
                        atoms.info["temperature_K"] = temperature_K

                    if stress_matrix is not None:
                        atoms.info["stress"] = stress_matrix

                    write(fp, atoms, format="extxyz")
                    n_ok += 1

                except Exception as e:
                    print(f"[skip] {tdir.name}/{d.name}: {e}")
                    n_skip += 1

    print(f"[DONE] wrote {n_ok} frames -> {out_path}")
    print(f"[DONE] skipped {n_skip} frames")


if __name__ == "__main__":
    main()
