#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""POSCAR -> LAMMPS data file, with an optional supercell.

The LAMMPS atom types follow --elements (type 1 = first element, ...). Use the same order in
"pair_coeff * * <elements>" of the LAMMPS input.

Example
    python poscar_to_lammps.py POSCAR --elements Li Al F --supercell 2 2 2 --out structure.data
"""
import argparse

from ase.io import read, write


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("poscar")
    ap.add_argument("--elements", nargs="+", required=True, help="element order = LAMMPS type order, e.g. Li Al F")
    ap.add_argument("--supercell", nargs=3, type=int, default=[1, 1, 1], metavar=("NA", "NB", "NC"))
    ap.add_argument("--out", default="structure.data")
    args = ap.parse_args()

    atoms = read(args.poscar)
    print(f"[INFO] loaded {args.poscar}: {len(atoms)} atoms, {atoms.get_chemical_formula()}")
    missing = sorted(set(atoms.get_chemical_symbols()) - set(args.elements))
    if missing:
        raise SystemExit(f"[ERROR] elements in the structure but not in --elements: {' '.join(missing)}")

    atoms = atoms.repeat(tuple(args.supercell))
    print(f"[INFO] supercell {tuple(args.supercell)}: {len(atoms)} atoms, cell lengths {atoms.cell.lengths()} A")

    write(args.out, atoms, format="lammps-data", atom_style="atomic", specorder=args.elements, masses=True)
    print(f"[INFO] wrote {args.out}")
    print(f"[INFO] LAMMPS line: pair_coeff * * {' '.join(args.elements)}")


if __name__ == "__main__":
    main()
