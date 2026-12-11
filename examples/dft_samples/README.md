# DFT data samples (CC BY 4.0)

Samples and a specification table of the four VASP DFT datasets released from this project. The full datasets
are registered on KISTI DataON (one record per dataset; under review as of December 2026).

- `dataset_spec.csv`: one row per dataset (elements, number of calculations and frames, range of atom counts,
  calculation types, functional, ENCUT, files)
- `<dataset>_sample.csv`: the sampled calculations, one row each (type, number of atoms, formula, energies,
  convergence flags, settings)
- `<dataset>_sample.extxyz`: final frame of the same calculations (cell, positions, energy, forces, stress) in
  extended XYZ

```python
from ase.io import read
frames = read("fluoride_SE_sample.extxyz", index=":")
print(len(frames), frames[0].get_potential_energy(), frames[0].get_forces().shape)
```

Units: positions and cell in Å, energies in eV, forces in eV/Å; the VASP stress is stored as `vasp_stress_kB`
(kBar, order XX YY ZZ XY YZ ZX, VASP sign convention). Column definitions are in the README of each DataON dataset.

License: CC BY 4.0. Please cite the corresponding DataON dataset. Some starting structures of the
halide/oxyhalide/sulfide set were taken from the supporting information of published papers; the references are
given in the README of that dataset.

The `files` and `dft_file` columns give the file names as registered on DataON (the files of the
halide/oxyhalide/sulfide set carry the prefix `oxyhalide2_`); `calc_id` is the identifier used in the DataON tables.
