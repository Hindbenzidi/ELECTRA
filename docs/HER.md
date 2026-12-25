[← Back to README](../README.md)

# HER — Hydrogen Evolution Reaction (scripts in `HER/`)

| Script | Purpose |
|---|---|
| `prepare_her_perovskite.py` | Generates H/H2O/OH adsorbate structures on perovskite Sn/Pb sites |
| `setup_her.py` | Configures INCAR/KPOINTS/run.sh for clean, MH, MH2O, MOH-H directories |
| `validate_her_structure.py` | Checks atom counts match expected adsorbate additions |
| `submit_her.py` | Asks for a job-name prefix and runs `sbatch run.sh` in each structure directory (needs INCAR, KPOINTS, POTCAR, POSCAR, run.sh) |
| `setup_zpe_her.py` | Builds frequency-calculation `ZPE/` directories from relaxed CONTCARs (does not create a POTCAR) |
| `submit_zpe_her.py` | Runs `setup_zpe_her.py`, checks each `ZPE/` folder, then submits `sbatch run.sh` with a job-name prefix |
| `analyze_adsorbates_her.py` | Checks adsorbate bond distances (Sn-H, Sn-O, O-H) against expected values |
| `process_her.py` | Processes each termination directory: reads OUTCAR energies and thermal corrections, builds the HER free-energy profiles at one temperature or a range, and writes results and plots to `--output-dir` (default `results`). Options: `--temp`, `--temp-range`, `--style`, `--terminations`. |
| `her_plot.py` | Extracts energies, applies ZPE corrections, plots HER reaction diagrams |

**Thermal input (HER):** `process_her.py` and `her_plot.py` need a VASPKIT-style `thermal_vaspkit.dat` (lines such as `Zero-point energy E_ZPE`, `Thermal correction to H(T)` and the entropy term) in `<termination>/MH/ZPE/`, written from the finished ZPE calculation of the MH structure. If it is missing, `process_her.py` stops for that termination with "Failed to get thermal properties". The HER scripts do not read phonopy `thermal_properties.yaml` files.

**POTCAR in HER:** no HER script creates or copies a POTCAR. Put one in every structure directory before `submit_her.py`, and in every `ZPE/` folder before `submit_zpe_her.py`. Because `submit_zpe_her.py` runs setup, validation and submission in one go and stops if a `ZPE/` POTCAR is missing, run `setup_zpe_her.py` first, add the POTCARs, then run `submit_zpe_her.py`; the second run keeps the POTCARs you added.

`HER_bonds.json` stores metal–adsorbate bond-length defaults and binding rules (Pt, Pd, Rh, Ni, Co, Fe, Cu, Ru, Ir, and non-metal sites).

**HER folder layout** (one directory per termination, e.g. `Sn_term/`):

```
<termination>/
├── clean/          bare surface (OUTCAR)
├── MH/             H-adsorbed structure (OUTCAR)
│   └── ZPE/        frequency run: OUTCAR + thermal_vaspkit.dat
└── MH2O/, MOH-H/   other structures (optional)
```

Run `process_her.py` from inside a termination directory (it defaults to `--terminations .`), or pass several termination directories: `process_her.py --terminations Sn_term A_term`. `her_plot.py [DIR ...]` uses the same folders but reads different files: `process_her.py` reads `clean/OUTCAR` and `MH/ZPE/OUTCAR`; `her_plot.py` reads `clean/OSZICAR` and `MH/OSZICAR`; both read `MH/ZPE/thermal_vaspkit.dat`. A normal VASP run writes all of these.

**Workflow:** `prepare_her_perovskite.py <OH_site_index> <H_site_index>` → `setup_her.py` → `validate_her_structure.py` → `submit_her.py` → (relax) → `setup_zpe_her.py` → add a POTCAR to each `ZPE/` folder → `submit_zpe_her.py` → (ZPE calc) → `analyze_adsorbates_her.py` → `process_her.py` / `her_plot.py`
