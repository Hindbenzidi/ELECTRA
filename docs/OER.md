[← Back to README](../README.md)

# OER — Oxygen Evolution Reaction (scripts in `OER/`)

| Script | Purpose |
|---|---|
| `prepare_oer.py` | Generates M, MO, MOH, MOOH structures on a selected metal site with metal-specific defaults |
| `setup_oer.py` | Configures INCAR (GGA/HSE), KPOINTS, run.sh; installs auto-ZPE hooks |
| `setup_gas_oer.py` | Builds isolated gas-phase references (H2, H2O); there is no submit script for them: add a POTCAR and run `sbatch run.sh` in each folder yourself (or use `vasp_oer_workflow.py`) |
| `validate_oer_structure.py` | Verifies atom counts for MO/MOH/MOOH match expected compositions |
| `submit_oer.py` | Interactive SLURM submission for M/MO/MOH/MOOH relaxations |
| `setup_zpe_oer.py` | Prepares frequency-calculation directories (IBRION=5, NSW=1, NFREE=2) |
| `submit_zpe_oer.py` | Interactive SLURM submission for ZPE jobs |
| `generate_thermal_oer.py` | Computes ZPE/enthalpy/entropy via ASE `HarmonicThermo`/`IdealGasThermo` |
| `oer_site_analysis.py` | Computes binding energies, validates geometry, ranks sites, writes `site_result.json` |
| `bader_oer_analysis.py` | Extracts Bader charge distributions from OUTCAR |
| `plot_dos_oer.py` | Plots density of states from `vasprun.xml` (pymatgen) |
| `process_oer.py` | Processes one site directory: reads the M, MO, MOH and MOOH energies, adds thermal corrections, computes the OER step free energies and overpotential, and writes `results/process_result.json` plus plots (OER diagram, adsorption energies, step bars). Options: `--gas-root`, `--style`, `--temperature`, `--potential`, `--no-additional-temperatures`, `--debug-output`. |
| `oer_volcano.py` | Builds OER overpotential volcano plots across sites |
| `plot_oer_dataset.py` | Cross-site comparison plots (overpotential, rate-limiting step, binding trends) |
| `export_oer_site_table.py` | Exports site results to Excel/CSV |
| `vasp_oer_workflow.py` | Orchestrates the full pipeline above end-to-end |
| `run.sh` | SLURM job template for VASP execution |

**Thermal input (OER):** `process_oer.py` looks, for each structure folder, for `ZPE/thermal_vaspkit.dat`, `ZPE/thermal_properties.yaml`, `phonopy/thermal_properties.yaml`, `thermal_vaspkit.dat` and `thermal_properties.yaml`, in that order, and uses the first one it can parse (VASPKIT text or phonopy YAML). `generate_thermal_oer.py` can write `thermal_vaspkit.dat` from finished ZPE calculations. A structure without a usable thermal file triggers a warning and falls back to its raw DFT energy (no thermal correction), so check the log; the bare surface needs none and is used with its total energy only.

`oer_initial_bonds.json` stores metal-specific adsorption geometry defaults (M-O, M-OH, M-OOH distances/angles) for Co, Ni, Fe, Mn, Cu, Pt, Ru, Ir.

**Workflow:** `prepare_oer.py <N>` → `setup_oer.py` / `setup_gas_oer.py` → `validate_oer_structure.py` → `submit_oer.py` → (relax) → `setup_zpe_oer.py` → `submit_zpe_oer.py` → (ZPE calc) → `generate_thermal_oer.py` → `process_oer.py` → `oer_site_analysis.py` → `bader_oer_analysis.py` / `plot_dos_oer.py` → `oer_volcano.py` / `plot_oer_dataset.py` / `export_oer_site_table.py`

Alternatively, `vasp_oer_workflow.py` drives the entire pipeline interactively.
