![ELECTRA: HER, OER and CORR workflows plus an MCP server for AI assistants](docs/banner.svg)

[DOI: 10.5281/zenodo.25627860](https://doi.org/10.5281/zenodo.25627860)

**VASP electrocatalysis workflows (HER, OER, CO2 reduction) that you can drive from an AI assistant.** Prepare structures, set up and submit VASP jobs, and turn the results into free-energy diagrams, overpotentials and volcano plots, either with the scripts or by asking an assistant through the built-in [MCP server](docs/mcp.md).

## Quick start

```bash
git clone https://github.com/Hindbenzidi/ELECTRA.git
cd ELECTRA
pip install .                # installs the `electra-mcp` command (mcp, numpy, ase, pyyaml)
pip install ".[full]"        # optional: plotting and Excel export (matplotlib, pandas, pymatgen, ...)
```

**Use it from an AI assistant (MCP):**

```bash
claude mcp add electra -- electra-mcp
```

Then ask in plain words, for example:

- "Validate the CORR structures in `~/work/Cu_site5`."
- "Compute the HER free-energy profiles for Sn_term and A_term in `~/work/her`."
- "Rank OER sites site_12, site_13 and site_14 at 298 K."

Job-submitting tools only do a dry run until you confirm. Other MCP clients: register the command `electra-mcp`. Details, tool list and safety notes: [docs/mcp.md](docs/mcp.md).

**Use the scripts directly:** each reaction has its own pipeline (prepare → setup → validate → submit → relax → thermal corrections → process/plot). See the guides below.

## What you need

- Python 3.10+, VASP (tested with 6.x), a SLURM cluster
- **Your own POTCARs.** No script creates or copies a POTCAR: put yours in every calculation directory (including each `ZPE/` folder), with elements in the same order as the POSCAR.
- Optional: `vaspkit` or `phonopy` for thermal/ZPE corrections

## Guides

| Reaction | What you get | Guide |
|---|---|---|
| **HER** (hydrogen evolution) | Hydrogen binding free energy, HER diagrams | [docs/HER.md](docs/HER.md) |
| **OER** (oxygen evolution) | Step free energies, overpotential, volcano plots | [docs/OER.md](docs/OER.md) |
| **CORR** (CO2 reduction) | Free-energy profile of the CO2 → C2H4 intermediates | [docs/CORR.md](docs/CORR.md) |
| Cluster settings and notes | Neutral `run.sh`, POTCAR order | [docs/configuration.md](docs/configuration.md) |

Results are thermodynamic descriptors (computational hydrogen electrode, U = 0 V). Kinetic barriers and solvent effects are not modelled.

## License

Released under the [MIT License](LICENSE).
