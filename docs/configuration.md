[← Back to README](../README.md)

# Configuration and notes

- Generated `run.sh` files are neutral: `--account=YOUR_ACCOUNT`, no QoS or module lines, and `srun vasp_std`. Edit `run.sh` (or the template in your surface folder) for your cluster, including `--ntasks` (default 48) and any partition or QoS lines.

## Notes

- POTCAR files are never stored in this repo. HER expects you to place a POTCAR in each calculation directory (including `ZPE/`); OER setup scripts do not create or copy them either (including into `ZPE/` folders and the gas-phase H2/H2O folders); supply your own.

- The prepared POSCARs may list an element twice in the species line (e.g. `Cu C O O`). Build the POTCAR in that same order (duplicates included), or merge the entries yourself; the validators print a note when this happens.
