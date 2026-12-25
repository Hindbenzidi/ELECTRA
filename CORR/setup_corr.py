#!/usr/bin/env python3
"""Prepare CO2RR calculation directories.

Run from the folder that holds the template INCAR / KPOINTS / run.sh and one
sub-directory per adsorbate (as made by prepare_corr.py). The templates are
copied into every sub-directory and an INCAR preset is applied.

Usage:
    setup_corr.py [--preset CO2RR|CO2RR_ZPE|CO2RR_SP|none] [--dirs CO CO2 ...] [--force]
"""
import argparse
import os
import re
import shutil
import sys
from typing import Dict, List, Optional, Tuple

TEMPLATE_FILES = ["INCAR", "KPOINTS", "run.sh"]
EXCLUDED_DIRS = {"logs", "ZPE", "__pycache__"}

PRESETS = {
    "CO2RR": {
        "ENCUT": "520",
        "EDIFF": "1E-6",
        "NELM": "200",
        "NELMIN": "6",
        "ALGO": "Normal",
        "ISMEAR": "0",
        "SIGMA": "0.05",
        "IBRION": "2",
        "NSW": "200",
        "ISIF": "2",
        "EDIFFG": "-0.03",
        "ISPIN": "2",
        "MAGMOM": "0.6",
        "IVDW": "12",
        "GGA": "RP",
        "LDIPOL": ".TRUE.",
        "IDIPOL": "3",
        "DIPOL": "0.5 0.5 0.5",
        "LREAL": "Auto",
        "NCORE": "4",
        "KPAR": "2",
        "LWAVE": ".TRUE.",
        "LCHARG": ".TRUE.",
        "LAECHG": ".TRUE.",
        "LORBIT": "11",
    },
    "CO2RR_ZPE": {
        "IBRION": "5",
        "NFREE": "2",
        "POTIM": "0.015",
        "NSW": "1",
        "ISIF": "2",
        "EDIFF": "1E-6",
        "ENCUT": "520",
        "PREC": "Accurate",
        "ISYM": "0",
        "ISMEAR": "0",
        "SIGMA": "0.05",
        "IVDW": "12",
        "GGA": "RP",
        "NCORE": "4",
        "LREAL": ".FALSE.",
        "NWRITE": "3",
    },
    "CO2RR_SP": {
        "IBRION": "-1",
        "NSW": "0",
        "ENCUT": "520",
        "EDIFF": "1E-6",
        "ISMEAR": "0",
        "SIGMA": "0.05",
        "IVDW": "12",
        "GGA": "RP",
        "LORBIT": "11",
        "NEDOS": "3000",
        "LCHARG": ".TRUE.",
    },
}


def find_structure_dirs(explicit: Optional[List[str]] = None) -> List[str]:
    """Return directories to process: the given ones, or every sub-directory with a POSCAR."""
    if explicit:
        return explicit
    return sorted(
        d
        for d in os.listdir(".")
        if os.path.isdir(d)
        and not d.startswith((".", "_"))
        and d not in EXCLUDED_DIRS
        and os.path.exists(os.path.join(d, "POSCAR"))
    )


def read_poscar_info(poscar_path: str) -> Tuple[List[str], List[int]]:
    """Read element symbols and counts from a VASP5 POSCAR."""
    with open(poscar_path) as f:
        lines = f.readlines()
    types = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    if len(types) != len(counts):
        raise ValueError("species and count lines differ in length")
    return types, counts


def set_incar_tags(incar_path: str, tags: Dict[str, str], natoms: int) -> None:
    """Set each tag in the INCAR, replacing existing lines and appending missing ones."""
    with open(incar_path) as f:
        lines = f.readlines()
    remaining = dict(tags)
    out = []
    for line in lines:
        key = line.split("=")[0].split("#")[0].strip().upper()
        if key in remaining:
            value = remaining.pop(key)
            if key == "MAGMOM" and re.fullmatch(r"[-+]?\d*\.?\d+", value):
                value = f"{natoms}*{value}"  # a single number would only set the first atom
            out.append(f"{key} = {value}\n")
        elif key in tags:
            continue  # duplicate of a tag already written
        else:
            out.append(line)
    if out and not out[-1].endswith("\n"):
        out[-1] += "\n"
    for key, value in remaining.items():
        if key == "MAGMOM" and re.fullmatch(r"[-+]?\d*\.?\d+", value):
            value = f"{natoms}*{value}"
        out.append(f"{key} = {value}\n")
    with open(incar_path, "w") as f:
        f.writelines(out)


def setup_directory(directory: str, preset: Optional[str], force: bool) -> None:
    print(f"\nProcessing {directory}:")
    for name in TEMPLATE_FILES:
        target = os.path.join(directory, name)
        if not os.path.exists(name):
            continue
        if os.path.exists(target) and not force:
            print(f"  - {name} already present (use --force to overwrite)")
            continue
        shutil.copy2(name, target)
        print(f"  \u2713 Copied {name}")

    try:
        types, counts = read_poscar_info(os.path.join(directory, "POSCAR"))
    except Exception as exc:
        print(f"  \u2717 Cannot read POSCAR: {exc}")
        return
    print("  Composition: " + ", ".join(f"{t}{c}" for t, c in zip(types, counts)))

    incar = os.path.join(directory, "INCAR")
    if not os.path.exists(incar):
        print("  \u2717 INCAR not found (put a template INCAR in the current folder)")
        return
    if preset:
        set_incar_tags(incar, PRESETS[preset], sum(counts))
        print(f"  \u2713 Applied INCAR preset {preset}")

    if not os.path.exists(os.path.join(directory, "POTCAR")):
        print("  Note: no POTCAR here; add your own before submitting.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preset", default="CO2RR", choices=list(PRESETS) + ["none"],
                        help="INCAR preset to apply (default: CO2RR)")
    parser.add_argument("--dirs", nargs="*", help="Directories to process (default: all with a POSCAR)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing INCAR/KPOINTS/run.sh")
    args = parser.parse_args()

    directories = find_structure_dirs(args.dirs)
    if not directories:
        print("No directories with a POSCAR found.")
        sys.exit(1)
    for directory in directories:
        if not os.path.isdir(directory):
            print(f"\n\u2717 Directory {directory} not found, skipping...")
            continue
        setup_directory(directory, None if args.preset == "none" else args.preset, args.force)
    print("\nSetup completed!")


if __name__ == "__main__":
    main()
