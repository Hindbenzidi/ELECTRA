#!/usr/bin/env python3
"""Check that every CO2RR adsorbate POSCAR has the expected atoms.

Run from the folder that holds the original (clean-surface) POSCAR and the
adsorbate sub-directories made by prepare_corr.py. Each adsorbate directory
must contain the original atoms plus the atoms of the adsorbate.

Usage:
    validate_corr_structure.py [--dirs CO CO2 ...]
"""
import argparse
import os
import sys
from collections import Counter
from typing import Dict, List, Optional, Tuple

# Atoms added to the surface by prepare_corr.py, per adsorbate directory name
ADDED_ATOMS: Dict[str, Dict[str, int]] = {
    "CO2": {"C": 1, "O": 2},
    "CO": {"C": 1, "O": 1},
    "COOH": {"C": 1, "O": 2, "H": 1},
    "CHO": {"C": 1, "O": 1, "H": 1},
    "OH": {"O": 1, "H": 1},
    "OCCO": {"C": 2, "O": 2},
    "H": {"H": 1},
    "CH2CH2": {"C": 2, "H": 4},
    "CHCH": {"C": 2, "H": 2},
    "CH2": {"C": 1, "H": 2},
    "CHCH2": {"C": 2, "H": 3},
    "CCH2": {"C": 2, "H": 2},
    "CHCH3": {"C": 2, "H": 4},
    "COCOH": {"C": 2, "O": 2, "H": 1},
    "CCO": {"C": 2, "O": 1},
    "HCCO": {"C": 2, "O": 1, "H": 1},
    "OCHCH": {"C": 2, "O": 1, "H": 3},
}


def read_poscar_composition(directory: str) -> Tuple[List[str], List[int]]:
    """Read element symbols and counts from a VASP5 POSCAR."""
    path = os.path.join(directory, "POSCAR")
    try:
        with open(path) as f:
            lines = f.readlines()
        types = lines[5].split()
        counts = [int(x) for x in lines[6].split()]
    except Exception as exc:
        raise IOError(f"Error reading {path}: {exc}")
    if len(types) != len(counts):
        raise IOError(f"{path}: species and count lines differ in length")
    return types, counts


def merge_by_element(types: List[str], counts: List[int]) -> Dict[str, int]:
    """Sum counts per element (the species line may list an element more than once)."""
    total: Counter = Counter()
    for element, count in zip(types, counts):
        total[element] += count
    return dict(total)


def find_adsorbate_dirs(explicit: Optional[List[str]]) -> List[str]:
    if explicit:
        return explicit
    return sorted(d for d in ADDED_ATOMS if os.path.isdir(d))


def validate_directory(name: str, original: Dict[str, int]) -> bool:
    print(f"\nProcessing {name}:")
    if not os.path.exists(os.path.join(name, "POSCAR")):
        print("  POSCAR not found")
        return False
    if name not in ADDED_ATOMS:
        print(f"  Unknown adsorbate name '{name}'; known: {', '.join(sorted(ADDED_ATOMS))}")
        return False

    try:
        types, counts = read_poscar_composition(name)
    except IOError as exc:
        print(f"  \u2717 {exc}")
        return False
    found = merge_by_element(types, counts)
    print("  Composition: " + ", ".join(f"{t}{c}" for t, c in found.items()) + f"  (total {sum(counts)})")

    expected = Counter(original)
    expected.update(ADDED_ATOMS[name])
    valid = True
    for element in sorted(set(expected) | set(found)):
        if found.get(element, 0) != expected.get(element, 0):
            print(f"  \u2717 {element}: expected {expected.get(element, 0)}, found {found.get(element, 0)}")
            valid = False

    repeated = [e for e, n in Counter(types).items() if n > 1]
    if repeated:
        print(
            "  Note: species line lists "
            + ", ".join(repeated)
            + " more than once; the POTCAR must repeat that pseudopotential in the same order."
        )

    print("  \u2713 Structure is valid" if valid else "  \u2717 Structure validation failed")
    return valid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dirs", nargs="*", help="Adsorbate directories (default: all known ones present)")
    args = parser.parse_args()

    try:
        types, counts = read_poscar_composition(".")
    except IOError as exc:
        print(exc)
        print("Run this from the folder that holds the original surface POSCAR and the adsorbate sub-directories.")
        sys.exit(1)
    original = merge_by_element(types, counts)
    print("Original POSCAR composition: " + ", ".join(f"{t}{c}" for t, c in original.items()))

    directories = find_adsorbate_dirs(args.dirs)
    if not directories:
        print("No adsorbate directories found.")
        sys.exit(1)

    results = {d: validate_directory(d, original) for d in directories}
    failed = [d for d, ok in results.items() if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} structures valid")
    if failed:
        print("Check: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
