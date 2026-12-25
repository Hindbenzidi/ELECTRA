#!/usr/bin/env python3
import os
import sys
import numpy as np
from typing import Dict, List, Tuple


def read_poscar_composition(directory: str) -> Tuple[List[str], List[int]]:
    """Read atom types and counts from POSCAR"""
    poscar_path = os.path.join(directory, "POSCAR")
    try:
        with open(poscar_path, "r") as f:
            lines = f.readlines()
            atom_types = lines[5].split()
            atom_counts = [int(x) for x in lines[6].split()]
            return atom_types, atom_counts
    except Exception as e:
        raise IOError(f"Error reading POSCAR in {directory}: {e}")


def merge_by_element(types: List[str], counts: List[int]) -> Dict[str, int]:
    """Sum counts per element (the species line may list an element more than once)."""
    total: Dict[str, int] = {}
    for element, count in zip(types, counts):
        total[element] = total.get(element, 0) + count
    return total


def validate_structures() -> None:
    """Validate all generated structures"""
    directories = ["clean", "MH", "MH2O", "MOH-H"]

    # Expected total atoms for each structure type
    # These are the changes from the original structure
    expected_additions = {
        "clean": {},  # No additions for clean structure
        "MH": {"H": 1},  # MH adds one H
        "MH2O": {"O": 1, "H": 2},  # MH2O adds one O and two H
        "MOH-H": {"O": 1, "H": 2},  # MOH-H adds one O and two H (one for OH, one separate H)
    }

    # First read original POSCAR composition
    try:
        orig_types, orig_counts = read_poscar_composition(".")
        print("\nOriginal POSCAR composition:")
        for t, c in zip(orig_types, orig_counts):
            print(f"  {t}: {c}")
        print(f"  Total atoms: {sum(orig_counts)}")

        # Verify presence of required elements (Sn and I/F/N)
        has_ligand = any(x in orig_types for x in ["I", "F", "N"])
        if not has_ligand:
            print("  Warning: Structure should contain I, F, or N as ligands")

    except Exception as e:
        print(f"Error reading original POSCAR: {e}")
        return

    # Create dictionary of original composition
    orig_composition = merge_by_element(orig_types, orig_counts)

    # Process each structure
    for dir_name in directories:
        print(f"\nProcessing {dir_name} structure:")

        # Check if directory exists
        if not os.path.exists(dir_name):
            print(f"  Directory {dir_name} not found")
            continue

        # Check if POSCAR exists
        if not os.path.exists(os.path.join(dir_name, "POSCAR")):
            print(f"  POSCAR not found in {dir_name}")
            continue

        try:
            # Read new composition
            new_types, new_counts = read_poscar_composition(dir_name)
            new_composition = merge_by_element(new_types, new_counts)

            print(f"  Composition:")
            for t, c in new_composition.items():
                print(f"    {t}: {c}")
            print(f"    Total atoms: {sum(new_counts)}")
            repeated = sorted({t for t in new_types if new_types.count(t) > 1})
            if repeated:
                print(
                    f"    Note: species line lists {', '.join(repeated)} more than once; "
                    "the POTCAR must repeat that pseudopotential in the same order."
                )

            # Validate
            print("  Validation:")
            valid = True

            # For clean structure, verify it matches original exactly
            if dir_name == "clean":
                if new_composition != orig_composition:
                    print("    Error: Clean structure doesn't match original")
                    valid = False
            else:
                # Check that original atoms are preserved
                for atom_type, orig_count in orig_composition.items():
                    if atom_type not in new_composition:
                        print(f"    Error: Missing original atom type {atom_type}")
                        valid = False
                        continue

                    # For atoms being added (like O), we need to check against expected additions
                    expected_addition = expected_additions[dir_name].get(atom_type, 0)
                    expected_total = orig_count + expected_addition

                    if new_composition[atom_type] != expected_total:
                        print(
                            f"    Error: Count mismatch for {atom_type}: expected {expected_total}, got {new_composition[atom_type]}"
                        )
                        valid = False

                # Check that new atoms are present
                for atom_type, expected_count in expected_additions[dir_name].items():
                    if atom_type not in new_composition:
                        print(f"    Error: Missing added atom type {atom_type}")
                        valid = False
                    elif atom_type not in orig_composition:
                        # For completely new atoms (like H)
                        if new_composition[atom_type] != expected_count:
                            print(
                                f"    Error: Incorrect count for new {atom_type}: expected {expected_count}, got {new_composition[atom_type]}"
                            )
                            valid = False

            # Check selective dynamics for MOH-H
            if dir_name == "MOH-H":
                try:
                    with open(os.path.join(dir_name, "POSCAR"), "r") as f:
                        lines = f.readlines()
                        if len(lines) < 8 or not lines[7].strip().lower().startswith("s"):
                            print("    Warning: Missing selective dynamics flags")
                except Exception as e:
                    print(f"    Error checking selective dynamics: {e}")

            # Final validation message
            if valid:
                print(
                    f"    ✓ Structure is valid (Original atoms preserved + {dir_name} additions)"
                )
            else:
                print("    ✗ Structure validation failed")

        except Exception as e:
            print(f"  Error processing {dir_name}: {e}")


def main():
    try:
        validate_structures()
    except Exception as e:
        print(f"Error during validation: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()