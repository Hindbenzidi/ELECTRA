#!/usr/bin/env python3
import os
import sys
import shutil
import subprocess
from typing import List, Dict, Tuple


def read_poscar_info(poscar_path: str) -> Tuple[List[str], List[int]]:
    """Read atom types and counts from POSCAR"""
    try:
        with open(poscar_path, "r") as f:
            lines = f.readlines()
            atom_types = lines[5].split()
            atom_counts = [int(x) for x in lines[6].split()]
        return atom_types, atom_counts
    except Exception as e:
        raise IOError(f"Error reading POSCAR: {e}")


def copy_and_update_files(directory: str) -> None:
    """Copy and update files for each structure directory"""
    print(f"\nProcessing {directory}:")

    # 1. Copy necessary files
    files_to_copy = ["INCAR", "KPOINTS", "run.sh"]
    for file in files_to_copy:
        if os.path.exists(file):
            try:
                shutil.copy2(file, directory)
                print(f"  ✓ Copied {file}")
            except IOError as e:
                print(f"  ✗ Error copying {file}: {e}")

    # 2. Read POSCAR information
    poscar_path = os.path.join(directory, "POSCAR")
    try:
        atom_types, atom_counts = read_poscar_info(poscar_path)
        print(f"\n  Structure composition:")
        for t, c in zip(atom_types, atom_counts):
            print(f"    {t}: {c}")
    except Exception as e:
        print(f"  ✗ Error reading POSCAR: {e}")
        return

    # 3. Update INCAR
    incar_path = os.path.join(directory, "INCAR")
    if not os.path.exists(incar_path):
        print(f"  ✗ INCAR not found in {directory}")
        return

    try:
        with open(incar_path, "r") as f:
            lines = f.readlines()

        # Remove any existing MAGMOM or LDAU parameters
        new_lines = [
            line
            for line in lines
            if not any(
                param in line.lower()
                for param in ["magmom", "ldaul", "ldauu", "ldauj", "ldauprint"]
            )
        ]

        # Add specific parameters for MOH-H directory (if needed)
        if directory == "MOH-H":
            # Add any specific parameters for water decomposition calculation
            # For example, you might want to adjust NSW, EDIFFG, etc.
            pass

        with open(incar_path, "w") as f:
            f.writelines(new_lines)

        print("\n  Updated INCAR parameters:")
        print("    ✓ Removed MAGMOM and LDAU parameters (not needed for Sn-based HER)")

    except Exception as e:
        print(f"  ✗ Error updating INCAR: {e}")
        return


def main():
    directories = ["clean", "MH", "MH2O", "MOH-H"]

    try:
        for directory in directories:
            if os.path.exists(directory):
                copy_and_update_files(directory)
            else:
                print(f"\n✗ Directory {directory} not found, skipping...")

        print("\nSetup completed!")

    except Exception as e:
        print(f"\nError during setup: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
