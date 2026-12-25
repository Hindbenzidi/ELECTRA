#!/usr/bin/env python3
import os
import sys
import shutil
import numpy as np
from typing import List, Tuple


class ZPESetup:
    def __init__(self):
        self.directories = ["clean", "MH", "MH2O", "MOH-H"]

    def print_step(self, message: str) -> None:
        """Print formatted step header"""
        print("\n" + "=" * 80)
        print(f"Step: {message}")
        print("=" * 80)

    def read_poscar(
        self, filename: str) -> Tuple[List[str], List[str], List[int], np.ndarray, List[str]]:
        """Read POSCAR/CONTCAR file"""
        with open(filename, "r") as f:
            lines = f.readlines()

        header_lines = lines[:5]  # Comment and lattice vectors
        atom_types = lines[5].split()
        atom_counts = [int(x) for x in lines[6].split()]

        # Find start of coordinates
        coord_start = 7
        while coord_start < len(lines):
            if any(s in lines[coord_start].lower() for s in ["direct", "cartesian"]):
                break
            coord_start += 1
        else:
            raise ValueError("Could not find coordinate type line")

        coord_type = lines[coord_start].strip()

        # Read coordinates and selective dynamics flags
        total_atoms = sum(atom_counts)
        coordinates = []
        selective_dynamics = []

        for i in range(coord_start + 1, coord_start + 1 + total_atoms):
            parts = lines[i].split()
            coordinates.append([float(x) for x in parts[:3]])
            if len(parts) > 3:
                selective_dynamics.append([x for x in parts[3:6]])
            else:
                selective_dynamics.append(["T", "T", "T"])

        return (
            header_lines,
            atom_types,
            atom_counts,
            np.array(coordinates),
            selective_dynamics,
        )

    def get_adsorbate_indices(
        self, atom_types: List[str], atom_counts: List[int], structure_type: str) -> List[int]:
        """Get indices of atoms that should be allowed to move for ZPE calculation"""
        movable_indices = []

        # Calculate the starting index for each atom type
        start_indices = {}
        current_index = 0
        for atom_type, count in zip(atom_types, atom_counts):
            start_indices[atom_type] = current_index
            current_index += count

        if structure_type == "clean":
            # No movable atoms for clean surface
            movable_indices = []

        elif structure_type == "MH":
            # Only the adsorbed H atom should move
            h_start = start_indices.get("H", 0)
            last_h_index = h_start + atom_counts[atom_types.index("H")] - 1
            movable_indices = [last_h_index]

        elif structure_type == "MH2O":
            # All atoms in H2O molecule should move (O and 2 H)
            o_start = start_indices.get("O", 0)
            h_start = start_indices.get("H", 0)
            last_o_index = o_start + atom_counts[atom_types.index("O")] - 1
            h_indices = [
                h_start + atom_counts[atom_types.index("H")] - 2,
                h_start + atom_counts[atom_types.index("H")] - 1,
            ]
            movable_indices = [last_o_index] + h_indices

        elif structure_type == "MOH-H":
            # Both OH group and separate H should move
            o_start = start_indices.get("O", 0)
            h_start = start_indices.get("H", 0)
            last_o_index = o_start + atom_counts[atom_types.index("O")] - 1
            h_indices = [
                h_start + atom_counts[atom_types.index("H")] - 2,
                h_start + atom_counts[atom_types.index("H")] - 1,
            ]
            movable_indices = [last_o_index] + h_indices

        print(f"\nStructure: {structure_type}")
        print(f"Movable atom indices: {movable_indices}")
        print("Atom positions in POSCAR:")
        total_atoms = sum(atom_counts)
        for i in range(total_atoms):
            status = "MOVABLE" if i in movable_indices else "FIXED"
            print(f"Atom {i+1}: {status}")

        return movable_indices

    def create_zpe_poscar(self, directory: str) -> None:
        """Create POSCAR for ZPE calculation with selective dynamics"""
        contcar_path = os.path.join(directory, "CONTCAR")
        if not os.path.exists(contcar_path):
            print(f"CONTCAR not found in {directory}, trying POSCAR")
            contcar_path = os.path.join(directory, "POSCAR")
            if not os.path.exists(contcar_path):
                print(f"Neither CONTCAR nor POSCAR found in {directory}")
                return

        # Read structure file
        header_lines, atom_types, atom_counts, coordinates, _ = self.read_poscar(
            contcar_path
        )

        # Get movable atom indices
        movable_indices = self.get_adsorbate_indices(atom_types, atom_counts, directory)

        # Create selective dynamics flags
        total_atoms = sum(atom_counts)
        selective_dynamics = [["F", "F", "F"] for _ in range(total_atoms)]
        for idx in movable_indices:
            selective_dynamics[idx] = ["T", "T", "T"]

        # Create ZPE directory
        zpe_dir = os.path.join(directory, "ZPE")
        os.makedirs(zpe_dir, exist_ok=True)

        # Write new POSCAR with selective dynamics
        poscar_path = os.path.join(zpe_dir, "POSCAR")
        with open(poscar_path, "w") as f:
            f.writelines(header_lines)
            f.write(" ".join(atom_types) + "\n")
            f.write(" ".join(str(x) for x in atom_counts) + "\n")
            f.write("Selective dynamics\n")
            f.write("Direct\n")
            for coord, flags in zip(coordinates, selective_dynamics):
                coord_str = " ".join(f"{x:20.16f}" for x in coord)
                flags_str = " ".join(flags)
                f.write(f"{coord_str} {flags_str}\n")

        print(f"Created POSCAR with selective dynamics in {zpe_dir}")

        # Copy other VASP files
        for file in ["KPOINTS", "run.sh"]:
            src = os.path.join(directory, file)
            if os.path.exists(src):
                shutil.copy2(src, zpe_dir)
                print(f"Copied {file} to {zpe_dir}")

    def update_incar_for_zpe(self, directory: str) -> None:
        """Update INCAR for ZPE calculation"""
        src_incar = os.path.join(directory, "INCAR")
        if not os.path.exists(src_incar):
            print(f"INCAR not found in {directory}")
            return

        zpe_dir = os.path.join(directory, "ZPE")
        dst_incar = os.path.join(zpe_dir, "INCAR")

        # Read original INCAR
        with open(src_incar, "r") as f:
            lines = f.readlines()

        # ZPE parameters for HER calculations
        new_lines = []
        zpe_params = {
            "NSW": "1",
            "IBRION": "5",  # Frequency calculation
            "NFREE": "2",  # 2 displacements per degree of freedom
            "POTIM": "0.015",  # Displacement distance
            "ISYM": "0",  # Turn off symmetry
            "ISMEAR": "0",  # Gaussian smearing
            "SIGMA": "0.05",  # Smearing width
        }

        params_found = set()

        # Update existing parameters
        for line in lines:
            param = line.split("=")[0].strip().upper() if "=" in line else ""
            if param in zpe_params:
                new_lines.append(f"{param} = {zpe_params[param]}\n")
                params_found.add(param)
            else:
                new_lines.append(line)

        # Add missing parameters
        for param, value in zpe_params.items():
            if param not in params_found:
                new_lines.append(f"{param} = {value}\n")

        # Write new INCAR
        with open(dst_incar, "w") as f:
            f.writelines(new_lines)

        print(f"Updated INCAR for ZPE calculation in {zpe_dir}")
        print("ZPE calculation parameters:")
        for param, value in zpe_params.items():
            print(f"  {param} = {value}")

    def run(self):
        """Run the complete ZPE setup process"""
        self.print_step("Setting up ZPE calculations")

        for directory in self.directories:
            if not os.path.exists(directory):
                print(f"Directory {directory} not found, skipping...")
                continue

            print(f"\nProcessing {directory}:")

            # Create POSCAR with selective dynamics
            self.create_zpe_poscar(directory)

            # Update INCAR for ZPE
            self.update_incar_for_zpe(directory)

        zpe_dirs = [os.path.join(d, "ZPE") for d in self.directories if os.path.isdir(os.path.join(d, "ZPE"))]
        if zpe_dirs:
            print("\nNext step: place your own POTCAR in each ZPE folder, then run submit_zpe_her.py:")
            for d in zpe_dirs:
                print(f"  {d}" + ("" if os.path.exists(os.path.join(d, "POTCAR")) else "  (POTCAR missing)"))


def main():
    setup = ZPESetup()
    setup.run()


if __name__ == "__main__":
    main()