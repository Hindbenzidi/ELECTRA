#!/usr/bin/env python3
import os
import sys
import numpy as np
from typing import List, Tuple, Dict

# Optimal metal-hydrogen and metal-ligand bond lengths in Angstroms for Sn
METAL_H_BONDS = {
    "Sn": 1.95,  # Sn-H typical bond length
}

METAL_LIGAND_BONDS = {
    "Sn": {
        "I": 2.85,  # Sn-I typical bond length
        "F": 2.05,  # Sn-F typical bond length
        "N": 2.15,  # Sn-N typical bond length
    }
}

# Bond lengths and angles for adsorbates
ADSORBATE_PARAMS = {
    "H": {
        "M_H_dist": 1.95,  # Sn-H distance in Å
    },
    "H2O": {
        "M_O_dist": 2.25,  # Sn-O distance in Å
        "O_H_dist": 0.98,  # O-H bond length in Å
        "H_O_H_angle": 104.5,  # H-O-H angle in degrees
        "M_O_tilt": 15,  # Tilt angle of H2O relative to surface normal
    },
    "OH": {
        "M_O_dist": 2.15,  # Sn-O distance in Å
        "O_H_dist": 0.98,  # O-H bond length in Å
        "M_O_H_angle": 105,  # M-O-H angle in degrees
        "tilt_angle": 10,  # Tilt angle relative to surface normal
    },
}

METAL_O_BONDS = {
    "Pb": 2.45,  # Pb-O typical bond length in perovskites
    "Sn": 2.25,  # Sn-O typical bond length in perovskites
}


def get_metal_site_info(
    vesta_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,) -> Tuple[str, np.ndarray]:
    """Get metal type and position from VESTA index"""
    site_index = vesta_index - 1  # Convert to 0-based indexing

    if site_index < 0 or site_index >= len(coordinates):
        raise ValueError(
            f"Invalid VESTA index {vesta_index}. Valid range is 1 to {len(coordinates)}"
        )

    # Find metal type for the given index
    current_count = 0
    metal_type = None
    for atom_type, count in zip(atom_types, atom_counts):
        if current_count <= site_index < current_count + count:
            metal_type = atom_type
            break
        current_count += count

    if metal_type not in METAL_O_BONDS:
        raise ValueError(
            f"Site {vesta_index} corresponds to {metal_type}, which is not a supported metal"
        )

    return metal_type, coordinates[site_index]


    """Read and parse POSCAR file"""
    try:
        with open(filename, "r") as f:
            lines = f.readlines()

        header_lines = [lines[0]]
        scale_factor = float(lines[1].strip())
        
        lattice = np.array([[float(x) for x in lines[i].split()] for i in range(2, 5)]) * scale_factor
        
        atom_types = lines[5].split()
        atom_counts = [int(x) for x in lines[6].split()]
        
        # Check if it's a 2D perovskite structure
        if not any(metal in atom_types for metal in ["Pb", "Sn"]):
            raise ValueError("Input structure must contain Pb or Sn for 2D perovskite")

        coord_type = lines[7].strip()[0].lower()
        is_cartesian = coord_type == "c"
        
        coords = []
        total_atoms = sum(atom_counts)
        for i in range(8, 8 + total_atoms):
            if i >= len(lines) or not lines[i].strip():
                break
            coords.append([float(x) for x in lines[i].split()[:3]])
            
        coordinates = np.array(coords)
        
        if is_cartesian:
            coordinates = np.dot(coordinates, np.linalg.inv(lattice))
            
        return header_lines, lattice, atom_types, atom_counts, coordinates
        
    except Exception as e:
        raise IOError(f"Error reading POSCAR file: {e}")

def create_directories() -> None:
    """Create directories for different adsorbate configurations"""
    directories = ["MH", "MH2O", "MOH-H", "clean"]
    created = []
    for dir_name in directories:
        if not os.path.exists(dir_name):
            try:
                os.makedirs(dir_name)
                created.append(dir_name)
            except OSError as e:
                print(f"Error creating directory {dir_name}: {e}")
    if created:
        print(f"Created directories: {', '.join(created)}")

def read_poscar(
    filename: str = "POSCAR",) -> Tuple[List[str], np.ndarray, List[str], List[int], np.ndarray]:
    """Read and parse POSCAR file"""
    try:
        with open(filename, "r") as f:
            lines = f.readlines()

        header_lines = [lines[0]]
        scale_factor = float(lines[1].strip())

        lattice = (
            np.array([[float(x) for x in lines[i].split()] for i in range(2, 5)])
            * scale_factor
        )

        atom_types = lines[5].split()
        atom_counts = [int(x) for x in lines[6].split()]

        # Check if it's a valid structure with Sn and I/F/N
        if "Sn" not in atom_types:
            raise ValueError("Input structure must contain Sn")
        if not any(x in atom_types for x in ["I", "F", "N"]):
            raise ValueError("Input structure must contain I, F, or N")

        coord_type = lines[7].strip()[0].lower()
        is_cartesian = coord_type == "c"

        coords = []
        total_atoms = sum(atom_counts)
        for i in range(8, 8 + total_atoms):
            if i >= len(lines) or not lines[i].strip():
                break
            coords.append([float(x) for x in lines[i].split()[:3]])

        coordinates = np.array(coords)

        if is_cartesian:
            coordinates = np.dot(coordinates, np.linalg.inv(lattice))

        return header_lines, lattice, atom_types, atom_counts, coordinates

    except Exception as e:
        raise IOError(f"Error reading POSCAR file: {e}")

def get_ligand_type(atom_types: List[str]) -> str:
    """Determine the ligand type (I, F, or N) from atom types"""
    ligands = ["I", "F", "N"]
    for ligand in ligands:
        if ligand in atom_types:
            return ligand
    raise ValueError("No valid ligand (I, F, N) found in structure")

def get_surface_normal(
    metal_pos: np.ndarray,
    coordinates: np.ndarray,
    lattice: np.ndarray,
    atom_types: List[str],
    atom_counts: List[int],) -> np.ndarray:
    """Calculate surface normal vector based on Sn-ligand coordination"""
    ligand_type = get_ligand_type(atom_types)
    metal_cart = np.dot(metal_pos, lattice)
    coords_cart = np.dot(coordinates, lattice)

    # Find nearby ligand atoms
    cutoff = METAL_LIGAND_BONDS["Sn"][ligand_type] * 1.2  # 20% tolerance
    nearby_ligands = []

    start_idx = 0
    for i, atype in enumerate(atom_types):
        if atype == ligand_type:
            ligand_coords = coords_cart[start_idx : start_idx + atom_counts[i]]
            for coord in ligand_coords:
                dist = np.linalg.norm(coord - metal_cart)
                if dist < cutoff:
                    nearby_ligands.append(coord)
        start_idx += atom_counts[i]

    if len(nearby_ligands) < 3:
        return np.array([0, 0, 1])  # Default to z-direction

    # Calculate normal vector from three nearest ligands
    v1 = nearby_ligands[1] - nearby_ligands[0]
    v2 = nearby_ligands[2] - nearby_ligands[0]
    normal = np.cross(v1, v2)
    return normal / np.linalg.norm(normal)

def add_mh(
    metal_pos: np.ndarray,
    lattice: np.ndarray,
    coordinates: np.ndarray,
    atom_types: List[str],
    atom_counts: List[int],) -> np.ndarray:
    """Add hydrogen atom above Sn site"""
    bond_length = METAL_H_BONDS["Sn"]
    normal = get_surface_normal(
        metal_pos, coordinates, lattice, atom_types, atom_counts
    )

    metal_cart = np.dot(metal_pos, lattice)
    h_pos_cart = metal_cart + normal * bond_length
    h_pos_frac = np.dot(h_pos_cart, np.linalg.inv(lattice))

    return h_pos_frac % 1.0

def add_h2o(
    metal_pos: np.ndarray,
    lattice: np.ndarray,
    coordinates: np.ndarray,
    atom_types: List[str],
    atom_counts: List[int],) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add H2O molecule above Sn site"""
    params = ADSORBATE_PARAMS["H2O"]
    normal = get_surface_normal(
        metal_pos, coordinates, lattice, atom_types, atom_counts
    )

    metal_cart = np.dot(metal_pos, lattice)

    # Create rotation matrix for H2O tilt
    tilt = np.radians(params["M_O_tilt"])
    rot_matrix = np.array(
        [[np.cos(tilt), 0, -np.sin(tilt)], [0, 1, 0], [np.sin(tilt), 0, np.cos(tilt)]]
    )

    # Place O atom
    o_pos_cart = metal_cart + normal * params["M_O_dist"]

    # Place H atoms with appropriate orientation
    theta = np.radians(params["H_O_H_angle"] / 2)
    h1_vector = (
        np.dot(rot_matrix, np.array([np.sin(theta), 0, np.cos(theta)]))
        * params["O_H_dist"]
    )

    h2_vector = (
        np.dot(rot_matrix, np.array([-np.sin(theta), 0, np.cos(theta)]))
        * params["O_H_dist"]
    )

    h1_pos_cart = o_pos_cart + h1_vector
    h2_pos_cart = o_pos_cart + h2_vector

    # Convert to fractional coordinates
    positions = [o_pos_cart, h1_pos_cart, h2_pos_cart]
    return tuple(np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions)

def add_moh_h(
    metal_pos1: np.ndarray,
    metal_pos2: np.ndarray,
    lattice: np.ndarray,
    coordinates: np.ndarray,
    atom_types: List[str],
    atom_counts: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Add OH group and H atom for water decomposition at two different sites

    Parameters:
    -----------
    metal_pos1: np.ndarray
        Position of first Sn site (for OH)
    metal_pos2: np.ndarray
        Position of second Sn site (for H)
    lattice: np.ndarray
        Lattice vectors
    coordinates: np.ndarray
        All atomic positions
    atom_types: List[str]
        List of atomic species
    atom_counts: List[int]
        Number of atoms for each species

    Returns:
    --------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Positions of O, H(OH), and H atoms in fractional coordinates
    """
    params = ADSORBATE_PARAMS["OH"]

    # Get surface normals for both sites
    normal1 = get_surface_normal(
        metal_pos1, coordinates, lattice, atom_types, atom_counts
    )
    normal2 = get_surface_normal(
        metal_pos2, coordinates, lattice, atom_types, atom_counts
    )

    # Convert positions to cartesian
    metal1_cart = np.dot(metal_pos1, lattice)
    metal2_cart = np.dot(metal_pos2, lattice)

    # Place OH group on first site
    # Place O atom with tilt
    tilt = np.radians(params["tilt_angle"])
    rot_matrix = np.array(
        [[np.cos(tilt), 0, -np.sin(tilt)], [0, 1, 0], [np.sin(tilt), 0, np.cos(tilt)]]
    )

    o_pos_cart = metal1_cart + normal1 * params["M_O_dist"]

    # Place OH hydrogen
    oh_vector = (
        np.dot(
            rot_matrix,
            np.array(
                [
                    np.sin(np.radians(params["M_O_H_angle"])),
                    0,
                    np.cos(np.radians(params["M_O_H_angle"])),
                ]
            ),
        )
        * params["O_H_dist"]
    )

    h1_pos_cart = o_pos_cart + oh_vector

    # Place second H atom on different site
    h2_pos_cart = metal2_cart + normal2 * METAL_H_BONDS["Sn"]

    # Convert to fractional coordinates
    positions = [o_pos_cart, h1_pos_cart, h2_pos_cart]
    return tuple(np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions)

def write_poscar(
    filename: str,
    header: List[str],
    lattice: np.ndarray,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    is_direct: bool = True,
    selective_dynamics: bool = False,
    dynamics_flags: np.ndarray = None,
) -> None:
    """
    Write structure to POSCAR file

    Parameters:
    -----------
    filename: str
        Output file path
    header: List[str]
        Header lines for POSCAR
    lattice: np.ndarray
        3x3 array of lattice vectors
    atom_types: List[str]
        List of atomic species
    atom_counts: List[int]
        Number of atoms for each species
    coordinates: np.ndarray
        Atomic positions (fractional or cartesian)
    is_direct: bool, optional
        True for fractional coordinates, False for cartesian
    selective_dynamics: bool, optional
        Whether to include selective dynamics flags
    dynamics_flags: np.ndarray, optional
        Nx3 array of boolean flags for selective dynamics
    """
    try:
        with open(filename, "w") as f:
            # Write header
            f.writelines(header)
            f.write("1.0\n")  # Scale factor

            # Write lattice vectors
            for vec in lattice:
                f.write(f"{vec[0]:20.10f} {vec[1]:20.10f} {vec[2]:20.10f}\n")

            # Write atom types and counts
            f.write("  " + "  ".join(atom_types) + "\n")
            f.write("  " + "  ".join(str(x) for x in atom_counts) + "\n")

            # Write selective dynamics if needed
            if selective_dynamics:
                f.write("Selective dynamics\n")

            # Write coordinate type
            f.write("Direct\n" if is_direct else "Cartesian\n")

            # Write coordinates and selective dynamics flags
            for i, pos in enumerate(coordinates):
                line = f"{pos[0]:20.10f} {pos[1]:20.10f} {pos[2]:20.10f}"
                if selective_dynamics and dynamics_flags is not None:
                    flags = dynamics_flags[i]
                    line += f"  {'T' if flags[0] else 'F'} {'T' if flags[1] else 'F'} {'T' if flags[2] else 'F'}"
                f.write(line + "\n")

    except Exception as e:
        raise IOError(f"Error writing POSCAR file {filename}: {e}")

def main():
    if len(sys.argv) != 3:
        print("Usage: python prepare_her_perovskite.py <OH_site_index> <H_site_index>")
        print("  site_index1: Site index for OH adsorption")
        print("  site_index2: Site index for H adsorption")
        sys.exit(1)

    try:
        vesta_index1 = int(sys.argv[1])
        vesta_index2 = int(sys.argv[2])
    except ValueError:
        print(f"Error: VESTA indices must be integers")
        sys.exit(1)

    try:
        create_directories()
        header, lattice, atom_types, atom_counts, coordinates = read_poscar()

        # Calculate total number of atoms and verify indices
        total_atoms = sum(atom_counts)
        if not (1 <= vesta_index1 <= total_atoms and 1 <= vesta_index2 <= total_atoms):
            raise ValueError(f"Site indices must be between 1 and {total_atoms}")

        # Get positions for both sites
        metal_pos1 = coordinates[vesta_index1 - 1]  # Convert to 0-based indexing
        metal_pos2 = coordinates[vesta_index2 - 1]

        # Get atom types for the selected positions
        start_idx = 0
        site1_type = None
        site2_type = None
        for atype, count in zip(atom_types, atom_counts):
            end_idx = start_idx + count
            if start_idx <= (vesta_index1 - 1) < end_idx:
                site1_type = atype
            if start_idx <= (vesta_index2 - 1) < end_idx:
                site2_type = atype
            start_idx = end_idx

        print(f"Processing sites:")
        print(f"  Site 1 (OH): VESTA index {vesta_index1} ({site1_type})")
        print(f"  Site 2 (H): VESTA index {vesta_index2} ({site2_type})")

        # Create all configurations
        # Clean structure
        write_poscar(
            "clean/POSCAR", header, lattice, atom_types, atom_counts, coordinates
        )
        print("Created clean structure")

        # MH structure (using first site)
        mh_coords = np.vstack(
            [
                coordinates,
                add_mh(metal_pos1, lattice, coordinates, atom_types, atom_counts),
            ]
        )
        mh_types = atom_types + ["H"]
        mh_counts = atom_counts + [1]
        write_poscar("MH/POSCAR", header, lattice, mh_types, mh_counts, mh_coords)
        print("Created MH structure")

        # H2O structure (using first site)
        o_pos, h1_pos, h2_pos = add_h2o(
            metal_pos1, lattice, coordinates, atom_types, atom_counts
        )
        h2o_coords = np.vstack([coordinates, o_pos, h1_pos, h2_pos])
        h2o_types = atom_types + ["O", "H", "H"]
        h2o_counts = atom_counts + [1, 1, 1]
        write_poscar("MH2O/POSCAR", header, lattice, h2o_types, h2o_counts, h2o_coords)
        print("Created MH2O structure")

        # MOH-H structure (using both sites)
        o_pos, h1_pos, h2_pos = add_moh_h(
            metal_pos1, metal_pos2, lattice, coordinates, atom_types, atom_counts
        )
        moh_h_coords = np.vstack([coordinates, o_pos, h1_pos, h2_pos])
        moh_h_types = atom_types + ["O", "H", "H"]
        moh_h_counts = atom_counts + [1, 1, 1]

        # Create selective dynamics flags
        n_atoms = len(coordinates)
        dynamics_flags = np.zeros(
            (n_atoms + 3, 3), dtype=bool
        )  # +3 for O and 2 H atoms
        # Make adsorbates movable
        dynamics_flags[n_atoms:] = True

        write_poscar(
            "MOH-H/POSCAR",
            header,
            lattice,
            moh_h_types,
            moh_h_counts,
            moh_h_coords,
            selective_dynamics=True,
            dynamics_flags=dynamics_flags,
        )
        print("Created MOH-H structure")

    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()

