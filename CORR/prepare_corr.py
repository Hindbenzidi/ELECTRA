#!/usr/bin/env python3

import os
import sys
import numpy as np
from typing import List, Tuple, Dict, Optional, Union

# Optimal metal-oxygen bond lengths in Angstroms
METAL_O_BONDS = {
    "Cu": 1.95,  # Typical Cu-O bond in CuO
    "Ag": 2.05,  # Typical Ag-O bond
    "Au": 2.05,  # Typical Au-O bond
    "Pd": 2.02,  # Typical Pd-O bond
    "Pt": 2.00,  # Typical Pt-O bond
}

# Metal-adsorbate bond lengths in Angstroms
METAL_ADSORBATE_BONDS = {
    "Cu": {
        "C": 2.0,  # Cu-C typical distance
        "O": 1.95,  # Cu-O typical distance
        "H": 1.7,  # Cu-H typical distance
    }
}

# Bond lengths and angles for CO2RR intermediates
ADSORBATE_PARAMS = {
    "CO2": {
        "C_O_dist": 1.2,  # C-O bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "O_C_O_angle": 120,  # O-C-O angle in degrees
    },
    "COOH": {
        "C_O_dist": 1.2,  # C-O bond length in Å
        "C_OH_dist": 1.4,  # C-OH bond length in Å
        "O_H_dist": 0.98,  # O-H bond length in Å
        "M_C_O_angle": 120,  # M-C-O angle in degrees
        "C_O_H_angle": 105,  # C-O-H angle in degrees
        "M_C_dist": 2.0,  # Metal-C distance in Å
    },
    "CO": {
        "C_O_dist": 1.2,  # C-O bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "M_C_O_angle": 180,  # M-C-O angle in degrees
    },
    "CHO": {
        "C_O_dist": 1.2,  # C-O bond length in Å
        "C_H_dist": 1.1,  # C-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "O_C_H_angle": 120,  # O-C-H angle in degrees
    },
    "OH": {
        "M_O_dist": 2.0,  # Metal-O distance in Å
        "O_H_dist": 0.98,  # O-H bond length in Å
        "M_O_H_angle": 105,  # M-O-H angle in degrees
    },
    "OCCO": {
        "C_O_dist": 1.2,  # C-O bond length in Å
        "C_C_dist": 1.4,  # C-C bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "O_C_C_angle": 120,  # O-C-C angle in degrees
    },
    "H": {
        "M_H_dist": 1.7,  # Metal-H distance in Å
    },
    "CHCH2": {
        "C_C_dist": 1.34,  # C-C double bond length in Å
        "C_H_dist": 1.09,  # C-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "H_C_H_angle": 120,  # H-C-H angle in degrees
        "C_C_H_angle": 120,  # C-C-H angle in degrees
    },
    "CCH2": {
        "C_C_dist": 1.36,  # C-C bond length in Å
        "C_H_dist": 1.09,  # C-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "H_C_C_angle": 120,  # H-C-C angle in degrees
    },
    "CHCH3": {
        "C_C_dist": 1.52,  # C-C single bond length in Å
        "C_H_dist": 1.09,  # C-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "H_C_H_angle": 109.5,  # H-C-H angle for CH3 group
        "C_C_H_angle": 109.5,  # C-C-H angle in degrees
    },
    "CH2CH2": {
        "C_C_dist": 1.54,  # C-C single bond length in Å
        "C_H_dist": 1.09,  # C-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "H_C_H_angle": 109.5,  # H-C-H angle in degrees
        "C_C_H_angle": 109.5,  # C-C-H angle in degrees
    },
    "CHCH": {
        "C_C_dist": 1.20,  # C-C triple bond length in Å
        "C_H_dist": 1.08,  # C-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "M_C_C_angle": 180,  # M-C-C angle in degrees
    },
    "CH2": {
        "C_H_dist": 1.09,  # C-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "H_C_H_angle": 120,  # H-C-H angle in degrees
    },
    # New molecules
    "COCOH": {
        "C_C_dist": 1.45,  # C-C single bond length in Å
        "C_O_dist": 1.2,  # C=O double bond length in Å
        "C_OH_dist": 1.4,  # C-OH single bond length in Å
        "O_H_dist": 0.98,  # O-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "C_C_O_angle": 120,  # C-C=O angle in degrees
        "C_C_OH_angle": 120,  # C-C-OH angle in degrees
        "C_O_H_angle": 105,  # C-O-H angle in degrees
    },
    "CCO": {
        "C_C_dist": 1.3,  # C=C double bond length in Å (slightly shorter due to resonance)
        "C_O_dist": 1.2,  # C=O double bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "C_C_O_angle": 180,  # C-C-O angle (linear ketene) in degrees
    },
    "HCCO": {
        "C_C_dist": 1.3,  # C=C bond length in Å
        "C_O_dist": 1.2,  # C=O bond length in Å
        "C_H_dist": 1.09,  # C-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "C_C_O_angle": 180,  # C-C-O angle in degrees
        "H_C_C_angle": 120,  # H-C-C angle in degrees
    },
    "OCHCH": {
        "C_C_dist": 1.34,  # C=C double bond length in Å
        "C_O_dist": 1.2,  # C=O double bond length in Å
        "C_H_dist": 1.09,  # C-H bond length in Å
        "M_C_dist": 2.0,  # Metal-C distance in Å
        "O_C_C_angle": 120,  # O=C-C angle in degrees
        "C_C_H_angle": 120,  # C-C-H angle in degrees
    },
}


class POSCARHandler:
    @staticmethod
    def read_poscar(
        filename: str = "POSCAR",
    ) -> Tuple[List[str], np.ndarray, List[str], List[int], np.ndarray]:
        """Read and parse POSCAR file"""
        with open(filename, "r") as f:
            lines = f.readlines()

        header_lines = [lines[0]]
        scale_factor = float(lines[1].strip())

        # Parse lattice vectors
        lattice = (
            np.array([[float(x) for x in lines[i].split()] for i in range(2, 5)])
            * scale_factor
        )

        # Parse atom types and counts
        atom_types = lines[5].split()
        atom_counts = [int(x) for x in lines[6].split()]

        # Find coordinate type
        coord_line = 7
        while coord_line < len(lines):
            if any(s in lines[coord_line].lower() for s in ["direct", "cartesian"]):
                is_cartesian = "cart" in lines[coord_line].lower()
                break
            coord_line += 1

        # Read coordinates
        coords = []
        total_atoms = sum(atom_counts)
        for i in range(coord_line + 1, coord_line + 1 + total_atoms):
            if i >= len(lines) or not lines[i].strip():
                break
            coords.append([float(x) for x in lines[i].split()[:3]])

        coordinates = np.array(coords)
        if is_cartesian:
            coordinates = np.dot(coordinates, np.linalg.inv(lattice))

        return header_lines, lattice, atom_types, atom_counts, coordinates

    @staticmethod
    def write_poscar(
        filename: str,
        header: List[str],
        lattice: np.ndarray,
        atom_types: List[str],
        atom_counts: List[int],
        coordinates: np.ndarray,
        is_direct: bool = True,
    ) -> None:
        """Write structure to POSCAR file"""
        with open(filename, "w") as f:
            # Write header
            f.writelines(header)
            f.write("1.0\n")

            # Write lattice vectors
            for vec in lattice:
                f.write(f"{vec[0]:20.10f} {vec[1]:20.10f} {vec[2]:20.10f}\n")

            # Write atom types and counts
            f.write(" ".join(atom_types) + "\n")
            f.write(" ".join(str(x) for x in atom_counts) + "\n")

            # Write selective dynamics
            f.write("Selective dynamics\n")
            f.write("Direct\n" if is_direct else "Cartesian\n")

            # Write coordinates
            base_atoms = sum(atom_counts[: -len(atom_types)])
            for i, pos in enumerate(coordinates):
                flags = "F F F" if i < base_atoms else "T T T"
                f.write(f"{pos[0]:20.10f} {pos[1]:20.10f} {pos[2]:20.10f} {flags}\n")


def get_metal_site_info(
    vesta_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
) -> Tuple[str, np.ndarray]:
    """Get metal type and position from VESTA index"""
    site_index = vesta_index - 1

    if site_index < 0 or site_index >= len(coordinates):
        raise ValueError(f"Invalid VESTA index {vesta_index}")

    current_count = 0
    for atom_type, count in zip(atom_types, atom_counts):
        if current_count <= site_index < current_count + count:
            if atom_type not in METAL_O_BONDS:
                raise ValueError(
                    f"Site {vesta_index} corresponds to {atom_type}, not a supported metal"
                )
            return atom_type, coordinates[site_index]
        current_count += count

    raise ValueError(f"Metal site not found for index {vesta_index}")


def add_co2(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add CO2 group above metal site"""
    params = ADSORBATE_PARAMS["CO2"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place C atom
    c_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place O atoms
    theta = np.radians(params["O_C_O_angle"] / 2)
    o1_pos = c_pos + params["C_O_dist"] * np.array([np.sin(theta), 0, np.cos(theta)])
    o2_pos = c_pos + params["C_O_dist"] * np.array([-np.sin(theta), 0, np.cos(theta)])

    # Convert back to fractional and stack
    c_pos_frac = np.dot(c_pos, np.linalg.inv(lattice)) % 1.0
    o1_pos_frac = np.dot(o1_pos, np.linalg.inv(lattice)) % 1.0
    o2_pos_frac = np.dot(o2_pos, np.linalg.inv(lattice)) % 1.0

    return np.vstack([c_pos_frac, o1_pos_frac, o2_pos_frac])


def add_co(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add CO group above metal site"""
    params = ADSORBATE_PARAMS["CO"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place atoms
    c_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])
    o_pos = c_pos + np.array([0, 0, params["C_O_dist"]])

    # Convert back to fractional and stack
    c_pos_frac = np.dot(c_pos, np.linalg.inv(lattice)) % 1.0
    o_pos_frac = np.dot(o_pos, np.linalg.inv(lattice)) % 1.0

    return np.vstack([c_pos_frac, o_pos_frac])


def add_cooh(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add COOH group above metal site"""
    params = ADSORBATE_PARAMS["COOH"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place C atom
    c_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place O atoms (one double-bonded, one single-bonded with H)
    o1_pos = c_pos + params["C_O_dist"] * np.array([0, 0, 1])
    o2_pos = c_pos + params["C_OH_dist"] * np.array(
        [
            np.sin(np.radians(params["M_C_O_angle"])),
            0,
            np.cos(np.radians(params["M_C_O_angle"])),
        ]
    )

    # Place H atom
    h_pos = o2_pos + params["O_H_dist"] * np.array(
        [
            np.sin(np.radians(params["C_O_H_angle"])),
            0,
            np.cos(np.radians(params["C_O_H_angle"])),
        ]
    )

    # Convert back to fractional coordinates
    positions = [c_pos, o1_pos, o2_pos, h_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_cho(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add CHO group above metal site"""
    params = ADSORBATE_PARAMS["CHO"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place atoms
    c_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])
    o_pos = c_pos + params["C_O_dist"] * np.array(
        [
            np.sin(np.radians(params["O_C_H_angle"])),
            0,
            np.cos(np.radians(params["O_C_H_angle"])),
        ]
    )
    h_pos = c_pos + params["C_H_dist"] * np.array(
        [
            -np.sin(np.radians(params["O_C_H_angle"])),
            0,
            np.cos(np.radians(params["O_C_H_angle"])),
        ]
    )

    # Convert back to fractional coordinates
    positions = [c_pos, o_pos, h_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_oh(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add OH group above metal site with corrected orientation"""
    params = ADSORBATE_PARAMS["OH"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place O atom
    o_pos = metal_cart + np.array([0, 0, params["M_O_dist"]])

    # Place H atom with corrected orientation - pointing more upward
    h_pos = o_pos + params["O_H_dist"] * np.array(
        [
            np.sin(
                np.radians(params["M_O_H_angle"] - 45)
            ),  # Adjusted to point more upward
            0,
            np.cos(np.radians(params["M_O_H_angle"] - 45)),
        ]
    )

    # Convert back to fractional coordinates
    positions = [o_pos, h_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_occo(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add OCCO group above metal site"""
    params = ADSORBATE_PARAMS["OCCO"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place atoms
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])
    c2_pos = c1_pos + params["C_C_dist"] * np.array(
        [
            np.cos(np.radians(params["O_C_C_angle"])),
            0,
            np.sin(np.radians(params["O_C_C_angle"])),
        ]
    )
    o1_pos = c1_pos + params["C_O_dist"] * np.array([0, 0, 1])
    o2_pos = c2_pos + params["C_O_dist"] * np.array([0, 0, 1])

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, o1_pos, o2_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_h(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add H atom above metal site"""
    params = ADSORBATE_PARAMS["H"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place H atom
    h_pos = metal_cart + np.array([0, 0, params["M_H_dist"]])

    # Convert back to fractional coordinates
    h_pos_frac = np.dot(h_pos, np.linalg.inv(lattice)) % 1.0

    return h_pos_frac.reshape(1, 3)


def add_ch2ch2(
    metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray
) -> np.ndarray:
    """Add CH2CH2 (ethylene) group above metal site"""
    params = ADSORBATE_PARAMS["CH2CH2"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place first C atom
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place second C atom with double bond orientation
    c2_pos = c1_pos + params["C_C_dist"] * np.array([1, 0, 0])

    # Place H atoms on first C
    h1_pos = c1_pos + params["C_H_dist"] * np.array(
        [
            -np.sin(np.radians(params["H_C_H_angle"] / 2)),
            np.cos(np.radians(params["H_C_H_angle"] / 2)),
            0,
        ]
    )
    h2_pos = c1_pos + params["C_H_dist"] * np.array(
        [
            -np.sin(np.radians(params["H_C_H_angle"] / 2)),
            -np.cos(np.radians(params["H_C_H_angle"] / 2)),
            0,
        ]
    )

    # Place H atoms on second C
    h3_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.sin(np.radians(params["H_C_H_angle"] / 2)),
            np.cos(np.radians(params["H_C_H_angle"] / 2)),
            0,
        ]
    )
    h4_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.sin(np.radians(params["H_C_H_angle"] / 2)),
            -np.cos(np.radians(params["H_C_H_angle"] / 2)),
            0,
        ]
    )

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, h1_pos, h2_pos, h3_pos, h4_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_chch(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add CHCH (acetylene) group above metal site"""
    params = ADSORBATE_PARAMS["CHCH"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place first C atom
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place second C atom with triple bond
    c2_pos = c1_pos + params["C_C_dist"] * np.array([0, 0, 1])

    # Place H atoms
    h1_pos = c1_pos + params["C_H_dist"] * np.array([1, 0, 0])
    h2_pos = c2_pos + params["C_H_dist"] * np.array([1, 0, 0])

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, h1_pos, h2_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_ch2(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add CH2 group above metal site"""
    params = ADSORBATE_PARAMS["CH2"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place C atom
    c_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place H atoms in a bent geometry
    h1_pos = c_pos + params["C_H_dist"] * np.array(
        [
            np.sin(np.radians(params["H_C_H_angle"] / 2)),
            np.cos(np.radians(params["H_C_H_angle"] / 2)),
            0,
        ]
    )
    h2_pos = c_pos + params["C_H_dist"] * np.array(
        [
            np.sin(np.radians(params["H_C_H_angle"] / 2)),
            -np.cos(np.radians(params["H_C_H_angle"] / 2)),
            0,
        ]
    )

    # Convert back to fractional coordinates
    positions = [c_pos, h1_pos, h2_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_chch2(
    metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray
) -> np.ndarray:
    """Add CHCH2 (vinyl) group above metal site"""
    params = ADSORBATE_PARAMS["CHCH2"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place first C atom
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place second C atom with double bond
    c2_pos = c1_pos + params["C_C_dist"] * np.array([0, 0, 1])

    # Place H atom on first C
    h1_pos = c1_pos + params["C_H_dist"] * np.array([1, 0, 0])

    # Place H atoms on second C
    h2_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.cos(np.radians(params["H_C_H_angle"])),
            np.sin(np.radians(params["H_C_H_angle"])),
            0,
        ]
    )
    h3_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.cos(np.radians(params["H_C_H_angle"])),
            -np.sin(np.radians(params["H_C_H_angle"])),
            0,
        ]
    )

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, h1_pos, h2_pos, h3_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_cch2(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add CCH2 group above metal site"""
    params = ADSORBATE_PARAMS["CCH2"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place first C atom
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place second C atom
    c2_pos = c1_pos + params["C_C_dist"] * np.array([0, 0, 1])

    # Place H atoms on second C
    h1_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.cos(np.radians(params["H_C_C_angle"])),
            np.sin(np.radians(params["H_C_C_angle"])),
            0,
        ]
    )
    h2_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.cos(np.radians(params["H_C_C_angle"])),
            -np.sin(np.radians(params["H_C_C_angle"])),
            0,
        ]
    )

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, h1_pos, h2_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_chch3(
    metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray
) -> np.ndarray:
    """Add CHCH3 (ethyl) group above metal site"""
    params = ADSORBATE_PARAMS["CHCH3"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place first C atom
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place second C atom
    c2_pos = c1_pos + params["C_C_dist"] * np.array([0, 0, 1])

    # Place H atom on first C
    h1_pos = c1_pos + params["C_H_dist"] * np.array([1, 0, 0])

    # Place H atoms on CH3 group in tetrahedral arrangement
    h2_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.sin(np.radians(params["H_C_H_angle"])) * np.cos(0),
            np.sin(np.radians(params["H_C_H_angle"])) * np.sin(0),
            np.cos(np.radians(params["H_C_H_angle"])),
        ]
    )
    h3_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.sin(np.radians(params["H_C_H_angle"])) * np.cos(2 * np.pi / 3),
            np.sin(np.radians(params["H_C_H_angle"])) * np.sin(2 * np.pi / 3),
            np.cos(np.radians(params["H_C_H_angle"])),
        ]
    )
    h4_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.sin(np.radians(params["H_C_H_angle"])) * np.cos(4 * np.pi / 3),
            np.sin(np.radians(params["H_C_H_angle"])) * np.sin(4 * np.pi / 3),
            np.cos(np.radians(params["H_C_H_angle"])),
        ]
    )

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, h1_pos, h2_pos, h3_pos, h4_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


# Add new functions for the additional molecules


def add_cocoh(
    metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray
) -> np.ndarray:
    """Add COCOH group above metal site"""
    params = ADSORBATE_PARAMS["COCOH"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place first C atom (bonded to metal)
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place second C atom
    c2_pos = c1_pos + params["C_C_dist"] * np.array([0, 0, 1])

    # Place O atom in C=O group
    o1_pos = c2_pos + params["C_O_dist"] * np.array(
        [
            np.sin(np.radians(params["C_C_O_angle"])),
            0,
            np.cos(np.radians(params["C_C_O_angle"])),
        ]
    )

    # Place OH group
    o2_pos = c1_pos + params["C_OH_dist"] * np.array(
        [
            np.sin(np.radians(params["C_C_OH_angle"])),
            0,
            np.cos(np.radians(params["C_C_OH_angle"])),
        ]
    )

    # Place H atom
    h_pos = o2_pos + params["O_H_dist"] * np.array(
        [
            np.sin(np.radians(params["C_O_H_angle"])),
            0,
            np.cos(np.radians(params["C_O_H_angle"])),
        ]
    )

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, o1_pos, o2_pos, h_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_cco(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add CCO (ketene) group above metal site"""
    params = ADSORBATE_PARAMS["CCO"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place first C atom (bonded to metal)
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place second C atom in linear arrangement
    c2_pos = c1_pos + params["C_C_dist"] * np.array([0, 0, 1])

    # Place O atom to form ketene (linear C=C=O)
    o_pos = c2_pos + params["C_O_dist"] * np.array([0, 0, 1])

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, o_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_hcco(metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray) -> np.ndarray:
    """Add HCCO (ketyl) group above metal site"""
    params = ADSORBATE_PARAMS["HCCO"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place first C atom (bonded to metal)
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place second C atom
    c2_pos = c1_pos + params["C_C_dist"] * np.array([0, 0, 1])

    # Place O atom in linear arrangement
    o_pos = c2_pos + params["C_O_dist"] * np.array([0, 0, 1])

    # Place H atom on first carbon
    h_pos = c1_pos + params["C_H_dist"] * np.array(
        [
            np.sin(np.radians(params["H_C_C_angle"])),
            0,
            np.cos(np.radians(params["H_C_C_angle"])),
        ]
    )

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, o_pos, h_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def add_ochch(
    metal_pos: np.ndarray, metal_type: str, lattice: np.ndarray
) -> np.ndarray:
    """Add OCHCH (vinyl aldehyde/acrolein) group above metal site"""
    params = ADSORBATE_PARAMS["OCHCH"]

    # Convert to cartesian
    metal_cart = np.dot(metal_pos, lattice)

    # Place first C atom (bonded to metal)
    c1_pos = metal_cart + np.array([0, 0, params["M_C_dist"]])

    # Place aldehyde oxygen
    o_pos = c1_pos + params["C_O_dist"] * np.array(
        [
            np.sin(np.radians(params["O_C_C_angle"])),
            0,
            np.cos(np.radians(params["O_C_C_angle"])),
        ]
    )

    # Place second C atom (forming vinyl group)
    c2_pos = c1_pos + params["C_C_dist"] * np.array(
        [
            -np.sin(np.radians(params["O_C_C_angle"])),
            0,
            np.cos(np.radians(params["O_C_C_angle"])),
        ]
    )

    # Place H atom on first carbon
    h1_pos = c1_pos + params["C_H_dist"] * np.array([0, 1, 0])

    # Place H atom on second carbon
    h2_pos = c2_pos + params["C_H_dist"] * np.array(
        [
            np.cos(np.radians(params["C_C_H_angle"])),
            0,
            np.sin(np.radians(params["C_C_H_angle"])),
        ]
    )

    # Place another H atom on second carbon
    h3_pos = c2_pos + params["C_H_dist"] * np.array([0, 1, 0])

    # Convert back to fractional coordinates
    positions = [c1_pos, c2_pos, o_pos, h1_pos, h2_pos, h3_pos]
    fractional = [np.dot(pos, np.linalg.inv(lattice)) % 1.0 for pos in positions]

    return np.vstack(fractional)


def get_user_choice(options: List[str]) -> str:
    """Get user's choice of adsorbate with 'All' option"""
    sorted_options = sorted(options)
    print("\nAvailable adsorbates:")
    for i, option in enumerate(sorted_options, 1):
        print(f"{i}. {option}")
    print(f"{len(sorted_options) + 1}. All")

    while True:
        try:
            choice = int(
                input("\nEnter the number of your chosen adsorbate (or 'All'): ")
            )
            if 1 <= choice <= len(sorted_options):
                return sorted_options[choice - 1]
            elif choice == len(sorted_options) + 1:
                return "All"
            print(f"Please enter a number between 1 and {len(sorted_options) + 1}")
        except ValueError:
            print("Please enter a valid number")


def generate_adsorbate(
    adsorbate_name: str,
    metal_type: str,
    metal_pos: np.ndarray,
    lattice: np.ndarray,
    header: List[str],
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    adsorbate_configs: Dict,
) -> None:
    """Generate a specific adsorbate structure"""
    config = adsorbate_configs[adsorbate_name]
    new_positions = config["func"](metal_pos, metal_type, lattice)
    new_coords = np.vstack([coordinates, new_positions])
    new_types = atom_types + config["new_atoms"]
    new_counts = atom_counts + [1] * len(config["new_atoms"])

    # Create directory
    os.makedirs(adsorbate_name, exist_ok=True)

    # Write POSCAR file
    POSCARHandler.write_poscar(
        f"{adsorbate_name}/POSCAR",
        header,
        lattice,
        new_types,
        new_counts,
        new_coords,
    )
    print(
        f"Successfully created {adsorbate_name} structure in ./{adsorbate_name}/POSCAR"
    )


def main():
    if len(sys.argv) != 2:
        print("Usage: python script.py [vesta_site_index]")
        sys.exit(1)

    try:
        vesta_index = int(sys.argv[1])
    except ValueError:
        print(f"Error: VESTA index must be an integer, got: {sys.argv[1]}")
        sys.exit(1)

    try:
        # Define all adsorbate configurations
        adsorbate_configs = {
            "CO2": {"func": add_co2, "new_atoms": ["C", "O", "O"]},
            "CO": {"func": add_co, "new_atoms": ["C", "O"]},
            "COOH": {"func": add_cooh, "new_atoms": ["C", "O", "O", "H"]},
            "CHO": {"func": add_cho, "new_atoms": ["C", "O", "H"]},
            "OH": {"func": add_oh, "new_atoms": ["O", "H"]},
            "OCCO": {"func": add_occo, "new_atoms": ["C", "C", "O", "O"]},
            "H": {"func": add_h, "new_atoms": ["H"]},
            "CH2CH2": {"func": add_ch2ch2, "new_atoms": ["C", "C", "H", "H", "H", "H"]},
            "CHCH": {"func": add_chch, "new_atoms": ["C", "C", "H", "H"]},
            "CH2": {"func": add_ch2, "new_atoms": ["C", "H", "H"]},
            "CHCH2": {"func": add_chch2, "new_atoms": ["C", "C", "H", "H", "H"]},
            "CCH2": {"func": add_cch2, "new_atoms": ["C", "C", "H", "H"]},
            "CHCH3": {"func": add_chch3, "new_atoms": ["C", "C", "H", "H", "H", "H"]},
            # New molecules
            "COCOH": {"func": add_cocoh, "new_atoms": ["C", "C", "O", "O", "H"]},
            "CCO": {"func": add_cco, "new_atoms": ["C", "C", "O"]},
            "HCCO": {"func": add_hcco, "new_atoms": ["C", "C", "O", "H"]},
            "OCHCH": {"func": add_ochch, "new_atoms": ["C", "C", "O", "H", "H", "H"]},
        }

        # Read original POSCAR
        header, lattice, atom_types, atom_counts, coordinates = (
            POSCARHandler.read_poscar()
        )

        # Get metal site information
        metal_type, metal_pos = get_metal_site_info(
            vesta_index, atom_types, atom_counts, coordinates
        )
        print(f"Processing {metal_type} site at VESTA index {vesta_index}")

        # Get user's choice of adsorbate
        chosen_ads = get_user_choice(list(adsorbate_configs.keys()))

        if chosen_ads == "All":
            # Generate all adsorbates
            print("\nGenerating all adsorbates...")
            for ads_name in adsorbate_configs.keys():
                generate_adsorbate(
                    ads_name,
                    metal_type,
                    metal_pos,
                    lattice,
                    header,
                    atom_types,
                    atom_counts,
                    coordinates,
                    adsorbate_configs,
                )
            print("\nAll adsorbate structures have been generated successfully.")
        else:
            # Generate just the chosen adsorbate
            generate_adsorbate(
                chosen_ads,
                metal_type,
                metal_pos,
                lattice,
                header,
                atom_types,
                atom_counts,
                coordinates,
                adsorbate_configs,
            )

    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
