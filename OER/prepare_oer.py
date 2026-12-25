#!/usr/bin/env python3
"""Generate initial OER structures for one selected surface metal site.

Outputs:
  M/POSCAR
  MO/POSCAR
  MOH/POSCAR
  MOOH/POSCAR
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase.data import atomic_numbers, covalent_radii


DEFAULT_METAL_O_BONDS = {
    "Ti": 1.90,
    "V": 1.88,
    "Cr": 1.85,
    "Mn": 1.90,
    "Fe": 1.85,
    "Co": 1.82,
    "Ni": 1.88,
    "Cu": 1.95,
    "Ru": 1.90,
    "Rh": 2.00,
    "Pd": 2.02,
    "Ir": 1.95,
    "Pt": 2.00,
    "Au": 2.05,
    "Mo": 1.95,
    "W": 1.90,
}

DEFAULT_CONFIG = {
    "site_filters": {
        "supported_metals": {
            "3d": ["Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu"],
            "4d": ["Ru", "Rh", "Pd"],
            "5d": ["Ir", "Pt"],
        },
        "inactive_sites": ["P", "S", "N", "C", "B"],
    },
    "metal_specific_defaults": {
        "Co": {"site": "top", "OH": 2.0, "O": 1.8, "OOH": 2.0},
        "Ni": {"site": "top", "OH": 2.0, "O": 1.8, "OOH": 2.0},
        "Fe": {"site": "top", "OH": 2.0, "O": 1.8, "OOH": 2.0},
        "Mn": {"site": "top", "OH": 2.0, "O": 1.8, "OOH": 2.0},
        "Cu": {"site": "top_or_bridge", "OH": 2.0, "O": 1.85, "OOH": 2.0},
        "Pt": {"site": "top_or_bridge", "OH": 2.0, "O": 1.85, "OOH": 2.0},
    },
    "adsorbates": {
        "OH": {"O_H_distance_A": 0.97, "M_O_H_angle_deg": 105.0},
        "OOH": {
            "O_O_distance_A": [1.40, 1.48],
            "O_H_distance_A": 0.97,
            "M_O_O_angle_deg": 120.0,
            "O_O_H_angle_deg": 100.0,
        },
    },
    "geometry_parameters": {
        "surface_site_layer_tolerance_A": 1.0,
        "coordination_tolerance_factor": 1.25,
        "bridge_candidate_max_distance_A": 4.0,
        "bridge_height_tolerance_A": 1.0,
    },
}

CONFIG_PATH = Path(__file__).with_name("oer_initial_bonds.json")


def load_config() -> Dict:
    if not CONFIG_PATH.exists():
        return DEFAULT_CONFIG
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data.get("OER_workflow"), dict):
        return data["OER_workflow"]
    if isinstance(data, dict):
        return data
    raise ValueError(f"Invalid JSON config: {CONFIG_PATH}")


def midpoint(value, fallback: float) -> float:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return 0.5 * (float(value[0]) + float(value[1]))
    if value is None:
        return float(fallback)
    return float(value)


OER_CONFIG = load_config()
SITE_FILTERS = OER_CONFIG.get("site_filters", {})
METAL_GROUPS = SITE_FILTERS.get("supported_metals", {})
INACTIVE_SITE_TYPES = set(SITE_FILTERS.get("inactive_sites", []))
METAL_SPECIFIC_DEFAULTS = OER_CONFIG.get("metal_specific_defaults", {})
ADSORBATE_LIBRARY = OER_CONFIG.get("adsorbates", {})
GEOMETRY = OER_CONFIG.get("geometry_parameters", {})

SUPPORTED_METALS = set(DEFAULT_METAL_O_BONDS) | set(METAL_SPECIFIC_DEFAULTS)
for group in METAL_GROUPS.values():
    SUPPORTED_METALS.update(group)

SURFACE_SITE_LAYER_TOLERANCE = float(GEOMETRY.get("surface_site_layer_tolerance_A", 1.0))
COORDINATION_TOLERANCE = float(GEOMETRY.get("coordination_tolerance_factor", 1.25))
BRIDGE_CANDIDATE_MAX_DISTANCE = float(GEOMETRY.get("bridge_candidate_max_distance_A", 4.0))
BRIDGE_HEIGHT_TOLERANCE = float(GEOMETRY.get("bridge_height_tolerance_A", 1.0))

OH_DISTANCE = midpoint(ADSORBATE_LIBRARY.get("OH", {}).get("O_H_distance_A"), 0.97)
MOH_ANGLE = midpoint(ADSORBATE_LIBRARY.get("OH", {}).get("M_O_H_angle_deg"), 105.0)
OO_DISTANCE = midpoint(ADSORBATE_LIBRARY.get("OOH", {}).get("O_O_distance_A"), 1.45)
OOH_DISTANCE = midpoint(ADSORBATE_LIBRARY.get("OOH", {}).get("O_H_distance_A"), 0.97)
MOO_ANGLE = midpoint(ADSORBATE_LIBRARY.get("OOH", {}).get("M_O_O_angle_deg"), 120.0)
OOH_ANGLE = midpoint(ADSORBATE_LIBRARY.get("OOH", {}).get("O_O_H_angle_deg"), 100.0)

METAL_O_BONDS = {
    metal: float(METAL_SPECIFIC_DEFAULTS.get(metal, {}).get("O", DEFAULT_METAL_O_BONDS.get(metal, 2.0)))
    for metal in sorted(SUPPORTED_METALS)
}

EXPECTED_ADDITIONS = {
    "MO": {"O": 1},
    "MOH": {"O": 1, "H": 1},
    "MOOH": {"O": 2, "H": 1},
}


def is_supported_metal(symbol: str) -> bool:
    return symbol in SUPPORTED_METALS and symbol not in INACTIVE_SITE_TYPES


def adsorbate_distance(metal: str, adsorbate: str) -> float:
    defaults = METAL_SPECIFIC_DEFAULTS.get(metal, {})
    if adsorbate in defaults:
        return float(defaults[adsorbate])
    return float(DEFAULT_METAL_O_BONDS.get(metal, 2.0))


def normalize(vector: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > 1e-12:
        return vector / norm
    if fallback is not None:
        fallback_norm = float(np.linalg.norm(fallback))
        if fallback_norm > 1e-12:
            return fallback / fallback_norm
    raise ValueError("Cannot normalize zero-length vector")


def expand_atom_types(atom_types: List[str], atom_counts: List[int]) -> List[str]:
    expanded = []
    for atom_type, count in zip(atom_types, atom_counts):
        expanded.extend([atom_type] * count)
    return expanded


def read_poscar(filename: str = "POSCAR") -> Tuple[List[str], np.ndarray, List[str], List[int], np.ndarray]:
    with open(filename, "r", encoding="utf-8") as handle:
        lines = handle.readlines()
    if len(lines) < 8:
        raise ValueError(f"POSCAR is too short: {filename}")

    header = [lines[0]]
    scale = float(lines[1].split()[0])
    lattice = np.array([[float(value) for value in lines[i].split()[:3]] for i in range(2, 5)])
    lattice *= scale

    atom_types = lines[5].split()
    atom_counts = [int(value) for value in lines[6].split()]
    total_atoms = sum(atom_counts)

    cursor = 7
    if cursor < len(lines) and lines[cursor].strip().lower().startswith("s"):
        cursor += 1
    if cursor >= len(lines):
        raise ValueError(f"Coordinate mode line missing in {filename}")

    coordinate_mode = lines[cursor].strip().lower()
    is_cartesian = coordinate_mode.startswith("c") or coordinate_mode.startswith("k")
    cursor += 1

    coords = []
    for line in lines[cursor : cursor + total_atoms]:
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"Invalid coordinate line in {filename}: {line.rstrip()}")
        coords.append([float(parts[0]), float(parts[1]), float(parts[2])])
    if len(coords) != total_atoms:
        raise ValueError(f"Expected {total_atoms} atoms in {filename}, found {len(coords)}")

    coordinates = np.array(coords, dtype=float)
    if is_cartesian:
        coordinates = coordinates @ np.linalg.inv(lattice)
    return header, lattice, atom_types, atom_counts, coordinates


def write_poscar(
    filename: str,
    header: List[str],
    lattice: np.ndarray,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    selective_flags: Optional[Sequence[Tuple[bool, bool, bool]]] = None,
) -> None:
    with open(filename, "w", encoding="utf-8") as handle:
        handle.writelines(header)
        handle.write("1.0\n")
        for vector in lattice:
            handle.write(f"{vector[0]:20.10f} {vector[1]:20.10f} {vector[2]:20.10f}\n")
        handle.write(" ".join(atom_types) + "\n")
        handle.write(" ".join(str(count) for count in atom_counts) + "\n")
        if selective_flags is not None:
            if len(selective_flags) != len(coordinates):
                raise ValueError("Selective-dynamics flags do not match coordinate count")
            handle.write("Selective dynamics\n")
        handle.write("Direct\n")
        for index, coord in enumerate(coordinates):
            handle.write(f"{coord[0]:20.10f} {coord[1]:20.10f} {coord[2]:20.10f}")
            if selective_flags is not None:
                flags = selective_flags[index]
                handle.write(" {} {} {}".format(*(("T" if flag else "F") for flag in flags)))
            handle.write("\n")


def minimum_image_cartesian(origin_frac: np.ndarray, target_frac: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    delta = target_frac - origin_frac
    delta -= np.round(delta)
    return delta @ lattice


def covalent_radius(symbol: str) -> float:
    number = atomic_numbers.get(symbol)
    if number is None:
        return 1.2
    radius = float(covalent_radii[number])
    return radius if radius > 0.0 else 1.2


def estimate_coordination_number(
    atom_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    lattice: np.ndarray,
) -> int:
    expanded = expand_atom_types(atom_types, atom_counts)
    center = expanded[atom_index]
    cutoff_base = covalent_radius(center)
    coordination = 0
    for other_index, other in enumerate(expanded):
        if other_index == atom_index or other == "H":
            continue
        distance = np.linalg.norm(minimum_image_cartesian(coordinates[atom_index], coordinates[other_index], lattice))
        cutoff = COORDINATION_TOLERANCE * (cutoff_base + covalent_radius(other))
        if 1e-8 < distance <= cutoff:
            coordination += 1
    return coordination


def surface_normal_for_site(lattice: np.ndarray, coordinates: np.ndarray, site_index: int) -> np.ndarray:
    base_normal = normalize(np.cross(lattice[0], lattice[1]))
    cart = coordinates @ lattice
    heights = cart @ base_normal
    if heights[site_index] < float(np.mean(heights)):
        return -base_normal
    return base_normal


def rank_supported_surface_sites(
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    lattice: np.ndarray,
) -> List[Dict[str, float]]:
    expanded = expand_atom_types(atom_types, atom_counts)
    base_normal = normalize(np.cross(lattice[0], lattice[1]))
    cart = coordinates @ lattice
    heights = cart @ base_normal
    slab_center = float(np.mean(heights))
    lateral_center = np.array([0.5, 0.5])

    candidates = []
    for index, symbol in enumerate(expanded):
        if not is_supported_metal(symbol):
            continue
        height = float(heights[index])
        side = "upper" if height >= slab_center else "lower"
        lateral_delta = coordinates[index, :2] - lateral_center
        lateral_delta -= np.round(lateral_delta)
        lateral_distance = float(
            np.linalg.norm(lateral_delta[0] * lattice[0] + lateral_delta[1] * lattice[1])
        )
        candidates.append(
            {
                "index": index + 1,
                "symbol": symbol,
                "coordination": estimate_coordination_number(index, atom_types, atom_counts, coordinates, lattice),
                "height": height,
                "center_distance": lateral_distance,
                "surface_side": side,
            }
        )

    upper = [item for item in candidates if item["surface_side"] == "upper"]
    if upper:
        max_height = max(item["height"] for item in upper)
        pool = [
            item
            for item in upper
            if max_height - item["height"] <= SURFACE_SITE_LAYER_TOLERANCE
        ]
    else:
        pool = candidates

    pool.sort(
        key=lambda item: (
            -item["height"],
            item["center_distance"],
            item["coordination"],
            item["index"],
        )
    )
    return pool


def select_default_site_index(
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    lattice: np.ndarray,
) -> int:
    ranked = rank_supported_surface_sites(atom_types, atom_counts, coordinates, lattice)
    if not ranked:
        raise ValueError("No supported exposed metal sites found in POSCAR")
    return int(ranked[0]["index"])


def get_atom_site_ranges(atom_types: List[str], atom_counts: List[int]) -> List[Tuple[str, int, int]]:
    ranges = []
    start = 1
    for atom_type, count in zip(atom_types, atom_counts):
        end = start + count - 1
        ranges.append((atom_type, start, end))
        start = end + 1
    return ranges


def get_metal_site_info(
    vesta_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
) -> Tuple[str, np.ndarray]:
    site_index = vesta_index - 1
    if site_index < 0 or site_index >= len(coordinates):
        raise ValueError(f"Invalid VESTA index {vesta_index}; valid range is 1-{len(coordinates)}")

    current = 0
    selected_type = None
    for atom_type, count in zip(atom_types, atom_counts):
        if current <= site_index < current + count:
            selected_type = atom_type
            break
        current += count

    if not is_supported_metal(selected_type):
        ranges = [
            f"{atom_type}:{start}-{end}"
            for atom_type, start, end in get_atom_site_ranges(atom_types, atom_counts)
            if is_supported_metal(atom_type)
        ]
        raise ValueError(
            f"VESTA index {vesta_index} is {selected_type}, not a supported metal. "
            f"Supported metal ranges: {', '.join(ranges) if ranges else 'none'}"
        )
    return selected_type, coordinates[site_index]


def local_frame(
    metal_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    lattice: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal = surface_normal_for_site(lattice, coordinates, metal_index)
    expanded = expand_atom_types(atom_types, atom_counts)
    metal_frac = coordinates[metal_index]

    nearest_vector = None
    nearest_distance = float("inf")
    for index, symbol in enumerate(expanded):
        if index == metal_index or symbol == "H":
            continue
        vector = minimum_image_cartesian(metal_frac, coordinates[index], lattice)
        distance = float(np.linalg.norm(vector))
        if 1e-8 < distance < nearest_distance:
            nearest_distance = distance
            nearest_vector = vector

    if nearest_vector is not None:
        lateral = nearest_vector - np.dot(nearest_vector, normal) * normal
        if np.linalg.norm(lateral) > 1e-8:
            lateral = normalize(lateral)
        else:
            lateral = normalize(lattice[0] - np.dot(lattice[0], normal) * normal, fallback=np.array([1.0, 0.0, 0.0]))
    else:
        lateral = normalize(lattice[0] - np.dot(lattice[0], normal) * normal, fallback=np.array([1.0, 0.0, 0.0]))

    transverse = normalize(np.cross(normal, lateral))
    return normal, lateral, transverse


def bridge_partner(
    metal_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    lattice: np.ndarray,
    explicit_partner_index: Optional[int],
) -> int:
    expanded = expand_atom_types(atom_types, atom_counts)
    if explicit_partner_index is not None:
        partner = explicit_partner_index - 1
        if partner == metal_index or partner < 0 or partner >= len(expanded):
            raise ValueError(f"Invalid bridge partner index: {explicit_partner_index}")
        if not is_supported_metal(expanded[partner]):
            raise ValueError(f"Bridge partner {explicit_partner_index} is not a supported metal")
        return partner

    normal = surface_normal_for_site(lattice, coordinates, metal_index)
    metal_cart = coordinates[metal_index] @ lattice
    metal_height = float(metal_cart @ normal)
    candidates = []
    for index, symbol in enumerate(expanded):
        if index == metal_index or not is_supported_metal(symbol):
            continue
        vector = minimum_image_cartesian(coordinates[metal_index], coordinates[index], lattice)
        distance = float(np.linalg.norm(vector))
        height = float((metal_cart + vector) @ normal)
        if distance <= BRIDGE_CANDIDATE_MAX_DISTANCE and abs(height - metal_height) <= BRIDGE_HEIGHT_TOLERANCE:
            candidates.append((distance, index))
    if not candidates:
        raise ValueError("No nearby top-layer metal partner found for bridge adsorption")
    candidates.sort()
    return candidates[0][1]


def anchor_position(
    metal_pos: np.ndarray,
    metal_type: str,
    adsorbate: str,
    lattice: np.ndarray,
    metal_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    mode: str,
    bridge_partner_index: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    normal, lateral, transverse = local_frame(metal_index, atom_types, atom_counts, coordinates, lattice)
    metal_cart = metal_pos @ lattice

    if mode == "bridge":
        expanded = expand_atom_types(atom_types, atom_counts)
        partner = bridge_partner(metal_index, atom_types, atom_counts, coordinates, lattice, bridge_partner_index)
        partner_cart = metal_cart + minimum_image_cartesian(coordinates[metal_index], coordinates[partner], lattice)
        bridge_vec = partner_cart - metal_cart
        bridge_lateral = bridge_vec - np.dot(bridge_vec, normal) * normal
        if np.linalg.norm(bridge_lateral) > 1e-8:
            lateral = normalize(bridge_lateral)
            transverse = normalize(np.cross(normal, lateral))
        bond = 0.5 * (
            adsorbate_distance(metal_type, adsorbate)
            + adsorbate_distance(expanded[partner], adsorbate)
        )
        half_distance = 0.5 * float(np.linalg.norm(bridge_vec))
        height = bond if half_distance >= bond else float(np.sqrt(max(bond * bond - half_distance * half_distance, 1e-8)))
        anchor_cart = 0.5 * (metal_cart + partner_cart) + height * normal
        direction = normalize(anchor_cart - metal_cart)
        return anchor_cart @ np.linalg.inv(lattice), direction, normal, lateral

    bond = adsorbate_distance(metal_type, adsorbate)
    anchor_cart = metal_cart + bond * normal
    return anchor_cart @ np.linalg.inv(lattice), normal, normal, lateral


def add_mo(
    metal_pos: np.ndarray,
    metal_type: str,
    lattice: np.ndarray,
    metal_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    mode: str,
    bridge_partner_index: Optional[int],
) -> np.ndarray:
    pos, _, _, _ = anchor_position(
        metal_pos,
        metal_type,
        "O",
        lattice,
        metal_index,
        atom_types,
        atom_counts,
        coordinates,
        mode,
        bridge_partner_index,
    )
    return pos


def add_moh(
    metal_pos: np.ndarray,
    metal_type: str,
    lattice: np.ndarray,
    metal_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    mode: str,
    bridge_partner_index: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    o_pos, anchor_dir, normal, lateral = anchor_position(
        metal_pos,
        metal_type,
        "OH",
        lattice,
        metal_index,
        atom_types,
        atom_counts,
        coordinates,
        mode,
        bridge_partner_index,
    )
    o_cart = o_pos @ lattice
    theta = np.radians(MOH_ANGLE)
    h_dir = normalize(np.sin(theta) * lateral - np.cos(theta) * anchor_dir)
    h_pos = (o_cart + OH_DISTANCE * h_dir) @ np.linalg.inv(lattice)
    return o_pos, h_pos


def add_mooh(
    metal_pos: np.ndarray,
    metal_type: str,
    lattice: np.ndarray,
    metal_index: int,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    mode: str,
    bridge_partner_index: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    o1_pos, anchor_dir, normal, lateral = anchor_position(
        metal_pos,
        metal_type,
        "OOH",
        lattice,
        metal_index,
        atom_types,
        atom_counts,
        coordinates,
        mode,
        bridge_partner_index,
    )
    o1_cart = o1_pos @ lattice
    theta = np.radians(MOO_ANGLE)
    oo_dir = normalize(np.sin(theta) * lateral - np.cos(theta) * anchor_dir)
    o2_cart = o1_cart + OO_DISTANCE * oo_dir
    o2_pos = o2_cart @ np.linalg.inv(lattice)

    theta_h = np.radians(OOH_ANGLE)
    h_plane = normal - np.dot(normal, oo_dir) * oo_dir
    if np.linalg.norm(h_plane) < 1e-8:
        h_plane = lateral - np.dot(lateral, oo_dir) * oo_dir
    h_plane = normalize(h_plane)
    h_dir = normalize(np.cos(theta_h) * (-oo_dir) + np.sin(theta_h) * h_plane)
    h_pos = (o2_cart + OOH_DISTANCE * h_dir) @ np.linalg.inv(lattice)
    return o1_pos, o2_pos, h_pos


def canonicalize_structure(
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
) -> Tuple[List[str], List[int], np.ndarray]:
    expanded = expand_atom_types(atom_types, atom_counts)
    if len(expanded) != len(coordinates):
        raise ValueError("Atom counts do not match coordinate count")

    order = []
    grouped: Dict[str, List[np.ndarray]] = {}
    for symbol, coord in zip(expanded, coordinates):
        if symbol not in grouped:
            order.append(symbol)
            grouped[symbol] = []
        grouped[symbol].append(coord)

    counts = [len(grouped[symbol]) for symbol in order]
    coords = np.vstack([np.array(grouped[symbol], dtype=float) for symbol in order])
    return order, counts, coords


def composition(atom_types: List[str], atom_counts: List[int]) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for atom_type, count in zip(atom_types, atom_counts):
        result[atom_type] = result.get(atom_type, 0) + count
    return result


def read_poscar_composition(filename: str) -> Dict[str, int]:
    _, _, atom_types, atom_counts, _ = read_poscar(filename)
    return composition(atom_types, atom_counts)


def assign_surface_relaxation_flags(
    lattice: np.ndarray,
    coordinates: np.ndarray,
    substrate_atom_count: int,
    target_site_index: int,
    free_layers: int = 2,
    layer_tolerance: float = 0.75,
) -> List[Tuple[bool, bool, bool]]:
    normal = surface_normal_for_site(lattice, coordinates[:substrate_atom_count], target_site_index)
    heights = (coordinates[:substrate_atom_count] @ lattice) @ normal
    order = np.argsort(-heights)
    layer_ids = np.full(substrate_atom_count, -1, dtype=int)

    layer = -1
    previous = None
    for index in order:
        height = float(heights[index])
        if previous is None or abs(previous - height) > layer_tolerance:
            layer += 1
            previous = height
        layer_ids[index] = layer

    movable_substrate = {
        index for index in range(substrate_atom_count) if layer_ids[index] < free_layers
    }
    flags = []
    for index in range(len(coordinates)):
        flags.append((True, True, True) if index >= substrate_atom_count or index in movable_substrate else (False, False, False))
    return flags


def validate_generated_structures(original: Dict[str, int]) -> bool:
    ok = True
    print("\nValidation summary:")
    for directory, additions in EXPECTED_ADDITIONS.items():
        poscar = os.path.join(directory, "POSCAR")
        if not os.path.exists(poscar):
            print(f"  {directory}: POSCAR missing")
            ok = False
            continue
        expected = dict(original)
        for atom_type, count in additions.items():
            expected[atom_type] = expected.get(atom_type, 0) + count
        found = read_poscar_composition(poscar)
        if found == expected:
            print(f"  {directory}: valid")
        else:
            print(f"  {directory}: invalid")
            print(f"    expected: {expected}")
            print(f"    found:    {found}")
            ok = False
    return ok


def write_generated_structure(
    directory: str,
    header: List[str],
    lattice: np.ndarray,
    atom_types: List[str],
    atom_counts: List[int],
    coordinates: np.ndarray,
    substrate_atom_count: int,
    metal_index: int,
) -> None:
    atom_types, atom_counts, coordinates = canonicalize_structure(atom_types, atom_counts, coordinates)
    flags = assign_surface_relaxation_flags(lattice, coordinates, substrate_atom_count, metal_index)
    os.makedirs(directory, exist_ok=True)
    write_poscar(os.path.join(directory, "POSCAR"), header, lattice, atom_types, atom_counts, coordinates, flags)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate M, MO, MOH, and MOOH POSCAR files for one exposed OER site."
    )
    parser.add_argument(
        "vesta_site_index",
        nargs="?",
        type=int,
        help="1-based VESTA atom index. If omitted, the highest exposed supported metal is selected.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "atop", "bridge"],
        default="auto",
        help="Initial adsorption motif. auto is deterministic atop; use bridge to force binuclear placement.",
    )
    parser.add_argument(
        "--bridge-partner-index",
        type=int,
        default=None,
        help="Optional 1-based VESTA atom index for the bridge partner.",
    )
    args = parser.parse_args()

    try:
        header, lattice, atom_types, atom_counts, coordinates = read_poscar("POSCAR")
        original_composition = composition(atom_types, atom_counts)
        substrate_atom_count = len(coordinates)

        if args.vesta_site_index is None:
            ranked = rank_supported_surface_sites(atom_types, atom_counts, coordinates, lattice)
            if not ranked:
                raise ValueError("No exposed supported metal sites were found")
            chosen = ranked[0]
            vesta_index = int(chosen["index"])
            print(
                "Auto-selected exposed {symbol} site {index} "
                "(height={height:.3f} A, CN={coordination}).".format(**chosen)
            )
            if len(ranked) > 1:
                preview = ", ".join(
                    "{symbol}{index}[z={height:.2f},CN={coordination}]".format(**item)
                    for item in ranked[:5]
                )
                print(f"Top candidate sites: {preview}")
        else:
            vesta_index = args.vesta_site_index

        metal_type, metal_pos = get_metal_site_info(vesta_index, atom_types, atom_counts, coordinates)
        metal_index = vesta_index - 1
        mode = "atop" if args.mode == "auto" else args.mode
        print(f"Generating OER structures for {metal_type}{vesta_index} using {mode} placement")

        m_flags = assign_surface_relaxation_flags(lattice, coordinates, substrate_atom_count, metal_index)
        os.makedirs("M", exist_ok=True)
        write_poscar("M/POSCAR", header, lattice, atom_types, atom_counts, coordinates, m_flags)
        print("Created M/POSCAR")

        common = (
            metal_pos,
            metal_type,
            lattice,
            metal_index,
            atom_types,
            atom_counts,
            coordinates,
            mode,
            args.bridge_partner_index,
        )

        mo_coords = np.vstack([coordinates, add_mo(*common)])
        write_generated_structure(
            "MO", header, lattice, atom_types + ["O"], atom_counts + [1], mo_coords, substrate_atom_count, metal_index
        )
        print("Created MO/POSCAR")

        o_pos, h_pos = add_moh(*common)
        moh_coords = np.vstack([coordinates, o_pos, h_pos])
        write_generated_structure(
            "MOH", header, lattice, atom_types + ["O", "H"], atom_counts + [1, 1], moh_coords, substrate_atom_count, metal_index
        )
        print("Created MOH/POSCAR")

        o1_pos, o2_pos, h_pos = add_mooh(*common)
        mooh_coords = np.vstack([coordinates, o1_pos, o2_pos, h_pos])
        write_generated_structure(
            "MOOH", header, lattice, atom_types + ["O", "O", "H"], atom_counts + [1, 1, 1], mooh_coords, substrate_atom_count, metal_index
        )
        print("Created MOOH/POSCAR")

        if not validate_generated_structures(original_composition):
            raise ValueError("Generated structures failed composition validation")
        print("All generated OER structures passed composition validation")

    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
