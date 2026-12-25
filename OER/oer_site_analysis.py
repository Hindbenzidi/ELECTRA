#!/usr/bin/env python3
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from ase import Atoms

from prepare_oer import METAL_O_BONDS
from setup_zpe_oer import get_last_atom_indices, read_structure


STATE_FILENAME = "oer_state.json"
RESULTS_DIRNAME = "results"
REPORTS_DIRNAME = RESULTS_DIRNAME
LEGACY_REPORTS_DIRNAME = "reports"
LEGACY_ANALYSIS_DIRNAME = "analysis"
GEOMETRY_REPORT_JSON = "geometry_check.json"
LEGACY_GEOMETRY_REPORT_JSON = "post_relaxation_check.json"
PROCESS_REPORT_JSON = "process_result.json"
LEGACY_PROCESS_REPORT_JSON_TEMPLATE = "oer_summary_{label}.json"
SITE_REPORT_JSON = "site_result.json"
SITE_SUMMARY_TEXT = "summary.txt"
RANKING_DIRNAME = "oer_reports"

VALID_BINDING_TYPES = {"metal_top", "metal_bridge"}
METAL_TYPES = set(METAL_O_BONDS)
OUTCAR_COMPLETION_MARKERS = (
    "General timing and accounting informations for this job",
    "General timing and accounting informations for this job:",
)
RELAX_CONVERGENCE_MARKERS = (
    "reached required accuracy - stopping structural energy minimisation",
    "aborting loop because EDIFF is reached",
)


def format_temperature_label(temperature: float) -> str:
    text = f"{temperature:.2f}".rstrip("0").rstrip(".")
    return f"{text}K"


def current_timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def results_dir(site_dir: str) -> Path:
    path = Path(site_dir) / RESULTS_DIRNAME
    path.mkdir(exist_ok=True)
    return path


def resolve_path_text(path_value: Optional[str]) -> Optional[str]:
    if not path_value:
        return None
    try:
        return str(Path(path_value).resolve())
    except OSError:
        return path_value


def resolve_site_path(site_dir: str, path_value: Optional[str]) -> Optional[str]:
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = Path(site_dir) / path
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("Could not normalize zero-length vector")
    return vector / norm


def structure_data_to_atoms(structure_path: str) -> Atoms:
    data = read_structure(structure_path)
    scale = float(data.scale.split()[0])
    cell = np.array(
        [[float(value) for value in line.split()] for line in data.lattice_lines],
        dtype=float,
    )
    cell *= scale

    symbols: List[str] = []
    positions = []
    for atom_type, atom_count in zip(data.atom_types, data.atom_counts):
        symbols.extend([atom_type] * atom_count)
    for coords in data.coordinates:
        positions.append([float(value) for value in coords[:3]])

    atoms = Atoms(symbols=symbols, cell=cell, pbc=True)
    if data.coordinate_mode.lower().startswith("d"):
        atoms.set_scaled_positions(positions)
    else:
        atoms.set_positions(np.array(positions) * scale)
    return atoms


def infer_site_index(site_dir: str, state: Optional[Dict] = None) -> Optional[int]:
    if state and isinstance(state.get("site_index"), int):
        return state["site_index"]

    name = Path(site_dir).name
    if name.isdigit():
        return int(name)
    return None


def load_state(site_dir: str) -> Dict:
    state_path = Path(site_dir) / STATE_FILENAME
    resolved_site_dir = str(Path(site_dir).resolve())
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
            changed = False
            if state.get("site_dir") != resolved_site_dir:
                state["site_dir"] = resolved_site_dir
                changed = True
            if state.get("site_index") is None:
                state["site_index"] = infer_site_index(site_dir, state)
                changed = True
            state.setdefault("created_at", None)
            state.setdefault("stages", {})
            state.setdefault("structures", {})
            if changed:
                state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
            return state
        except Exception:
            pass

    site_index = infer_site_index(site_dir)
    return {
        "site_dir": resolved_site_dir,
        "site_index": site_index,
        "created_at": None,
        "stages": {},
        "structures": {},
    }


def save_state(site_dir: str, state: Dict) -> None:
    state_path = Path(site_dir) / STATE_FILENAME
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def update_state(
    site_dir: str,
    stage_name: str,
    status: str,
    details: Optional[Dict] = None,
    structure_updates: Optional[Dict[str, Dict]] = None,
) -> Dict:
    state = load_state(site_dir)
    timestamp = current_timestamp()
    state["site_dir"] = str(Path(site_dir).resolve())
    state["site_index"] = infer_site_index(site_dir, state)
    state.setdefault("stages", {})
    state.setdefault("structures", {})

    state["stages"][stage_name] = {
        "status": status,
        "updated_at": timestamp,
        "details": details or {},
    }

    if state.get("created_at") is None:
        state["created_at"] = timestamp

    if structure_updates:
        for name, payload in structure_updates.items():
            merged = dict(state["structures"].get(name, {}))
            merged.update(payload)
            merged["updated_at"] = timestamp
            state["structures"][name] = merged

    save_state(site_dir, state)
    return state


def get_structure_path(
    site_dir: str, structure_name: str, prefer_contcar: bool = True, zpe: bool = False
) -> Optional[Path]:
    base = Path(site_dir) / structure_name
    if zpe:
        zpe_poscar = base / "ZPE" / "POSCAR"
        return zpe_poscar if zpe_poscar.exists() else None

    if structure_name == "M":
        contcar = base / "CONTCAR"
        poscar = base / "POSCAR"
    else:
        contcar = base / "CONTCAR"
        poscar = base / "POSCAR"

    if prefer_contcar and contcar.exists() and contcar.stat().st_size > 0:
        return contcar
    if poscar.exists():
        return poscar
    return None


def parse_outcar_status(outcar_path: Path, require_relax_convergence: bool = True) -> Dict:
    status = {
        "path": str(outcar_path),
        "exists": outcar_path.exists(),
        "has_energy": False,
        "completed": False,
        "relax_converged": False,
        "is_static": False,
        "ready": False,
        "final_energy": None,
        "nsw": None,
        "ibrion": None,
        "reasons": [],
    }
    if not outcar_path.exists():
        status["reasons"].append("OUTCAR missing")
        return status

    pattern_map = {
        "NSW": re.compile(r"^\s*NSW\s*=\s*(-?\d+)"),
        "IBRION": re.compile(r"^\s*IBRION\s*=\s*(-?\d+)"),
    }

    try:
        with outcar_path.open("r", errors="ignore") as handle:
            for line in handle:
                stripped = line.strip()
                if "free  energy   TOTEN" in line:
                    try:
                        status["final_energy"] = float(line.split()[-2])
                        status["has_energy"] = True
                    except (IndexError, ValueError):
                        pass
                if any(marker in stripped for marker in OUTCAR_COMPLETION_MARKERS):
                    status["completed"] = True
                if any(marker in stripped for marker in RELAX_CONVERGENCE_MARKERS):
                    status["relax_converged"] = True
                for key, pattern in pattern_map.items():
                    if status[key.lower()] is not None:
                        continue
                    match = pattern.match(line)
                    if match:
                        status[key.lower()] = int(match.group(1))
    except OSError as exc:
        status["reasons"].append(f"OUTCAR unreadable: {exc}")
        return status

    status["is_static"] = status["nsw"] == 0 or status["ibrion"] == -1
    if not status["has_energy"]:
        status["reasons"].append("final TOTEN missing")
    if not status["completed"]:
        status["reasons"].append("OUTCAR not completed")
    if require_relax_convergence and not status["is_static"] and not status["relax_converged"]:
        status["reasons"].append("relaxation not converged")

    if (
        status["has_energy"]
        and status["completed"]
        and (
            not require_relax_convergence
            or status["is_static"]
            or status["relax_converged"]
        )
    ):
        status["ready"] = True

    return status


def inspect_calculation_directories(
    site_dir: str,
    structure_names: Sequence[str],
    target_subdir: str = "",
    require_relax_convergence: bool = True,
) -> Dict[str, Dict]:
    inspections: Dict[str, Dict] = {}
    for structure_name in structure_names:
        workdir = Path(site_dir) / structure_name / target_subdir if target_subdir else Path(site_dir) / structure_name
        outcar_path = workdir / "OUTCAR"
        status = parse_outcar_status(
            outcar_path, require_relax_convergence=require_relax_convergence
        )
        status["structure"] = structure_name
        status["workdir"] = str(workdir)
        inspections[structure_name] = status
    return inspections


def current_parent_structure_path(site_dir: str, structure_name: str) -> Optional[Path]:
    return get_structure_path(site_dir, structure_name, prefer_contcar=True, zpe=False)


def inspect_zpe_consistency(
    site_dir: str,
    structure_names: Sequence[str],
    expect_thermal: bool = False,
) -> Dict[str, Dict]:
    inspections: Dict[str, Dict] = {}
    for structure_name in structure_names:
        parent_source = current_parent_structure_path(site_dir, structure_name)
        zpe_dir = Path(site_dir) / structure_name / "ZPE"
        zpe_poscar = zpe_dir / "POSCAR"
        zpe_outcar = zpe_dir / "OUTCAR"
        thermal_candidates = [
            zpe_dir / "thermal_vaspkit.dat",
            zpe_dir / "thermal_properties.yaml",
        ]
        thermal_files = [path for path in thermal_candidates if path.exists()]
        reasons: List[str] = []

        if parent_source is None:
            reasons.append("parent structure missing")
        if not zpe_poscar.exists():
            reasons.append("ZPE/POSCAR missing")
        if not zpe_outcar.exists():
            reasons.append("ZPE/OUTCAR missing")

        if parent_source and zpe_poscar.exists():
            if zpe_poscar.stat().st_mtime + 1e-6 < parent_source.stat().st_mtime:
                reasons.append("ZPE/POSCAR older than current structure")

        zpe_status = parse_outcar_status(
            zpe_outcar, require_relax_convergence=False
        )
        if zpe_outcar.exists() and not zpe_status["ready"]:
            reasons.extend(
                reason
                for reason in zpe_status["reasons"]
                if reason not in {"OUTCAR missing"}
            )

        if zpe_poscar.exists() and zpe_outcar.exists():
            if zpe_outcar.stat().st_mtime + 1e-6 < zpe_poscar.stat().st_mtime:
                reasons.append("ZPE/OUTCAR older than ZPE/POSCAR")

        if expect_thermal and not thermal_files:
            reasons.append("thermal file missing")

        newest_reference = None
        if zpe_poscar.exists():
            newest_reference = zpe_poscar.stat().st_mtime
        if zpe_outcar.exists():
            newest_reference = max(newest_reference or 0.0, zpe_outcar.stat().st_mtime)

        for thermal_file in thermal_files:
            if newest_reference is not None and thermal_file.stat().st_mtime + 1e-6 < newest_reference:
                reasons.append(f"{thermal_file.name} older than ZPE inputs")

        ready = not reasons
        inspections[structure_name] = {
            "structure": structure_name,
            "ready": ready,
            "parent_source": str(parent_source) if parent_source else None,
            "zpe_poscar": str(zpe_poscar) if zpe_poscar.exists() else None,
            "zpe_outcar": str(zpe_outcar) if zpe_outcar.exists() else None,
            "thermal_files": [str(path) for path in thermal_files],
            "reasons": reasons,
        }
    return inspections


def adsorbate_indices(structure_name: str, structure_path: str) -> Dict[str, List[int]]:
    data = read_structure(structure_path)
    mapping: Dict[str, List[int]] = {}
    if structure_name == "MO":
        mapping["O"] = get_last_atom_indices(data.atom_types, data.atom_counts, "O", 1)
    elif structure_name == "MOH":
        mapping["O"] = get_last_atom_indices(data.atom_types, data.atom_counts, "O", 1)
        mapping["H"] = get_last_atom_indices(data.atom_types, data.atom_counts, "H", 1)
    elif structure_name == "MOOH":
        mapping["O"] = get_last_atom_indices(data.atom_types, data.atom_counts, "O", 2)
        mapping["H"] = get_last_atom_indices(data.atom_types, data.atom_counts, "H", 1)
    elif structure_name == "H2":
        mapping["H"] = list(range(sum(data.atom_counts)))
    elif structure_name == "H2O":
        mapping["O"] = get_last_atom_indices(data.atom_types, data.atom_counts, "O", 1)
        mapping["H"] = get_last_atom_indices(data.atom_types, data.atom_counts, "H", 2)
    return mapping


def analyze_surface_structure(
    structure_name: str,
    structure_path: str,
    target_site_index: Optional[int] = None,
) -> Dict:
    atoms = structure_data_to_atoms(structure_path)
    symbols = atoms.get_chemical_symbols()
    mapping = adsorbate_indices(structure_name, structure_path)
    adsorbate_set = set(index for indices in mapping.values() for index in indices)

    anchor_o_index = None
    distal_o_index = None
    h_index = mapping.get("H", [None])[-1]
    target_zero_index = target_site_index - 1 if target_site_index else None

    if structure_name in {"MO", "MOH"}:
        anchor_o_index = mapping["O"][0]
    elif structure_name == "MOOH":
        oxygen_indices = mapping["O"]
        if target_zero_index is not None:
            anchor_o_index = min(
                oxygen_indices,
                key=lambda idx: atoms.get_distance(idx, target_zero_index, mic=True),
            )
        else:
            anchor_o_index = min(
                oxygen_indices,
                key=lambda idx: min(
                    atoms.get_distance(idx, j, mic=True)
                    for j, sym in enumerate(symbols)
                    if sym in METAL_TYPES and j not in adsorbate_set
                ),
            )
        distal_candidates = [idx for idx in oxygen_indices if idx != anchor_o_index]
        distal_o_index = distal_candidates[0] if distal_candidates else None
    else:
        raise ValueError(f"Unsupported surface structure for analysis: {structure_name}")

    metal_neighbors = []
    nonmetal_neighbors = []
    for atom_index, atom_symbol in enumerate(symbols):
        if atom_index in adsorbate_set:
            continue
        distance = atoms.get_distance(anchor_o_index, atom_index, mic=True)
        neighbor = {
            "index": atom_index + 1,
            "symbol": atom_symbol,
            "distance": distance,
        }
        if atom_symbol in METAL_TYPES:
            metal_neighbors.append(neighbor)
        elif atom_symbol != "H":
            nonmetal_neighbors.append(neighbor)

    metal_neighbors.sort(key=lambda item: item["distance"])
    nonmetal_neighbors.sort(key=lambda item: item["distance"])

    nearest_metal = metal_neighbors[0] if metal_neighbors else None
    second_metal = metal_neighbors[1] if len(metal_neighbors) > 1 else None
    nearest_nonmetal = nonmetal_neighbors[0] if nonmetal_neighbors else None

    base_normal = normalize_vector(np.cross(atoms.cell[0], atoms.cell[1]))
    projected_heights = np.dot(atoms.positions, base_normal)
    slab_center = float(np.mean(projected_heights))
    reference_index = target_zero_index
    if reference_index is None and nearest_metal is not None:
        reference_index = nearest_metal["index"] - 1
    if reference_index is None:
        reference_index = anchor_o_index
    if projected_heights[reference_index] < slab_center:
        base_normal = -base_normal
        projected_heights = np.dot(atoms.positions, base_normal)
        slab_center = float(np.mean(projected_heights))

    clearance = 0.15
    bridge_tolerance = 0.35
    binding_type = "unknown"
    if nearest_metal and (
        nearest_nonmetal is None
        or nearest_metal["distance"] + clearance < nearest_nonmetal["distance"]
    ):
        if second_metal and second_metal["distance"] <= nearest_metal["distance"] + bridge_tolerance:
            binding_type = "metal_bridge"
        else:
            binding_type = "metal_top"
    elif nearest_nonmetal and (
        nearest_metal is None
        or nearest_nonmetal["distance"] + clearance < nearest_metal["distance"]
    ):
        binding_type = f"nonmetal_{nearest_nonmetal['symbol'].lower()}"
    else:
        binding_type = "mixed_or_uncertain"

    anchor_matches_target = True
    if target_zero_index is not None:
        valid_anchor_indices = []
        if nearest_metal:
            valid_anchor_indices.append(nearest_metal["index"] - 1)
        if second_metal and binding_type == "metal_bridge":
            valid_anchor_indices.append(second_metal["index"] - 1)
        anchor_matches_target = target_zero_index in valid_anchor_indices

    geometry = {
        "structure": structure_name,
        "source_path": structure_path,
        "binding_type": binding_type,
        "anchor_matches_target": anchor_matches_target,
        "anchor_o_index": anchor_o_index + 1 if anchor_o_index is not None else None,
        "distal_o_index": distal_o_index + 1 if distal_o_index is not None else None,
        "h_index": h_index + 1 if h_index is not None else None,
        "nearest_metal": nearest_metal,
        "second_metal": second_metal,
        "nearest_nonmetal": nearest_nonmetal,
        "adsorbate_z": {
            "O": round(float(projected_heights[anchor_o_index] - slab_center), 6),
        },
    }

    key_distances = {}
    if nearest_metal:
        key_distances["anchor_metal_o"] = nearest_metal["distance"]
    if nearest_nonmetal:
        key_distances["anchor_nonmetal_o"] = nearest_nonmetal["distance"]
    if h_index is not None:
        key_distances["o_h"] = atoms.get_distance(anchor_o_index, h_index, mic=True)
        geometry["adsorbate_z"]["H"] = round(float(projected_heights[h_index] - slab_center), 6)
    if distal_o_index is not None:
        key_distances["o_o"] = atoms.get_distance(anchor_o_index, distal_o_index, mic=True)
        geometry["adsorbate_z"]["O_distal"] = round(
            float(projected_heights[distal_o_index] - slab_center), 6
        )
    geometry["key_distances"] = {
        key: round(float(value), 6) for key, value in key_distances.items()
    }

    valid = binding_type in VALID_BINDING_TYPES and anchor_matches_target
    reasons = []
    if binding_type not in VALID_BINDING_TYPES:
        reasons.append(f"binding={binding_type}")
    if not anchor_matches_target:
        reasons.append("target metal lost")

    if structure_name == "MOH" and "o_h" in key_distances:
        if not 0.85 <= key_distances["o_h"] <= 1.10:
            valid = False
            reasons.append(f"O-H={key_distances['o_h']:.3f} A")
    if structure_name == "MOOH":
        oo_distance = key_distances.get("o_o")
        oh_distance = None
        if distal_o_index is not None and h_index is not None:
            oh_distance = atoms.get_distance(distal_o_index, h_index, mic=True)
            geometry["key_distances"]["o_terminal_h"] = round(float(oh_distance), 6)
        if oo_distance is None or not 1.20 <= oo_distance <= 1.75:
            valid = False
            reasons.append(
                "O-O out of range" if oo_distance is None else f"O-O={oo_distance:.3f} A"
            )
        if oh_distance is None or not 0.85 <= oh_distance <= 1.10:
            valid = False
            reasons.append(
                "terminal O-H missing"
                if oh_distance is None
                else f"O-H={oh_distance:.3f} A"
            )
        if nearest_metal is not None and distal_o_index is not None:
            metal_zero_index = nearest_metal["index"] - 1
            geometry["key_distances"]["m_o_o_angle"] = round(
                float(atoms.get_angle(metal_zero_index, anchor_o_index, distal_o_index, mic=True)),
                6,
            )
        if distal_o_index is not None and h_index is not None:
            geometry["key_distances"]["o_o_h_angle"] = round(
                float(atoms.get_angle(anchor_o_index, distal_o_index, h_index, mic=True)),
                6,
            )

    geometry["valid"] = valid
    geometry["reasons"] = reasons
    return geometry


def analyze_gas_structure(structure_name: str, structure_path: str) -> Dict:
    atoms = structure_data_to_atoms(structure_path)
    mapping = adsorbate_indices(structure_name, structure_path)
    result = {
        "structure": structure_name,
        "source_path": structure_path,
        "binding_type": "gas",
        "valid": True,
        "reasons": [],
        "key_distances": {},
    }
    if structure_name == "H2":
        h1, h2 = mapping["H"]
        result["key_distances"]["h_h"] = round(float(atoms.get_distance(h1, h2)), 6)
    elif structure_name == "H2O":
        o_idx = mapping["O"][0]
        h1, h2 = mapping["H"]
        result["key_distances"]["o_h_1"] = round(float(atoms.get_distance(o_idx, h1)), 6)
        result["key_distances"]["o_h_2"] = round(float(atoms.get_distance(o_idx, h2)), 6)
    return result


def analyze_structure(
    site_dir: str,
    structure_name: str,
    prefer_contcar: bool = True,
    zpe: bool = False,
) -> Dict:
    state = load_state(site_dir)
    structure_path = get_structure_path(site_dir, structure_name, prefer_contcar, zpe)
    if structure_path is None:
        return {
            "structure": structure_name,
            "source_path": None,
            "binding_type": "missing",
            "valid": False,
            "reasons": ["structure file missing"],
            "key_distances": {},
        }

    if structure_name in {"MO", "MOH", "MOOH"}:
        return analyze_surface_structure(
            structure_name,
            str(structure_path),
            target_site_index=infer_site_index(site_dir, state),
        )
    if structure_name in {"H2", "H2O"}:
        return analyze_gas_structure(structure_name, str(structure_path))
    return {
        "structure": structure_name,
        "source_path": str(structure_path),
        "binding_type": "reference",
        "valid": True,
        "reasons": [],
        "key_distances": {},
    }


def analyze_site_structures(
    site_dir: str,
    structure_names: Sequence[str],
    prefer_contcar: bool = True,
    zpe: bool = False,
) -> Dict[str, Dict]:
    return {
        structure_name: analyze_structure(
            site_dir, structure_name, prefer_contcar=prefer_contcar, zpe=zpe
        )
        for structure_name in structure_names
    }


def write_geometry_report(site_dir: str, analyses: Dict[str, Dict]) -> None:
    payload = {
        "metadata": {
            "generated_at": current_timestamp(),
            "site_dir": str(Path(site_dir).resolve()),
            "output_schema": 2,
        },
        "structures": analyses,
    }
    json_path = results_dir(site_dir) / GEOMETRY_REPORT_JSON
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_json_payload(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def payload_matches_site(payload: Dict, site_dir: str) -> bool:
    current_site_dir = str(Path(site_dir).resolve())
    payload_site_dir = resolve_path_text(
        payload.get("site_dir") or payload.get("metadata", {}).get("site_dir")
    )
    if payload_site_dir is None:
        return True
    return payload_site_dir == current_site_dir


def read_process_summary(site_dir: str, temperature: float = 298.15) -> Optional[Dict]:
    label = format_temperature_label(temperature)
    candidate_paths = [
        Path(site_dir) / RESULTS_DIRNAME / PROCESS_REPORT_JSON,
        Path(site_dir)
        / LEGACY_ANALYSIS_DIRNAME
        / LEGACY_PROCESS_REPORT_JSON_TEMPLATE.format(label=label),
    ]
    for summary_path in candidate_paths:
        payload = load_json_payload(summary_path)
        if payload is None:
            continue
        if payload_matches_site(payload, site_dir):
            return payload
    return None


def read_geometry_report(site_dir: str) -> Optional[Dict]:
    candidate_paths = [
        Path(site_dir) / RESULTS_DIRNAME / GEOMETRY_REPORT_JSON,
        Path(site_dir) / LEGACY_REPORTS_DIRNAME / LEGACY_GEOMETRY_REPORT_JSON,
    ]
    for report_path in candidate_paths:
        payload = load_json_payload(report_path)
        if payload is None:
            continue
        if not payload_matches_site(payload, site_dir):
            continue
        if "structures" in payload:
            return payload.get("structures") or {}
        return payload
    return None


def summarize_workflow_state(state: Dict) -> Dict:
    return {
        "site_dir": state.get("site_dir"),
        "site_index": state.get("site_index"),
        "created_at": state.get("created_at"),
        "stages": {
            name: {
                "status": item.get("status"),
                "updated_at": item.get("updated_at"),
            }
            for name, item in sorted((state.get("stages") or {}).items())
        },
    }


def summarize_structure_results(
    site_dir: str, geometry: Dict[str, Dict], process_summary: Optional[Dict]
) -> Dict[str, Dict]:
    process_structures = (process_summary or {}).get("structures", {})
    structure_statuses = (process_summary or {}).get("structure_statuses", {})
    names = sorted(set(geometry) | set(process_structures) | set(structure_statuses))
    summary: Dict[str, Dict] = {}
    for name in names:
        geometry_item = geometry.get(name, {})
        process_item = process_structures.get(name, {})
        status_item = structure_statuses.get(name, {})
        summary[name] = {
            "valid_geometry": geometry_item.get("valid"),
            "binding_type": geometry_item.get("binding_type"),
            "source_path": resolve_site_path(
                site_dir, geometry_item.get("source_path") or status_item.get("directory")
            ),
            "E_total": process_item.get("E_total"),
            "G_simple": process_item.get("G_simple"),
            "energy_source": status_item.get("energy_source"),
            "thermal_correction_applied": status_item.get("thermal_correction_applied"),
            "reasons": list(geometry_item.get("reasons", [])) + list(status_item.get("reasons", [])),
        }
    return summary


def build_status_summary(
    site_dir: str,
    geometry: Dict[str, Dict],
    process_summary: Optional[Dict],
) -> Dict:
    reaction = (process_summary or {}).get("reaction", {})
    structure_statuses = (process_summary or {}).get("structure_statuses", {})
    process_structures = (process_summary or {}).get("structures", {})

    geometry_valid = all(
        geometry.get(name, {}).get("valid", False) for name in ["MO", "MOH", "MOOH"]
    )
    reaction_complete = bool(reaction.get("steps"))
    missing_structures = list((process_summary or {}).get("missing_structures", []))

    raw_dft_fallback_structures = []
    thermal_complete = True
    thermal_required = ["MO", "MOH", "MOOH", "H2", "H2O"]
    for name in thermal_required:
        status_item = structure_statuses.get(name, {})
        process_item = process_structures.get(name, {})
        thermal_applied = status_item.get("thermal_correction_applied")
        if thermal_applied is None:
            thermal_applied = process_item.get("thermal_properties") is not None
        if not thermal_applied:
            thermal_complete = False
            if name in process_structures:
                raw_dft_fallback_structures.append(name)

    step_values = [
        float(value)
        for value in (reaction.get("steps") or {}).values()
        if value is not None
    ]
    adsorption_values = [
        float(value)
        for value in ((process_summary or {}).get("adsorption_energies") or {}).values()
        if value is not None
    ]
    overpotential = reaction.get("overpotential")
    chemistry_warnings: List[str] = []
    chemistry_sanity_pass = True
    if overpotential is not None and (float(overpotential) < -0.5 or float(overpotential) > 5.0):
        chemistry_sanity_pass = False
        chemistry_warnings.append(
            "Overpotential is outside a physically plausible OER range; check reference states and structures."
        )
    if any(abs(value) > 5.0 for value in step_values):
        chemistry_sanity_pass = False
        chemistry_warnings.append(
            "At least one OER step energy exceeds 5 eV in magnitude; this usually indicates inconsistent chemistry or references."
        )
    if any(abs(value) > 5.0 for value in adsorption_values):
        chemistry_sanity_pass = False
        chemistry_warnings.append(
            "At least one adsorption energy exceeds 5 eV in magnitude; check the clean reference state and adsorbate structures."
        )

    warnings = []
    warnings.extend((process_summary or {}).get("notes", []))
    warnings.extend(chemistry_warnings)
    for structure_name in ["MO", "MOH", "MOOH"]:
        item = geometry.get(structure_name, {})
        if item.get("reasons"):
            warnings.append(
                "{} geometry warning: {}".format(
                    structure_name, "; ".join(item.get("reasons", []))
                )
            )

    if not reaction_complete or not geometry_valid or not chemistry_sanity_pass:
        status_label = "invalid"
    elif thermal_complete:
        status_label = "trusted"
    else:
        status_label = "partial"

    return {
        "label": status_label,
        "trusted_for_ranking": status_label == "trusted",
        "reaction_complete": reaction_complete,
        "geometry_valid": geometry_valid,
        "thermal_complete": thermal_complete,
        "chemistry_sanity_pass": chemistry_sanity_pass,
        "missing_structures": missing_structures,
        "raw_dft_fallback_structures": sorted(raw_dft_fallback_structures),
        "warning_count": len(warnings),
        "warnings": warnings,
    }


def build_site_report(site_dir: str, temperature: float = 298.15) -> Dict:
    state = load_state(site_dir)
    geometry = read_geometry_report(site_dir) or {}
    process_summary = read_process_summary(site_dir, temperature)
    structure_results = summarize_structure_results(site_dir, geometry, process_summary)
    status = build_status_summary(site_dir, geometry, process_summary)

    return {
        "metadata": {
            "generated_at": current_timestamp(),
            "site_dir": str(Path(site_dir).resolve()),
            "site_index": infer_site_index(site_dir, state),
            "temperature": temperature,
            "output_schema": 2,
        },
        "workflow": summarize_workflow_state(state),
        "status": status,
        "reaction": (process_summary or {}).get("reaction", {}),
        "adsorption_energies": (process_summary or {}).get("adsorption_energies", {}),
        "reference_energies": (process_summary or {}).get("reference_energies", {}),
        "geometry": geometry,
        "structures": structure_results,
    }


def render_site_summary_text(report: Dict) -> str:
    metadata = report.get("metadata", {})
    status = report.get("status", {})
    reaction = report.get("reaction", {})
    adsorption = report.get("adsorption_energies", {})
    structures = report.get("structures", {})
    geometry = report.get("geometry", {})

    lines = [
        "OER Site Summary",
        "Site: {}".format(metadata.get("site_index")),
        "Directory: {}".format(metadata.get("site_dir")),
        "Temperature: {} K".format(metadata.get("temperature")),
        "Status: {}".format(status.get("label", "unknown")),
        "Trusted for ranking: {}".format(status.get("trusted_for_ranking", False)),
        "",
        "Reaction summary:",
        "  Overpotential: {}".format(reaction.get("overpotential")),
        "  Rate-limiting step: {}".format(reaction.get("rate_limiting_step")),
        "  Max step: {}".format(reaction.get("max_step")),
    ]

    for step_name, value in (reaction.get("steps") or {}).items():
        lines.append("  {} = {}".format(step_name, value))

    lines.extend(
        [
            "",
            "Adsorption energies:",
            "  delta_G_OH = {}".format(adsorption.get("delta_G_OH")),
            "  delta_G_O = {}".format(adsorption.get("delta_G_O")),
            "  delta_G_OOH = {}".format(adsorption.get("delta_G_OOH")),
            "",
            "Readiness:",
            "  Geometry valid: {}".format(status.get("geometry_valid")),
            "  Thermal complete: {}".format(status.get("thermal_complete")),
            "  Raw DFT fallback: {}".format(
                ", ".join(status.get("raw_dft_fallback_structures", [])) or "none"
            ),
        ]
    )

    lines.append("")
    lines.append("Structures:")
    for structure_name in sorted(structures):
        item = structures[structure_name]
        details = [
            "G={}".format(item.get("G_simple")),
            "energy_source={}".format(item.get("energy_source")),
            "thermal={}".format(item.get("thermal_correction_applied")),
        ]
        if item.get("binding_type"):
            details.append("binding={}".format(item.get("binding_type")))
        lines.append("  {}: {}".format(structure_name, ", ".join(details)))

    if geometry:
        lines.append("")
        lines.append("Geometry checks:")
        for structure_name in ["MO", "MOH", "MOOH"]:
            item = geometry.get(structure_name)
            if not item:
                continue
            key_distances = item.get("key_distances", {})
            distance_summary = ", ".join(
                "{}={}".format(key, value) for key, value in key_distances.items()
            )
            lines.append(
                "  {}: valid={}, binding={}, {}".format(
                    structure_name,
                    item.get("valid"),
                    item.get("binding_type"),
                    distance_summary,
                )
            )

    warnings = status.get("warnings", [])
    if warnings:
        lines.append("")
        lines.append("Warnings:")
        for warning in warnings:
            lines.append("  - {}".format(warning))

    return "\n".join(lines) + "\n"


def write_site_report(site_dir: str, temperature: float = 298.15) -> Dict:
    report = build_site_report(site_dir, temperature)
    output_dir = results_dir(site_dir)
    (output_dir / SITE_REPORT_JSON).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    (output_dir / SITE_SUMMARY_TEXT).write_text(render_site_summary_text(report))
    return report


def write_site_ranking(
    parent_dir: str, site_dirs: Sequence[str], temperature: float = 298.15
) -> List[Dict]:
    rows = []
    for site_dir in site_dirs:
        report = build_site_report(site_dir, temperature)
        status = report.get("status", {})
        reaction = report.get("reaction", {})
        rows.append(
            {
                "site": str(report.get("metadata", {}).get("site_index") or Path(site_dir).name),
                "site_dir": str(Path(site_dir).resolve()),
                "status": status.get("label"),
                "trusted_for_ranking": status.get("trusted_for_ranking"),
                "geometry_valid": status.get("geometry_valid"),
                "thermal_complete": status.get("thermal_complete"),
                "used_raw_dft": bool(status.get("raw_dft_fallback_structures")),
                "overpotential": reaction.get("overpotential"),
                "rate_limiting_step": reaction.get("rate_limiting_step"),
                "max_step": reaction.get("max_step"),
                "warning_count": status.get("warning_count", 0),
            }
        )

    rows.sort(
        key=lambda item: (
            not item["trusted_for_ranking"],
            item["status"] == "invalid",
            item["overpotential"] is None,
            item["overpotential"] if item["overpotential"] is not None else float("inf"),
            item["warning_count"],
            item["site"],
        )
    )

    output_dir = Path(parent_dir) / RANKING_DIRNAME
    output_dir.mkdir(exist_ok=True)
    label = format_temperature_label(temperature)
    tsv_path = output_dir / f"site_ranking_{label}.tsv"
    text_path = output_dir / f"site_ranking_{label}.txt"

    lines = [
        "site\tstatus\ttrusted_for_ranking\tgeometry_valid\tthermal_complete\tused_raw_dft\toverpotential\trate_limiting_step\tmax_step\twarning_count\tsite_dir"
    ]
    for row in rows:
        lines.append(
            "\t".join(
                [
                    str(row["site"]),
                    str(row["status"]),
                    str(row["trusted_for_ranking"]),
                    str(row["geometry_valid"]),
                    str(row["thermal_complete"]),
                    str(row["used_raw_dft"]),
                    str(row["overpotential"]),
                    str(row["rate_limiting_step"]),
                    str(row["max_step"]),
                    str(row["warning_count"]),
                    row["site_dir"],
                ]
            )
        )
    tsv_path.write_text("\n".join(lines) + "\n")

    text_lines = ["OER Site Ranking", "Parent directory: {}".format(str(Path(parent_dir).resolve())), ""]
    for index, row in enumerate(rows, start=1):
        text_lines.append(
            "{idx}. site {site}: status={status}, eta={eta}, rls={rls}, thermal_complete={thermal}, raw_dft={raw}, warnings={warnings}".format(
                idx=index,
                site=row["site"],
                status=row["status"],
                eta=row["overpotential"],
                rls=row["rate_limiting_step"],
                thermal=row["thermal_complete"],
                raw=row["used_raw_dft"],
                warnings=row["warning_count"],
            )
        )
    text_path.write_text("\n".join(text_lines) + "\n")
    return rows


def make_stub_logger(name: str = "OER_Workflow_Summary"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    return type("StubLogger", (), {"logger": logger})()
