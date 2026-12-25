#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from oer_site_analysis import (
    REPORTS_DIRNAME,
    adsorbate_indices,
    analyze_structure,
    get_structure_path,
    load_state,
)
from setup_zpe_oer import read_structure


VALENCE_ELECTRONS = {
    "H": 1,
    "He": 2,
    "Li": 1,
    "Be": 2,
    "B": 3,
    "C": 4,
    "N": 5,
    "O": 6,
    "F": 7,
    "Na": 7,
    "Mg": 2,
    "Al": 3,
    "Si": 4,
    "P": 5,
    "S": 6,
    "Cl": 7,
    "K": 9,
    "Ca": 10,
    "Sc": 11,
    "Ti": 4,
    "V": 5,
    "Cr": 6,
    "Mn": 7,
    "Fe": 8,
    "Co": 9,
    "Ni": 10,
    "Cu": 11,
    "Zn": 12,
    "Ga": 3,
    "Ge": 4,
    "As": 5,
    "Se": 6,
    "Br": 7,
    "Rb": 9,
    "Sr": 10,
    "Y": 11,
    "Zr": 4,
    "Nb": 5,
    "Mo": 6,
    "Tc": 7,
    "Ru": 8,
    "Rh": 9,
    "Pd": 10,
    "Ag": 11,
    "Cd": 12,
    "In": 3,
    "Sn": 4,
    "Sb": 5,
    "Te": 6,
    "I": 7,
    "Cs": 9,
    "Ba": 10,
    "La": 11,
    "Ce": 12,
    "Pr": 13,
    "Nd": 14,
    "W": 6,
    "Re": 7,
    "Os": 8,
    "Ir": 9,
    "Pt": 10,
    "Au": 11,
    "Hg": 12,
    "Tl": 3,
    "Pb": 4,
    "Bi": 5,
}

DEFAULT_STRUCTURES = ["M", "MO", "MOH", "MOOH", "H2", "H2O"]


def detect_site_directories(root: Path) -> List[Path]:
    sites = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if any((child / name).is_dir() for name in ["M", "MO", "MOH", "MOOH"]):
            sites.append(child)
    return sites


def expand_atom_types(atom_types: Sequence[str], atom_counts: Sequence[int]) -> List[str]:
    expanded = []
    for atom_type, count in zip(atom_types, atom_counts):
        expanded.extend([atom_type] * count)
    return expanded


def parse_acf(path: Path) -> List[float]:
    charges = []
    with open(path, "r") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("-"):
                continue
            if "VACUUM" in stripped:
                break
            parts = stripped.split()
            if len(parts) >= 5:
                try:
                    charges.append(float(parts[4]))
                except ValueError:
                    continue
    return charges


def parse_potcar_zvals(path: Path, species_order: Sequence[str]) -> Dict[str, float]:
    if not path.exists():
        return {}

    zvals = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if "ZVAL" not in line:
                continue
            tokens = line.replace("=", " ").split()
            try:
                idx = tokens.index("ZVAL")
            except ValueError:
                continue
            if idx + 1 < len(tokens):
                try:
                    zvals.append(float(tokens[idx + 1]))
                except ValueError:
                    continue

    return {element: value for element, value in zip(species_order, zvals)}


def structure_species_and_symbols(structure_path: Path) -> Tuple[List[str], List[str]]:
    data = read_structure(str(structure_path))
    return data.atom_types, expand_atom_types(data.atom_types, data.atom_counts)


def role_map_for_structure(site_dir: Path, structure_name: str, structure_path: Path) -> Dict[int, str]:
    roles: Dict[int, str] = {}
    state = load_state(str(site_dir))
    site_index = state.get("site_index")

    if structure_name == "M" and isinstance(site_index, int):
        roles[site_index - 1] = "target_site_metal"
        return roles

    if structure_name in {"MO", "MOH", "MOOH"}:
        analysis = analyze_structure(str(site_dir), structure_name, prefer_contcar=True, zpe=False)
        if analysis.get("nearest_metal"):
            roles[analysis["nearest_metal"]["index"] - 1] = "anchor_metal"
        if analysis.get("second_metal"):
            roles[analysis["second_metal"]["index"] - 1] = "bridge_metal"
        if analysis.get("anchor_o_index"):
            roles[analysis["anchor_o_index"] - 1] = "anchor_O"
        if analysis.get("distal_o_index"):
            roles[analysis["distal_o_index"] - 1] = "distal_O"
        if analysis.get("h_index"):
            roles[analysis["h_index"] - 1] = "adsorbate_H"
        return roles

    if structure_name == "H2":
        for idx in adsorbate_indices(structure_name, str(structure_path)).get("H", []):
            roles[idx] = "H"
    elif structure_name == "H2O":
        for idx in adsorbate_indices(structure_name, str(structure_path)).get("O", []):
            roles[idx] = "O"
        for idx in adsorbate_indices(structure_name, str(structure_path)).get("H", []):
            roles[idx] = "H"
    return roles


def analyze_structure_bader(site_dir: Path, structure_name: str) -> Optional[Dict]:
    structure_dir = site_dir / structure_name
    acf_path = structure_dir / "ACF.dat"
    if not acf_path.exists():
        return None

    structure_path = get_structure_path(str(site_dir), structure_name, prefer_contcar=True, zpe=False)
    if structure_path is None:
        return None
    structure_path = Path(structure_path)

    species_order, symbols = structure_species_and_symbols(structure_path)
    bader_populations = parse_acf(acf_path)
    if len(bader_populations) != len(symbols):
        raise ValueError(
            f"{structure_name}: mismatch between structure atoms ({len(symbols)}) and ACF entries ({len(bader_populations)})"
        )

    zvals = parse_potcar_zvals(structure_dir / "POTCAR", species_order)
    roles = role_map_for_structure(site_dir, structure_name, structure_path)

    atomic_rows = []
    element_groups: Dict[str, List[float]] = defaultdict(list)
    for index, (symbol, bader_population) in enumerate(zip(symbols, bader_populations), start=1):
        valence = zvals.get(symbol, VALENCE_ELECTRONS.get(symbol))
        net_charge = None if valence is None else valence - bader_population
        element_groups[symbol].append(net_charge if net_charge is not None else float("nan"))
        atomic_rows.append(
            {
                "index": index,
                "element": symbol,
                "role": roles.get(index - 1, "bulk"),
                "bader_population": bader_population,
                "valence": valence,
                "net_charge": net_charge,
            }
        )

    element_summary = []
    for element, values in sorted(element_groups.items()):
        clean_values = [value for value in values if value == value]
        if not clean_values:
            continue
        element_summary.append(
            {
                "element": element,
                "count": len(clean_values),
                "avg_net_charge": sum(clean_values) / len(clean_values),
            }
        )

    key_atoms = [row for row in atomic_rows if row["role"] != "bulk"]
    return {
        "structure": structure_name,
        "structure_path": str(structure_path),
        "acf_path": str(acf_path),
        "atomic_rows": atomic_rows,
        "key_atoms": key_atoms,
        "element_summary": element_summary,
    }


def write_site_outputs(site_dir: Path, results: Dict[str, Dict], output_dir: Optional[Path] = None) -> None:
    target_dir = output_dir or (site_dir / REPORTS_DIRNAME)
    target_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for structure_name, payload in results.items():
        if payload is None:
            continue

        atomic_tsv = target_dir / f"bader_atomic_{structure_name}.tsv"
        lines = ["structure\tindex\telement\trole\tbader_population\tvalence\tnet_charge"]
        for row in payload["atomic_rows"]:
            lines.append(
                "\t".join(
                    [
                        structure_name,
                        str(row["index"]),
                        row["element"],
                        row["role"],
                        str(row["bader_population"]),
                        str(row["valence"]),
                        str(row["net_charge"]),
                    ]
                )
            )
            if row["role"] != "bulk":
                summary_rows.append(
                    {
                        "structure": structure_name,
                        "role": row["role"],
                        "element": row["element"],
                        "index": row["index"],
                        "net_charge": row["net_charge"],
                    }
                )
        atomic_tsv.write_text("\n".join(lines) + "\n")

        element_tsv = target_dir / f"bader_elements_{structure_name}.tsv"
        lines = ["structure\telement\tcount\tavg_net_charge"]
        for row in payload["element_summary"]:
            lines.append(
                "\t".join(
                    [
                        structure_name,
                        row["element"],
                        str(row["count"]),
                        str(row["avg_net_charge"]),
                    ]
                )
            )
        element_tsv.write_text("\n".join(lines) + "\n")

    json_path = target_dir / "bader_summary.json"
    json_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")

    summary_tsv = target_dir / "bader_key_atoms.tsv"
    lines = ["structure\trole\telement\tindex\tnet_charge"]
    for row in summary_rows:
        lines.append(
            "\t".join(
                [
                    row["structure"],
                    row["role"],
                    row["element"],
                    str(row["index"]),
                    str(row["net_charge"]),
                ]
            )
        )
    summary_tsv.write_text("\n".join(lines) + "\n")

    if summary_rows:
        fig, ax = plt.subplots(figsize=(10, 6))
        labels = [f"{row['structure']}:{row['role']}" for row in summary_rows]
        values = [row["net_charge"] for row in summary_rows]
        colors = ["#4C78A8" if "metal" in row["role"] else "#F28E2B" for row in summary_rows]
        ax.bar(range(len(summary_rows)), values, color=colors, edgecolor="black")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_xticks(range(len(summary_rows)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Net Bader charge (e)", fontweight="bold")
        ax.set_title(f"Bader Charges: {site_dir.name}", fontweight="bold")
        fig.savefig(target_dir / "bader_key_atoms.png", dpi=400, bbox_inches="tight")
        plt.close(fig)


def write_dataset_outputs(root: Path, dataset_rows: List[Dict]) -> None:
    output_dir = root / "oer_reports"
    plot_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "bader_dataset_summary.json"
    tsv_path = output_dir / "bader_dataset_summary.tsv"
    json_path.write_text(json.dumps(dataset_rows, indent=2, sort_keys=True) + "\n")

    lines = ["site\tstructure\trole\telement\tindex\tnet_charge"]
    for row in dataset_rows:
        lines.append(
            "\t".join(
                [
                    row["site"],
                    row["structure"],
                    row["role"],
                    row["element"],
                    str(row["index"]),
                    str(row["net_charge"]),
                ]
            )
        )
    tsv_path.write_text("\n".join(lines) + "\n")

    grouped: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for row in dataset_rows:
        grouped[row["role"]].append((row["site"], row["net_charge"]))

    for role, rows in grouped.items():
        fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(rows)), 5.5))
        xs = range(len(rows))
        vals = [value for _, value in rows]
        ax.bar(xs, vals, color="#4C78A8", edgecolor="black")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([site for site, _ in rows], rotation=45, ha="right")
        ax.set_ylabel("Net Bader charge (e)", fontweight="bold")
        ax.set_title(f"Bader Charge by Site: {role}", fontweight="bold")
        fig.savefig(plot_dir / f"bader_{role}.png", dpi=400, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Bader charges, write tables, and plot key-atom summaries for OER structures."
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=".",
        help="Site folder or parent folder containing site directories (default: current directory)",
    )
    parser.add_argument(
        "--site-dirs",
        nargs="+",
        help="Explicit site directories to analyze instead of auto-detection",
    )
    parser.add_argument(
        "--structures",
        nargs="+",
        default=DEFAULT_STRUCTURES,
        help="Structures to inspect inside each site folder",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if args.site_dirs:
        site_dirs = [Path(path).resolve() for path in args.site_dirs]
    elif any((root / name).is_dir() for name in ["M", "MO", "MOH", "MOOH"]):
        site_dirs = [root]
    else:
        site_dirs = detect_site_directories(root)

    if not site_dirs:
        raise SystemExit("No site folders found.")

    dataset_rows: List[Dict] = []
    for site_dir in site_dirs:
        site_results = {}
        for structure_name in args.structures:
            try:
                result = analyze_structure_bader(site_dir, structure_name)
            except Exception as exc:
                result = None
                print(f"{site_dir.name}/{structure_name}: {exc}")
            if result is not None:
                site_results[structure_name] = result
                for row in result["key_atoms"]:
                    dataset_rows.append(
                        {
                            "site": site_dir.name,
                            "structure": structure_name,
                            "role": row["role"],
                            "element": row["element"],
                            "index": row["index"],
                            "net_charge": row["net_charge"],
                        }
                    )

        if site_results:
            write_site_outputs(site_dir, site_results)
            print(f"Wrote Bader outputs for {site_dir}")

    if len(site_dirs) > 1 and dataset_rows:
        write_dataset_outputs(root, dataset_rows)
        print(f"Wrote dataset Bader summary to {root / 'oer_reports'}")


if __name__ == "__main__":
    main()
