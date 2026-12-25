#!/usr/bin/env python3
"""Export OER site JSON reports to Excel and CSV tables."""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd


RESULT_FILES = {
    "site": "site_result.json",
    "process": "process_result.json",
    "geometry": "geometry_check.json",
}


def load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return value


def site_label(site_dir: Path) -> str:
    return site_dir.name


def summary_rows(site_dir: Path, site: Dict, process: Dict) -> List[Dict]:
    metadata = site.get("metadata", {})
    status = site.get("status", {})
    reaction = site.get("reaction", {})
    rows = [
        {"field": "site", "value": site_label(site_dir)},
        {"field": "site_dir", "value": str(site_dir.resolve())},
        {"field": "temperature_K", "value": metadata.get("temperature") or process.get("temperature")},
        {"field": "status", "value": status.get("label")},
        {"field": "trusted_for_ranking", "value": status.get("trusted_for_ranking")},
        {"field": "geometry_valid", "value": status.get("geometry_valid")},
        {"field": "thermal_complete", "value": status.get("thermal_complete")},
        {"field": "reaction_complete", "value": status.get("reaction_complete")},
        {"field": "overpotential_V", "value": reaction.get("overpotential")},
        {"field": "max_step_eV", "value": reaction.get("max_step")},
        {"field": "rate_limiting_step", "value": reaction.get("rate_limiting_step")},
        {
            "field": "raw_dft_fallback_structures",
            "value": ", ".join(status.get("raw_dft_fallback_structures", [])),
        },
        {"field": "warning_count", "value": status.get("warning_count")},
    ]
    return rows


def structure_rows(site_dir: Path, site: Dict, process: Dict) -> List[Dict]:
    site_structures = site.get("structures") or {}
    process_structures = process.get("structures") or {}
    statuses = process.get("structure_statuses", {})
    rows = []
    for name in ["M", "MO", "MOH", "MOOH", "H2", "H2O"]:
        item = site_structures.get(name, {})
        process_item = process_structures.get(name, {})
        status = statuses.get(name, {})
        thermal = item.get("thermal_properties") or process_item.get("thermal_properties") or {}
        rows.append(
            {
                "site": site_label(site_dir),
                "structure": name,
                "E_total_eV": item.get("E_total", process_item.get("E_total")),
                "G_simple_eV": item.get("G_simple", process_item.get("G_simple")),
                "energy_source": item.get("energy_source") or status.get("energy_source"),
                "thermal_applied": item.get("thermal_correction_applied")
                if "thermal_correction_applied" in item
                else status.get("thermal_correction_applied"),
                "thermal_free_energy_eV": thermal.get("free_energy"),
                "zero_point_energy_eV": thermal.get("zero_point_energy"),
                "entropy_eV_per_K": thermal.get("entropy"),
                "ts_contribution_eV": thermal.get("ts_contribution"),
                "ready": status.get("ready"),
                "processed": status.get("processed"),
                "reasons": "; ".join(item.get("reasons") or status.get("reasons") or []),
                "source_path": item.get("source_path") or status.get("directory"),
            }
        )
    return rows


def reaction_rows(site_dir: Path, site: Dict) -> List[Dict]:
    reaction = site.get("reaction", {})
    steps = reaction.get("steps", {})
    rows = []
    for label, value in steps.items():
        rows.append(
            {
                "site": site_label(site_dir),
                "step": label,
                "delta_G_eV": value,
                "is_rate_limiting": label == reaction.get("rate_limiting_step"),
                "overpotential_V": reaction.get("overpotential"),
            }
        )
    for key, value in (reaction.get("step_differences") or {}).items():
        rows.append(
            {
                "site": site_label(site_dir),
                "step": key,
                "delta_G_eV": value,
                "is_rate_limiting": False,
                "overpotential_V": reaction.get("overpotential"),
            }
        )
    return rows


def adsorption_rows(site_dir: Path, site: Dict) -> List[Dict]:
    return [
        {"site": site_label(site_dir), "quantity": key, "value_eV": value}
        for key, value in (site.get("adsorption_energies") or {}).items()
    ]


def geometry_rows(site_dir: Path, site: Dict, geometry_report: Dict) -> List[Dict]:
    geometry = site.get("geometry") or geometry_report.get("structures") or {}
    rows = []
    for name in ["MO", "MOH", "MOOH"]:
        item = geometry.get(name, {})
        distances = item.get("key_distances") or {}
        z = item.get("adsorbate_z") or {}
        nearest_metal = item.get("nearest_metal") or {}
        second_metal = item.get("second_metal") or {}
        nearest_nonmetal = item.get("nearest_nonmetal") or {}
        rows.append(
            {
                "site": site_label(site_dir),
                "structure": name,
                "valid": item.get("valid"),
                "binding_type": item.get("binding_type"),
                "anchor_matches_target": item.get("anchor_matches_target"),
                "anchor_o_index": item.get("anchor_o_index"),
                "distal_o_index": item.get("distal_o_index"),
                "h_index": item.get("h_index"),
                "nearest_metal": nearest_metal.get("symbol"),
                "nearest_metal_index": nearest_metal.get("index"),
                "nearest_metal_distance_A": nearest_metal.get("distance"),
                "second_metal_index": second_metal.get("index"),
                "second_metal_distance_A": second_metal.get("distance"),
                "nearest_nonmetal": nearest_nonmetal.get("symbol"),
                "nearest_nonmetal_index": nearest_nonmetal.get("index"),
                "nearest_nonmetal_distance_A": nearest_nonmetal.get("distance"),
                "anchor_metal_o_A": distances.get("anchor_metal_o"),
                "anchor_nonmetal_o_A": distances.get("anchor_nonmetal_o"),
                "o_h_A": distances.get("o_h"),
                "o_terminal_h_A": distances.get("o_terminal_h"),
                "o_o_A": distances.get("o_o"),
                "m_o_o_angle_deg": distances.get("m_o_o_angle"),
                "o_o_h_angle_deg": distances.get("o_o_h_angle"),
                "adsorbate_z_O_A": z.get("O"),
                "adsorbate_z_O_distal_A": z.get("O_distal"),
                "adsorbate_z_H_A": z.get("H"),
                "reasons": "; ".join(item.get("reasons") or []),
                "source_path": item.get("source_path"),
            }
        )
    return rows


def reference_rows(site_dir: Path, site: Dict) -> List[Dict]:
    return [
        {"site": site_label(site_dir), "quantity": key, "value_eV": value}
        for key, value in (site.get("reference_energies") or {}).items()
    ]


def warning_rows(site_dir: Path, site: Dict, process: Dict) -> List[Dict]:
    warnings = list((site.get("status") or {}).get("warnings") or [])
    warnings.extend(process.get("notes") or [])
    seen = set()
    rows = []
    for warning in warnings:
        if warning in seen:
            continue
        seen.add(warning)
        rows.append({"site": site_label(site_dir), "warning": warning})
    return rows


def dataframe(rows: Iterable[Dict]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return frame
    return frame.applymap(fmt)


def autosize_excel(writer: pd.ExcelWriter, frames: Dict[str, pd.DataFrame]) -> None:
    for sheet_name, frame in frames.items():
        worksheet = writer.sheets[sheet_name]
        worksheet.freeze_panes = "A2"
        for index, column in enumerate(frame.columns, start=1):
            values = [str(column)]
            values.extend(str(value) for value in frame[column].dropna().head(200))
            width = min(max(len(value) for value in values) + 2, 60)
            worksheet.column_dimensions[worksheet.cell(row=1, column=index).column_letter].width = width


def export_site(site_dir: Path, output: Optional[Path] = None, write_csv: bool = True) -> Path:
    results_dir = site_dir / "results"
    site = load_json(results_dir / RESULT_FILES["site"])
    process = load_json(results_dir / RESULT_FILES["process"])
    geometry = load_json(results_dir / RESULT_FILES["geometry"])
    if not site and process:
        site = process
    if not site:
        raise FileNotFoundError(f"No site/process result JSON found in {results_dir}")

    output = output or results_dir / "oer_site_summary.xlsx"
    output.parent.mkdir(parents=True, exist_ok=True)

    frames = {
        "summary": dataframe(summary_rows(site_dir, site, process)),
        "structures": dataframe(structure_rows(site_dir, site, process)),
        "reaction_steps": dataframe(reaction_rows(site_dir, site)),
        "adsorption": dataframe(adsorption_rows(site_dir, site)),
        "geometry_bonds": dataframe(geometry_rows(site_dir, site, geometry)),
        "references": dataframe(reference_rows(site_dir, site)),
        "warnings": dataframe(warning_rows(site_dir, site, process)),
    }

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, frame in frames.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
        autosize_excel(writer, frames)

    if write_csv:
        csv_dir = output.with_suffix("")
        csv_dir.mkdir(exist_ok=True)
        for sheet_name, frame in frames.items():
            frame.to_csv(csv_dir / f"{sheet_name}.csv", index=False)

    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export OER site result JSON files into Excel and CSV tables."
    )
    parser.add_argument(
        "site_dirs",
        nargs="+",
        help="One or more site folders containing results/site_result.json.",
    )
    parser.add_argument(
        "--output",
        help="Output .xlsx path. Only valid with one site directory.",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Do not write per-sheet CSV files next to the workbook.",
    )
    args = parser.parse_args()

    if args.output and len(args.site_dirs) != 1:
        raise SystemExit("--output can only be used with one site directory")

    for site_dir_text in args.site_dirs:
        site_dir = Path(site_dir_text).resolve()
        output = Path(args.output).resolve() if args.output else None
        written = export_site(site_dir, output=output, write_csv=not args.no_csv)
        print(f"Wrote {written}")


if __name__ == "__main__":
    main()
