#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STEP_ORDER = ["*→*OH", "*OH→*O", "*O→*OOH", "*OOH→*+O2"]
STEP_COLORS = {
    "*→*OH": "#4C78A8",
    "*OH→*O": "#59A14F",
    "*O→*OOH": "#F28E2B",
    "*OOH→*+O2": "#E15759",
}


def format_temperature_label(temperature: float) -> str:
    text = f"{temperature:.2f}".rstrip("0").rstrip(".")
    return f"{text}K"


def detect_site_dirs(root: Path) -> List[Path]:
    site_dirs = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if any((child / name).is_dir() for name in ["M", "MO", "MOH", "MOOH"]):
            site_dirs.append(child)
    return site_dirs


def load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def load_site_entry(site_dir: Path, temperature: float) -> Optional[Dict]:
    site_report = load_json(site_dir / "results" / "site_result.json")
    if site_report is None:
        label = format_temperature_label(temperature)
        analysis = load_json(site_dir / "analysis" / f"oer_summary_{label}.json")
        if analysis is None:
            return None
        geometry = load_json(site_dir / "reports" / "post_relaxation_check.json") or {}
        state = load_json(site_dir / "oer_state.json") or {}
        site_name = str(state.get("site_index") or site_dir.name)
        reaction = analysis.get("reaction", {})
        adsorption = analysis.get("adsorption_energies", {})
        structures = analysis.get("structures", {})
        geometry_valid = all(
            geometry.get(name, {}).get("valid", False)
            for name in ["MO", "MOH", "MOOH"]
        )
    else:
        geometry = site_report.get("geometry", {})
        site_name = str(
            site_report.get("metadata", {}).get("site_index") or site_dir.name
        )
        reaction = site_report.get("reaction", {})
        adsorption = site_report.get("adsorption_energies", {})
        structures = site_report.get("structures", {})
        geometry_valid = bool(site_report.get("status", {}).get("geometry_valid"))

    mo = geometry.get("MO", {})
    moh = geometry.get("MOH", {})
    mooh = geometry.get("MOOH", {})

    return {
        "site": site_name,
        "site_dir": str(site_dir.resolve()),
        "geometry_valid": geometry_valid,
        "overpotential": reaction.get("overpotential"),
        "rate_limiting_step": reaction.get("rate_limiting_step"),
        "steps": reaction.get("steps", {}),
        "adsorption": adsorption,
        "mo_m_o": mo.get("key_distances", {}).get("anchor_metal_o"),
        "moh_o_h": moh.get("key_distances", {}).get("o_h"),
        "mooh_m_o": mooh.get("key_distances", {}).get("anchor_metal_o"),
        "mooh_o_o": mooh.get("key_distances", {}).get("o_o"),
        "mooh_o_h": mooh.get("key_distances", {}).get("o_terminal_h"),
        "mooh_m_o_o_angle": mooh.get("key_distances", {}).get("m_o_o_angle"),
        "mo_z": mo.get("adsorbate_z", {}).get("O"),
        "moh_o_z": moh.get("adsorbate_z", {}).get("O"),
        "moh_h_z": moh.get("adsorbate_z", {}).get("H"),
        "mooh_o_z": mooh.get("adsorbate_z", {}).get("O"),
        "mooh_odist_z": mooh.get("adsorbate_z", {}).get("O_distal"),
        "mooh_h_z": mooh.get("adsorbate_z", {}).get("H"),
        "g_m": structures.get("M", {}).get("G_simple"),
        "g_mo": structures.get("MO", {}).get("G_simple"),
        "g_moh": structures.get("MOH", {}).get("G_simple"),
        "g_mooh": structures.get("MOOH", {}).get("G_simple"),
    }


def sorted_entries(entries: List[Dict]) -> List[Dict]:
    def sort_key(item: Dict):
        site = item["site"]
        if str(site).isdigit():
            return (0, int(site))
        return (1, str(site))

    return sorted(entries, key=sort_key)


def fit_line(ax, xs: np.ndarray, ys: np.ndarray, color: str = "black") -> None:
    if len(xs) < 2:
        return
    coeffs = np.polyfit(xs, ys, 1)
    x_line = np.linspace(xs.min(), xs.max(), 100)
    y_line = np.polyval(coeffs, x_line)
    ax.plot(x_line, y_line, linestyle="--", color=color, linewidth=1.3)


def plot_volcano(entries: List[Dict], output_dir: Path) -> None:
    rows = [
        entry
        for entry in entries
        if entry["overpotential"] is not None
        and entry["adsorption"].get("delta_G_O") is not None
        and entry["adsorption"].get("delta_G_OH") is not None
    ]
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    for entry in rows:
        x = entry["adsorption"]["delta_G_O"] - entry["adsorption"]["delta_G_OH"]
        y = entry["overpotential"]
        marker = "o" if entry["geometry_valid"] else "x"
        color = STEP_COLORS.get(entry["rate_limiting_step"], "#666666")
        ax.scatter(x, y, s=80, c=color, marker=marker, edgecolors="black")
        ax.text(x, y, str(entry["site"]), fontsize=9, ha="left", va="bottom")

    ax.set_xlabel(r"$\Delta G_O - \Delta G_{OH}$ (eV)", fontweight="bold")
    ax.set_ylabel("Overpotential (V)", fontweight="bold")
    ax.set_title("Volcano-Style OER Descriptor Plot", fontweight="bold")
    ax.grid(alpha=0.25)
    fig.savefig(output_dir / "volcano_plot.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_scaling_relations(entries: List[Dict], output_dir: Path) -> None:
    rows = [
        entry
        for entry in entries
        if entry["adsorption"].get("delta_G_OH") is not None
        and entry["adsorption"].get("delta_G_O") is not None
        and entry["adsorption"].get("delta_G_OOH") is not None
    ]
    if not rows:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    x_oh = np.array([entry["adsorption"]["delta_G_OH"] for entry in rows], dtype=float)
    y_o = np.array([entry["adsorption"]["delta_G_O"] for entry in rows], dtype=float)
    y_ooh = np.array([entry["adsorption"]["delta_G_OOH"] for entry in rows], dtype=float)

    for ax, ys, ylabel, filename in [
        (axes[0], y_o, r"$\Delta G_O$ (eV)", "delta_G_O_vs_delta_G_OH"),
        (axes[1], y_ooh, r"$\Delta G_{OOH}$ (eV)", "delta_G_OOH_vs_delta_G_OH"),
    ]:
        for entry, y in zip(rows, ys):
            marker = "o" if entry["geometry_valid"] else "x"
            color = STEP_COLORS.get(entry["rate_limiting_step"], "#666666")
            ax.scatter(entry["adsorption"]["delta_G_OH"], y, s=80, c=color, marker=marker, edgecolors="black")
            ax.text(entry["adsorption"]["delta_G_OH"], y, str(entry["site"]), fontsize=9, ha="left", va="bottom")
        fit_line(ax, x_oh, ys)
        ax.set_xlabel(r"$\Delta G_{OH}$ (eV)", fontweight="bold")
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.grid(alpha=0.25)

    axes[0].set_title(r"$\Delta G_O$ vs $\Delta G_{OH}$", fontweight="bold")
    axes[1].set_title(r"$\Delta G_{OOH}$ vs $\Delta G_{OH}$", fontweight="bold")
    fig.savefig(output_dir / "scaling_relations.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_step_energy_bars(entries: List[Dict], output_dir: Path) -> None:
    rows = [entry for entry in entries if all(step in entry["steps"] for step in STEP_ORDER)]
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(max(10, 1.4 * len(rows)), 6))
    x = np.arange(len(rows))
    width = 0.18

    for offset, step in enumerate(STEP_ORDER):
        values = [entry["steps"][step] for entry in rows]
        ax.bar(
            x + (offset - 1.5) * width,
            values,
            width=width,
            label=step,
            color=STEP_COLORS[step],
            edgecolor="black",
            linewidth=1.0,
        )

    ax.axhline(1.23, color="red", linestyle="--", linewidth=1.4, label="1.23 eV")
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([str(entry["site"]) for entry in rows], rotation=45, ha="right")
    ax.set_ylabel("Step free energy (eV)", fontweight="bold")
    ax.set_xlabel("Site", fontweight="bold")
    ax.set_title("OER Step Energies by Site", fontweight="bold")
    ax.legend(frameon=False, ncol=3)
    fig.savefig(output_dir / "step_energy_bar_chart.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_rate_limiting_step_map(entries: List[Dict], output_dir: Path) -> None:
    rows = [entry for entry in entries if entry["rate_limiting_step"] in STEP_ORDER]
    if not rows:
        return

    step_to_y = {step: idx for idx, step in enumerate(STEP_ORDER)}
    fig, ax = plt.subplots(figsize=(max(10, 1.2 * len(rows)), 4.8))

    for index, entry in enumerate(rows):
        y = step_to_y[entry["rate_limiting_step"]]
        color = STEP_COLORS[entry["rate_limiting_step"]]
        size = 90 if entry["geometry_valid"] else 110
        marker = "s" if entry["geometry_valid"] else "x"
        ax.scatter(index, y, s=size, c=color, marker=marker, edgecolors="black")
        if entry["overpotential"] is not None:
            ax.text(index, y + 0.12, f"{entry['overpotential']:.2f}", ha="center", fontsize=8)

    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([str(entry["site"]) for entry in rows], rotation=45, ha="right")
    ax.set_yticks(range(len(STEP_ORDER)))
    ax.set_yticklabels(STEP_ORDER)
    ax.set_xlabel("Site", fontweight="bold")
    ax.set_ylabel("Rate-limiting step", fontweight="bold")
    ax.set_title("Rate-Limiting Step Map", fontweight="bold")
    ax.grid(alpha=0.2)
    fig.savefig(output_dir / "rate_limiting_step_map.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_bond_length_distribution(entries: List[Dict], output_dir: Path) -> None:
    metrics = {
        "M-O in MO": [entry["mo_m_o"] for entry in entries if entry["mo_m_o"] is not None],
        "O-H in MOH": [entry["moh_o_h"] for entry in entries if entry["moh_o_h"] is not None],
        "O-O in MOOH": [entry["mooh_o_o"] for entry in entries if entry["mooh_o_o"] is not None],
        "M-O-O angle in MOOH": [
            entry["mooh_m_o_o_angle"] for entry in entries if entry["mooh_m_o_o_angle"] is not None
        ],
    }
    if not any(metrics.values()):
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()
    for ax, (title, values) in zip(axes, metrics.items()):
        if values:
            ax.hist(values, bins=min(8, max(3, len(values))), color="#4C78A8", edgecolor="black")
            ax.axvline(np.mean(values), color="red", linestyle="--", linewidth=1.2)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Count")
        ax.set_xlabel("Angle (deg)" if "angle" in title else "Distance (A)")
        ax.grid(alpha=0.2)

    fig.suptitle("Bond-Length and Angle Distributions", fontweight="bold")
    fig.savefig(output_dir / "bond_length_distribution.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_bond_height(entries: List[Dict], output_dir: Path) -> None:
    rows = [entry for entry in entries if any(entry.get(key) is not None for key in ["mo_z", "moh_o_z", "mooh_o_z"])]
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(max(10, 1.2 * len(rows)), 6))
    x = np.arange(len(rows))
    series = [
        ("MO O", "mo_z", "#4C78A8"),
        ("MOH O", "moh_o_z", "#59A14F"),
        ("MOH H", "moh_h_z", "#9C755F"),
        ("MOOH O(anchor)", "mooh_o_z", "#F28E2B"),
        ("MOOH O(distal)", "mooh_odist_z", "#B6992D"),
        ("MOOH H", "mooh_h_z", "#E15759"),
    ]
    offsets = np.linspace(-0.25, 0.25, len(series))
    for offset, (label, key, color) in zip(offsets, series):
        xs = []
        ys = []
        for idx, entry in enumerate(rows):
            if entry.get(key) is None:
                continue
            xs.append(idx + offset)
            ys.append(entry[key])
        if xs:
            ax.scatter(xs, ys, s=70, c=color, label=label, edgecolors="black")

    ax.set_xticks(x)
    ax.set_xticklabels([str(entry["site"]) for entry in rows], rotation=45, ha="right")
    ax.set_xlabel("Site", fontweight="bold")
    ax.set_ylabel("Adsorbate z height (A)", fontweight="bold")
    ax.set_title("Adsorbate Height Plot", fontweight="bold")
    ax.legend(frameon=False, ncol=2)
    ax.grid(alpha=0.2)
    fig.savefig(output_dir / "bond_height_plot.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate multi-site OER plots from processed site folders."
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=".",
        help="Parent directory containing site folders (default: current directory)",
    )
    parser.add_argument(
        "--site-dirs",
        nargs="+",
        help="Explicit site directories to include instead of auto-detection",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=298.15,
        help="Temperature label to read from analysis summaries (default: 298.15)",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    site_dirs = [Path(path).resolve() for path in args.site_dirs] if args.site_dirs else detect_site_dirs(root)
    entries = [load_site_entry(site_dir, args.temperature) for site_dir in site_dirs]
    entries = sorted_entries([entry for entry in entries if entry is not None])

    if not entries:
        raise SystemExit("No processed site summaries found.")

    output_dir = root / "oer_reports" / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_volcano(entries, output_dir)
    plot_scaling_relations(entries, output_dir)
    plot_step_energy_bars(entries, output_dir)
    plot_rate_limiting_step_map(entries, output_dir)
    plot_bond_length_distribution(entries, output_dir)
    plot_bond_height(entries, output_dir)

    print(f"Wrote dataset plots to {output_dir}")


if __name__ == "__main__":
    main()
