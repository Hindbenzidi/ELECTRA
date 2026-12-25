#!/usr/bin/env python3
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymatgen.electronic_structure.core import OrbitalType, Spin
from pymatgen.io.vasp import Vasprun

from oer_site_analysis import analyze_structure, get_structure_path


DEFAULT_DIRS = ["M", "MO", "MOH", "MOOH", "H2", "H2O"]
DEFAULT_COLORS = ["#4C78A8", "#59A14F", "#F28E2B", "#E15759", "#B6992D", "#79706E"]


def is_complete_xml(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with open(path, "rb") as f:
            f.seek(max(0, path.stat().st_size - 512))
            tail = f.read().decode("utf-8", errors="ignore")
        return "</modeling>" in tail
    except Exception:
        return False


def load_complete_dos(directory: Path):
    vasprun_path = directory / "vasprun.xml"
    if not is_complete_xml(vasprun_path):
        return None, f"incomplete or missing vasprun.xml: {vasprun_path}"
    try:
        vasprun = Vasprun(str(vasprun_path), parse_potcar_file=False)
        return vasprun.complete_dos, None
    except (ET.ParseError, ValueError, RuntimeError) as exc:
        return None, f"failed to parse {vasprun_path}: {exc}"


def parse_doscar_tdos(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()
    if len(lines) < 7:
        raise ValueError(f"DOSCAR too short: {path}")

    header = lines[5].split()
    nedos = int(float(header[2]))
    efermi = float(header[3])
    data_lines = lines[6 : 6 + nedos]

    energies = []
    dos_up = []
    dos_down = []
    for line in data_lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        energies.append(float(parts[0]) - efermi)
        if len(parts) >= 5:
            dos_up.append(float(parts[1]))
            dos_down.append(-float(parts[2]))
        else:
            dos_up.append(float(parts[1]))
            dos_down = []

    return (
        np.array(energies),
        np.array(dos_up),
        np.array(dos_down) if dos_down else None,
        efermi,
    )


def dos_arrays(dos_obj) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    energies = np.array(dos_obj.energies) - dos_obj.efermi
    densities = dos_obj.densities
    if Spin.down in densities:
        return energies, np.array(densities[Spin.up]), -np.array(densities[Spin.down])
    return energies, np.array(densities[Spin.up]), None


def plot_tdos_for_directory(
    directory: Path,
    output_dir: Path,
    energy_window: Tuple[float, float],
) -> bool:
    complete_dos, error = load_complete_dos(directory)
    fig, ax = plt.subplots(figsize=(8, 6))

    if complete_dos is not None:
        energies, up, down = dos_arrays(complete_dos)
        title_note = "vasprun.xml"
    else:
        doscar_path = directory / "DOSCAR"
        if not doscar_path.exists() or doscar_path.stat().st_size < 500:
            print(f"{directory.name}: TDOS unavailable ({error}; DOSCAR missing or too small)")
            return False
        energies, up, down, _ = parse_doscar_tdos(doscar_path)
        title_note = "DOSCAR fallback"

    mask = (energies >= energy_window[0]) & (energies <= energy_window[1])
    ax.plot(energies[mask], up[mask], color="#4C78A8", linewidth=1.6, label="up/total")
    if down is not None:
        ax.plot(energies[mask], down[mask], color="#E15759", linewidth=1.6, label="down")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xlabel(r"$E - E_F$ (eV)", fontweight="bold")
    ax.set_ylabel("DOS", fontweight="bold")
    ax.set_title(f"TDOS: {directory.name} ({title_note})", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(output_dir / f"tdos_{directory.name}.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    return True


def default_site_indices(site_root: Path, directory_name: str) -> List[int]:
    if directory_name not in {"MO", "MOH", "MOOH"}:
        return []
    try:
        analysis = analyze_structure(str(site_root), directory_name, prefer_contcar=True, zpe=False)
    except Exception:
        return []
    indices = []
    if analysis.get("nearest_metal"):
        indices.append(analysis["nearest_metal"]["index"])
    if analysis.get("anchor_o_index"):
        indices.append(analysis["anchor_o_index"])
    if analysis.get("distal_o_index"):
        indices.append(analysis["distal_o_index"])
    if analysis.get("h_index"):
        indices.append(analysis["h_index"])
    unique = []
    for idx in indices:
        if idx not in unique:
            unique.append(idx)
    return unique


def orbital_type_from_string(name: str) -> OrbitalType:
    mapping = {
        "s": OrbitalType.s,
        "p": OrbitalType.p,
        "d": OrbitalType.d,
        "f": OrbitalType.f,
    }
    return mapping[name.lower()]


def plot_pdos_for_directory(
    site_root: Path,
    directory: Path,
    output_dir: Path,
    energy_window: Tuple[float, float],
    elements: Optional[Sequence[str]],
    orbitals: Sequence[str],
    site_indices: Optional[Sequence[int]],
) -> bool:
    complete_dos, error = load_complete_dos(directory)
    if complete_dos is None:
        print(f"{directory.name}: PDOS unavailable ({error})")
        return False

    fig, ax = plt.subplots(figsize=(9, 6.5))
    energies, up_total, down_total = dos_arrays(complete_dos)
    mask = (energies >= energy_window[0]) & (energies <= energy_window[1])
    ax.plot(energies[mask], up_total[mask], color="0.75", linewidth=1.4, label="TDOS")
    if down_total is not None:
        ax.plot(energies[mask], down_total[mask], color="0.85", linewidth=1.2)

    plotted = 0
    colors = iter(DEFAULT_COLORS * 8)
    orbitals = [orbital_type_from_string(orbital) for orbital in orbitals]

    if elements:
        element_map = complete_dos.get_element_dos()
        for element in elements:
            target = None
            for key in element_map:
                if str(key) == element:
                    target = key
                    break
            if target is None:
                continue
            spd_map = complete_dos.get_element_spd_dos(target)
            for orbital in orbitals:
                dos = spd_map.get(orbital)
                if dos is None:
                    continue
                energies, up, down = dos_arrays(dos)
                mask = (energies >= energy_window[0]) & (energies <= energy_window[1])
                color = next(colors)
                label = f"{element}-{orbital.name}"
                ax.plot(energies[mask], up[mask], color=color, linewidth=1.6, label=label)
                if down is not None:
                    ax.plot(energies[mask], down[mask], color=color, linewidth=1.2, linestyle="--")
                plotted += 1

    selected_sites = list(site_indices or [])
    if not selected_sites:
        selected_sites = default_site_indices(site_root, directory.name)
    if selected_sites:
        for site_index in selected_sites:
            try:
                site = complete_dos.structure[site_index - 1]
            except IndexError:
                continue
            site_spd = complete_dos.get_site_spd_dos(site)
            for orbital in orbitals:
                dos = site_spd.get(orbital)
                if dos is None:
                    continue
                energies, up, down = dos_arrays(dos)
                mask = (energies >= energy_window[0]) & (energies <= energy_window[1])
                color = next(colors)
                label = f"site{site_index}-{site.specie}-{orbital.name}"
                ax.plot(energies[mask], up[mask], color=color, linewidth=1.4, label=label)
                if down is not None:
                    ax.plot(energies[mask], down[mask], color=color, linewidth=1.1, linestyle=":")
                plotted += 1

    if plotted == 0:
        plt.close(fig)
        print(f"{directory.name}: no PDOS curves matched the requested elements/sites/orbitals")
        return False

    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xlabel(r"$E - E_F$ (eV)", fontweight="bold")
    ax.set_ylabel("DOS", fontweight="bold")
    ax.set_title(f"PDOS: {directory.name}", fontweight="bold")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.grid(alpha=0.2)
    fig.savefig(output_dir / f"pdos_{directory.name}.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_tdos_comparison(
    site_root: Path,
    directories: Sequence[Path],
    output_dir: Path,
    energy_window: Tuple[float, float],
) -> None:
    series = []
    for directory in directories:
        complete_dos, error = load_complete_dos(directory)
        if complete_dos is not None:
            energies, up, down = dos_arrays(complete_dos)
            total = up + (np.abs(down) if down is not None else 0.0)
        else:
            doscar_path = directory / "DOSCAR"
            if not doscar_path.exists() or doscar_path.stat().st_size < 500:
                continue
            energies, up, down, _ = parse_doscar_tdos(doscar_path)
            total = up + (np.abs(down) if down is not None else 0.0)
        series.append((directory.name, energies, total))

    if not series:
        return

    fig, ax = plt.subplots(figsize=(9, 6))
    for color, (label, energies, total) in zip(DEFAULT_COLORS * 4, series):
        mask = (energies >= energy_window[0]) & (energies <= energy_window[1])
        ax.plot(energies[mask], total[mask], linewidth=1.7, color=color, label=label)

    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel(r"$E - E_F$ (eV)", fontweight="bold")
    ax.set_ylabel("Total DOS", fontweight="bold")
    ax.set_title(f"TDOS Comparison: {site_root.name}", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(output_dir / "tdos_comparison.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


def existing_directories(site_root: Path, names: Sequence[str]) -> List[Path]:
    return [site_root / name for name in names if (site_root / name).is_dir()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot TDOS and PDOS for OER calculations using vasprun.xml when available and DOSCAR fallback for TDOS."
    )
    parser.add_argument(
        "site_root",
        nargs="?",
        default=".",
        help="Site folder containing M/MO/MOH/MOOH/H2/H2O (default: current directory)",
    )
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=DEFAULT_DIRS,
        help="Structure directories to plot (default: M MO MOH MOOH H2 H2O)",
    )
    parser.add_argument(
        "--elements",
        nargs="+",
        help="Element symbols for element-resolved PDOS (e.g. Co O P)",
    )
    parser.add_argument(
        "--site-indices",
        nargs="+",
        type=int,
        help="1-based site indices for site-projected DOS curves",
    )
    parser.add_argument(
        "--orbitals",
        nargs="+",
        default=["s", "p", "d"],
        help="Orbitals to include in PDOS (default: s p d)",
    )
    parser.add_argument(
        "--emin",
        type=float,
        default=-6.0,
        help="Minimum energy relative to EF (default: -6.0)",
    )
    parser.add_argument(
        "--emax",
        type=float,
        default=4.0,
        help="Maximum energy relative to EF (default: 4.0)",
    )
    parser.add_argument(
        "--output-dir",
        help="Optional output directory (default: <site_root>/plots/dos)",
    )
    args = parser.parse_args()

    site_root = Path(args.site_root).resolve()
    directories = existing_directories(site_root, args.dirs)
    if not directories:
        raise SystemExit("No structure directories found.")

    output_dir = Path(args.output_dir).resolve() if args.output_dir else (site_root / "plots" / "dos")
    output_dir.mkdir(parents=True, exist_ok=True)
    energy_window = (args.emin, args.emax)

    for directory in directories:
        plot_tdos_for_directory(directory, output_dir, energy_window)
        plot_pdos_for_directory(
            site_root,
            directory,
            output_dir,
            energy_window,
            args.elements,
            args.orbitals,
            args.site_indices,
        )

    plot_tdos_comparison(site_root, directories, output_dir, energy_window)
    print(f"Wrote DOS plots to {output_dir}")


if __name__ == "__main__":
    main()
