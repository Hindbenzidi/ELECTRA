#!/usr/bin/env python3

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Optional


def save_data(data: Dict, filename: str):
    """Save data to JSON file in Data directory"""
    os.makedirs("Data", exist_ok=True)
    filepath = os.path.join("Data", filename)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)
    print(f"Data saved to {filepath}")


def extract_vasp_energy_old(directory: str) -> Optional[float]:
    """Extract total energy from VASP OUTCAR file"""
    outcar_path = os.path.join(directory, "OUTCAR")
    try:
        with open(outcar_path, "r") as f:
            lines = f.readlines()
            for line in reversed(lines):
                if "free  energy   TOTEN" in line:
                    energy = float(line.split()[-2])
                    print(f"Extracted energy from {outcar_path}: {energy:.6f} eV")
                    return energy
        print(f"Warning: No energy found in {outcar_path}")
        return None
    except (FileNotFoundError, ValueError) as e:
        print(f"Error reading {outcar_path}: {e}")
        return None

def extract_vasp_energy(directory: str) -> Optional[float]:
    """Extract total energy from VASP OSZICAR file"""
    oszicar_path = os.path.join(directory, "OSZICAR")
    try:
        with open(oszicar_path, "r") as f:
            lines = f.readlines()
            # Get the last line containing 'F='
            for line in reversed(lines):
                if "F=" in line:
                    # Extract energy value after 'F=' and before 'E0='
                    energy_str = line.split("F=")[1].split("E0=")[0].strip()
                    energy = float(energy_str)
                    print(f"Extracted energy from {oszicar_path}: {energy:.6f} eV")
                    return energy
        print(f"Warning: No energy found in {oszicar_path}")
        return None
    except (FileNotFoundError, ValueError) as e:
        print(f"Error reading {oszicar_path}: {e}")
        return None

def get_thermal_properties(directory: str) -> Dict[str, float]:
    """Extract thermal properties from vaspkit output file"""
    thermal_path = os.path.join(directory, "thermal_vaspkit.dat")
    properties = {}

    try:
        with open(thermal_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            if ":" not in line:
                continue

            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()

            if "Zero-point energy E_ZPE" in key:
                value_parts = value.split()
                for i, part in enumerate(value_parts):
                    if part == "eV":
                        properties["ZPE"] = float(value_parts[i - 1])
            elif "Thermal correction to H(T)" in key:
                value_parts = value.split()
                for i, part in enumerate(value_parts):
                    if part == "eV":
                        properties["H_T"] = float(value_parts[i - 1])
            elif "Entropy S" in key:
                value_parts = value.split()
                for i, part in enumerate(value_parts):
                    if part == "eV/K":
                        properties["S"] = float(value_parts[i - 1])
            elif "Temperature (T)" in key:
                properties["T"] = float(value.split()[0])

        print(f"Extracted thermal properties from {thermal_path}:")
        for key, value in properties.items():
            print(f"  {key}: {value}")

        return properties
    except Exception as e:
        print(f"Error reading thermal properties: {e}")
        return {}


def calculate_hbe(clean_dir: str, mh_dir: str) -> Optional[Dict]:
    """Calculate Hydrogen Binding Energy with corrections and return all components"""
    print(f"\nCalculating HBE for:")
    print(f"M state directory: {clean_dir}")
    print(f"MH state directory: {mh_dir}")

    # Extract DFT energies
    EM = extract_vasp_energy(os.path.join(clean_dir, "clean"))
    E_MH = extract_vasp_energy(os.path.join(mh_dir, "MH"))

    # Check if energies were successfully extracted
    if EM is None or E_MH is None:
        print(f"Error: Could not extract energies for {clean_dir} or {mh_dir}")
        return None

    # Get thermal corrections for MH state
    thermal_props = get_thermal_properties(os.path.join(mh_dir, "MH/ZPE"))

    # Check if thermal properties were successfully extracted
    if not thermal_props:
        print(f"Error: Could not extract thermal properties for {mh_dir}")
        return None

    # Standard H2 reference values
    E_H2 = -6.77
    ZPE_H2 = 0.27
    H_T_H2 = 0.09
    TS_H2 = 0.41

    # Get thermal corrections with default values if not found
    ZPE_MH = thermal_props.get("ZPE", 0)
    H_T_MH = thermal_props.get("H_T", 0)
    T = thermal_props.get("T", 298.15)
    S = thermal_props.get("S", 0)
    TS_MH = T * S

    # Calculate free energies
    G_MH = E_MH + ZPE_MH + H_T_MH - TS_MH
    G_H2_half = 0.5 * (E_H2 + ZPE_H2 + H_T_H2 - TS_H2)
    HBE = G_MH - EM - G_H2_half

    print("\nCalculation details:")
    print(f"EM: {EM:.6f} eV")
    print(f"E_MH: {E_MH:.6f} eV")
    print(f"G_MH: {G_MH:.6f} eV")
    print(f"G_H2_half: {G_H2_half:.6f} eV")
    print(f"Final HBE: {HBE:.6f} eV")

    # Store all components
    data = {
        "EM": EM,
        "E_MH": E_MH,
        "thermal_corrections": {
            "ZPE_MH": ZPE_MH,
            "H_T_MH": H_T_MH,
            "T*S_MH": TS_MH,
            "Temperature": T,
        },
        "H2_reference": {
            "E_H2": E_H2,
            "ZPE_H2": ZPE_H2,
            "H_T_H2": H_T_H2,
            "T*S_H2": TS_H2,
        },
        "free_energies": {
            "G_MH": G_MH,
            "G_H2_half": G_H2_half,
            "HBE": HBE,
            "components": {
                "E_binding": E_MH - EM,
                "thermal_contribution": ZPE_MH + H_T_MH - TS_MH,
                "H2_reference": -G_H2_half,
            },
        },
    }

    # Print detailed energy breakdown
    print("\nEnergy Breakdown:")
    print(f"Direct binding energy (E_MH - EM): {E_MH - EM:.6f} eV")
    print(f"Thermal corrections: {ZPE_MH + H_T_MH - TS_MH:.6f} eV")
    print(f"H2 reference contribution: {-G_H2_half:.6f} eV")

    return data


def plot_her_diagram(energies_dict: Dict[str, float], save_path: Optional[str] = None):
    """Plot HER energy diagram"""
    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(12, 8))

    colors = {
        "Sn_term": "#1f77b4",
        "I_term": "#ff7f0e",
        "A_term": "#2ca02c",
        "A1_term": "#d62728",
        "A2_term": "#9467bd",
    }

    x_coords = [0.5, 2, 3.5]

    for term, energy in energies_dict.items():
        # Plot horizontal lines
        ax.plot(
            [x_coords[0] - 0.3, x_coords[0] + 0.3],
            [0, 0],
            "-",
            color=colors.get(term, "#333333"),
            linewidth=3,
        )
        ax.plot(
            [x_coords[1] - 0.3, x_coords[1] + 0.3],
            [energy, energy],
            "-",
            color=colors.get(term, "#333333"),
            linewidth=3,
            label=term,
        )
        ax.plot(
            [x_coords[2] - 0.3, x_coords[2] + 0.3],
            [0, 0],
            "-",
            color=colors.get(term, "#333333"),
            linewidth=3,
        )

        # Plot connecting dashed lines
        ax.plot(
            [x_coords[0] + 0.3, x_coords[1] - 0.3],
            [0, energy],
            "--",
            color=colors.get(term, "#333333"),
            linewidth=2,
        )
        ax.plot(
            [x_coords[1] + 0.3, x_coords[2] - 0.3],
            [energy, 0],
            "--",
            color=colors.get(term, "#333333"),
            linewidth=2,
        )

        # Add energy values on the plot
        ax.text(
            x_coords[1],
            energy + 0.1,
            f"{energy:.2f} eV",
            ha="center",
            va="bottom",
            fontsize=12,
        )

    # Customize plot
    ax.set_xlabel("Reaction Coordinate", fontsize=16, labelpad=10)
    ax.set_ylabel("Free Energy (eV)", fontsize=16, labelpad=10)
    ax.set_title("Hydrogen Evolution Reaction Energy Diagram", fontsize=18, pad=20)

    ax.set_xticks(x_coords)
    ax.set_xticklabels(["H+ + e-", "H*", "½ H2"], fontsize=14)
    ax.tick_params(axis="y", labelsize=14)

    # Determine y-axis limits based on energies
    energies = list(energies_dict.values())
    y_min = min(min(energies) - 0.5, -0.5)
    y_max = max(max(energies) + 0.5, 0.5)
    ax.set_ylim(y_min, y_max)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=14)
    ax.axhline(y=0, color="black", linestyle="-", alpha=0.2, linewidth=1)

    plt.tight_layout()

    if save_path:
        os.makedirs("./Figure", exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved plot to {save_path}")

    return fig, ax


if __name__ == "__main__":
    # Define base directories for different terminations
    # Usage: her_plot.py [TERMINATION_DIR ...]; each needs <dir>/clean and <dir>/MH
    import sys

    names = sys.argv[1:] or ["Sn_term", "A1_term", "A2_term", "A_term", "I_term"]
    base_dirs = {name: name for name in names}

    # Calculate and store detailed data for each termination
    all_data = {}
    plot_energies = {}

    for term, base_dir in base_dirs.items():
        print(f"\nProcessing {term}...")
        data = calculate_hbe(base_dir, base_dir)
        if data is not None:
            all_data[term] = data
            plot_energies[term] = data["free_energies"]["HBE"]
            print(
                f"Successfully calculated HBE for {term}: {data['free_energies']['HBE']:.3f} eV"
            )
        else:
            print(f"Failed to calculate HBE for {term}")

    # Only proceed if we have data to plot
    if all_data:
        # Save detailed data
        os.makedirs("Data", exist_ok=True)
        save_data(all_data, "her_analysis_data.json")
        print("\nSaved detailed data to Data/her_analysis_data.json")

        # Create plot and save in Figure directory
        if plot_energies:
            plot_her_diagram(plot_energies, "./Figure/her_diagram.png")
    else:
        print("\nNo valid data to plot. Please check the input directories and files.")
