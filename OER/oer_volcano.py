#!/usr/bin/env python3

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
from pathlib import Path
import pandas as pd


class DebugLogger:
    """Class to handle debug logging"""

    def __init__(self, name: str = "OER_Analysis"):
        # Create logs directory if it doesn't exist
        os.makedirs("logs", exist_ok=True)

        # Setup logging configuration
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)

        # File handler for detailed debugging
        fh = logging.FileHandler(f"logs/debug_{timestamp}.log")
        fh.setLevel(logging.DEBUG)

        # Console handler for important information
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)

        # Create formatters and add them to the handlers
        file_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        console_formatter = logging.Formatter("%(levelname)s: %(message)s")
        fh.setFormatter(file_formatter)
        ch.setFormatter(console_formatter)

        # Add handlers to the logger
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)

        self.logger.info(f"Starting OER Analysis at {timestamp}")



class ThermodynamicAnalyzer:
    """Class for thermodynamic calculations"""

    def __init__(self, logger: DebugLogger):
        self.logger = logger.logger
        self.standard_temperature = 298.15
        self.O2_correction = 4.92

    def extract_vasp_energy(self, directory: str) -> Optional[float]:
        """Extract total energy from OUTCAR"""
        outcar_path = os.path.join(directory, "OUTCAR")
        try:
            with open(outcar_path, "r") as f:
                for line in f:
                    if "free  energy   TOTEN" in line:
                        energy = float(line.split()[-2])
                        self.logger.debug(f"Extracted energy: {energy} eV")
                        return energy
            self.logger.warning(f"No energy found in {outcar_path}")
            return None
        except Exception as e:
            self.logger.error(f"Error reading energy from {outcar_path}: {e}")
            return None

    def get_thermal_properties(
        self, directory: str, temperature: float
    ) -> Optional[Dict]:
        """Get thermal properties from VASPKIT output"""
        vaspkit_path = os.path.join(directory, "ZPE", "thermal_vaspkit.dat")
        try:
            with open(vaspkit_path, "r") as f:
                lines = f.readlines()

            properties = {
                "temperature": temperature,
                "zero_point_energy": 0.0,
                "free_energy": 0.0,
                "entropy": 0.0,
                "ts_contribution": 0.0,
            }

            for line in lines:
                if ":" not in line:
                    continue
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()

                # Extract numerical value in eV
                def get_ev_value(text):
                    parts = text.split()
                    for i, part in enumerate(parts):
                        if part == "eV":
                            return float(parts[i - 1])
                    return None

                if "Zero-point energy" in key:
                    properties["zero_point_energy"] = get_ev_value(value) or 0.0
                elif "Thermal correction to G(T)" in key:
                    properties["free_energy"] = get_ev_value(value) or 0.0
                elif "Entropy contribution T*S" in key:
                    properties["ts_contribution"] = get_ev_value(value) or 0.0
                elif "Entropy S" in key:
                    properties["entropy"] = get_ev_value(value) or 0.0

            return properties

        except Exception as e:
            self.logger.debug(f"Could not read thermal properties: {e}")
            return None

    def calculate_gibbs_energy(
        self, E_total: float, thermal_props: Optional[Dict], T: float
    ) -> float:
        """Calculate Gibbs energy with thermal corrections"""
        # If no thermal properties, return just E_total
        if thermal_props is None:
            return E_total

        # Calculate Gibbs energy with thermal corrections
        G = E_total + thermal_props["free_energy"]

        self.logger.debug(f"Gibbs energy calculation:")
        self.logger.debug(f"E_total: {E_total:.6f} eV")
        self.logger.debug(f"Thermal correction: {thermal_props['free_energy']:.6f} eV")
        self.logger.debug(f"G = {G:.6f} eV")

        return G

    def calculate_reference_energies(self, data: Dict) -> Dict:
        """Calculate reference energies including O2"""
        G_H2O = data["H2O"]["G_simple"]
        G_H2 = data["H2"]["G_simple"]
        G_O2 = self.O2_correction + 2 * G_H2O - 2 * G_H2

        return {"G_H2O": G_H2O, "G_H2": G_H2, "G_O2": G_O2}


class OERVolcanoAnalyzer:
    def __init__(self, logger: DebugLogger):
        self.logger = logger.logger
        self.standard_temperature = 298.15
        self.O2_correction = 4.92

    def process_system(self, base_path: str) -> Optional[Dict]:
        """Process a single OER system using step-wise calculations"""
        try:
            data = {}
            structures = ["M", "MO", "MOH", "MOOH", "H2", "H2O"]
            analyzer = ThermodynamicAnalyzer(DebugLogger())

            # Process each structure
            for struct in structures:
                struct_path = os.path.join(base_path, struct)
                if not os.path.exists(struct_path):
                    self.logger.error(f"Directory {struct} not found")
                    return None

                # Extract energies
                E_total = analyzer.extract_vasp_energy(struct_path)
                if E_total is None:
                    self.logger.error(f"Failed to get total energy for {struct}")
                    return None

                # Get thermal properties
                thermal_props = analyzer.get_thermal_properties(
                    struct_path, self.standard_temperature
                )
                G_simple = analyzer.calculate_gibbs_energy(
                    E_total, thermal_props, self.standard_temperature
                )

                data[struct] = {"E_total": E_total, "G_simple": G_simple}

            # Calculate energetics
            G_M = data["M"]["G_simple"]
            G_MO = data["MO"]["G_simple"]
            G_MOH = data["MOH"]["G_simple"]
            G_MOOH = data["MOOH"]["G_simple"]
            G_H2 = data["H2"]["G_simple"]
            G_H2O = data["H2O"]["G_simple"]
            G_O2 = 4.92 + 2 * G_H2O - 2 * G_H2

            # Calculate absolute energies
            G_1 = G_M + 2 * G_H2O
            G_2 = G_MOH + 0.5 * G_H2 + G_H2O
            G_3 = G_MO + G_H2O + 2 * (0.5 * G_H2)
            G_4 = G_MOOH + 3 * (0.5 * G_H2)
            G_5 = G_M + G_O2 + 4 * (0.5 * G_H2)

            # Calculate step differences
            steps = {
                "*→*OH": G_2 - G_1,
                "*OH→*O": G_3 - G_2,
                "*O→*OOH": G_4 - G_3,
                "*OOH→*": G_5 - G_4,
            }

            # Calculate descriptors
            descriptors = {
                "G_OH": steps["*→*OH"],
                "G_O": steps["*→*OH"] + steps["*OH→*O"],
                "G_OOH": steps["*→*OH"] + steps["*OH→*O"] + steps["*O→*OOH"],
            }

            # Calculate overpotential
            max_step = max(steps.values())
            overpotential = max_step - 1.23

            return {
                "reaction_data": {
                    "steps": steps,
                    "overpotential": overpotential,
                    "rate_limiting_step": max(steps.items(), key=lambda x: x[1])[0],
                },
                "descriptors": descriptors,
                "system_name": os.path.basename(os.path.dirname(base_path)),
                "surface": os.path.basename(base_path),
            }

        except Exception as e:
            self.logger.error(f"Error processing {base_path}: {e}")
            return None


    def extract_vasp_energy(self, directory: str) -> Optional[float]:
        """Extract total energy from OUTCAR"""
        outcar_path = os.path.join(directory, "OUTCAR")
        try:
            with open(outcar_path, "r") as f:
                for line in f:
                    if "free  energy   TOTEN" in line:
                        return float(line.split()[-2])
        except:
            self.logger.error(f"Could not read energy from {outcar_path}")
            return None

    def get_thermal_properties(
        self, directory: str, temperature: float
    ) -> Optional[Dict]:
        """Get thermal properties from VASPKIT output"""
        thermal_file = os.path.join(directory, "ZPE", "thermal_vaspkit.dat")
        try:
            with open(thermal_file, "r") as f:
                lines = f.readlines()

            props = {
                "temperature": temperature,
                "zero_point_energy": 0.0,
                "free_energy": 0.0,
            }

            for line in lines:
                if ":" not in line:
                    continue
                key, value = line.split(":", 1)
                if "Zero-point energy" in key:
                    props["zero_point_energy"] = float(value.split()[0])
                elif "Thermal correction to G(T)" in key:
                    props["free_energy"] = float(value.split()[0])

            return props

        except Exception as e:
            self.logger.debug(f"Could not read thermal properties: {e}")
            return None

    def create_volcano_plot_old(self, systems_data: List[Dict], output_dir: str = "plots"):
        """Create comprehensive volcano plot with proper descriptors"""
        plt.figure(figsize=(12, 8))

        # Prepare data points
        g_oh_values = []
        overpotentials = []
        labels = []
        g_o_values = []
        g_ooh_values = []

        for system in systems_data:
            if system is not None:
                g_oh_values.append(system["descriptors"]["G_OH"])
                g_o_values.append(system["descriptors"]["G_O"])
                g_ooh_values.append(system["descriptors"]["G_OOH"])
                overpotentials.append(system["reaction_data"]["overpotential"])
                labels.append(f"{system['system_name']}\n{system['surface']}")

        # Create scatter plot
        colors = plt.cm.viridis(np.linspace(0, 1, len(g_oh_values)))
        scatter = plt.scatter(g_oh_values, overpotentials, c=colors, s=100, zorder=5)

        # Add labels
        for i, label in enumerate(labels):
            plt.annotate(
                label,
                (g_oh_values[i], overpotentials[i]),
                xytext=(10, 10),
                textcoords="offset points",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
                zorder=6,
            )

        # Calculate and plot theoretical volcano line
        g_oh_range = np.linspace(min(g_oh_values) - 0.5, max(g_oh_values) + 0.5, 100)
        eta_left = np.maximum(g_oh_range - 1.23, 0)
        eta_right = np.maximum(3.2 - g_oh_range - 1.23, 0)
        eta_theoretical = np.minimum(eta_left, eta_right)

        plt.plot(
            g_oh_range,
            eta_theoretical,
            "k--",
            alpha=0.5,
            label="Theoretical limit",
            zorder=1,
        )

        # Customize plot
        plt.grid(True, linestyle="--", alpha=0.3, zorder=0)
        plt.xlabel("ΔG$_{OH*}$ (eV)", fontsize=14, fontweight="bold")
        plt.ylabel("Overpotential (V)", fontsize=14, fontweight="bold")
        plt.title("OER Volcano Plot", fontsize=16, fontweight="bold", pad=20)

        # Add statistics box
        stats_text = (
            f"Number of catalysts: {len(g_oh_values)}\n"
            f"Best catalyst: {labels[np.argmin(overpotentials)]}\n"
            f"Minimum overpotential: {min(overpotentials):.2f} V\n"
            f"GOH-GOOH scaling: {np.mean(np.array(g_ooh_values) - np.array(g_oh_values)):.2f} eV"
        )
        plt.text(
            0.02,
            0.98,
            stats_text,
            transform=plt.gca().transAxes,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="black"),
            verticalalignment="top",
            fontsize=10,
        )

        # Save results
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(
            os.path.join(output_dir, "oer_volcano.png"), dpi=300, bbox_inches="tight"
        )
        plt.close()

        # Save data to CSV
        df = pd.DataFrame(
            {
                "System": [s["system_name"] for s in systems_data if s is not None],
                "Surface": [s["surface"] for s in systems_data if s is not None],
                "G_OH": g_oh_values,
                "G_O": g_o_values,
                "G_OOH": g_ooh_values,
                "Overpotential": overpotentials,
                "Rate_Limiting_Step": [
                    s["reaction_data"]["rate_limiting_step"]
                    for s in systems_data
                    if s is not None
                ],
            }
        )
        df.to_csv(os.path.join(output_dir, "volcano_data.csv"), index=False)

        return df

    def create_volcano_plot_old2(systems_data: List[Dict], output_dir: str = "plots"):
        """Create volcano plot with GO-GOH descriptor vs overpotential"""
        plt.figure(figsize=(12, 8))

        # Prepare data points
        g_oh_values = []
        g_o_values = []
        overpotentials = []
        labels = []

        for system in systems_data:
            if system is not None:
                g_oh_values.append(system["descriptors"]["G_OH"])
                g_o_values.append(system["descriptors"]["G_O"])
                overpotentials.append(system["reaction_data"]["overpotential"])
                labels.append(f"{system['system_name']}\n{system['surface']}")

        # Calculate GO-GOH differences
        go_goh_diff = np.array(g_o_values) - np.array(g_oh_values)

        # Create scatter plot
        colors = plt.cm.viridis(np.linspace(0, 1, len(go_goh_diff)))
        scatter = plt.scatter(go_goh_diff, overpotentials, c=colors, s=100, zorder=5)

        # Add labels
        for i, label in enumerate(labels):
            plt.annotate(
                label,
                (go_goh_diff[i], overpotentials[i]),
                xytext=(10, 10),
                textcoords="offset points",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
                zorder=6,
            )

        # Customize plot
        plt.grid(True, linestyle="--", alpha=0.3, zorder=0)
        plt.xlabel("ΔG$_{O*}$ - ΔG$_{OH*}$ (eV)", fontsize=14, fontweight="bold")
        plt.ylabel("Overpotential (V)", fontsize=14, fontweight="bold")
        plt.title(
            "OER Activity vs GO-GOH Descriptor", fontsize=16, fontweight="bold", pad=20
        )

        # Add statistics box
        stats_text = (
            f"Number of catalysts: {len(go_goh_diff)}\n"
            f"Best catalyst: {labels[np.argmin(overpotentials)]}\n"
            f"Minimum overpotential: {min(overpotentials):.2f} V\n"
            f"Average GO-GOH diff: {np.mean(go_goh_diff):.2f} eV"
        )
        plt.text(
            0.02,
            0.98,
            stats_text,
            transform=plt.gca().transAxes,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="black"),
            verticalalignment="top",
            fontsize=10,
        )

        # Fit polynomial regression
        z = np.polyfit(go_goh_diff, overpotentials, 2)
        p = np.poly1d(z)
        x_range = np.linspace(min(go_goh_diff) - 0.2, max(go_goh_diff) + 0.2, 100)
        plt.plot(x_range, p(x_range), "r--", alpha=0.8, label="Polynomial fit")
        plt.legend()

        # Save results
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(
            os.path.join(output_dir, "oer_go_goh_volcano.png"), dpi=300, bbox_inches="tight"
        )
        plt.close()

        # Save data to CSV
        df = pd.DataFrame(
            {
                "System": [s["system_name"] for s in systems_data if s is not None],
                "Surface": [s["surface"] for s in systems_data if s is not None],
                "GO_minus_GOH": go_goh_diff,
                "Overpotential": overpotentials,
                "Rate_Limiting_Step": [
                    s["reaction_data"]["rate_limiting_step"]
                    for s in systems_data
                    if s is not None
                ],
            }
        )
        df.to_csv(os.path.join(output_dir, "go_goh_volcano_data.csv"), index=False)

        return df

    def create_volcano_plot(systems_data: List[Dict], output_dir: str = "plots"):
        """Create volcano plot with GO-GOH descriptor vs overpotential"""
        plt.figure(figsize=(12, 8))

        # Prepare data points
        g_oh_values = []
        g_o_values = []
        overpotentials = []
        labels = []

        for system in systems_data:
            if system is not None:
                g_oh_values.append(system["descriptors"]["G_OH"])
                g_o_values.append(system["descriptors"]["G_O"])
                overpotentials.append(system["reaction_data"]["overpotential"])
                labels.append(f"{system['system_name']}\n{system['surface']}")

        # Calculate GO-GOH differences
        go_goh_diff = np.array(g_o_values) - np.array(g_oh_values)

        # Create scatter plot
        colors = plt.cm.viridis(np.linspace(0, 1, len(go_goh_diff)))
        scatter = plt.scatter(go_goh_diff, overpotentials, c=colors, s=100, zorder=5)

        # Add labels
        for i, label in enumerate(labels):
            plt.annotate(
                label,
                (go_goh_diff[i], overpotentials[i]),
                xytext=(10, 10),
                textcoords="offset points",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
                zorder=6,
            )

        # Customize plot
        plt.grid(True, linestyle="--", alpha=0.3, zorder=0)
        plt.xlabel("ΔG$_{O*}$ - ΔG$_{OH*}$ (eV)", fontsize=14, fontweight="bold")
        plt.ylabel("Overpotential (V)", fontsize=14, fontweight="bold")
        plt.title(
            "OER Activity vs GO-GOH Descriptor", fontsize=16, fontweight="bold", pad=20
        )

        # Add statistics box
        stats_text = (
            f"Number of catalysts: {len(go_goh_diff)}\n"
            f"Best catalyst: {labels[np.argmin(overpotentials)]}\n"
            f"Minimum overpotential: {min(overpotentials):.2f} V\n"
            f"Average GO-GOH diff: {np.mean(go_goh_diff):.2f} eV"
        )
        plt.text(
            0.02,
            0.98,
            stats_text,
            transform=plt.gca().transAxes,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="black"),
            verticalalignment="top",
            fontsize=10,
        )

        # Fit polynomial regression
        z = np.polyfit(go_goh_diff, overpotentials, 2)
        p = np.poly1d(z)
        x_range = np.linspace(min(go_goh_diff) - 0.2, max(go_goh_diff) + 0.2, 100)
        plt.plot(x_range, p(x_range), "r--", alpha=0.8, label="Polynomial fit")
        plt.legend()

        # Save results
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(
            os.path.join(output_dir, "oer_go_goh_volcano.png"), dpi=300, bbox_inches="tight"
        )
        plt.close()

        # Save data to CSV
        df = pd.DataFrame(
            {
                "System": [s["system_name"] for s in systems_data if s is not None],
                "Surface": [s["surface"] for s in systems_data if s is not None],
                "GO_minus_GOH": go_goh_diff,
                "Overpotential": overpotentials,
                "Rate_Limiting_Step": [
                    s["reaction_data"]["rate_limiting_step"]
                    for s in systems_data
                    if s is not None
                ],
            }
        )
        df.to_csv(os.path.join(output_dir, "go_goh_volcano_data.csv"), index=False)

        return df


def main():
    # Initialize logger
    logger = DebugLogger()
    analyzer = OERVolcanoAnalyzer(logger)

    # Find available systems
    available_systems = {}
    counter = 1

    # Walk through directories to find valid OER systems
    for root, dirs, files in os.walk("."):
        if set(["M", "MO", "MOH", "MOOH", "H2", "H2O"]).intersection(set(dirs)):
            rel_path = os.path.relpath(root, ".")
            if rel_path == ".":
                continue
            system_name = os.path.dirname(rel_path)
            surface = os.path.basename(rel_path)
            if system_name == ".":
                system_name = surface
                surface = "default"
            available_systems[counter] = (system_name, surface, rel_path)
            counter += 1

    # Display available systems
    print("\nAvailable systems:")
    print("-" * 60)
    print(f"{'Number':<8} {'System':<15} {'Surface':<15} {'Path':<20}")
    print("-" * 60)
    for num, (system, surface, path) in available_systems.items():
        print(f"{num:<8} {system:<15} {surface:<15} {path:<20}")
    print("-" * 60)

    # Get user selection
    while True:
        try:
            selection = input(
                "\nEnter the numbers of systems to include (comma-separated) or 'all': "
            ).strip()
            if selection.lower() == "all":
                selected_numbers = list(available_systems.keys())
                break
            else:
                selected_numbers = [int(num.strip()) for num in selection.split(",")]
                if all(num in available_systems for num in selected_numbers):
                    break
                else:
                    print("Invalid selection. Please try again.")
        except ValueError:
            print("Invalid input. Please enter numbers separated by commas or 'all'.")

    # Process selected systems
    processed_systems = []
    for num in selected_numbers:
        system, surface, path = available_systems[num]
        print(f"\nProcessing {system} - {surface}...")
        system_data = analyzer.process_system(path)
        if system_data:
            processed_systems.append(system_data)
            print(f"Successfully processed {system} - {surface}")
            print(f"OH binding energy: {system_data['descriptors']['G_OH']:.3f} eV")
            print(
                f"Overpotential: {system_data['reaction_data']['overpotential']:.3f} V"
            )
            print(
                f"Rate limiting step: {system_data['reaction_data']['rate_limiting_step']}"
            )
        else:
            print(f"Failed to process {system} - {surface}")

    # Create modified volcano plot with GO-GOH descriptor
    if processed_systems:
        print("\nCreating volcano plot...")

        # Create a new function for the modified plot
        def create_modified_volcano_plot(systems_data):
            plt.figure(figsize=(12, 8))

            # Prepare data points
            g_oh_values = []
            g_o_values = []
            overpotentials = []
            labels = []

            for system in systems_data:
                if system is not None:
                    g_oh_values.append(system["descriptors"]["G_OH"])
                    g_o_values.append(system["descriptors"]["G_O"])
                    overpotentials.append(system["reaction_data"]["overpotential"])
                    labels.append(f"{system['system_name']}\n{system['surface']}")

            # Calculate GO-GOH differences
            go_goh_diff = np.array(g_o_values) - np.array(g_oh_values)

            # Create scatter plot
            colors = plt.cm.viridis(np.linspace(0, 1, len(go_goh_diff)))
            scatter = plt.scatter(
                go_goh_diff, overpotentials, c=colors, s=100, zorder=5
            )

            # Add labels
            for i, label in enumerate(labels):
                plt.annotate(
                    label,
                    (go_goh_diff[i], overpotentials[i]),
                    xytext=(10, 10),
                    textcoords="offset points",
                    bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
                    zorder=6,
                )

            # Customize plot
            plt.grid(True, linestyle="--", alpha=0.3, zorder=0)
            plt.xlabel("ΔG$_{O*}$ - ΔG$_{OH*}$ (eV)", fontsize=14, fontweight="bold")
            plt.ylabel("Overpotential (V)", fontsize=14, fontweight="bold")
            plt.title(
                "OER Activity vs GO-GOH Descriptor",
                fontsize=16,
                fontweight="bold",
                pad=20,
            )

            # Add statistics box
            stats_text = (
                f"Number of catalysts: {len(go_goh_diff)}\n"
                f"Best catalyst: {labels[np.argmin(overpotentials)]}\n"
                f"Minimum overpotential: {min(overpotentials):.2f} V\n"
                f"Average GO-GOH diff: {np.mean(go_goh_diff):.2f} eV"
            )
            plt.text(
                0.02,
                0.98,
                stats_text,
                transform=plt.gca().transAxes,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="black"),
                verticalalignment="top",
                fontsize=10,
            )

            # Save results
            os.makedirs("plots", exist_ok=True)
            plt.savefig(
                os.path.join("plots", "oer_go_goh_volcano.png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.close()

            # Save data to CSV
            df = pd.DataFrame(
                {
                    "System": [s["system_name"] for s in systems_data if s is not None],
                    "Surface": [s["surface"] for s in systems_data if s is not None],
                    "GO_minus_GOH": go_goh_diff,
                    "Overpotential": overpotentials,
                    "Rate_Limiting_Step": [
                        s["reaction_data"]["rate_limiting_step"]
                        for s in systems_data
                        if s is not None
                    ],
                }
            )
            df.to_csv(os.path.join("plots", "go_goh_volcano_data.csv"), index=False)
            return df

        # Call the modified plotting function
        df = create_modified_volcano_plot(processed_systems)
        print("\nVolcano plot and data saved in plots/ directory")
        print("\nCatalyst Summary:")
        print(df.to_string(index=False))
    else:
        print("\nNo systems were successfully processed. Cannot create volcano plot.")


if __name__ == "__main__":
    main()