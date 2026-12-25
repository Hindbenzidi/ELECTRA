#!/usr/bin/env python3
import os
import sys
import numpy as np
from typing import Dict, List, Optional
import argparse
from pathlib import Path
from datetime import datetime
import logging
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import AutoMinorLocator


class DebugLogger:
    """Class to handle debug logging"""

    def __init__(self, name: str = "HER_Analysis"):
        os.makedirs("logs", exist_ok=True)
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

        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
        self.logger.info(f"Starting HER Analysis at {timestamp}")


class HERAnalyzer:
    """Enhanced class for HER thermodynamic calculations with VASP file parsing capabilities"""

    def __init__(self, logger: DebugLogger):
        self.logger = logger.logger
        self.standard_temperature = 298.15
        self.logger.info("Initialized ImprovedHERAnalyzer")

    def extract_vasp_energy(self, directory: str) -> Optional[float]:
        """Extract total energy from VASP OUTCAR file"""
        self.logger.debug(f"Extracting VASP energy from {directory}")
        outcar_path = os.path.join(directory, "OUTCAR")

        try:
            with open(outcar_path, "r") as f:
                lines = f.readlines()
                for line in reversed(lines):
                    if "free  energy   TOTEN" in line:
                        energy = float(line.split()[-2])
                        self.logger.debug(f"Extracted energy: {energy} eV")
                        return energy

            self.logger.warning(f"No energy found in {outcar_path}")
            return None

        except FileNotFoundError:
            self.logger.error(f"OUTCAR not found in {directory}")
            return None
        except Exception as e:
            self.logger.error(f"Error reading {outcar_path}: {e}")
            return None

    def get_thermal_properties(
        self, directory: str, temperature: float) -> Optional[Dict]:
        """Extract thermal properties from vaspkit output file"""
        thermal_path = os.path.join(directory, "thermal_vaspkit.dat")
        self.logger.debug(f"Reading thermal properties from {thermal_path}")

        try:
            with open(thermal_path, "r") as f:
                lines = f.readlines()

            properties = {}
            for line in lines:
                if ":" not in line:
                    continue

                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()

                # Map vaspkit output keys to our property names
                if "Zero-point energy E_ZPE" in key:
                    properties["zero_point_energy"] = self._extract_ev_value(value)
                elif "Thermal correction to H(T)" in key:
                    properties["thermal_energy"] = self._extract_ev_value(value)
                elif "Entropy S" in key:
                    entropy_parts = value.split()
                    for i, part in enumerate(entropy_parts):
                        if part == "eV/K":
                            properties["entropy"] = float(entropy_parts[i - 1])
                            break
                elif "Temperature (T)" in key:
                    properties["temperature"] = float(value.split()[0])

            self.logger.debug("Extracted thermal properties:")
            for key, value in properties.items():
                self.logger.debug(f"  {key}: {value}")

            return properties

        except Exception as e:
            self.logger.error(f"Error reading thermal properties: {e}")
            return None

    def _extract_ev_value(self, text: str) -> Optional[float]:
        """Extract eV value from thermal property string"""
        try:
            parts = text.split()
            for i, part in enumerate(parts):
                if part == "eV":
                    return float(parts[i - 1])
            return None
        except Exception as e:
            self.logger.error(f"Error extracting eV value: {e}")
            return None


    
    def calculate_hydrogen_binding_energy(
        self,
        E_MH: float,
        ZPE_MH: float,
        H_T_MH: float,
        TS_MH: float,
        E_clean: float,
        E_H2: float = -6.77,  # Standard reference value for H2 molecule
        ZPE_H2: float = 0.27,  # Standard zero-point energy for H2
        H_T_H2: float = 0.09,  # Standard thermal correction for H2 at 298.15K
        TS_H2: float = 0.41,  # Standard entropy term for H2 at 298.15K
    ) -> Dict:
        """Calculate Hydrogen Binding Energy (ΔGH*) with all thermodynamic corrections
    
        Args:
            E_MH: DFT energy of the M-H state
            ZPE_MH: Zero-point energy of M-H state
            H_T_MH: Thermal correction to enthalpy for M-H state
            TS_MH: Entropy contribution for M-H state
            E_clean: DFT energy of clean surface
            E_H2: DFT energy of H2 molecule (default from standard reference)
            ZPE_H2: Zero-point energy of H2 (default from standard reference)
            H_T_H2: Thermal correction for H2 (default from standard reference)
            TS_H2: Entropy term for H2 (default from standard reference)
    
        Returns:
            Dict containing HBE and all components used in calculation
        """
        try:
            # Calculate G for MH state
            G_MH = E_MH + ZPE_MH + H_T_MH - TS_MH
            self.logger.debug(
                f"G_MH = {E_MH:.6f} + {ZPE_MH:.6f} + {H_T_MH:.6f} - {TS_MH:.6f} = {G_MH:.6f}"
            )
    
            # Calculate G for H2 reference (half)
            G_H2_half = 0.5 * (E_H2 + ZPE_H2 + H_T_H2 - TS_H2)
            self.logger.debug(
                f"½G_H2 = 0.5 * ({E_H2:.6f} + {ZPE_H2:.6f} + {H_T_H2:.6f} - {TS_H2:.6f}) = {G_H2_half:.6f}"
            )
    
            # Calculate HBE
            HBE = G_MH - E_clean - G_H2_half
            self.logger.debug(
                f"ΔGH* = {G_MH:.6f} - {E_clean:.6f} - {G_H2_half:.6f} = {HBE:.6f}"
            )
    
            return {
                "HBE": HBE,
                "components": {
                    "G_MH": {
                        "E_MH": E_MH,
                        "ZPE_MH": ZPE_MH,
                        "H_T_MH": H_T_MH,
                        "TS_MH": TS_MH,
                        "total": G_MH,
                    },
                    "E_clean": E_clean,
                    "G_H2_half": {
                        "E_H2": E_H2,
                        "ZPE_H2": ZPE_H2,
                        "H_T_H2": H_T_H2,
                        "TS_H2": TS_H2,
                        "total": G_H2_half,
                    },
                },
            }
    
        except Exception as e:
            self.logger.error(f"Error calculating HBE: {e}")
            raise ValueError(f"Error calculating hydrogen binding energy: {e}")   

class ImprovedHERPlotter:
    """Enhanced class for creating publication-quality HER energy diagrams"""

    def __init__(self, logger: DebugLogger = None):
        self.logger = logger.logger if logger else None
        self.setup_plot_style()
        if self.logger:
            self.logger.info("Initialized ImprovedHERPlotter")

    def setup_plot_style(self):
        """Configure publication-quality plot style"""
        plt.style.use("default")
        rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Arial"],
                "font.size": 12.5,
                "axes.linewidth": 3,
                "axes.labelpad": 10.0,
                "axes.labelweight": "bold",
                "figure.figsize": (12, 8),
                "xtick.major.width": 2,
                "ytick.major.width": 2,
                "xtick.major.size": 12,
                "ytick.major.size": 12,
                "lines.linewidth": 3,
                "lines.markersize": 10,
            }
        )

    def create_energy_diagram(
        self,
        reaction_data: Optional[Dict] = None,
        terminations: Optional[Dict] = None,
        temperature: float = 298.15,
        style: str = "publication",
        save_path: Optional[str] = None,
    ):
        """Create enhanced HER energy diagram"""
        fig, ax = plt.subplots(figsize=(12, 8))

        if terminations:
            colors = {
                "A1_term": "#1f77b4",  # blue
                "A2_term": "#ff7f0e",  # orange
                "I_term": "#2ca02c",  # green
                "Sn_term": "#d62728",  # red
                "A_term": "#9467bd",  # purple
            }

            for term in terminations.keys():
                if term not in colors:
                    colors[term] = f"C{len(colors) % 10}"

            self._plot_multiple_terminations(ax, terminations, colors)

        elif reaction_data:
            self._plot_single_pathway(ax, reaction_data)

        self._customize_plot(ax)
        plt.text(
            0.98,
            0.02,
            f"T = {temperature:.1f} K",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=14,
            fontweight="bold",
        )

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            if self.logger:
                self.logger.info(f"Saved plot to {save_path}")

        return fig, ax

    def _plot_multiple_terminations(self, ax, terminations: Dict, colors: Dict):
        """Plot multiple termination pathways"""
        x_coords = [2, 7, 12, 17]

        for term_name, energies in terminations.items():
            color = colors.get(term_name, "gray")

            for i, (x, energy) in enumerate(zip(x_coords, energies)):
                # Horizontal segments
                x_horizontal = [x - 0.3, x + 0.3]
                y_horizontal = [energy, energy]
                ax.plot(x_horizontal, y_horizontal, "-", color=color, linewidth=3)

                if i < len(energies) - 1:
                    ax.plot(
                        [x + 0.3, x_coords[i + 1] - 0.3],
                        [energy, energies[i + 1]],
                        "--",
                        color=color,
                        linewidth=2,
                    )

            ax.plot([], [], "-", color=color, label=term_name, linewidth=3)

            for i in range(len(energies) - 1):
                delta_G = energies[i + 1] - energies[i]
                x = (x_coords[i] + x_coords[i + 1]) / 2
                y = max(energies[i], energies[i + 1]) + 0.1
                ax.text(x, y, f"{delta_G:.2f}", ha="center", va="bottom", fontsize=12)

    def _customize_plot(self, ax):
        """Apply publication-quality styling to plot"""
        ax.set_xlabel("Reaction Coordinate", fontsize=16, labelpad=10)
        ax.set_ylabel("Gibbs Free Energy (eV)", fontsize=16, labelpad=10)
        ax.set_title("Hydrogen Evolution Reaction Energy Diagram", fontsize=18, pad=20)
        ax.set_xticks([])
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if len(ax.get_lines()) > 3:
            ax.legend(
                bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=12, frameon=False
            )

        ax.axhline(y=0, color="black", linestyle="-", alpha=0.2, linewidth=1)

        ymin = min(
            [
                min(line.get_ydata())
                for line in ax.get_lines()
                if len(line.get_ydata()) > 0
            ]
        )
        ymax = max(
            [
                max(line.get_ydata())
                for line in ax.get_lines()
                if len(line.get_ydata()) > 0
            ]
        )
        margin = (ymax - ymin) * 0.1
        ax.set_ylim(ymin - margin, ymax + margin)
        ax.set_xlim(0, 19)

        plt.tight_layout()


def find_outcar(base_dir: str) -> Optional[str]:
    """Find OUTCAR file in directory structure"""
    subdirs = ["SCF", "ZPE", ".", "phonon"]
    for subdir in subdirs:
        path = os.path.join(base_dir, subdir, "OUTCAR")
        if os.path.isfile(path):
            return path
    return None


def process_termination(
    analyzer: HERAnalyzer, termination: str, temperature: float, logger: DebugLogger
) -> Optional[Dict]:
    """Process a single termination's energy profile with proper HBE calculation"""
    try:
        # Get clean surface energy
        clean_outcar = find_outcar(os.path.join(termination, "clean"))
        E_clean = analyzer.extract_vasp_energy(os.path.dirname(clean_outcar))
        logger.logger.debug(f"E_clean: {E_clean}")

        # Get MH state data
        mh_dir = os.path.join(termination, "MH/ZPE")
        E_MH = analyzer.extract_vasp_energy(os.path.dirname(find_outcar(mh_dir)))
        logger.logger.debug(f"E_MH: {E_MH}")

        # Get thermal properties
        thermal_props = analyzer.get_thermal_properties(mh_dir, temperature)
        if thermal_props is None:
            raise ValueError(f"Failed to get thermal properties for {termination}")

        # Extract thermal property components
        ZPE_MH = thermal_props["zero_point_energy"]
        H_T_MH = thermal_props["thermal_energy"]
        TS_MH = temperature * thermal_props["entropy"]

        logger.logger.debug(f"ZPE_MH: {ZPE_MH}")
        logger.logger.debug(f"H_T_MH: {H_T_MH}")
        logger.logger.debug(f"TS_MH: {TS_MH}")

        # Calculate HBE using the full correction method
        hbe_result = analyzer.calculate_hydrogen_binding_energy(
            E_MH=E_MH, ZPE_MH=ZPE_MH, H_T_MH=H_T_MH, TS_MH=TS_MH, E_clean=E_clean
        )

        HBE = hbe_result["HBE"]
        logger.logger.debug(f"Calculated HBE: {HBE}")

        return {
            "steps": {"Volmer": HBE, "Heyrovsky": -HBE},
            "HBE": HBE,
            "rate_limiting_step": "Volmer" if HBE > 0 else "Heyrovsky",
            "max_step": abs(HBE),
            "components": hbe_result["components"],
        }

    except Exception as e:
        logger.logger.error(f"Error processing termination {termination}: {e}")
        return None


def process_all_terminations(
    analyzer: HERAnalyzer,
    terminations: List[str],
    temperature: float,
    logger: DebugLogger,
) -> Dict[str, List[float]]:
    """Process all terminations and prepare energy profiles"""
    term_data = {}

    for term in terminations:
        reaction_data = process_termination(analyzer, term, temperature, logger)
        if reaction_data:
            energies = [
                0.0,  # Initial state
                reaction_data["steps"]["Volmer"],  # First step
                reaction_data["steps"]["Volmer"]
                + reaction_data["steps"]["Heyrovsky"],  # Second step
                0.0,  # Final state
            ]
            term_data[term] = energies

            logger.logger.info(f"\nResults for {term}:")
            logger.logger.info(
                f"Volmer step: {reaction_data['steps']['Volmer']:.3f} eV"
            )
            logger.logger.info(
                f"Heyrovsky step: {reaction_data['steps']['Heyrovsky']:.3f} eV"
            )
            logger.logger.info(f"HBE: {reaction_data['HBE']:.3f} eV")

    return term_data


def save_results(results: Dict, output_dir: str):
    """Save analysis results to files"""
    os.makedirs(output_dir, exist_ok=True)

    # Save detailed results
    with open(os.path.join(output_dir, "detailed_results.txt"), "w") as f:
        f.write("HER Analysis Detailed Results\n")
        f.write("===========================\n\n")

        for temp, term_results in results.items():
            f.write(f"\nTemperature: {temp:.1f} K\n")
            f.write("=" * 30 + "\n\n")

            for term, data in term_results.items():
                f.write(f"{term}:\n")
                f.write("-" * 20 + "\n\n")
                f.write("Step Energies:\n")
                for step, energy in data["steps"].items():
                    f.write(f"{step}: {energy:.6f} eV\n")

                f.write(f"\nHydrogen Binding Energy: {data['HBE']:.6f} eV\n")
                f.write(f"Rate Limiting Step: {data['rate_limiting_step']}\n")
                f.write(f"Maximum Step Energy: {data['max_step']:.6f} eV\n\n")

                if "step_energies" in data:
                    f.write("Detailed Step Energies:\n")
                    for step, energy in data["step_energies"].items():
                        f.write(f"{step}: {energy:.6f} eV\n")

    # Save summary
    with open(os.path.join(output_dir, "summary.txt"), "w") as f:
        f.write("HER Analysis Summary\n")
        f.write("===================\n\n")

        for temp, term_results in results.items():
            f.write(f"\nTemperature: {temp:.1f} K\n")
            f.write("=" * 30 + "\n\n")

            for term, data in term_results.items():
                f.write(f"{term}:\n")
                f.write("-" * 20 + "\n")
                f.write(f"Volmer step energy: {data['steps']['Volmer']:.3f} eV\n")
                f.write(f"Heyrovsky step energy: {data['steps']['Heyrovsky']:.3f} eV\n")
                f.write(f"HBE: {data['HBE']:.3f} eV\n")
                f.write(f"Rate limiting step: {data['rate_limiting_step']}\n\n")


def setup_argparser() -> argparse.ArgumentParser:
    """Setup command line argument parser"""
    parser = argparse.ArgumentParser(description="HER Analysis System")
    parser.add_argument(
        "--temp",
        type=float,
        default=298.15,
        help="Temperature in Kelvin (default: 298.15)",
    )
    parser.add_argument(
        "--temp-range",
        nargs=3,
        type=float,
        metavar=("START", "END", "STEP"),
        help="Temperature range analysis (start, end, step)",
    )
    parser.add_argument(
        "--style",
        choices=["publication", "presentation", "colorblind"],
        default="publication",
        help="Plot style (default: publication)",
    )
    parser.add_argument(
        "--terminations",
        nargs="+",
        type=str,
        default=["."],
        help="Termination directories to process, each containing clean/ and MH/ZPE/ (default: . = current directory)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory (default: results)",
    )
    return parser



def main():
    """Main execution function"""
    parser = setup_argparser()
    args = parser.parse_args()

    # Initialize
    logger = DebugLogger()
    analyzer = HERAnalyzer(logger)
    plotter = ImprovedHERPlotter(logger)
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        results = {}
        temperatures = (
            [args.temp]
            if not args.temp_range
            else np.arange(
                args.temp_range[0],
                args.temp_range[1] + args.temp_range[2],
                args.temp_range[2],
            )
        )

        for temp in temperatures:
            logger.logger.info(f"\nProcessing temperature: {temp:.1f} K")

            if args.terminations:
                term_results = {}
                for term in args.terminations:
                    result = process_termination(analyzer, term, temp, logger)
                    if result:
                        term_results[term] = result

                if term_results:
                    # Create plots
                    plots_dir = os.path.join(args.output_dir, "plots")
                    os.makedirs(plots_dir, exist_ok=True)

                    term_energies = {
                        term: [
                            0.0,
                            data["steps"]["Volmer"],
                            data["steps"]["Volmer"] + data["steps"]["Heyrovsky"],
                            0.0,
                        ]
                        for term, data in term_results.items()
                    }

                    plotter.create_energy_diagram(
                        terminations=term_energies,
                        temperature=temp,
                        style=args.style,
                        save_path=os.path.join(
                            plots_dir, f"HER_comparison_{temp:.1f}K.png"
                        ),
                    )

                results[temp] = term_results

        # Save results
        save_results(results, args.output_dir)
        logger.logger.info("\nAnalysis completed successfully!")

    except Exception as e:
        logger.logger.error(f"Error in main execution: {e}")
        raise


if __name__ == "__main__":
    main()