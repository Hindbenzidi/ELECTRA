#!/usr/bin/env python3
import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import AutoMinorLocator
import logging
from datetime import datetime
from pathlib import Path

class DebugLogger:
    """Class to handle debug logging"""
    def __init__(self, name: str = "CO2RR_Analysis"):
        os.makedirs("logs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        
        # File handler
        fh = logging.FileHandler(f"logs/debug_{timestamp}.log")
        fh.setLevel(logging.DEBUG)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Formatters
        file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_formatter = logging.Formatter('%(levelname)s: %(message)s')
        fh.setFormatter(file_formatter)
        ch.setFormatter(console_formatter)
        
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
        
        self.logger.info(f"Starting CO2RR Analysis at {timestamp}")

class CO2RRAnalyzer:
    """Class for CO2RR thermodynamic calculations"""
    def __init__(self, logger: DebugLogger):
        self.logger = logger.logger
        self.standard_temperature = 298.15
        
    def extract_vasp_energy(self, directory: str) -> float:
        """Extract total energy from OUTCAR"""
        outcar_path = os.path.join(directory, "OUTCAR")
        energy = None
        converged = False
        try:
            with open(outcar_path, "r") as f:
                for line in f:
                    if "free  energy   TOTEN" in line:
                        energy = float(line.split()[-2])  # keep the last (final) value
                    elif "reached required accuracy" in line:
                        converged = True
        except Exception as e:
            self.logger.error(f"Error reading {outcar_path}: {e}")
            return None
        if energy is None:
            self.logger.error(f"No TOTEN energy found in {outcar_path}")
            return None
        if not converged:
            self.logger.warning(
                f"{outcar_path}: no 'reached required accuracy' line; "
                "the relaxation may be unfinished (expected for single-point runs)"
            )
        self.logger.debug(f"Extracted energy: {energy} eV")
        return energy

    # Adsorbate composition (n_C, n_H, n_O) added to the bare surface
    COMPOSITION = {
        "CO2": (1, 0, 2), "COOH": (1, 1, 2), "CO": (1, 0, 1), "CHO": (1, 1, 1),
        "CH2": (1, 2, 0), "CHCH2": (2, 3, 0), "CH2CH2": (2, 4, 0),
    }

    def calculate_reaction_energies(self, data: dict, gas: dict, clean_dir: str = "clean") -> dict:
        """Computational-hydrogen-electrode free energies at U = 0 V, relative to
        bare surface + n CO2(g) + (H+ + e-) pool, with (H+ + e-) = 1/2 H2.
        nCO2 + m(H+ + e-) + * -> *X + w H2O, w = 2n - nO, m = nH + 2w.
        gas needs E_CO2, E_H2, E_H2O (and optionally E_C2H4), in eV.
        No ZPE/entropy corrections are applied."""
        try:
            G_clean = data[clean_dir]["energy"]
            steps = {"*+CO2": 0.0}
            for name, (nC, nH, nO) in self.COMPOSITION.items():
                w = 2 * nC - nO
                m = nH + 2 * w
                steps["*" + name] = (
                    data[name]["energy"] - G_clean - nC * gas["CO2"]
                    - 0.5 * m * gas["H2"] + w * gas["H2O"]
                )
            if gas.get("C2H4") is not None:
                steps["*+C2H4"] = gas["C2H4"] + 4 * gas["H2O"] - 2 * gas["CO2"] - 6 * gas["H2"]

            # Largest uphill step between consecutive states
            keys = list(steps)
            diffs = {keys[i + 1]: steps[keys[i + 1]] - steps[keys[i]] for i in range(len(keys) - 1)}
            rds = max(diffs, key=diffs.get)
            return {"steps": steps, "rate_determining_step": rds, "max_barrier": diffs[rds]}

        except KeyError as e:
            self.logger.error(f"Missing energy data: {e}")
            raise ValueError(f"Missing energy data: {e}")

class CO2RRPlotter:
    """Class for creating CO2RR energy diagrams"""
    def __init__(self, logger: DebugLogger):
        self.logger = logger.logger
        self.setup_plot_style()
        
    def setup_plot_style(self):
        """Configure matplotlib plot style"""
        plt.style.use('default')
        rcParams.update({
            'font.family': 'sans-serif',
            'font.sans-serif': ['Calibri'],
            'font.size': 12.5,
            'axes.linewidth': 3,
            'figure.figsize': (12, 8),
            'axes.labelweight': 'bold'
        })

    def create_energy_diagram(self, reaction_data: dict, output_prefix: str = "CO2RR_diagram"):
        """Create reaction energy diagram for CO2RR pathway"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Define reaction coordinates and labels
        steps = reaction_data["steps"]
        coords = list(range(len(steps)))
        labels = list(steps.keys())
        energies = list(steps.values())
        
        # Create step plot
        plt.plot(coords, energies, 'ko-', linewidth=2, markersize=8)
        
        # Add labels and energies
        for i, (x, y, label) in enumerate(zip(coords, energies, labels)):
            plt.text(x, y-0.2, label, ha='center', va='top', fontsize=12, rotation=45)
            plt.text(x, y+0.1, f'{y:.2f} eV', ha='center', va='bottom', fontsize=10)
        
        # Customize plot
        plt.xlabel('Reaction Coordinate', fontsize=14, fontweight='bold')
        plt.ylabel('Free Energy (eV)', fontsize=14, fontweight='bold')
        
        # Add rate determining step info
        plt.text(0.95, 0.95, 
                f'RDS: {reaction_data["rate_determining_step"]}\nBarrier: {reaction_data["max_barrier"]:.2f} eV',
                transform=ax.transAxes, ha='right', va='top',
                bbox=dict(facecolor='white', alpha=0.8))
        
        # Save plot
        os.makedirs("plots", exist_ok=True)
        plt.savefig(f"plots/{output_prefix}.png", dpi=300, bbox_inches='tight')
        plt.close()

def main():
    parser = argparse.ArgumentParser(description="CO2RR reaction energy diagram from OUTCAR files")
    parser.add_argument(
        "--clean-dir",
        default="clean",
        help="Folder with the relaxed bare surface (default: clean)",
    )
    for g in ("co2", "h2", "h2o"):
        parser.add_argument(f"--e-{g}", type=float, required=True,
                            help=f"Total energy of gas-phase {g.upper()} (eV)")
    parser.add_argument("--e-c2h4", type=float, default=None,
                        help="Total energy of gas-phase C2H4 (eV); adds the final state")
    args = parser.parse_args()
    gas = {"CO2": args.e_co2, "H2": args.e_h2, "H2O": args.e_h2o, "C2H4": args.e_c2h4}

    # Initialize logger
    logger = DebugLogger()
    analyzer = CO2RRAnalyzer(logger)
    plotter = CO2RRPlotter(logger)

    try:
        # Define structures to analyze
        structures = [args.clean_dir, "CO2", "COOH", "CO", "CHO", "CH2", "CHCH2", "CH2CH2"]
        data = {}

        # Extract energies for each structure
        for struct in structures:
            logger.logger.info(f"Processing {struct}")
            energy = analyzer.extract_vasp_energy(struct)
            if energy is not None:
                data[struct] = {"energy": energy}
            else:
                logger.logger.error(f"Failed to get energy for {struct}")
                return

        # Calculate reaction energies
        reaction_data = analyzer.calculate_reaction_energies(data, gas, args.clean_dir)

        # Create energy diagram
        plotter.create_energy_diagram(reaction_data)
        logger.logger.info("Analysis completed successfully!")

    except Exception as e:
        logger.logger.error(f"Error in main execution: {e}")
        raise

if __name__ == "__main__":
    main()