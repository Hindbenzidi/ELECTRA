#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams, colors
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
from pathlib import Path
from matplotlib.ticker import AutoMinorLocator


def format_temperature_label(temperature: float) -> str:
    text = f"{temperature:.2f}".rstrip("0").rstrip(".")
    return f"{text}K"


def format_potential_label(potential: float) -> str:
    text = f"{potential:.2f}".rstrip("0").rstrip(".")
    return f"{text}V"


def format_potential_filename_label(potential: float) -> str:
    text = f"{abs(potential):.2f}".rstrip("0").rstrip(".").replace(".", "p")
    prefix = "m" if potential < 0 else ""
    return f"U{prefix}{text}V"


EV_PER_KJMOL = 1.0 / 96.48533212331002
EV_PER_JMOL = EV_PER_KJMOL / 1000.0
RESULTS_DIRNAME = "results"
PLOTS_DIRNAME = os.path.join(RESULTS_DIRNAME, "plots")
DEBUG_DIRNAME = os.path.join(RESULTS_DIRNAME, "debug")
PROCESS_RESULT_JSON = "process_result.json"


class DebugLogger:
    """Class to handle debug logging"""

    def __init__(
        self,
        name: str = "OER_Analysis",
        log_to_file: bool = False,
        log_directory: Optional[str] = None,
    ):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()

        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        self.logger.addHandler(ch)

        if log_to_file:
            target_dir = log_directory or DEBUG_DIRNAME
            os.makedirs(target_dir, exist_ok=True)
            fh = logging.FileHandler(os.path.join(target_dir, f"process_{timestamp}.log"))
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(
                logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                )
            )
            self.logger.addHandler(fh)

        self.logger.info(f"Starting OER Analysis at {timestamp}")


class ThermodynamicAnalyzer:
    """Class for thermodynamic calculations and analysis"""

    def __init__(self, logger: DebugLogger):
        self.logger = logger.logger
        self.standard_temperature = 298.15
        self.O2_correction = 4.92  # Empirical correction for O2
        self.logger.info("Initialized ThermodynamicAnalyzer")
        self.logger.debug(f"Standard temperature: {self.standard_temperature} K")
        self.logger.debug(f"O2 correction: {self.O2_correction} eV")

    def extract_vasp_energy(self, directory: str) -> Optional[float]:
        """Extract total energy from OUTCAR"""
        self.logger.debug(f"Extracting VASP energy from {directory}")
        outcar_path = os.path.join(directory, "OUTCAR")
        try:
            energy = None
            with open(outcar_path, "r") as f:
                for line in f:
                    if "free  energy   TOTEN" in line:
                        energy = float(line.split()[-2])
            if energy is not None:
                self.logger.debug(f"Extracted final energy: {energy} eV")
                return energy
            self.logger.warning(f"No energy found in {outcar_path}")
            return None
        except (FileNotFoundError, ValueError) as e:
            self.logger.error(f"Error reading energy from {outcar_path}: {e}")
            return None

    def inspect_outcar(
        self, directory: str, require_relax_convergence: bool = True
    ) -> Dict:
        """Inspect OUTCAR completeness and convergence."""
        outcar_path = os.path.join(directory, "OUTCAR")
        status = {
            "path": outcar_path,
            "exists": os.path.exists(outcar_path),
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
        if not os.path.exists(outcar_path):
            status["reasons"].append("OUTCAR missing")
            return status

        nsw_pattern = re.compile(r"^\s*NSW\s*=\s*(-?\d+)")
        ibrion_pattern = re.compile(r"^\s*IBRION\s*=\s*(-?\d+)")

        try:
            with open(outcar_path, "r", errors="ignore") as f:
                for line in f:
                    stripped = line.strip()
                    if "free  energy   TOTEN" in line:
                        try:
                            status["final_energy"] = float(line.split()[-2])
                            status["has_energy"] = True
                        except (ValueError, IndexError):
                            pass
                    if "General timing and accounting informations for this job" in stripped:
                        status["completed"] = True
                    if (
                        "reached required accuracy - stopping structural energy minimisation"
                        in stripped
                        or "aborting loop because EDIFF is reached" in stripped
                    ):
                        status["relax_converged"] = True
                    if status["nsw"] is None:
                        match = nsw_pattern.match(line)
                        if match:
                            status["nsw"] = int(match.group(1))
                    if status["ibrion"] is None:
                        match = ibrion_pattern.match(line)
                        if match:
                            status["ibrion"] = int(match.group(1))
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

    def get_current_structure_path(self, directory: str) -> Optional[str]:
        contcar_path = os.path.join(directory, "CONTCAR")
        poscar_path = os.path.join(directory, "POSCAR")
        if os.path.exists(contcar_path) and os.path.getsize(contcar_path) > 0:
            return contcar_path
        if os.path.exists(poscar_path):
            return poscar_path
        return None

    def validate_thermal_consistency(
        self, directory: str, thermal_props: Dict
    ) -> Tuple[bool, List[str]]:
        """Check for stale or missing ZPE/thermal files relative to the current structure."""
        reasons = []
        structure_path = self.get_current_structure_path(directory)
        zpe_poscar = os.path.join(directory, "ZPE", "POSCAR")
        zpe_outcar = os.path.join(directory, "ZPE", "OUTCAR")
        thermal_path = thermal_props.get("source_path")

        if structure_path is None:
            reasons.append("current structure missing")
        if not os.path.exists(zpe_poscar):
            reasons.append("ZPE/POSCAR missing")
        if not os.path.exists(zpe_outcar):
            reasons.append("ZPE/OUTCAR missing")
        if not thermal_path or not os.path.exists(thermal_path):
            reasons.append("thermal file missing")

        if structure_path and os.path.exists(zpe_poscar):
            if os.path.getmtime(zpe_poscar) + 1e-6 < os.path.getmtime(structure_path):
                reasons.append("ZPE/POSCAR older than current structure")
        if os.path.exists(zpe_poscar) and os.path.exists(zpe_outcar):
            if os.path.getmtime(zpe_outcar) + 1e-6 < os.path.getmtime(zpe_poscar):
                reasons.append("ZPE/OUTCAR older than ZPE/POSCAR")
        if thermal_path and os.path.exists(thermal_path):
            newest_reference = 0.0
            if os.path.exists(zpe_poscar):
                newest_reference = max(newest_reference, os.path.getmtime(zpe_poscar))
            if os.path.exists(zpe_outcar):
                newest_reference = max(newest_reference, os.path.getmtime(zpe_outcar))
            if newest_reference and os.path.getmtime(thermal_path) + 1e-6 < newest_reference:
                reasons.append("thermal file older than ZPE inputs")

        zpe_status = self.inspect_outcar(os.path.join(directory, "ZPE"), require_relax_convergence=False)
        if os.path.exists(zpe_outcar) and not zpe_status["ready"]:
            reasons.extend(
                reason for reason in zpe_status["reasons"] if reason != "OUTCAR missing"
            )

        return not reasons, reasons

    def get_thermal_file_candidates(self, directory: str) -> List[Tuple[str, str]]:
        """Return common candidate thermal files for one structure directory."""
        candidates = [
            ("vaspkit", os.path.join(directory, "ZPE", "thermal_vaspkit.dat")),
            ("phonopy", os.path.join(directory, "ZPE", "thermal_properties.yaml")),
            ("phonopy", os.path.join(directory, "phonopy", "thermal_properties.yaml")),
            ("vaspkit", os.path.join(directory, "thermal_vaspkit.dat")),
            ("phonopy", os.path.join(directory, "thermal_properties.yaml")),
        ]

        deduped = []
        seen = set()
        for source_type, path in candidates:
            if path in seen:
                continue
            deduped.append((source_type, path))
            seen.add(path)
        return deduped

    def parse_vaspkit_thermal_file(
        self, path: str, temperature: float
    ) -> Tuple[Optional[Dict], Optional[str]]:
        """Parse thermal properties from a VASPKIT output file."""
        try:
            with open(path, "r") as f:
                lines = f.readlines()
        except FileNotFoundError:
            return None, f"not found: {path}"
        except Exception as e:
            return None, f"could not read {path}: {e}"

        actual_temp = None
        zpe = None
        entropy = None
        ts_contribution = None
        g_correction = None
        u_correction = None
        h_correction = None

        for line in lines:
            line = line.strip()
            if ":" not in line:
                continue

            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()

            def get_ev_value(text):
                parts = text.split()
                for i, part in enumerate(parts):
                    if part.startswith("eV"):
                        return float(parts[i - 1])
                return None

            if "Temperature (T)" in key:
                actual_temp = float(value.split("K")[0].strip())
            elif "Zero-point energy E_ZPE" in key:
                zpe = get_ev_value(value)
            elif "Thermal correction to G(T)" in key:
                g_correction = get_ev_value(value)
            elif "Thermal correction to U(T)" in key:
                u_correction = get_ev_value(value)
            elif "Thermal correction to H(T)" in key:
                h_correction = get_ev_value(value)
            elif "Entropy S" in key:
                entropy = get_ev_value(value)
            elif "Entropy contribution T*S" in key:
                ts_contribution = get_ev_value(value)

        required_values = [actual_temp, zpe, g_correction]
        if any(v is None for v in required_values):
            missing = [
                name
                for name, value in [
                    ("temp", actual_temp),
                    ("ZPE", zpe),
                    ("G_corr", g_correction),
                ]
                if value is None
            ]
            return None, f"missing {', '.join(missing)} in {path}"

        if abs(actual_temp - temperature) > 0.1:
            return (
                None,
                f"temperature mismatch in {path}: requested {temperature} K, found {actual_temp} K",
            )

        properties = {
            "temperature": actual_temp,
            "zero_point_energy": zpe,
            "free_energy": g_correction,
            "entropy": entropy if entropy is not None else 0.0,
            "heat_capacity": 0.0,
            "energy": u_correction if u_correction is not None else g_correction,
            "ts_contribution": ts_contribution if ts_contribution is not None else 0.0,
            "enthalpy_correction": h_correction if h_correction is not None else u_correction,
            "source_path": path,
            "source_type": "vaspkit",
        }
        return properties, None

    def parse_phonopy_thermal_file(
        self, path: str, temperature: float
    ) -> Tuple[Optional[Dict], Optional[str]]:
        """Parse thermal properties from a phonopy thermal_properties.yaml file."""
        try:
            with open(path, "r") as f:
                data = yaml.safe_load(f)
        except FileNotFoundError:
            return None, f"not found: {path}"
        except Exception as e:
            return None, f"could not read {path}: {e}"

        try:
            unit_section = data.get("unit", {}) if isinstance(data.get("unit", {}), dict) else {}
            zpe = self.convert_phonopy_energy(
                data["zero_point_energy"],
                self.get_phonopy_unit(unit_section, "zero_point_energy", "energy", "free_energy"),
                path,
                "zero_point_energy",
            )
            for prop in data["thermal_properties"]:
                if abs(prop["temperature"] - temperature) < 0.1:
                    return {
                        "temperature": prop["temperature"],
                        "free_energy": self.convert_phonopy_energy(
                            prop["free_energy"],
                            self.get_phonopy_unit(unit_section, "free_energy", "energy"),
                            path,
                            "free_energy",
                        ),
                        "entropy": self.convert_phonopy_energy_per_temperature(
                            prop["entropy"],
                            self.get_phonopy_unit(unit_section, "entropy"),
                            path,
                            "entropy",
                        ),
                        "heat_capacity": self.convert_phonopy_energy_per_temperature(
                            prop["heat_capacity"],
                            self.get_phonopy_unit(
                                unit_section, "heat_capacity", "heat_capacity_v", "cv"
                            ),
                            path,
                            "heat_capacity",
                        ),
                        "energy": self.convert_phonopy_energy(
                            prop["energy"],
                            self.get_phonopy_unit(unit_section, "energy", "free_energy"),
                            path,
                            "energy",
                        ),
                        "zero_point_energy": zpe,
                        "source_path": path,
                        "source_type": "phonopy",
                    }, None
            return None, f"temperature {temperature} K not found in {path}"
        except Exception as e:
            return None, f"invalid phonopy data in {path}: {e}"

    def get_phonopy_unit(self, unit_section: Dict, *candidate_keys: str) -> Optional[str]:
        """Return the first matching unit label from the phonopy unit section."""
        if not isinstance(unit_section, dict):
            return None

        normalized_units = {
            key.strip().lower().replace("-", "_"): value
            for key, value in unit_section.items()
            if isinstance(key, str)
        }
        for key in candidate_keys:
            normalized_key = key.strip().lower().replace("-", "_")
            if normalized_key in normalized_units:
                return normalized_units[normalized_key]
        return None

    def normalize_unit_label(self, unit_label: Optional[str]) -> str:
        if unit_label is None:
            return ""
        return unit_label.strip().lower().replace(" ", "")

    def convert_phonopy_energy(
        self,
        value: float,
        unit_label: Optional[str],
        path: str,
        quantity_name: str,
    ) -> float:
        """Convert phonopy energy-like quantities to eV when the unit is recognized."""
        label = self.normalize_unit_label(unit_label)
        if not label:
            self.logger.warning(
                "No phonopy unit metadata found for %s in %s; assuming the value is already in eV.",
                quantity_name,
                path,
            )
            return float(value)
        if "ev" in label:
            return float(value)
        if "kj/mol" in label or "kjmol" in label:
            return float(value) * EV_PER_KJMOL
        if "j/mol" in label or "jmol" in label:
            return float(value) * EV_PER_JMOL
        raise ValueError(
            f"Unsupported phonopy unit for {quantity_name} in {path}: {unit_label}"
        )

    def convert_phonopy_energy_per_temperature(
        self,
        value: float,
        unit_label: Optional[str],
        path: str,
        quantity_name: str,
    ) -> float:
        """Convert phonopy entropy or heat capacity to eV/K when the unit is recognized."""
        label = self.normalize_unit_label(unit_label)
        if not label:
            self.logger.warning(
                "No phonopy unit metadata found for %s in %s; assuming the value is already in eV/K.",
                quantity_name,
                path,
            )
            return float(value)
        if "ev/k" in label:
            return float(value)
        if "kj/mol/k" in label or "kj/k/mol" in label or "kjmol/k" in label:
            return float(value) * EV_PER_KJMOL
        if "j/mol/k" in label or "j/k/mol" in label or "jmol/k" in label:
            return float(value) * EV_PER_JMOL
        raise ValueError(
            f"Unsupported phonopy unit for {quantity_name} in {path}: {unit_label}"
        )

    def get_thermal_properties(
        self, directory: str, temperature: float
    ) -> Optional[Dict]:
        """Get thermal properties from VASPKIT or phonopy files automatically."""
        candidate_files = self.get_thermal_file_candidates(directory)
        self.logger.debug(
            f"Looking for thermal properties in {directory}; candidates: "
            + ", ".join(path for _, path in candidate_files)
        )

        failure_reasons = []
        for source_type, path in candidate_files:
            if source_type == "vaspkit":
                properties, error = self.parse_vaspkit_thermal_file(path, temperature)
            else:
                properties, error = self.parse_phonopy_thermal_file(path, temperature)

            if properties is not None:
                self.logger.info(
                    f"Using {source_type} thermal data for {directory}: {path}"
                )
                self.logger.debug(f"Temperature: {properties['temperature']} K")
                self.logger.debug(f"ZPE: {properties['zero_point_energy']} eV")
                self.logger.debug(f"Gibbs correction: {properties['free_energy']} eV")
                if "entropy" in properties:
                    self.logger.debug(f"Entropy: {properties['entropy']} eV/K")
                if "ts_contribution" in properties:
                    self.logger.debug(
                        f"T*S contribution: {properties['ts_contribution']} eV"
                    )
                if "energy" in properties:
                    self.logger.debug(f"Energy correction: {properties['energy']} eV")
                return properties

            if error:
                failure_reasons.append(error)

        if failure_reasons:
            self.logger.error(
                f"No usable thermal properties found for {directory}. Checked: "
                + " | ".join(failure_reasons)
            )
        else:
            self.logger.error(f"No thermal properties found for {directory}")
        return None

    def calculate_gibbs_energy(
        self,
        E_total: float,
        thermal_props: Optional[Dict],
        T: float,
        method: str = "simple",
    ) -> Optional[float]:
        """Calculate Gibbs energy using specified method"""
        self.logger.debug(f"Calculating Gibbs energy using {method} method")
        self.logger.debug(f"Input values:")
        self.logger.debug(f"E_total: {E_total} eV")
        self.logger.debug(f"Temperature: {T} K")

        # If no thermal properties (e.g., for bare surface), return just E_total
        if thermal_props is None:
            self.logger.debug("No thermal properties provided, returning E_total")
            return E_total

        try:
            ZPE = thermal_props["zero_point_energy"]
            G = E_total + thermal_props["free_energy"]

            self.logger.debug(f"Calculation details:")
            self.logger.debug(f"E_total: {E_total:.6f} eV")
            self.logger.debug(f"G correction: {thermal_props['free_energy']:.6f} eV")
            self.logger.debug(f"ZPE: {ZPE:.6f} eV")
            if "ts_contribution" in thermal_props:
                self.logger.debug(
                    f"T*S contribution: {thermal_props['ts_contribution']:.6f} eV"
                )

            self.logger.debug(f"Calculated Gibbs energy: G = {G:.6f} eV")
            return G

        except KeyError as e:
            self.logger.error(f"Missing thermal property: {e}")
            return None

    def calculate_reference_energies(self, data: Dict) -> Dict:
        """Calculate reference energies including O2"""
        self.logger.info("Calculating reference energies")
        try:
            # Extract basic energies
            G_H2O = data["H2O"]["G_simple"]
            G_H2 = data["H2"]["G_simple"]

            self.logger.debug(f"Raw energies:")
            self.logger.debug(f"G_H2O = {G_H2O:.4f} eV")
            self.logger.debug(f"G_H2 = {G_H2:.4f} eV")

            # Calculate O2 energy with correction
            G_O2 = self.O2_correction + 2 * G_H2O - 2 * G_H2
            self.logger.debug(f"Calculated G_O2:")
            self.logger.debug(f"G_O2 = {self.O2_correction} + 2*({G_H2O}) - 2*({G_H2})")
            self.logger.debug(f"G_O2 = {G_O2:.4f} eV")

            reference_energies = {
                "G_H2O": G_H2O,
                "G_H2": G_H2,
                "G_O2": G_O2,
                "G_H2O/2": G_H2O / 2,
                "G_H2/2": G_H2 / 2,
                "G_O2/4": G_O2 / 4,
            }

            self.logger.debug("Reference energies:")
            for key, value in reference_energies.items():
                self.logger.debug(f"{key} = {value:.4f} eV")

            return reference_energies

        except KeyError as e:
            self.logger.error(f"Missing reference energy data: {e}")
            raise ValueError(f"Missing reference energy data: {e}")

    def calculate_partial_adsorption_energies(self, data: Dict, ref_energies: Dict) -> Dict:
        """Calculate adsorption free energies for any available OER intermediates."""
        self.logger.info("Calculating adsorption free energies")
        if "M" not in data:
            self.logger.warning(
                "Cannot calculate adsorption free energies without the clean surface (M)."
            )
            return {}

        G_M = data["M"]["G_simple"]
        G_H2 = ref_energies["G_H2"]
        G_H2O = ref_energies["G_H2O"]
        adsorption = {}

        if "MOH" in data:
            adsorption["delta_G_OH"] = G_MOH = data["MOH"]["G_simple"] - G_M - (
                G_H2O - 0.5 * G_H2
            )
            self.logger.debug(f"delta_G_OH = {G_MOH:.6f} eV")

        if "MO" in data:
            adsorption["delta_G_O"] = G_MO = data["MO"]["G_simple"] - G_M - (
                G_H2O - G_H2
            )
            self.logger.debug(f"delta_G_O = {G_MO:.6f} eV")

        if "MOOH" in data:
            adsorption["delta_G_OOH"] = G_MOOH = data["MOOH"]["G_simple"] - G_M - (
                2 * G_H2O - 1.5 * G_H2
            )
            self.logger.debug(f"delta_G_OOH = {G_MOOH:.6f} eV")

        return adsorption

    def calculate_adsorption_energies(self, data: Dict, ref_energies: Dict) -> Dict:
        """Calculate standard OER adsorption free energies on the clean surface."""
        required = ["M", "MO", "MOH", "MOOH"]
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(
                "Missing surface structures for full adsorption-energy analysis: "
                + ", ".join(missing)
            )
        return self.calculate_partial_adsorption_energies(data, ref_energies)

    def calculate_reaction_energies(self, data: Dict, ref_energies: Dict) -> Dict:
        """Calculate reaction step energies for the OER mechanism using Gibbs free energies:
        G1 = GM + 2G_H2O                       (Initial state)
        G2 = GMOH + 1/2G_H2 + G_H2O           (After first proton/electron transfer)
        G3 = GMO + G_H2O + 2(1/2G_H2)         (After second proton/electron transfer)
        G4 = GMOOH + 3(1/2G_H2)               (After third proton/electron transfer)
        G5 = GM + O2 + 4(1/2G_H2)             (Final state)

        Calculates both:
        1. Absolute differences from initial state (G_xx)
        2. Step-wise differences (delta_Gx)
        """
        self.logger.info("Calculating reaction step energies")
        try:
            # Extract surface Gibbs energies
            G_M = data["M"]["G_simple"]  # GM (clean surface)
            G_MO = data["MO"]["G_simple"]  # GMO
            G_MOH = data["MOH"]["G_simple"]  # GMOH
            G_MOOH = data["MOOH"]["G_simple"]  # GMOOH

            # Reference energies
            G_H2 = ref_energies["G_H2"]
            G_H2O = ref_energies["G_H2O"]
            G_O2 = 4.92 + 2 * G_H2O - 2 * G_H2  # G_O2 from water splitting equilibrium

            # Calculate absolute Gibbs energies for each state
            G_1 = G_M + 2 * G_H2O
            G_2 = G_MOH + 0.5 * G_H2 + G_H2O
            G_3 = G_MO + G_H2O + 2 * (0.5 * G_H2)
            G_4 = G_MOOH + 3 * (0.5 * G_H2)
            G_5 = G_M + G_O2 + 4 * (0.5 * G_H2)

            # Calculate differences from initial state (G_xx)
            G_11 = G_1 - G_1  # Always 0
            G_22 = G_2 - G_1
            G_33 = G_3 - G_1
            G_44 = G_4 - G_1
            G_55 = G_5 - G_1

            self.logger.debug("\nAbsolute differences from initial state:")
            self.logger.debug(f"G_11 = {G_11:.4f} eV")
            self.logger.debug(f"G_22 = {G_22:.4f} eV")
            self.logger.debug(f"G_33 = {G_33:.4f} eV")
            self.logger.debug(f"G_44 = {G_44:.4f} eV")
            self.logger.debug(f"G_55 = {G_55:.4f} eV")

            # Calculate step-wise differences (delta_Gx)
            delta_G1 = G_1 - G_1  # Always 0
            delta_G2 = G_2 - G_1
            delta_G3 = G_3 - G_2
            delta_G4 = G_4 - G_3
            delta_G5 = G_5 - G_4

            self.logger.debug("\nStep-wise energy differences:")
            self.logger.debug(f"delta_G1 = {delta_G1:.4f} eV")
            self.logger.debug(f"delta_G2 = {delta_G2:.4f} eV")
            self.logger.debug(f"delta_G3 = {delta_G3:.4f} eV")
            self.logger.debug(f"delta_G4 = {delta_G4:.4f} eV")
            self.logger.debug(f"delta_G5 = {delta_G5:.4f} eV")

            # Map step-wise differences to the expected step keys for plotting
            steps = {
                "*→*OH": delta_G2,
                "*OH→*O": delta_G3,
                "*O→*OOH": delta_G4,
                "*OOH→*+O2": delta_G5,
            }

            if any(abs(value) > 10 for value in steps.values()):
                self.logger.warning(
                    "Unusually large OER step energies detected. "
                    "This usually means the reference state is chemically inconsistent "
                    "(for example a pristine phosphide surface used as the OER clean state) "
                    "or the input energies come from mismatched calculations."
                )

            # Calculate overpotential
            max_step = max(steps.values())
            overpotential = (
                max_step - 1.23
            )  # 1.23V is the thermodynamic potential for OER
            rate_limiting_step = max(steps.items(), key=lambda x: x[1])[0]

            return {
                "steps": steps,
                "overpotential": overpotential,
                "rate_limiting_step": rate_limiting_step,
                "max_step": max_step,
                "absolute_differences": {
                    "G_11": G_11,
                    "G_22": G_22,
                    "G_33": G_33,
                    "G_44": G_44,
                    "G_55": G_55,
                },
                "step_differences": {
                    "delta_G1": delta_G1,
                    "delta_G2": delta_G2,
                    "delta_G3": delta_G3,
                    "delta_G4": delta_G4,
                    "delta_G5": delta_G5,
                },
            }
        except KeyError as e:
            self.logger.error(f"Missing energy data: {e}")
            raise ValueError(f"Missing energy data: {e}")

    def apply_electrode_potential(self, reaction_data: Dict, potential: float) -> Dict:
        """Apply a CHE potential shift to each proton-electron transfer step."""
        step_order = ["*→*OH", "*OH→*O", "*O→*OOH", "*OOH→*+O2"]
        adjusted_steps = {
            step: reaction_data["steps"][step] - potential for step in step_order
        }

        cumulative = [0.0]
        current = 0.0
        for step in step_order:
            current += adjusted_steps[step]
            cumulative.append(current)

        max_step = max(adjusted_steps.values())
        rate_limiting_step = max(adjusted_steps.items(), key=lambda item: item[1])[0]

        adjusted = dict(reaction_data)
        adjusted["steps"] = adjusted_steps
        adjusted["max_step"] = max_step
        adjusted["rate_limiting_step"] = rate_limiting_step
        adjusted["applied_potential"] = potential
        adjusted["absolute_differences"] = {
            "G_11": cumulative[0],
            "G_22": cumulative[1],
            "G_33": cumulative[2],
            "G_44": cumulative[3],
            "G_55": cumulative[4],
        }
        adjusted["step_differences"] = {
            "delta_G1": 0.0,
            "delta_G2": adjusted_steps["*→*OH"],
            "delta_G3": adjusted_steps["*OH→*O"],
            "delta_G4": adjusted_steps["*O→*OOH"],
            "delta_G5": adjusted_steps["*OOH→*+O2"],
        }
        return adjusted


class OERPlotter    :
    """Class for creating publication-quality OER plots"""

    def __init__(self, logger: DebugLogger):
        self.logger = logger.logger
        self.has_cursors = False
        self.mplcursors = None
        try:
            import mplcursors  # type: ignore

            self.has_cursors = True
            self.mplcursors = mplcursors
        except ImportError:
            self.has_cursors = False
        self.setup_plot_style()
        self.logger.info("Initialized OERPlotter")

    def setup_plot_style(self):
        """Configure matplotlib plot style"""
        self.logger.debug("Setting up plot style")

        # Use basic style
        plt.style.use("default")

        # Configure plot parameters
        rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Calibri"],
                "font.size": 12.5,
                "axes.linewidth": 3,
                "axes.labelpad": 10.0,
                "axes.labelweight": "bold",
                "axes.xmargin": 0,
                "axes.ymargin": 0,
                "figure.figsize": (9, 8),
                "figure.subplot.left": 0.177,
                "figure.subplot.right": 0.946,
                "axes.autolimit_mode": "round_numbers",
                "xtick.major.size": 12,
                "xtick.minor.size": 8,
                "xtick.major.width": 2,
                "xtick.minor.width": 2,
                "xtick.major.pad": 5,
                "xtick.minor.visible": False,
                "ytick.major.size": 12,
                "ytick.minor.size": 8,
                "ytick.major.width": 2,
                "ytick.minor.width": 2,
                "ytick.major.pad": 5,
                "ytick.minor.visible": True,
                "lines.markersize": 10,
                "lines.markerfacecolor": "none",
                "lines.markeredgewidth": 0.8,
            }
        )

        self.logger.debug("Plot style setup complete")

    def get_style_palette(self, style: str) -> Dict[str, object]:
        normalized = (style or "default").strip().lower()
        if normalized == "publication":
            return {
                "line": "#111111",
                "adsorption": ["#1f4e79", "#4c6f44", "#8a5a11"],
                "steps": ["#244c7a", "#4d7f52", "#c47a2c", "#9f3d56"],
                "reference": "#b22222",
            }
        if normalized == "colorblind":
            palette = sns.color_palette("colorblind", 6).as_hex()
            return {
                "line": palette[0],
                "adsorption": [palette[0], palette[2], palette[4]],
                "steps": [palette[0], palette[1], palette[2], palette[4]],
                "reference": palette[3],
            }
        return {
            "line": "black",
            "adsorption": ["#2E6F95", "#4C956C", "#C77D2B"],
            "steps": ["#6C91BF", "#77B28C", "#D8A15A", "#C56C86"],
            "reference": "red",
        }

    def create_energy_diagram(
        self,
        reaction_data: Dict,
        temperature: float,
        style: str = "publication",
        applied_potential: Optional[float] = None,
        output_prefix: str = "OER_diagram",
    ):
        """Create reaction energy diagram"""
        self.logger.info(f"Creating energy diagram at {temperature}K")
        palette = self.get_style_palette(style)

        # Create figure
        fig, ax = plt.subplots(figsize=(9, 8))

        # Calculate energies (starting from 0)
        energies = [0.0]  # Initial state
        current_energy = 0.0
        step_energies = []

        for step_key in ["*→*OH", "*OH→*O", "*O→*OOH", "*OOH→*+O2"]:
            current_energy += reaction_data["steps"][step_key]
            energies.append(current_energy)
            step_energies.append(reaction_data["steps"][step_key])

        # Define x-coordinates matching the number of energy points
        x_coords = [2, 5, 10, 15, 20]  # Reduced to 5 points to match energies

        self.logger.debug("Step energies:")
        for x, e in zip(x_coords, energies):
            self.logger.debug(f"x={x}, G={e:.4f} eV")

        # Create step plot
        plt.step(
            x_coords,
            energies,
            where="mid",
            linewidth=3,
            color=palette["line"],
        )

        # Add labels
        labels = ["*", "*OH", "*O", "*OOH", "*+O2"]  # Removed empty label
        for i, (x, y, label) in enumerate(zip(x_coords, energies, labels)):
            plt.text(
                x - 2,
                y,
                label,
                ha="center",
                va="bottom",
                fontname="Calibri",
                fontsize=16,
                fontweight="bold",
            )

        # Add delta G values
        for i in range(len(energies) - 1):
            delta_G = energies[i + 1] - energies[i]
            x = x_coords[i] + (x_coords[i + 1] - x_coords[i]) / 2
            y = max(energies[i], energies[i + 1])
            plt.text(
                x + 1.4,
                y - 0.4,
                f"{delta_G:.2f} eV",
                ha="center",
                fontname="Calibri",
                fontsize=16,
                fontweight="bold",
            )

        # Add overpotential information
        overpotential = reaction_data["overpotential"]
        applied_potential = (
            reaction_data.get("applied_potential")
            if applied_potential is None
            else applied_potential
        )
        plt.text(
            20,
            -0.4,
            (
                f"η = {overpotential:.2f} V"
                if applied_potential is None
                else f"U = {format_potential_label(applied_potential)}\nmax ΔG(U) = {reaction_data['max_step']:.2f} eV"
            ),
            fontname="Calibri",
            fontsize=16,
            fontweight="bold",
        )

        # Customize plot
        plt.tick_params(
            axis="x", which="both", bottom=False, top=False, labelbottom=False
        )
        plt.ylabel(
            "Gibbs free energy (eV)", fontname="Calibri", fontsize=16, fontweight="bold"
        )

        # Set y-axis minor ticks
        ax.yaxis.set_minor_locator(AutoMinorLocator(n=2))

        # Set plot limits based on energies
        ymin = min(energies) - 0.6
        ymax = max(energies) + 0.6
        plt.ylim(ymin, ymax)
        plt.xlim(3, 22)  # Adjusted x-axis limit to match new coordinate range

        # Save plot
        os.makedirs(PLOTS_DIRNAME, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIRNAME, f"{output_prefix}.png"), dpi=600, bbox_inches="tight")

        return fig, ax

    def create_adsorption_energy_plot(
        self,
        adsorption_energies: Dict,
        temperature: float,
        style: str = "publication",
        output_prefix: str = "adsorption_energies",
    ):
        """Create a bar chart for OH, O, and OOH adsorption free energies."""
        key_order = [
            ("delta_G_OH", r"$\Delta G_{OH}$"),
            ("delta_G_O", r"$\Delta G_{O}$"),
            ("delta_G_OOH", r"$\Delta G_{OOH}$"),
        ]
        available = [
            (key, label) for key, label in key_order if key in adsorption_energies
        ]
        if not available:
            raise ValueError("No adsorption energies are available to plot.")

        fig, ax = plt.subplots(figsize=(8, 6))
        labels = [label for _, label in available]
        keys = [key for key, _ in available]
        values = [adsorption_energies[key] for key in keys]
        palette = self.get_style_palette(style)
        colors = palette["adsorption"][: len(keys)]

        bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=1.2)
        ax.axhline(0.0, color="black", linewidth=1.2)
        ax.set_ylabel("Adsorption free energy (eV)", fontweight="bold")
        ax.set_title(f"Adsorption Free Energies at {temperature:.2f} K", fontweight="bold")

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.08 if value >= 0 else -0.12),
                f"{value:.2f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontweight="bold",
            )

        os.makedirs(PLOTS_DIRNAME, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIRNAME, f"{output_prefix}.png"), dpi=600, bbox_inches="tight")
        return fig, ax

    def create_step_energy_bar_chart(
        self,
        reaction_data: Dict,
        temperature: float,
        style: str = "publication",
        applied_potential: Optional[float] = None,
        output_prefix: str = "step_energy_bars",
    ):
        """Create a bar chart of the four OER step energies."""
        fig, ax = plt.subplots(figsize=(10, 6))
        steps = list(reaction_data["steps"].keys())
        values = [reaction_data["steps"][step] for step in steps]
        palette = self.get_style_palette(style)
        colors = palette["steps"]
        bars = ax.bar(range(len(steps)), values, color=colors, edgecolor="black", linewidth=1.2)
        ax.axhline(
            1.23,
            color=palette["reference"],
            linestyle="--",
            linewidth=1.4,
            label="1.23 eV ideal",
        )
        ax.axhline(0.0, color="black", linewidth=1.1)
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels(steps, rotation=20, ha="right")
        ax.set_ylabel("Step free energy (eV)", fontweight="bold")
        if applied_potential is None:
            ax.set_title(f"OER Step Energies at {temperature:.2f} K", fontweight="bold")
        else:
            ax.set_title(
                f"OER Step Energies at {temperature:.2f} K, U = {format_potential_label(applied_potential)}",
                fontweight="bold",
            )
        ax.legend(frameon=False)

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.08 if value >= 0 else -0.12),
                f"{value:.2f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontweight="bold",
            )

        os.makedirs(PLOTS_DIRNAME, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIRNAME, f"{output_prefix}.png"), dpi=600, bbox_inches="tight")
        return fig, ax

    def _add_hover_annotations(self, fig, x_coords: List[float], energies: List[float]):
        """Add interactive hover annotations if mplcursors is available"""
        if self.has_cursors and self.mplcursors is not None:
            scatter = fig.axes[0].scatter(x_coords, energies, alpha=0)
            self.mplcursors.cursor(scatter).connect(
                "add",
                lambda sel: sel.annotation.set_text(
                    f"Energy: {energies[sel.target.index]:.2f} eV"
                ),
            )
        else:
            self.logger.info("Hover annotations disabled (mplcursors not available)")


def write_analysis_summary(
    data: Dict,
    ref_energies: Dict,
    reaction_data: Optional[Dict],
    adsorption_energies: Dict,
    temperature: float,
    structure_statuses: Optional[Dict] = None,
    missing_structures: Optional[List[str]] = None,
    notes: Optional[List[str]] = None,
    gas_root: Optional[str] = None,
    canonical: bool = True,
) -> None:
    """Write the machine-readable OER result payload used by the site-level report."""
    output_dir = Path(RESULTS_DIRNAME)
    output_dir.mkdir(exist_ok=True)
    label = format_temperature_label(temperature)
    reaction_payload = reaction_data or {}

    payload = {
        "metadata": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "site_dir": str(Path.cwd().resolve()),
            "gas_root": os.path.abspath(gas_root) if gas_root else None,
            "temperature_label": label,
            "output_schema": 2,
        },
        "temperature": temperature,
        "complete": bool(reaction_data and reaction_payload.get("steps")),
        "available_structures": sorted(data.keys()),
        "missing_structures": missing_structures or [],
        "notes": notes or [],
        "structure_statuses": structure_statuses or {},
        "structures": {},
        "reference_energies": ref_energies,
        "adsorption_energies": adsorption_energies,
        "reaction": {
            "steps": reaction_payload.get("steps", {}),
            "overpotential": reaction_payload.get("overpotential"),
            "rate_limiting_step": reaction_payload.get("rate_limiting_step"),
            "max_step": reaction_payload.get("max_step"),
            "absolute_differences": reaction_payload.get("absolute_differences", {}),
            "step_differences": reaction_payload.get("step_differences", {}),
        },
    }

    for name, values in data.items():
        payload["structures"][name] = {
            "E_total": values.get("E_total"),
            "G_simple": values.get("G_simple"),
            "thermal_properties": values.get("thermal_properties"),
        }

    output_path = output_dir / PROCESS_RESULT_JSON
    if not canonical:
        output_path = output_dir / f"process_result_{label}.json"
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def find_shared_gas_root(explicit_root: Optional[str]) -> str:
    if explicit_root:
        return os.path.abspath(explicit_root)

    start_dir = os.path.abspath(os.getcwd())
    current = start_dir
    while True:
        if all(os.path.isdir(os.path.join(current, name)) for name in ("H2", "H2O")):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            raise FileNotFoundError(
                "Could not find shared H2 and H2O directories starting from {} and searching parent folders.".format(
                    start_dir
                )
            )
        current = parent


def main():
    parser = argparse.ArgumentParser(
        description="Process OER energies for one site directory, optionally using shared gas references."
    )
    parser.add_argument(
        "--gas-root",
        default=None,
        help="Directory containing shared H2 and H2O calculations. If omitted, search upward from the current directory.",
    )
    parser.add_argument(
        "--style",
        choices=["default", "publication", "colorblind"],
        help="Plotting style. If omitted, the script asks interactively.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=298.15,
        help="Primary processing temperature in K (default: 298.15)",
    )
    parser.add_argument(
        "--no-additional-temperatures",
        action="store_true",
        help="Skip the interactive additional-temperature prompt.",
    )
    parser.add_argument(
        "--potential",
        nargs="+",
        type=float,
        help="Applied potentials in V for additional CHE-shifted OER plots.",
    )
    parser.add_argument(
        "--debug-output",
        action="store_true",
        help="Write detailed process logs to results/debug/.",
    )
    args = parser.parse_args()

    # Initialize logger
    logger = DebugLogger(log_to_file=args.debug_output, log_directory=DEBUG_DIRNAME)

    try:
        # Create analyzer and plotter instances
        analyzer = ThermodynamicAnalyzer(logger)
        plotter = OERPlotter(logger)

        # Process at default temperature (298.15K)
        temperature = args.temperature
        logger.logger.info(f"\nProcessing data at {temperature}K")

        gas_root = find_shared_gas_root(args.gas_root)
        logger.logger.info(f"Using shared gas root: {gas_root}")

        # Directory structure
        structures = ["M", "MO", "MOH", "MOOH", "H2O", "H2"]
        structure_dirs = {
            "M": "M",
            "MO": "MO",
            "MOH": "MOH",
            "MOOH": "MOOH",
            "H2": os.path.join(gas_root, "H2"),
            "H2O": os.path.join(gas_root, "H2O"),
        }
        data = {}
        structure_statuses = {}
        notes = []

        # Process each structure
        for struct in structures:
            struct_dir = structure_dirs[struct]
            logger.logger.info(f"\nProcessing {struct} from {struct_dir}")
            status = {
                "directory": struct_dir,
                "ready": False,
                "processed": False,
                "energy_source": None,
                "thermal_correction_applied": False,
                "reasons": [],
            }
            if not os.path.exists(struct_dir):
                message = f"Directory {struct_dir} not found"
                logger.logger.warning(message)
                status["reasons"].append("directory missing")
                structure_statuses[struct] = status
                continue

            calc_status = analyzer.inspect_outcar(
                struct_dir, require_relax_convergence=True
            )
            if not calc_status["ready"]:
                reasons = calc_status["reasons"]
                logger.logger.warning(
                    f"Calculation for {struct} is not ready: " + "; ".join(reasons)
                )
                status["reasons"].extend(reasons)
                structure_statuses[struct] = status
                continue

            # Extract energies
            E_total = analyzer.extract_vasp_energy(struct_dir)
            if E_total is None:
                logger.logger.warning(f"Failed to get total energy for {struct}")
                status["reasons"].append("total energy missing")
                structure_statuses[struct] = status
                continue

            # Special case for bare surface (M)
            if struct == "M":
                data[struct] = {
                    "E_total": E_total,
                    "thermal_properties": None,
                    "G_simple": E_total,  # For bare surface, G ≈ E_total
                }
                status["ready"] = True
                status["processed"] = True
                status["energy_source"] = "E_total"
                status["final_energy"] = E_total
                structure_statuses[struct] = status
                logger.logger.info(
                    f"Processed bare surface {struct} without thermal corrections"
                )
                continue

            # For all other structures, get thermal properties from ZPE folder
            thermal_props = analyzer.get_thermal_properties(struct_dir, temperature)
            if thermal_props is None:
                fallback_reason = "thermal properties unavailable"
                logger.logger.warning(
                    f"Thermal data missing for {struct}. "
                    "Using raw DFT energy for plotting and provisional OER analysis."
                )
                status["reasons"].append(fallback_reason)
                thermal_props = None
            else:
                thermal_ok, thermal_reasons = analyzer.validate_thermal_consistency(
                    struct_dir, thermal_props
                )
                if not thermal_ok:
                    fallback_reason = (
                        "thermal data stale or incomplete: "
                        + "; ".join(thermal_reasons)
                    )
                    logger.logger.warning(
                        f"Thermal data for {struct} is stale or incomplete. "
                        "Using raw DFT energy for plotting and provisional OER analysis: "
                        + "; ".join(thermal_reasons)
                    )
                    status["reasons"].append(fallback_reason)
                    thermal_props = None

            # Calculate Gibbs energies
            data[struct] = {
                "E_total": E_total,
                "thermal_properties": thermal_props,
                "G_simple": analyzer.calculate_gibbs_energy(
                    E_total, thermal_props, temperature, "simple"
                ),
            }
            status["ready"] = True
            status["processed"] = True
            status["energy_source"] = (
                "E_total+thermal" if thermal_props is not None else "E_total"
            )
            status["thermal_correction_applied"] = thermal_props is not None
            status["final_energy"] = E_total
            structure_statuses[struct] = status
            if thermal_props is None:
                message = (
                    f"Used raw DFT energy for {struct} because ZPE/thermal data is not ready."
                )
                logger.logger.warning(message)
                notes.append(message)

        missing_structures = [struct for struct in structures if struct not in data]
        if not data:
            raise ValueError("No ready structures were found for OER processing.")

        if missing_structures:
            message = (
                "Proceeding with partial OER processing. Missing ready structures: "
                + ", ".join(missing_structures)
            )
            logger.logger.warning(message)
            notes.append(message)

        ref_energies = {}
        adsorption_energies = {}
        reaction_data = None

        missing_reference_structures = [
            struct for struct in ["H2", "H2O"] if struct not in data
        ]
        if missing_reference_structures:
            message = (
                "Reference energies were not calculated because these gas structures are missing: "
                + ", ".join(missing_reference_structures)
            )
            logger.logger.warning(message)
            notes.append(message)
        else:
            ref_energies = analyzer.calculate_reference_energies(data)
            adsorption_energies = analyzer.calculate_partial_adsorption_energies(
                data, ref_energies
            )
            incomplete_adsorbates = [
                name
                for name, key in [
                    ("MOH", "delta_G_OH"),
                    ("MO", "delta_G_O"),
                    ("MOOH", "delta_G_OOH"),
                ]
                if key not in adsorption_energies
            ]
            if incomplete_adsorbates:
                message = (
                    "Adsorption energies are partial because these structures are missing: "
                    + ", ".join(incomplete_adsorbates)
                )
                logger.logger.warning(message)
                notes.append(message)

            required_reaction_structures = ["M", "MO", "MOH", "MOOH", "H2", "H2O"]
            missing_reaction_structures = [
                struct for struct in required_reaction_structures if struct not in data
            ]
            if missing_reaction_structures:
                message = (
                    "Full OER reaction analysis was skipped because these structures are missing: "
                    + ", ".join(missing_reaction_structures)
                )
                logger.logger.warning(message)
                notes.append(message)
            else:
                reaction_data = analyzer.calculate_reaction_energies(data, ref_energies)
        write_analysis_summary(
            data,
            ref_energies,
            reaction_data,
            adsorption_energies,
            temperature,
            structure_statuses=structure_statuses,
            missing_structures=missing_structures,
            notes=notes,
            gas_root=gas_root,
            canonical=True,
        )

        # Create plots
        available_styles = ["default", "publication", "colorblind"]
        if args.style:
            selected_style = args.style
        else:
            print("\nAvailable plotting styles:")
            for i, style in enumerate(available_styles, 1):
                print(f"{i}. {style}")

            style_choice = int(input("\nSelect plotting style (number): ")) - 1
            selected_style = available_styles[style_choice]

        if adsorption_energies:
            plotter.create_adsorption_energy_plot(
                adsorption_energies, temperature, selected_style
            )
        else:
            logger.logger.warning("Skipping adsorption-energy plot because no adsorption energies are available.")

        if reaction_data and reaction_data.get("steps"):
            plotter.create_energy_diagram(reaction_data, temperature, selected_style)
            plotter.create_step_energy_bar_chart(
                reaction_data, temperature, selected_style
            )
        else:
            logger.logger.warning(
                "Skipping OER reaction plots because the full reaction data is not available."
            )

        requested_potentials = []
        if args.potential:
            seen = set()
            for value in args.potential:
                potential = float(value)
                if potential in seen:
                    continue
                requested_potentials.append(potential)
                seen.add(potential)

        if reaction_data and reaction_data.get("steps"):
            for potential in requested_potentials:
                adjusted_reaction_data = analyzer.apply_electrode_potential(
                    reaction_data, potential
                )
                potential_tag = format_potential_filename_label(potential)
                plotter.create_energy_diagram(
                    adjusted_reaction_data,
                    temperature,
                    selected_style,
                    applied_potential=potential,
                    output_prefix=f"OER_diagram_{potential_tag}",
                )
                plotter.create_step_energy_bar_chart(
                    adjusted_reaction_data,
                    temperature,
                    selected_style,
                    applied_potential=potential,
                    output_prefix=f"step_energy_bars_{potential_tag}",
                )

        # Ask for additional temperature calculations
        if not args.no_additional_temperatures and input("\nCalculate for additional temperatures? (y/n): ").lower() == "y":
            temp_start = float(input("Start temperature (K): "))
            temp_end = float(input("End temperature (K): "))
            temp_step = float(input("Temperature step (K): "))

            temperatures = np.arange(temp_start, temp_end + temp_step, temp_step)
            temp_results = {}

            for temp in temperatures:
                logger.logger.info(f"\nProcessing temperature: {temp}K")
                # Process data for each temperature
                data_temp = {}
                temp_notes = []

                # Process each structure at this temperature
                for struct in structures:
                    struct_dir = structure_dirs[struct]
                    calc_status = analyzer.inspect_outcar(
                        struct_dir, require_relax_convergence=True
                    )
                    if not calc_status["ready"]:
                        logger.logger.warning(
                            f"Calculation for {struct} is not ready at {temp}K: "
                            + "; ".join(calc_status["reasons"])
                        )
                        continue

                    E_total = analyzer.extract_vasp_energy(struct_dir)
                    if E_total is None:
                        continue

                    # Special case for bare surface (M)
                    if struct == "M":
                        data_temp[struct] = {
                            "E_total": E_total,
                            "thermal_properties": None,
                            "G_simple": E_total,
                        }
                        continue

                    # For other structures, get thermal properties
                    thermal_props = analyzer.get_thermal_properties(struct_dir, temp)
                    if thermal_props is None:
                        logger.logger.warning(
                            f"Thermal data missing for {struct} at {temp}K. "
                            "Using raw DFT energy for plotting and provisional OER analysis."
                        )
                        thermal_props = None
                    else:
                        thermal_ok, thermal_reasons = analyzer.validate_thermal_consistency(
                            struct_dir, thermal_props
                        )
                        if not thermal_ok:
                            logger.logger.warning(
                                f"Thermal data for {struct} is stale or incomplete at {temp}K. "
                                "Using raw DFT energy for plotting and provisional OER analysis: "
                                + "; ".join(thermal_reasons)
                            )
                            thermal_props = None

                    data_temp[struct] = {
                        "E_total": E_total,
                        "thermal_properties": thermal_props,
                        "G_simple": analyzer.calculate_gibbs_energy(
                            E_total, thermal_props, temp, "simple"
                        ),
                    }
                    if thermal_props is None:
                        temp_notes.append(
                            f"Used raw DFT energy for {struct} at {temp}K because ZPE/thermal data is not ready."
                        )

                if not data_temp:
                    logger.logger.error(f"No ready structures found at {temp}K")
                    continue

                missing_structures_temp = [
                    struct for struct in structures if struct not in data_temp
                ]
                if missing_structures_temp:
                    message = (
                        f"Partial OER processing at {temp}K. Missing ready structures: "
                        + ", ".join(missing_structures_temp)
                    )
                    logger.logger.warning(message)
                    temp_notes.append(message)

                ref_energies_temp = {}
                adsorption_energies_temp = {}
                reaction_data_temp = None

                missing_reference_structures_temp = [
                    struct for struct in ["H2", "H2O"] if struct not in data_temp
                ]
                if missing_reference_structures_temp:
                    message = (
                        f"Reference energies were not calculated at {temp}K because these gas structures are missing: "
                        + ", ".join(missing_reference_structures_temp)
                    )
                    logger.logger.warning(message)
                    temp_notes.append(message)
                else:
                    ref_energies_temp = analyzer.calculate_reference_energies(data_temp)
                    adsorption_energies_temp = analyzer.calculate_partial_adsorption_energies(
                        data_temp, ref_energies_temp
                    )
                    required_reaction_structures = ["M", "MO", "MOH", "MOOH", "H2", "H2O"]
                    missing_reaction_structures_temp = [
                        struct
                        for struct in required_reaction_structures
                        if struct not in data_temp
                    ]
                    if missing_reaction_structures_temp:
                        message = (
                            f"Full OER reaction analysis was skipped at {temp}K because these structures are missing: "
                            + ", ".join(missing_reaction_structures_temp)
                        )
                        logger.logger.warning(message)
                        temp_notes.append(message)
                    else:
                        reaction_data_temp = analyzer.calculate_reaction_energies(
                            data_temp, ref_energies_temp
                        )
                        temp_results[temp] = reaction_data_temp

                write_analysis_summary(
                    data_temp,
                    ref_energies_temp,
                    reaction_data_temp,
                    adsorption_energies_temp,
                    temp,
                    missing_structures=missing_structures_temp,
                    notes=temp_notes,
                    gas_root=gas_root,
                    canonical=False,
                )

                # Create plot for this temperature when enough data is available
                if adsorption_energies_temp:
                    plotter.create_adsorption_energy_plot(
                        adsorption_energies_temp,
                        temp,
                        selected_style,
                        output_prefix=f"adsorption_energies_{format_temperature_label(temp)}",
                    )
                else:
                    logger.logger.warning(
                        f"Skipping adsorption-energy plot at {temp}K because no adsorption energies are available."
                    )

                if reaction_data_temp and reaction_data_temp.get("steps"):
                    plotter.create_energy_diagram(
                        reaction_data_temp,
                        temp,
                        selected_style,
                        output_prefix=f"OER_diagram_{format_temperature_label(temp)}",
                    )
                    plotter.create_step_energy_bar_chart(
                        reaction_data_temp,
                        temp,
                        selected_style,
                        output_prefix=f"step_energy_bars_{format_temperature_label(temp)}",
                    )
                else:
                    logger.logger.warning(
                        f"Skipping OER reaction plots at {temp}K because the full reaction data is not available."
                    )

                if reaction_data_temp and reaction_data_temp.get("steps"):
                    for potential in requested_potentials:
                        adjusted_reaction_data = analyzer.apply_electrode_potential(
                            reaction_data_temp, potential
                        )
                        potential_tag = format_potential_filename_label(potential)
                        plotter.create_energy_diagram(
                            adjusted_reaction_data,
                            temp,
                            selected_style,
                            applied_potential=potential,
                            output_prefix=(
                                f"OER_diagram_{format_temperature_label(temp)}_{potential_tag}"
                            ),
                        )
                        plotter.create_step_energy_bar_chart(
                            adjusted_reaction_data,
                            temp,
                            selected_style,
                            applied_potential=potential,
                            output_prefix=(
                                f"step_energy_bars_{format_temperature_label(temp)}_{potential_tag}"
                            ),
                        )

        logger.logger.info("\nAnalysis completed successfully!")

    except Exception as e:
        logger.logger.error(f"Error in main execution: {e}")
        raise


if __name__ == "__main__":
    main()
