#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.thermochemistry import HarmonicThermo, IdealGasThermo

from setup_zpe_oer import get_structure_path, read_structure


DEFAULT_DIRECTORIES = ["MO", "MOH", "MOOH", "H2", "H2O"]
DEFAULT_TEMPERATURE = 298.15
DEFAULT_PRESSURE_ATM = 1.0
ATM_TO_PA = 101325.0
KB_EV_PER_K = 8.617333262145e-5

GAS_SETTINGS: Dict[str, Dict[str, object]] = {
    "H2": {
        "geometry": "linear",
        "symmetrynumber": 2,
        "spin": 0,
    },
    "H2O": {
        "geometry": "nonlinear",
        "symmetrynumber": 2,
        "spin": 0,
    },
}


def zpe_outcar_ready(outcar_path: Path) -> Tuple[bool, List[str]]:
    """Check that a ZPE OUTCAR finished writing completely."""
    reasons: List[str] = []
    if not outcar_path.exists():
        return False, ["OUTCAR missing"]

    has_toten = False
    completed = False
    try:
        with outcar_path.open("r", errors="ignore") as handle:
            for line in handle:
                if "free  energy   TOTEN" in line:
                    has_toten = True
                if "General timing and accounting informations for this job" in line:
                    completed = True
    except OSError as exc:
        return False, [f"OUTCAR unreadable: {exc}"]

    if not has_toten:
        reasons.append("final TOTEN missing")
    if not completed:
        reasons.append("OUTCAR not completed")
    return not reasons, reasons


def structure_data_to_atoms(structure_path: str) -> Atoms:
    """Read a POSCAR/CONTCAR-like file into ASE Atoms with normalized species."""
    data = read_structure(structure_path)
    scale = float(data.scale.split()[0])
    cell = np.array(
        [[float(value) for value in line.split()] for line in data.lattice_lines],
        dtype=float,
    )
    cell *= scale

    symbols = []
    positions = []
    for atom_type, atom_count in zip(data.atom_types, data.atom_counts):
        for _ in range(atom_count):
            symbols.append(atom_type)
    for coords in data.coordinates:
        positions.append([float(value) for value in coords[:3]])

    atoms = Atoms(symbols=symbols, cell=cell, pbc=False)
    if data.coordinate_mode.lower().startswith("d"):
        atoms.set_scaled_positions(positions)
    else:
        atoms.set_positions(positions)
    return atoms


def count_movable_atoms(poscar_path: str) -> int:
    """Count atoms marked as movable with Selective dynamics."""
    with open(poscar_path, "r") as f:
        lines = f.readlines()

    if len(lines) < 8:
        raise ValueError(f"Structure file is too short: {poscar_path}")

    species_line = lines[5].split()
    if species_line and all(re.fullmatch(r"[+-]?\d+", token) for token in species_line):
        counts = [int(value) for value in lines[5].split()]
        cursor = 6
    else:
        counts = [int(value) for value in lines[6].split()]
        cursor = 7

    has_selective = cursor < len(lines) and lines[cursor].strip().lower().startswith("s")
    if not has_selective:
        return 0

    cursor += 1  # selective dynamics line
    cursor += 1  # coordinate mode line

    movable = 0
    for line in lines[cursor : cursor + sum(counts)]:
        parts = line.split()
        if len(parts) >= 6 and parts[3:6] == ["T", "T", "T"]:
            movable += 1
    return movable


def parse_outcar_modes(outcar_path: str, total_modes: int) -> List[Tuple[bool, float]]:
    """Parse the last frequency block from OUTCAR as (is_real, energy_eV)."""
    mode_pattern = re.compile(
        r"^\s*\d+\s+(f/i|f)\s*=.*?([0-9.+-]+)\s+meV"
    )
    all_modes: List[Tuple[bool, float]] = []

    with open(outcar_path, "r", errors="ignore") as f:
        for line in f:
            match = mode_pattern.search(line)
            if not match:
                continue
            is_real = match.group(1) == "f"
            energy_ev = float(match.group(2)) / 1000.0
            all_modes.append((is_real, energy_ev))

    if len(all_modes) < total_modes:
        raise ValueError(
            f"Expected at least {total_modes} vibrational modes in {outcar_path}, "
            f"found {len(all_modes)}"
        )

    return all_modes[-total_modes:]


def select_vibrational_energies(
    directory_name: str, zpe_dir: Path
) -> Tuple[List[float], List[Tuple[bool, float]]]:
    """Select the physically relevant vibrational energies in eV."""
    structure_path = get_structure_path(str(zpe_dir), "auto")
    atoms = structure_data_to_atoms(structure_path)

    if directory_name in GAS_SETTINGS:
        natoms = len(atoms)
        total_modes = 3 * natoms
        if directory_name == "H2":
            target_modes = 3 * natoms - 5
        else:
            target_modes = 3 * natoms - 6
    else:
        movable_atoms = count_movable_atoms(str(zpe_dir / "POSCAR"))
        if movable_atoms <= 0:
            raise ValueError(
                f"No movable atoms found in {zpe_dir / 'POSCAR'}; cannot build adsorbate thermochemistry"
            )
        total_modes = 3 * movable_atoms
        target_modes = total_modes

    mode_block = parse_outcar_modes(str(zpe_dir / "OUTCAR"), total_modes)
    positive_energies = sorted(
        (energy for is_real, energy in mode_block if is_real), reverse=True
    )

    if len(positive_energies) < target_modes:
        raise ValueError(
            f"{directory_name}: expected {target_modes} real vibrational modes, "
            f"found {len(positive_energies)}"
        )

    selected = sorted(positive_energies[:target_modes], reverse=True)
    return selected, mode_block


def calculate_surface_thermal(
    vib_energies: Sequence[float], temperature: float
) -> Dict[str, float]:
    """Calculate harmonic thermochemistry for adsorbates."""
    thermo = HarmonicThermo(vib_energies=list(vib_energies), potentialenergy=0.0)
    zpe = thermo.get_ZPE_correction()
    internal_energy = thermo.get_internal_energy(temperature, verbose=False)
    entropy = thermo.get_entropy(temperature, verbose=False)
    free_energy = thermo.get_helmholtz_energy(temperature, verbose=False)
    ts = temperature * entropy
    return {
        "zero_point_energy": zpe,
        "u_correction": internal_energy,
        "h_correction": internal_energy,
        "g_correction": free_energy,
        "entropy": entropy,
        "ts_contribution": ts,
    }


def calculate_gas_thermal(
    directory_name: str, atoms: Atoms, vib_energies: Sequence[float], temperature: float, pressure_atm: float
) -> Dict[str, float]:
    """Calculate ideal-gas thermochemistry for gas references."""
    settings = GAS_SETTINGS[directory_name]
    pressure_pa = pressure_atm * ATM_TO_PA
    thermo = IdealGasThermo(
        vib_energies=list(vib_energies),
        geometry=str(settings["geometry"]),
        atoms=atoms,
        symmetrynumber=int(settings["symmetrynumber"]),
        spin=float(settings["spin"]),
        potentialenergy=0.0,
    )
    zpe = thermo.get_ZPE_correction()
    enthalpy = thermo.get_enthalpy(temperature, verbose=False)
    entropy = thermo.get_entropy(temperature, pressure_pa, verbose=False)
    gibbs = thermo.get_gibbs_energy(temperature, pressure_pa, verbose=False)
    ts = temperature * entropy
    internal_energy = enthalpy - KB_EV_PER_K * temperature
    return {
        "zero_point_energy": zpe,
        "u_correction": internal_energy,
        "h_correction": enthalpy,
        "g_correction": gibbs,
        "entropy": entropy,
        "ts_contribution": ts,
        "pressure_pa": pressure_pa,
    }


def write_thermal_vaspkit(
    output_path: Path,
    directory_name: str,
    vib_energies: Sequence[float],
    mode_block: Sequence[Tuple[bool, float]],
    temperature: float,
    thermal: Dict[str, float],
    overwrite: bool,
) -> None:
    """Write a minimal VASPKIT-like thermal summary file."""
    if output_path.exists() and not overwrite:
        print(f"Skipping {output_path} (already exists)")
        return

    real_modes = [energy for is_real, energy in mode_block if is_real]
    imag_modes = [energy for is_real, energy in mode_block if not is_real]

    lines = [
        "Generated by generate_thermal_oer.py using ASE thermochemistry",
        f"Structure name             : {directory_name}",
        f"Temperature (T)           : {temperature:11.2f} K",
    ]

    if "pressure_pa" in thermal:
        lines.append(f"Pressure (P)              : {thermal['pressure_pa']:11.3f} Pa")

    lines.extend(
        [
            f"Zero-point energy E_ZPE   : {thermal['zero_point_energy']:16.6f} eV",
            f"Thermal correction to U(T): {thermal['u_correction']:16.6f} eV",
            f"Thermal correction to H(T): {thermal['h_correction']:16.6f} eV",
            f"Thermal correction to G(T): {thermal['g_correction']:16.6f} eV",
            f"Entropy S                 : {thermal['entropy']:16.6f} eV/K",
            f"Entropy contribution T*S  : {thermal['ts_contribution']:16.6f} eV",
            f"Real modes found          : {len(real_modes):16d}",
            f"Imaginary modes found     : {len(imag_modes):16d}",
            "Selected vibrational modes (eV): "
            + ", ".join(f"{energy:.6f}" for energy in vib_energies),
        ]
    )

    output_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {output_path}")


def process_directory(
    directory: str, temperature: float, pressure_atm: float, overwrite: bool
) -> None:
    """Generate one thermal_vaspkit.dat file from a finished ZPE calculation."""
    zpe_dir = Path(directory) / "ZPE"
    directory_name = Path(directory).name

    if not zpe_dir.exists():
        raise FileNotFoundError(f"Missing ZPE directory: {zpe_dir}")
    if not (zpe_dir / "OUTCAR").exists():
        raise FileNotFoundError(f"Missing OUTCAR: {zpe_dir / 'OUTCAR'}")
    if not (zpe_dir / "POSCAR").exists():
        raise FileNotFoundError(f"Missing POSCAR: {zpe_dir / 'POSCAR'}")
    zpe_ready, zpe_reasons = zpe_outcar_ready(zpe_dir / "OUTCAR")
    if not zpe_ready:
        raise ValueError(
            f"ZPE calculation not finished in {zpe_dir}: " + "; ".join(zpe_reasons)
        )

    parent_structure = get_structure_path(directory, "auto")
    if parent_structure and Path(parent_structure).exists():
        if (zpe_dir / "POSCAR").stat().st_mtime + 1e-6 < Path(parent_structure).stat().st_mtime:
            raise ValueError(
                f"ZPE/POSCAR is older than the current parent structure in {directory}"
            )

    vib_energies, mode_block = select_vibrational_energies(directory_name, zpe_dir)
    structure_path = get_structure_path(str(zpe_dir), "auto")
    atoms = structure_data_to_atoms(structure_path)

    if directory_name in GAS_SETTINGS:
        thermal = calculate_gas_thermal(
            directory_name, atoms, vib_energies, temperature, pressure_atm
        )
    else:
        thermal = calculate_surface_thermal(vib_energies, temperature)

    write_thermal_vaspkit(
        zpe_dir / "thermal_vaspkit.dat",
        directory_name,
        vib_energies,
        mode_block,
        temperature,
        thermal,
        overwrite,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate thermal_vaspkit.dat files for finished OER ZPE calculations."
    )
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=DEFAULT_DIRECTORIES,
        help="Directories to process (default: MO MOH MOOH H2 H2O)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Temperature in K (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--pressure-atm",
        type=float,
        default=DEFAULT_PRESSURE_ATM,
        help=f"Pressure in atm for gas molecules (default: {DEFAULT_PRESSURE_ATM})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing thermal_vaspkit.dat files",
    )

    args = parser.parse_args()

    failures = []
    for directory in args.dirs:
        try:
            process_directory(
                directory,
                temperature=args.temperature,
                pressure_atm=args.pressure_atm,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            failures.append((directory, str(exc)))
            print(f"Failed for {directory}: {exc}")

    if failures:
        print("\nFailed directories:")
        for directory, error in failures:
            print(f"  {directory}: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
