#!/usr/bin/env python3
import sys
import os
import re
import argparse
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

AUTO_ZPE_HOOK_START = "# >>> OER AUTO ZPE HOOK >>>"
AUTO_ZPE_HOOK_END = "# <<< OER AUTO ZPE HOOK <<<"

# Enhanced dictionary of VASP tags
TAG_TYPES = {
    # Standard tags (keeping existing ones)
    "NSW": int,
    "ENCUT": float,
    "EDIFF": float,
    "EDIFFG": float,
    "ISMEAR": int,
    "SIGMA": float,
    "IBRION": int,
    "ISIF": int,
    "ISPIN": int,
    "MAGMOM": str,
    "NCORE": int,
    "LREAL": str,
    "PREC": str,
    "ALGO": str,
    "ICHARG": int,
    "LORBIT": int,
    "LWAVE": bool,
    "LCHARG": bool,
    "NELM": int,
    "NELMIN": int,
    # Additional tags for HER calculations (keeping existing ones)
    "LDIPOL": bool,
    "IDIPOL": int,
    "LVTOT": bool,
    "LVHAR": bool,
    "LSOL": bool,
    "EB_K": float,
    "TAU": float,
    "LAMBDA_D_K": float,
    "NELECT": float,
    "LRPA": bool,
    "AEXX": float,
    "GGA": str,
    "IVDW": int,
    "VDW_S8": float,
    "VDW_SR": float,
    "NFREE": int,
    "POTIM": float,
    "ISYM": int,
    "ADDGRID": bool,
    "NPAR": int,
    # Additional tags for HSE calculations (keeping existing ones)
    "LHFCALC": bool,
    "HFSCREEN": float,
    "TIME": float,
    "PRECFOCK": str,
    "NKRED": int,
    "NOMEGA": int,
    "ENCUTFOCK": float,
    # New tags for surface calculations
    "DIPOL": str,
    "LDIPOL": bool,
    "IDIPOL": int,
    "EFIELD": float,
    "LSEPB": bool,
    "LSEPK": bool,
    "NGX": int,
    "NGY": int,
    "NGZ": int,
    "EMIN": float,
    "EMAX": float,
    "NEDOS": int,
}

HER_SETTINGS = {
    # [Previous settings remain the same]
    "HSE_Calculation": {
        # [Keep existing HSE settings]
        "LHFCALC": ".TRUE.",
        "HFSCREEN": "0.2",
        "AEXX": "0.25",
        "NKRED": "1",
        "NKPTS": "4",
        "KSPACING": "0.25",
        "ALGO": "All",
        "NELM": "100",
        "NELMIN": "6",
        "EDIFF": "1E-5",
        "TIME": "0.4",
        "PREC": "Accurate",
        "PRECFOCK": "Fast",
        "ENCUTFOCK": "0",
        "LREAL": ".FALSE.",
        "NPAR": "4",
        "NSIM": "4",
        "NCORE": "2",
        "ISYM": "3",
        "ISMEAR": "0",
        "SIGMA": "0.05",
        "LVHAR": ".TRUE.",
        "LWAVE": ".TRUE.",
        "LCHARG": ".TRUE.",
        "AMIN": "0.01",
        "BMIX": "3.0",
        "AMIX": "0.4",
        "AMIX_MAG": "1.6",
        "ADDGRID": ".TRUE.",
        "ISPIN": "1",
    },
    # New section for surface calculations
    "Surf": {
        # Geometry optimization settings
        "IBRION": "2",  # Use conjugate gradient algorithm
        "NSW": "200",  # Maximum number of ionic steps
        "ISIF": "2",  # Allow atomic positions to relax, fix cell
        "EDIFFG": "-0.02",  # Force convergence criterion
        # Electronic structure settings
        "ENCUT": "500",  # Plane-wave cutoff energy
        "EDIFF": "1E-5",  # Electronic convergence criterion
        "ISMEAR": "0",  # Gaussian smearing
        "SIGMA": "0.05",  # Smearing width
        # Dipole correction (important for surfaces)
        "LDIPOL": ".TRUE.",  # Enable dipole corrections
        "IDIPOL": "3",  # Apply correction in z-direction
        "DIPOL": "0.5 0.5 0.5",  # Center of cell for dipole moment calculation
        # Vacuum settings
        "NGX": "100",  # FFT grid points (adjust based on cell size)
        "NGY": "100",
        "NGZ": "200",  # More points in z-direction for vacuum
        # DOS calculation settings
        "LORBIT": "11",  # Output DOSCAR with orbital projections
        "NEDOS": "3000",  # Number of points in DOS
        "EMIN": "-10",  # Energy range for DOS
        "EMAX": "10",
        # Performance settings
        "LREAL": "Auto",  # Projection operators in real space
        "NCORE": "4",  # Parallel calculations
        "LWAVE": ".TRUE.",  # Write WAVECAR
        "LCHARG": ".TRUE.",  # Write CHGCAR
        # van der Waals corrections (if needed)
        "IVDW": "11",  # DFT-D3 method with Becke-Jonson damping
        "GGA": "PE",  # PBE functional
        # Symmetry settings
        "ISYM": "0",  # Turn off symmetry for surface calculations
    },
    "Surf_ZPE": {
        # Frequency calculation settings
        "IBRION": "5",      # Frequency calculation using finite differences
        "NFREE": "2",       # Number of ionic steps per direction (2 for central differences)
        "POTIM": "0.015",   # Finite difference step size (in Å)
        "NSW": "1",         # Single point calculation for each displacement
        "ISIF": "2",        # Allow atomic positions to relax, fix cell
        
        # Electronic convergence settings
        "EDIFF": "1E-8",    # Tight electronic convergence for accurate forces
        "EDIFFG": "1E-6",   # Force convergence criterion
        "PREC": "Accurate", # High precision
        "ENCUT": "450",     # Plane-wave cutoff energy
        
        # Smearing settings
        "ISMEAR": "0",      # Gaussian smearing
        "SIGMA": "0.05",    # Smearing width
        
        # Performance settings
        "LREAL": ".FALSE.", # Projection operators in reciprocal space for accuracy
        "NCORE": "4",       # Parallel calculations
        "KPAR": "2",        # k-point parallelization
        
        # Output settings
        "NWRITE": "3",      # Write more detailed output
        "LWAVE": ".TRUE.",  # Write WAVECAR
        "LCHARG": ".TRUE.", # Write CHGCAR
        
        # Dipole correction (important for surfaces)
        "LDIPOL": ".TRUE.", # Enable dipole corrections
        "IDIPOL": "3",      # Apply correction in z-direction
        
        # Additional accuracy settings
        "SYMPREC": "1E-5",  # Symmetry precision
        "PSTRESS": "0",     # No external pressure
        "SCALEE": "1.0",    # Scale factor for forces
        
        # DOS related settings for analyzing vibrational states
        "LORBIT": "11",     # Write DOSCAR with orbital projections
        "NEDOS": "3000",    # Number of points in DOS
        
        # van der Waals corrections (if needed)
        "IVDW": "11",       # DFT-D3 method with Becke-Jonson damping
        
        # Symmetry settings
        "ISYM": "0",        # Turn off symmetry for frequency calculations
    },
    
    # New section for optimizing geometry before ZPE calculation
    "Surface_ZPE_Preopt": {
        # Geometry optimization settings
        "IBRION": "2",      # Conjugate gradient algorithm
        "NSW": "100",       # Maximum number of ionic steps
        "ISIF": "2",        # Allow atomic positions to relax, fix cell
        "EDIFFG": "-0.01",  # Force convergence criterion
        
        # Electronic convergence settings
        "EDIFF": "1E-6",    # Electronic convergence criterion
        "PREC": "Accurate", # High precision
        "ENCUT": "450",     # Plane-wave cutoff energy
        
        # Smearing settings
        "ISMEAR": "0",      # Gaussian smearing
        "SIGMA": "0.05",    # Smearing width
        
        # Performance settings
        "LREAL": ".FALSE.", # Projection operators in reciprocal space
        "NCORE": "4",       # Parallel calculations
        
        # Dipole correction
        "LDIPOL": ".TRUE.", # Enable dipole corrections
        "IDIPOL": "3",      # Apply correction in z-direction
        
        # van der Waals corrections
        "IVDW": "11",       # DFT-D3 method with Becke-Jonson damping
        
        # Output settings
        "LWAVE": ".TRUE.",  # Write WAVECAR
        "LCHARG": ".TRUE.", # Write CHGCAR
    }
}


HER_SETTINGS.update(
    {
        "CO2RR": {
            # Electronic structure settings
            "ENCUT": "520",        # Higher cutoff for accuracy
            "EDIFF": "1E-6",       # Tight electronic convergence
            "NELM": "200",         # Maximum number of electronic steps
            "NELMIN": "6",         # Minimum number of electronic steps
            "ALGO": "Normal",      # Electronic minimization algorithm
            "ISMEAR": "0",         # Gaussian smearing for metals
            "SIGMA": "0.05",       # Smearing width
            # Geometry optimization
            "IBRION": "2",         # Conjugate gradient algorithm
            "NSW": "200",          # Maximum number of ionic steps
            "ISIF": "2",           # Allow atomic positions to relax, fix cell
            "EDIFFG": "-0.03",     # Force convergence criterion
            # Spin polarization
            "ISPIN": "2",          # Spin-polarized calculation
            "MAGMOM": "0.6",       # Initial magnetic moment
            # van der Waals correction
            "IVDW": "12",          # DFT-D3 method with zero damping
            "GGA": "RP",           # revPBE functional often used for CO2RR
            # Surface and dipole corrections
            "LDIPOL": ".TRUE.",    # Enable dipole corrections
            "IDIPOL": "3",         # Apply correction in z-direction
            "DIPOL": "0.5 0.5 0.5",  # Center of cell
            # Performance settings
            "LREAL": "Auto",       # Projection operators in real space
            "NCORE": "4",          # Parallel calculations
            "KPAR": "2",           # k-point parallelization
            # Output settings
            "LWAVE": ".TRUE.",     # Write WAVECAR
            "LCHARG": ".TRUE.",    # Write CHGCAR
            "LAECHG": ".TRUE.",    # Write charge density
            "LORBIT": "11",        # Write projected DOS
        },
        "CO2RR_ZPE": {
            # Frequency calculation settings
            "IBRION": "5",         # Frequency calculation
            "NFREE": "2",          # Number of displacements
            "POTIM": "0.015",      # Displacement distance
            "NSW": "1",            # Single point calculation
            "ISIF": "2",           # Fix cell parameters
            # Electronic convergence
            "EDIFF": "1E-6",       # Tight convergence
            "ENCUT": "520",        # Consistent with CO2RR
            "PREC": "Accurate",    # High precision
            # Disable symmetry for frequencies
            "ISYM": "0",
            # Smearing settings
            "ISMEAR": "0",         # Gaussian smearing
            "SIGMA": "0.05",       # Smearing width
            # van der Waals correction
            "IVDW": "12",          # DFT-D3 method
            "GGA": "RP",           # revPBE functional
            # Performance and other settings
            "NCORE": "4",
            "LREAL": ".FALSE.",    # More accurate frequencies
            "NWRITE": "3",         # Detailed output
        },
        "CO2RR_SP": {
            # Single point calculation settings
            "IBRION": "-1",        # No ionic updates
            "NSW": "0",            # No ionic steps
            "ENCUT": "520",        # Higher cutoff
            "EDIFF": "1E-6",       # Tight convergence
            "ISMEAR": "0",         # Gaussian smearing
            "SIGMA": "0.05",       # Smearing width
            # DFT settings
            "IVDW": "12",          # DFT-D3 method
            "GGA": "RP",           # revPBE functional
            # Analysis settings
            "LORBIT": "11",        # Detailed DOS
            "NEDOS": "3000",       # More DOS points
            "LCHARG": ".TRUE.",    # Write charge density
        },
    }
)


CATEGORY_ALIASES = {
    "OER": "Surf",
    "OER_ZPE": "Surf_ZPE",
    "OER_Preopt": "Surface_ZPE_Preopt",
}

DEFAULT_OER_DIRECTORIES = ["M", "MO", "MOH", "MOOH"]
SURFACE_AUTO_ZPE_DIRECTORIES = {"MO", "MOH", "MOOH"}
SIMPLE_ZPE_INCAR_UPDATES = {
    "NSW": "1",
    "IBRION": "5",
    "NFREE": "2",
    "POTIM": "0.015",
    "ISYM": "0",
}
DEFAULT_MAGMOM_BY_ELEMENT = {
    "Ti": "1.0",
    "V": "2.0",
    "Cr": "3.0",
    "Mn": "5.0",
    "Fe": "4.0",
    "Co": "3.0",
    "Ni": "2.0",
    "Cu": "1.0",
    "Ru": "2.0",
    "Rh": "1.0",
    "Pd": "0.5",
    "Ir": "2.0",
    "Pt": "1.0",
    "H": "0.0",
    "O": "0.0",
    "P": "0.0",
    "S": "0.0",
    "N": "0.0",
    "C": "0.0",
}
PRESERVE_EXISTING_FOR_CATEGORIES = {"Surf", "Surf_ZPE", "Surface_ZPE_Preopt"}
PROTECTED_EXISTING_TAGS = {
    "ENCUT",
    "EDIFF",
    "PREC",
    "ISMEAR",
    "SIGMA",
    "ISPIN",
    "LDIPOL",
    "IDIPOL",
    "DIPOL",
    "NGX",
    "NGY",
    "NGZ",
    "LORBIT",
    "NEDOS",
    "EMIN",
    "EMAX",
    "LREAL",
    "NCORE",
    "LWAVE",
    "LCHARG",
    "IVDW",
    "GGA",
}
DEFAULT_RUN_SCRIPT_TYPE = "cpu"
DEFAULT_RUN_SCRIPT_TIME = "70:58:58"
DEFAULT_RUN_SCRIPT_JOB_NAME = "run"
DEFAULT_RUN_SCRIPT_PROFILE = "long"
RUN_PROFILE_FALLBACKS = {
    "long": {"type": "cpu", "time": "70:58:58"},
    "longa": {"type": "cpu", "time": "70:58:58"},
    "short": {"type": "cpu", "time": "02:00:00"},
}


def convert_value(value: str, tag_type: type) -> Union[str, int, float]:
    """Convert string value to appropriate type."""
    if tag_type == bool:
        return (
            ".TRUE." if value.lower() in ("true", "t", "1", "yes", "y") else ".FALSE."
        )
    return str(tag_type(value))


def modify_incar(tag: str, value: str, incar_path: str = "INCAR") -> None:
    """Modify or add a tag in an INCAR file."""
    if not os.path.exists(incar_path):
        raise FileNotFoundError(f"INCAR file not found: {incar_path}")

    with open(incar_path, "r") as f:
        lines = f.readlines()

    backup_path = f"{incar_path}.bak"
    if not os.path.exists(backup_path):
        with open(backup_path, "w") as f:
            f.writelines(lines)

    tag_found = False
    new_lines = []
    for line in lines:
        if line.strip().startswith("#"):  # Preserve comments
            new_lines.append(line)
            continue
        if re.match(rf"^\s*{tag}\s*=", line, re.IGNORECASE):
            new_lines.append(f"{tag} = {value}\n")
            tag_found = True
        else:
            new_lines.append(line)

    if not tag_found:
        new_lines.append(f"{tag} = {value}\n")

    with open(incar_path, "w") as f:
        f.writelines(new_lines)

    print(f"Successfully updated {tag} to {value} in {incar_path}")


def strip_inline_comment(value: str) -> str:
    """Strip common inline comment markers from an INCAR value."""
    for marker in ("#", "!"):
        if marker in value:
            value = value.split(marker, 1)[0]
    if "(" in value:
        value = value.split("(", 1)[0]
    return value.strip()


def read_incar_parameters(incar_path: str) -> Dict[str, str]:
    """Read active INCAR key/value pairs."""
    params = {}
    with open(incar_path, "r") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in line:
                continue
            key, raw_value = line.split("=", 1)
            params[key.strip().upper()] = strip_inline_comment(raw_value)
    return params


def normalize_incar_bool(value: str) -> bool:
    """Interpret common INCAR boolean spellings."""
    normalized = value.strip().upper().strip(".")
    return normalized in {"TRUE", "T", "1", "YES", "Y"}


def read_poscar_info(poscar_path: str) -> Tuple[List[str], List[int]]:
    """Read element order and counts from a POSCAR/CONTCAR."""
    with open(poscar_path, "r") as f:
        lines = f.readlines()
    if len(lines) < 7:
        raise ValueError(f"POSCAR too short: {poscar_path}")
    atom_types = lines[5].split()
    atom_counts = [int(value) for value in lines[6].split()]
    return atom_types, atom_counts


def read_poscar_lattice(poscar_path: str) -> np.ndarray:
    """Read lattice vectors from a POSCAR/CONTCAR."""
    with open(poscar_path, "r") as f:
        lines = f.readlines()
    if len(lines) < 5:
        raise ValueError(f"POSCAR too short: {poscar_path}")
    scale = float(lines[1].split()[0])
    lattice = np.array(
        [[float(value) for value in lines[index].split()[:3]] for index in range(2, 5)]
    )
    return scale * lattice


def write_bootstrap_incar(incar_path: str, poscar_path: str) -> None:
    """Write a minimal INCAR so the preset logic can finish the setup."""
    species, counts = read_poscar_info(poscar_path)
    default_magmoms = [
        f"{count}*{get_default_magmom(species_name)}"
        for species_name, count in zip(species, counts)
    ]
    any_spinful = any(float(get_default_magmom(species_name)) != 0.0 for species_name in species)
    with open(incar_path, "w") as f:
        f.write("SYSTEM = Auto-generated bootstrap INCAR\n")
        f.write(f"ISPIN = {'2' if any_spinful else '1'}\n")
        if any_spinful:
            f.write("MAGMOM = " + " ".join(default_magmoms) + "\n")


def suggest_surface_kmesh(poscar_path: str, target_density: float = 24.0) -> Tuple[int, int, int]:
    """Suggest a simple Gamma-centered slab mesh from the lattice lengths."""
    lattice = read_poscar_lattice(poscar_path)
    lengths = [np.linalg.norm(vector) for vector in lattice]
    if not lengths:
        return (1, 1, 1)

    longest_index = int(np.argmax(lengths))
    sorted_lengths = sorted(lengths)
    vacuum_like = lengths[longest_index] >= 14.0 or (
        len(sorted_lengths) >= 2 and lengths[longest_index] >= 1.6 * sorted_lengths[-2]
    )

    mesh = []
    for index, length in enumerate(lengths):
        if vacuum_like and index == longest_index:
            mesh.append(1)
            continue
        points = max(1, int(round(target_density / max(length, 1e-6))))
        mesh.append(min(points, 11))

    return tuple(mesh)


def write_surface_kpoints(kpoints_path: str, poscar_path: str) -> None:
    """Write a simple automatic Gamma-centered mesh for slab calculations."""
    kx, ky, kz = suggest_surface_kmesh(poscar_path)
    with open(kpoints_path, "w") as f:
        f.write("Auto-generated Gamma-centered mesh\n")
        f.write("0\n")
        f.write("Gamma\n")
        f.write(f"{kx} {ky} {kz}\n")
        f.write("0 0 0\n")


def strip_auto_zpe_hook(script_text: str) -> str:
    """Remove any existing automatic ZPE hook block."""
    start = script_text.find(AUTO_ZPE_HOOK_START)
    end = script_text.find(AUTO_ZPE_HOOK_END)
    if start == -1 or end == -1 or end < start:
        return script_text

    end += len(AUTO_ZPE_HOOK_END)
    if end < len(script_text) and script_text[end] == "\n":
        end += 1
    return script_text[:start] + script_text[end:]


def remove_auto_zpe_hook(run_path: str) -> None:
    """Remove any legacy automatic ZPE hook from a run script."""
    if not os.path.exists(run_path):
        raise FileNotFoundError(f"run.sh not found: {run_path}")

    with open(run_path, "r") as f:
        original_text = f.read()

    updated_text = strip_auto_zpe_hook(original_text)

    if updated_text != original_text:
        with open(run_path, "w") as f:
            f.write(updated_text)
        os.chmod(run_path, 0o755)


def remove_trailing_exit(script_text: str) -> str:
    """Remove the final exit from a run script before adding an automatic hook."""
    cleaned = script_text.rstrip()
    cleaned = re.sub(r"\n\s*exit(?:\s+\S+)?\s*$", "", cleaned)
    return cleaned + "\n"


def automatic_zpe_hook_text() -> str:
    """Return a run.sh hook that starts ZPE from the finished CONTCAR."""
    return "\n".join(
        [
            AUTO_ZPE_HOOK_START,
            "vasp_status=$?",
            'if [ -s CONTCAR ] && [ -f OUTCAR ] && grep -q "General timing and accounting informations for this job" OUTCAR; then',
            '    if [ ! -f ./setup_zpe_oer.py ]; then',
            '        echo "Local setup_zpe_oer.py missing; ZPE was not submitted"',
            '        exit "$vasp_status"',
            "    fi",
            '    python3 ./setup_zpe_oer.py --dirs "$PWD" --source CONTCAR',
            "    zpe_setup_status=$?",
            '    if [ "$zpe_setup_status" -ne 0 ]; then',
            '        echo "ZPE setup failed; ZPE was not submitted"',
            '        exit "$vasp_status"',
            "    fi",
            '    if [ -f ZPE/OUTCAR ] && [ ZPE/OUTCAR -nt ZPE/POSCAR ] && grep -q "General timing and accounting informations for this job" ZPE/OUTCAR; then',
            '        echo "ZPE calculation already finished; not submitting again"',
            "    elif [ ! -f ZPE/POTCAR ]; then",
            '        echo "ZPE/POTCAR missing; add your own POTCAR, then run sbatch run.sh in ZPE"',
            "    elif [ -f ZPE/run.sh ]; then",
            '        echo "Submitting ZPE calculation from $(pwd)/ZPE"',
            "        (cd ZPE && sbatch run.sh)",
            "    else",
            '        echo "ZPE/run.sh missing; ZPE was not submitted"',
            "    fi",
            "else",
            '    echo "Relaxation is not confirmed complete by OUTCAR/CONTCAR; ZPE was not submitted"',
            "fi",
            'exit "$vasp_status"',
            AUTO_ZPE_HOOK_END,
        ]
    )


def install_auto_zpe_hook(run_path: str) -> None:
    """Install the automatic ZPE submission hook after the VASP command."""
    if not os.path.exists(run_path):
        raise FileNotFoundError(f"run.sh not found: {run_path}")

    remove_auto_zpe_hook(run_path)
    with open(run_path, "r") as f:
        lines = remove_trailing_exit(f.read()).splitlines()

    insert_at = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if "vasp_std" in stripped or "vasp_gam" in stripped or "vasp_ncl" in stripped:
            insert_at = index + 1

    hook_lines = automatic_zpe_hook_text().splitlines()
    if insert_at is None:
        lines.extend(hook_lines)
    else:
        lines[insert_at:insert_at] = hook_lines

    with open(run_path, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    os.chmod(run_path, 0o755)


def install_local_zpe_helper(directory: str) -> None:
    """Copy helper scripts needed by the automatic ZPE hook into a calculation folder."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for filename in ["setup_zpe_oer.py", "setup_oer.py"]:
        source = os.path.join(script_dir, filename)
        target = os.path.join(directory, filename)
        if os.path.exists(source):
            shutil.copy2(source, target)


def outcar_completed(outcar_path: str) -> bool:
    """Return True if an OUTCAR contains the normal VASP completion marker."""
    if not os.path.exists(outcar_path):
        return False
    try:
        with open(outcar_path, "r", errors="ignore") as f:
            return any(
                "General timing and accounting informations for this job" in line
                for line in f
            )
    except OSError:
        return False


def prepare_surface_zpe_scaffold(directory: str) -> None:
    """Create the ZPE input folder used by the automatic parent run.sh hook."""
    if os.path.basename(os.path.normpath(directory)) not in SURFACE_AUTO_ZPE_DIRECTORIES:
        return

    zpe_dir = os.path.join(directory, "ZPE")
    if outcar_completed(os.path.join(zpe_dir, "OUTCAR")):
        print(f"Keeping completed ZPE calculation in {zpe_dir}")
        return

    os.makedirs(zpe_dir, exist_ok=True)
    install_local_zpe_helper(directory)
    for filename in ["INCAR", "KPOINTS", "run.sh"]:
        source = os.path.join(directory, filename)
        if os.path.exists(source):
            shutil.copy2(source, os.path.join(zpe_dir, filename))

    zpe_run = os.path.join(zpe_dir, "run.sh")
    if os.path.exists(zpe_run):
        remove_auto_zpe_hook(zpe_run)

    structure_source = os.path.join(directory, "CONTCAR")
    if not os.path.exists(structure_source) or os.path.getsize(structure_source) == 0:
        structure_source = os.path.join(directory, "POSCAR")
    if os.path.exists(structure_source):
        shutil.copy2(structure_source, os.path.join(zpe_dir, "POSCAR"))

    zpe_incar = os.path.join(zpe_dir, "INCAR")
    if os.path.exists(zpe_incar):
        for tag, value in SIMPLE_ZPE_INCAR_UPDATES.items():
            modify_incar(tag, value, zpe_incar)

    print(f"Prepared automatic ZPE scaffold in {zpe_dir}")


def write_default_run_script(
    run_path: str,
    profile: str = DEFAULT_RUN_SCRIPT_PROFILE,
    calc_type: Optional[str] = None,
    time: Optional[str] = None,
    job_name: str = DEFAULT_RUN_SCRIPT_JOB_NAME,
) -> None:
    """Write a neutral default run.sh."""
    resolved_profile = profile if profile in RUN_PROFILE_FALLBACKS else DEFAULT_RUN_SCRIPT_PROFILE
    defaults = RUN_PROFILE_FALLBACKS[resolved_profile]
    calc_type = calc_type or defaults["type"]
    time = time or defaults["time"]

    with open(run_path, "w") as f:
        f.write("#!/bin/bash\n")
        f.write("#SBATCH --account=YOUR_ACCOUNT\n")
        f.write(f"#SBATCH --time={time}\n")
        f.write(f"#SBATCH --job-name={job_name}\n")
        f.write("#SBATCH --cpus-per-task=1\n")
        f.write("#SBATCH --ntasks=48\n")
        f.write(f"#SBATCH --output=o_{job_name}.%j\n")
        f.write(f"#SBATCH --error=e_{job_name}.%j\n")
        f.write("srun vasp_std\n")
        f.write("exit\n")
    os.chmod(run_path, 0o755)
def resolve_categories(category: str = None) -> List[str]:
    """Resolve aliases to concrete setting categories."""
    if category == "all" or category is None:
        return list(HER_SETTINGS.keys())

    resolved = CATEGORY_ALIASES.get(category, category)
    if resolved not in HER_SETTINGS:
        raise ValueError(f"Unknown category '{category}'")
    return [resolved]


def infer_reference_species(
    target_species: List[str],
    current_species: List[str],
    current_tokens: List[str],
    fallback_species: Optional[List[str]] = None,
) -> Optional[List[str]]:
    """Choose the species list that matches an existing per-species INCAR array."""
    if len(current_tokens) == len(current_species):
        return current_species
    if fallback_species and len(current_tokens) == len(fallback_species):
        return fallback_species
    if len(current_tokens) == len(target_species):
        return target_species
    return None


def get_default_magmom(element: str) -> str:
    """Return the default per-species MAGMOM value for new species."""
    return DEFAULT_MAGMOM_BY_ELEMENT.get(element, "0.0")


def magmom_token_to_value(token: str) -> str:
    """Extract the per-atom moment value from a MAGMOM token."""
    token = token.strip()
    if "*" in token:
        return token.split("*", 1)[1].strip()
    return token


def atom_count_by_species(species: List[str], counts: List[int]) -> Dict[str, int]:
    """Return total atom counts by element, allowing repeated POSCAR labels."""
    totals: Dict[str, int] = {}
    for element, count in zip(species, counts):
        totals[element] = totals.get(element, 0) + count
    return totals


def added_atom_counts(
    target_species: List[str],
    target_counts: List[int],
    reference_species: Optional[List[str]],
    reference_counts: Optional[List[int]],
) -> List[int]:
    """Return added atom counts in target species order."""
    if not reference_species or not reference_counts:
        return []

    reference_totals = atom_count_by_species(reference_species, reference_counts)
    seen: Dict[str, int] = {}
    additions = []
    for element, count in zip(target_species, target_counts):
        previous = seen.get(element, 0)
        allowed_existing = max(reference_totals.get(element, 0) - previous, 0)
        added = max(count - allowed_existing, 0)
        additions.append(added)
        seen[element] = previous + count
    return additions


def update_incar_value(incar_path: str, tag: str, value: str) -> None:
    """Update one existing INCAR tag without touching unrelated settings."""
    with open(incar_path, "r") as f:
        lines = f.readlines()

    pattern = re.compile(rf"^\s*{re.escape(tag)}\s*=", re.IGNORECASE)
    updated = False
    new_lines = []
    for line in lines:
        if pattern.match(line) and not line.lstrip().startswith("#"):
            new_lines.append(f"{tag} = {value}\n")
            updated = True
        else:
            new_lines.append(line)

    if not updated:
        new_lines.append(f"{tag} = {value}\n")

    with open(incar_path, "w") as f:
        f.writelines(new_lines)


def append_zero_magmoms(
    current_magmom: str, additions: List[int], reference_group_count: int
) -> Optional[str]:
    """Append zero moments for added adsorbate atom groups."""
    extra_tokens = [f"{count}*0" for count in additions if count > 0]
    if not extra_tokens:
        return None
    tokens = current_magmom.split()
    if len(tokens) >= reference_group_count + len(extra_tokens):
        return None
    return " ".join(tokens + extra_tokens)


def append_default_ldau_arrays(
    current_params: Dict[str, str], additions: List[int], reference_group_count: int
) -> Optional[Tuple[str, str, str]]:
    """Append non-U defaults for added adsorbate atom groups."""
    extra_count = sum(1 for count in additions if count > 0)
    if extra_count <= 0:
        return None
    ldaul = current_params.get("LDAUL", "").split()
    ldauu = current_params.get("LDAUU", "").split()
    ldauj = current_params.get("LDAUJ", "").split()
    if not ldaul or not ldauu or not ldauj:
        return None
    if (
        len(ldaul) >= reference_group_count + extra_count
        and len(ldauu) >= reference_group_count + extra_count
        and len(ldauj) >= reference_group_count + extra_count
    ):
        return None
    return (
        " ".join(ldaul + ["-1"] * extra_count),
        " ".join(ldauu + ["0"] * extra_count),
        " ".join(ldauj + ["0"] * extra_count),
    )


def update_species_dependent_tags(
    incar_path: str,
    poscar_path: str,
    fallback_species: Optional[List[str]] = None,
) -> None:
    """Legacy hook kept for compatibility; OER uses append-only updates below."""
    return


def update_oer_incar_only_if_needed(
    incar_path: str,
    poscar_path: str,
    reference_poscar_path: Optional[str],
) -> None:
    """Keep INCAR unchanged except appending neutral entries for added adsorbates."""
    current_params = read_incar_parameters(incar_path)
    target_species, target_counts = read_poscar_info(poscar_path)
    reference_species = None
    reference_counts = None
    if reference_poscar_path and os.path.exists(reference_poscar_path):
        reference_species, reference_counts = read_poscar_info(reference_poscar_path)

    additions = added_atom_counts(
        target_species,
        target_counts,
        reference_species,
        reference_counts,
    )
    if not additions:
        return

    reference_group_count = len(reference_species or target_species)
    if current_params.get("ISPIN", "").strip() == "2" and "MAGMOM" in current_params:
        updated_magmom = append_zero_magmoms(
            current_params["MAGMOM"], additions, reference_group_count
        )
        if updated_magmom:
            update_incar_value(incar_path, "MAGMOM", updated_magmom)
            print(f"Updated MAGMOM for added OER adsorbate atoms in {incar_path}")

    if normalize_incar_bool(current_params.get("LDAU", ".FALSE.")):
        updated_ldau = append_default_ldau_arrays(
            current_params, additions, reference_group_count
        )
        if updated_ldau:
            ldaul, ldauu, ldauj = updated_ldau
            update_incar_value(incar_path, "LDAUL", ldaul)
            update_incar_value(incar_path, "LDAUU", ldauu)
            update_incar_value(incar_path, "LDAUJ", ldauj)
            print(f"Updated DFT+U arrays for added OER adsorbate atoms in {incar_path}")


def maybe_promote_contcar(directory: str, keep_poscar: bool = False) -> Optional[str]:
    """Use CONTCAR as the active POSCAR for continuation setups when available."""
    poscar_path = os.path.join(directory, "POSCAR")
    contcar_path = os.path.join(directory, "CONTCAR")
    if keep_poscar or not os.path.exists(contcar_path) or os.path.getsize(contcar_path) == 0:
        return poscar_path if os.path.exists(poscar_path) else None

    backup_path = os.path.join(directory, "POSCAR.before_contcar")
    if os.path.exists(poscar_path) and not os.path.exists(backup_path):
        shutil.copy2(poscar_path, backup_path)
        print(f"Backed up {poscar_path} to {backup_path}")

    shutil.copy2(contcar_path, poscar_path)
    print(f"Updated {poscar_path} from {contcar_path}")
    return poscar_path


def guess_fallback_species(poscar_path: str) -> Optional[List[str]]:
    """Guess the source species order for copied INCAR templates."""
    current_dir = os.path.dirname(os.path.abspath(poscar_path))
    parent_dir = os.path.dirname(current_dir)
    m_poscar = os.path.join(parent_dir, "M", "POSCAR")

    if os.path.abspath(m_poscar) == os.path.abspath(poscar_path):
        return None
    if os.path.exists(m_poscar):
        return read_poscar_info(m_poscar)[0]
    return None


def guess_reference_poscar(poscar_path: str) -> Optional[str]:
    """Return the clean M POSCAR used as the OER reference structure."""
    current_dir = os.path.dirname(os.path.abspath(poscar_path))
    parent_dir = os.path.dirname(current_dir)
    m_poscar = os.path.join(parent_dir, "M", "POSCAR")
    if os.path.abspath(m_poscar) == os.path.abspath(poscar_path):
        return None
    return m_poscar if os.path.exists(m_poscar) else None


def apply_her_settings(
    category: str = None,
    incar_path: str = "INCAR",
    poscar_path: str = "POSCAR",
    use_contcar: bool = True,
    preserve_existing_physics: bool = True,
) -> None:
    """Apply predefined settings to a single INCAR file."""
    structure_dir = os.path.dirname(os.path.abspath(poscar_path)) or "."
    active_poscar = maybe_promote_contcar(structure_dir, keep_poscar=not use_contcar)
    if active_poscar is None:
        raise FileNotFoundError(f"POSCAR not found in {structure_dir}")

    categories = resolve_categories(category)
    current_params = read_incar_parameters(incar_path)

    for cat in categories:
        print(f"\nApplying {cat} settings to {incar_path}...")
        for tag, value in HER_SETTINGS[cat].items():
            if (
                preserve_existing_physics
                and cat in PRESERVE_EXISTING_FOR_CATEGORIES
                and tag in PROTECTED_EXISTING_TAGS
                and tag in current_params
            ):
                print(f"Keeping existing {tag} = {current_params[tag]} in {incar_path}")
                continue
            modify_incar(tag, value, incar_path)
            current_params[tag] = value

    update_species_dependent_tags(
        incar_path,
        active_poscar,
        fallback_species=guess_fallback_species(active_poscar),
    )


def iter_template_roots(max_levels: int = 2) -> List[str]:
    """Return current and parent directories to search for setup templates."""
    roots = []
    current = os.path.abspath(os.getcwd())
    for _ in range(max_levels + 1):
        if current in roots:
            break
        roots.append(current)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return roots


def find_incar_template(directories: List[str]) -> Optional[str]:
    """Find an existing INCAR to use as a template for missing OER subdirectories."""
    return find_template_file("INCAR", directories, required=False)


def find_template_file(
    filename: str, directories: List[str], required: bool = True
) -> Optional[str]:
    """Find an existing template file in standard OER locations, including parent surface folders."""
    candidate_paths = []
    for root in iter_template_roots():
        candidate_paths.append(os.path.join(root, "M", filename))
        candidate_paths.append(os.path.join(root, filename))
        candidate_paths.extend(os.path.join(root, directory, filename) for directory in directories)

    seen = set()
    for path in candidate_paths:
        normalized = os.path.abspath(path)
        if normalized in seen:
            continue
        seen.add(normalized)
        if os.path.exists(normalized):
            return normalized

    if required:
        raise FileNotFoundError(
            f"No template {filename} found. Expected for example M/{filename}, ./{filename}, "
            f"or ../{filename} in a parent surface folder."
        )
    return None


def read_poscar_species(poscar_path: str) -> List[str]:
    """Read element order from a POSCAR file."""
    species, _ = read_poscar_info(poscar_path)
    return species


def apply_oer_directories(
    category: str,
    directories: List[str],
    use_contcar: bool = True,
    preserve_existing_physics: bool = True,
    run_profile: str = DEFAULT_RUN_SCRIPT_PROFILE,
    run_type: Optional[str] = None,
    run_time: Optional[str] = None,
) -> None:
    """Apply an OER preset across multiple standard OER directories."""
    updated = []
    missing_directories = []
    created_incars = []
    created_kpoints = []
    created_runs = []
    template_incar = find_incar_template(directories)
    template_kpoints = find_template_file("KPOINTS", directories, required=False)
    template_run = find_template_file("run.sh", directories, required=False)

    for directory in directories:
        if not os.path.isdir(directory):
            missing_directories.append(directory)
            continue

        active_poscar = maybe_promote_contcar(directory, keep_poscar=not use_contcar)
        if active_poscar is None:
            print(f"Skipping {directory}: POSCAR not found")
            continue

        incar_path = os.path.join(directory, "INCAR")
        if not os.path.exists(incar_path):
            if template_incar:
                shutil.copyfile(template_incar, incar_path)
                print(f"Created {incar_path} from template {template_incar}")
            else:
                write_bootstrap_incar(incar_path, active_poscar)
                print(f"Created {incar_path} with bootstrap defaults")
            created_incars.append(incar_path)

        kpoints_path = os.path.join(directory, "KPOINTS")
        if not os.path.exists(kpoints_path):
            if template_kpoints:
                shutil.copy2(template_kpoints, kpoints_path)
                print(f"Created {kpoints_path} from template {template_kpoints}")
            else:
                write_surface_kpoints(kpoints_path, active_poscar)
                print(f"Created {kpoints_path} with an auto-generated slab mesh")
            created_kpoints.append(kpoints_path)

        run_path = os.path.join(directory, "run.sh")
        if not os.path.exists(run_path):
            if template_run:
                shutil.copy2(template_run, run_path)
                print(f"Created {run_path} from template {template_run}")
            else:
                write_default_run_script(
                    run_path,
                    profile=run_profile,
                    calc_type=run_type,
                    time=run_time,
                )
                print(f"Created {run_path} with default settings")
            created_runs.append(run_path)
        if os.path.basename(os.path.normpath(directory)) in SURFACE_AUTO_ZPE_DIRECTORIES:
            install_local_zpe_helper(directory)
            install_auto_zpe_hook(run_path)
        else:
            remove_auto_zpe_hook(run_path)

        if not os.path.exists(os.path.join(directory, "POTCAR")):
            print(f"Note: no POTCAR in {directory}; add your own before submitting.")

        print(f"\n=== {directory} ===")
        update_oer_incar_only_if_needed(
            incar_path,
            active_poscar,
            reference_poscar_path=guess_reference_poscar(active_poscar),
        )
        prepare_surface_zpe_scaffold(directory)
        updated.append(directory)

    if updated:
        print("\nUpdated OER directories: " + ", ".join(updated))
    if missing_directories:
        print("Missing directories: " + ", ".join(missing_directories))
    if created_incars:
        print("Created INCAR files: " + ", ".join(created_incars))
    if created_kpoints:
        print("Created KPOINTS files: " + ", ".join(created_kpoints))
    if created_runs:
        print("Created run.sh files: " + ", ".join(created_runs))
    if not updated:
        raise FileNotFoundError("No OER INCAR files were updated")


def list_available_tags() -> None:
    """Display all available INCAR tags and their types."""
    print("\nAvailable INCAR tags and their types:")
    print("-" * 40)
    for tag, tag_type in sorted(TAG_TYPES.items()):
        print(f"{tag:<15} {tag_type.__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Modify VASP INCAR parameters for HER, OER, surface, and CO2RR calculations"
    )
    parser.add_argument("tag", nargs="?", help="INCAR tag to modify")
    parser.add_argument("value", nargs="?", help="New value for the tag")
    parser.add_argument("--list", action="store_true", help="List all available tags")
    category_choices = sorted(
        set(HER_SETTINGS.keys()) | set(CATEGORY_ALIASES.keys()) | {"all"}
    )
    parser.add_argument(
        "--apply-her",
        choices=category_choices,
        help="Apply predefined HER, OER alias, surface, or CO2RR settings to the current directory",
    )
    parser.add_argument(
        "--apply-oer",
        nargs="?",
        const="OER",
        choices=sorted(CATEGORY_ALIASES.keys()),
        help="Apply an OER preset across M/, MO/, MOH/, and MOOH/ automatically (default: OER)",
    )
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=DEFAULT_OER_DIRECTORIES,
        help="Directories used with --apply-oer (default: M MO MOH MOOH)",
    )
    parser.add_argument(
        "--keep-poscar",
        action="store_true",
        help="Do not replace POSCAR with CONTCAR during setup",
    )
    parser.add_argument(
        "--force-preset-physics",
        action="store_true",
        help="Overwrite existing ENCUT/functional and related physics tags instead of preserving template values",
    )
    parser.add_argument(
        "--run-profile",
        choices=["long", "longa", "short"],
        default=DEFAULT_RUN_SCRIPT_PROFILE,
        help="Profile used when run.sh must be auto-generated (default: long)",
    )
    parser.add_argument(
        "--run-type",
        choices=["cpu", "gpu"],
        help="Override calculation type when auto-generating run.sh",
    )
    parser.add_argument(
        "--run-time",
        help="Override time when auto-generating run.sh",
    )

    args = parser.parse_args()

    if args.list:
        list_available_tags()
        return

    if args.apply_her and args.apply_oer:
        parser.error("Use only one of --apply-her or --apply-oer")
        return

    if args.apply_oer:
        apply_oer_directories(
            args.apply_oer,
            args.dirs,
            use_contcar=not args.keep_poscar,
            preserve_existing_physics=not args.force_preset_physics,
            run_profile=args.run_profile,
            run_type=args.run_type,
            run_time=args.run_time,
        )
        return

    if args.apply_her:
        apply_her_settings(
            args.apply_her,
            use_contcar=not args.keep_poscar,
            preserve_existing_physics=not args.force_preset_physics,
        )
        return

    if bool(args.tag) != bool(args.value):
        parser.error("Both tag and value must be provided together")
        return

    if args.tag:
        if args.tag not in TAG_TYPES:
            print(f"Error: Unknown tag '{args.tag}'")
            print("Use --list to see available tags")
            return

        try:
            converted_value = convert_value(args.value, TAG_TYPES[args.tag])
            modify_incar(args.tag, converted_value)
        except ValueError as e:
            print(f"Error: Invalid value for {args.tag}: {e}")
            return
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
