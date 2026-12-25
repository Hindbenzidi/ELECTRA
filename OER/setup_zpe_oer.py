#!/usr/bin/env python3
import argparse
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List

from setup_oer import modify_incar, remove_auto_zpe_hook


DEFAULT_ZPE_DIRECTORIES = ["MO", "MOH", "MOOH"]
REQUIRED_PARENT_FILES = ["INCAR", "KPOINTS", "run.sh"]  # POTCAR is never copied; supply your own in each ZPE folder
DEFAULT_ZPE_INCAR_UPDATES = {
    "IBRION": "5",
    "NSW": "1",
    "NFREE": "2",
    "POTIM": "0.015",
    "ISYM": "0",
}
WORKFLOW_BACKUP_DIRNAME = "_workflow_backups"
OUTCAR_COMPLETION_MARKERS = (
    "General timing and accounting informations for this job",
    "General timing and accounting informations for this job:",
)
MOLECULE_ZPE_TAGS_TO_REMOVE = [
    "MAGMOM",
    "LDIPOL",
    "IDIPOL",
    "DIPOL",
    "LDAU",
    "LDAUTYPE",
    "LDAUL",
    "LDAUU",
    "LDAUJ",
    "LDAUPRINT",
    "LMAXMIX",
]


@dataclass
class StructureData:
    comment: str
    scale: str
    lattice_lines: List[str]
    atom_types: List[str]
    atom_counts: List[int]
    coordinate_mode: str
    coordinates: List[List[str]]


def is_integer_token(token: str) -> bool:
    """Return True if a token is an integer."""
    return re.fullmatch(r"[+-]?\d+", token) is not None


def normalize_atom_types(tokens: List[str]) -> List[str]:
    """Normalize atom labels from POSCAR/CONTCAR headers."""
    normalized = []
    for token in tokens:
        cleaned = token.strip().rstrip("/")
        if cleaned:
            normalized.append(cleaned)
    return normalized


def read_species_from_poscar(poscar_path: str) -> List[str]:
    """Read normalized species labels from a POSCAR-like file."""
    with open(poscar_path, "r") as f:
        lines = f.readlines()
    if len(lines) < 7:
        raise ValueError(f"Structure file is too short: {poscar_path}")
    return normalize_atom_types(lines[5].split())


def get_structure_path(directory: str, source_mode: str) -> str:
    """Return the structure file to use for ZPE setup."""
    contcar_path = os.path.join(directory, "CONTCAR")
    poscar_path = os.path.join(directory, "POSCAR")

    if source_mode == "CONTCAR":
        if not os.path.exists(contcar_path):
            raise FileNotFoundError(f"Missing CONTCAR in {directory}")
        return contcar_path

    if source_mode == "POSCAR":
        if not os.path.exists(poscar_path):
            raise FileNotFoundError(f"Missing POSCAR in {directory}")
        return poscar_path

    if os.path.exists(contcar_path) and os.path.getsize(contcar_path) > 0:
        return contcar_path
    if os.path.exists(poscar_path):
        return poscar_path
    raise FileNotFoundError(f"Missing both CONTCAR and POSCAR in {directory}")


def read_structure(path: str) -> StructureData:
    """Parse a POSCAR or CONTCAR file."""
    with open(path, "r") as f:
        lines = f.readlines()

    if len(lines) < 8:
        raise ValueError(f"Structure file is too short: {path}")

    raw_species_line = lines[5].split()
    if raw_species_line and all(is_integer_token(token) for token in raw_species_line):
        sibling_poscar = os.path.join(os.path.dirname(path), "POSCAR")
        if os.path.abspath(path) == os.path.abspath(sibling_poscar):
            raise ValueError(f"Species line is missing in {path}")
        atom_types = read_species_from_poscar(sibling_poscar)
        atom_counts = [int(value) for value in raw_species_line]
        cursor = 6
    else:
        atom_types = normalize_atom_types(raw_species_line)
        atom_counts = [int(value) for value in lines[6].split()]
        cursor = 7

    if cursor < len(lines) and lines[cursor].strip().lower().startswith("s"):
        cursor += 1

    if cursor >= len(lines):
        raise ValueError(f"Coordinate mode line not found in {path}")

    coordinate_mode = lines[cursor].strip()
    cursor += 1

    total_atoms = sum(atom_counts)
    coordinates = []
    for index in range(total_atoms):
        line_index = cursor + index
        if line_index >= len(lines):
            raise ValueError(f"Expected {total_atoms} atomic coordinates in {path}")
        parts = lines[line_index].split()
        if len(parts) < 3:
            raise ValueError(f"Invalid coordinate line in {path}: {lines[line_index].rstrip()}")
        coordinates.append(parts[:3])

    return StructureData(
        comment=lines[0],
        scale=lines[1],
        lattice_lines=lines[2:5],
        atom_types=atom_types,
        atom_counts=atom_counts,
        coordinate_mode=coordinate_mode,
        coordinates=coordinates,
    )


def get_last_atom_indices(
    atom_types: List[str], atom_counts: List[int], atom_type: str, count: int
) -> List[int]:
    """Return the last `count` indices for an atom type across all matching blocks."""
    matching_indices = []
    current = 0
    for current_type, atom_count in zip(atom_types, atom_counts):
        indices = range(current, current + atom_count)
        if current_type == atom_type:
            matching_indices.extend(indices)
        current += atom_count

    if len(matching_indices) < count:
        raise ValueError(
            f"Requested {count} {atom_type} atoms, but only found {len(matching_indices)}"
        )

    return matching_indices[-count:]


def get_movable_indices(structure_name: str, data: StructureData) -> List[int]:
    """Return 0-based atom indices to move for the ZPE calculation."""
    if structure_name == "M":
        return []
    if structure_name == "MO":
        return get_last_atom_indices(data.atom_types, data.atom_counts, "O", 1)
    if structure_name == "MOH":
        return get_last_atom_indices(data.atom_types, data.atom_counts, "O", 1) + (
            get_last_atom_indices(data.atom_types, data.atom_counts, "H", 1)
        )
    if structure_name == "MOOH":
        return get_last_atom_indices(data.atom_types, data.atom_counts, "O", 2) + (
            get_last_atom_indices(data.atom_types, data.atom_counts, "H", 1)
        )
    if structure_name in {"H2", "H2O"}:
        return list(range(sum(data.atom_counts)))

    raise ValueError(
        f"Unsupported OER ZPE directory '{structure_name}'. "
        "Supported names: M, MO, MOH, MOOH, H2, H2O."
    )


def write_zpe_poscar(path: str, data: StructureData, movable_indices: List[int]) -> None:
    """Write a POSCAR with selective dynamics for ZPE."""
    movable_set = set(movable_indices)
    with open(path, "w") as f:
        f.write(data.comment)
        f.write(data.scale)
        f.writelines(data.lattice_lines)
        f.write(" ".join(data.atom_types) + "\n")
        f.write(" ".join(str(value) for value in data.atom_counts) + "\n")
        f.write("Selective dynamics\n")
        f.write(f"{data.coordinate_mode}\n")
        for index, coord in enumerate(data.coordinates):
            flags = "T T T" if index in movable_set else "F F F"
            f.write(f"{coord[0]} {coord[1]} {coord[2]} {flags}\n")


def ensure_required_parent_files(directory: str) -> None:
    """Validate required parent VASP inputs."""
    missing = [
        filename
        for filename in REQUIRED_PARENT_FILES
        if not os.path.exists(os.path.join(directory, filename))
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing required files in {directory}: {', '.join(missing)}"
        )


def copy_parent_inputs(directory: str, zpe_dir: str) -> None:
    """Copy standard VASP inputs from the parent directory to ZPE."""
    for filename in REQUIRED_PARENT_FILES:
        shutil.copy2(os.path.join(directory, filename), os.path.join(zpe_dir, filename))
    remove_auto_zpe_hook(os.path.join(zpe_dir, "run.sh"))


def zpe_calculation_finished(zpe_dir: str) -> bool:
    """Return True when an existing ZPE calculation has a completed OUTCAR."""
    outcar_path = os.path.join(zpe_dir, "OUTCAR")
    if not os.path.exists(outcar_path):
        return False

    try:
        with open(outcar_path, "r", errors="ignore") as handle:
            return any(
                any(marker in line.strip() for marker in OUTCAR_COMPLETION_MARKERS)
                for line in handle
            )
    except OSError:
        return False


def zpe_calculation_current(zpe_dir: str, structure_path: str) -> bool:
    """Return True when a finished ZPE calculation matches the current parent structure."""
    if not zpe_calculation_finished(zpe_dir):
        return False

    zpe_poscar = os.path.join(zpe_dir, "POSCAR")
    zpe_outcar = os.path.join(zpe_dir, "OUTCAR")
    if not os.path.exists(zpe_poscar):
        return False

    try:
        structure_mtime = os.path.getmtime(structure_path)
        poscar_mtime = os.path.getmtime(zpe_poscar)
        outcar_mtime = os.path.getmtime(zpe_outcar)
    except OSError:
        return False

    return poscar_mtime >= structure_mtime and outcar_mtime >= poscar_mtime


def archive_existing_directory_contents(directory: str) -> str:
    """Archive existing ZPE contents before rewriting the directory."""
    if not os.path.isdir(directory):
        return ""

    existing_entries = [
        name
        for name in os.listdir(directory)
        if name not in (WORKFLOW_BACKUP_DIRNAME, "POTCAR")  # keep the user-supplied POTCAR in place
    ]
    if not existing_entries:
        return ""

    backup_root = os.path.join(directory, WORKFLOW_BACKUP_DIRNAME)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = os.path.join(backup_root, timestamp)
    os.makedirs(backup_dir, exist_ok=True)

    for name in existing_entries:
        shutil.move(os.path.join(directory, name), os.path.join(backup_dir, name))

    return backup_dir


def remove_incar_tags(incar_path: str, tags: List[str]) -> None:
    """Remove selected INCAR tags entirely."""
    patterns = [
        re.compile(rf"^\s*{re.escape(tag)}\s*=", re.IGNORECASE) for tag in tags
    ]

    with open(incar_path, "r") as f:
        lines = f.readlines()

    filtered_lines = [
        line for line in lines if not any(pattern.match(line) for pattern in patterns)
    ]

    with open(incar_path, "w") as f:
        f.writelines(filtered_lines)


def update_zpe_incar(incar_path: str, updates: Dict[str, str]) -> None:
    """Update only the ZPE-related INCAR tags, preserving all other settings."""
    for tag, value in updates.items():
        modify_incar(tag, value, incar_path)


def setup_directory(
    directory: str,
    source_mode: str,
    incar_updates: Dict[str, str],
    force: bool = False,
) -> None:
    """Create or refresh one OER ZPE directory."""
    structure_name = os.path.basename(os.path.normpath(directory))
    zpe_dir = os.path.join(directory, "ZPE")

    ensure_required_parent_files(directory)
    structure_path = get_structure_path(directory, source_mode)
    if not force and zpe_calculation_current(zpe_dir, structure_path):
        print(f"\nReusing finished ZPE calculation in {zpe_dir}")
        print("Use --force to archive and regenerate it.")
        return

    data = read_structure(structure_path)
    movable_indices = get_movable_indices(structure_name, data)

    os.makedirs(zpe_dir, exist_ok=True)
    backup_dir = archive_existing_directory_contents(zpe_dir)

    zpe_poscar = os.path.join(zpe_dir, "POSCAR")
    write_zpe_poscar(zpe_poscar, data, movable_indices)
    copy_parent_inputs(directory, zpe_dir)

    zpe_incar = os.path.join(zpe_dir, "INCAR")
    if structure_name in {"H2", "H2O"}:
        remove_incar_tags(zpe_incar, MOLECULE_ZPE_TAGS_TO_REMOVE)
        modify_incar("ISPIN", "1", zpe_incar)
    update_zpe_incar(zpe_incar, incar_updates)

    print(f"\nPrepared {zpe_dir}")
    if backup_dir:
        print(f"Archived previous ZPE contents: {backup_dir}")
    print(f"Structure source: {structure_path}")
    print(
        "Movable atoms (1-based indices): "
        + (", ".join(str(index + 1) for index in movable_indices) if movable_indices else "none")
    )
    print(
        "Updated INCAR tags: "
        + ", ".join(f"{tag}={value}" for tag, value in incar_updates.items())
    )


def submit_zpe_job(directory: str) -> None:
    """Submit the prepared ZPE job for one parent directory."""
    zpe_dir = os.path.join(directory, "ZPE")
    run_path = os.path.join(zpe_dir, "run.sh")
    if not os.path.exists(run_path):
        raise FileNotFoundError(f"Missing ZPE run script: {run_path}")

    result = subprocess.run(
        ["sbatch", "run.sh"],
        cwd=zpe_dir,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    print(f"Submitted ZPE job in {zpe_dir}")
    if result.stdout.strip():
        print(result.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Set up OER ZPE calculations in MO/, MOH/, MOOH/, and related directories"
    )
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=DEFAULT_ZPE_DIRECTORIES,
        help="Directories to prepare for ZPE (default: MO MOH MOOH)",
    )
    parser.add_argument(
        "--nsw",
        default=DEFAULT_ZPE_INCAR_UPDATES["NSW"],
        help=f"NSW value for ZPE INCAR (default: {DEFAULT_ZPE_INCAR_UPDATES['NSW']})",
    )
    parser.add_argument(
        "--ibrion",
        default=DEFAULT_ZPE_INCAR_UPDATES["IBRION"],
        help=f"IBRION value for ZPE INCAR (default: {DEFAULT_ZPE_INCAR_UPDATES['IBRION']})",
    )
    parser.add_argument(
        "--nfree",
        default=DEFAULT_ZPE_INCAR_UPDATES["NFREE"],
        help=f"NFREE value for ZPE INCAR (default: {DEFAULT_ZPE_INCAR_UPDATES['NFREE']})",
    )
    parser.add_argument(
        "--potim",
        default=DEFAULT_ZPE_INCAR_UPDATES["POTIM"],
        help=f"POTIM value for ZPE INCAR (default: {DEFAULT_ZPE_INCAR_UPDATES['POTIM']})",
    )
    parser.add_argument(
        "--isym",
        default=DEFAULT_ZPE_INCAR_UPDATES["ISYM"],
        help=f"ISYM value for ZPE INCAR (default: {DEFAULT_ZPE_INCAR_UPDATES['ISYM']})",
    )
    parser.add_argument(
        "--source",
        default="auto",
        choices=["auto", "CONTCAR", "POSCAR"],
        help="Structure source for ZPE POSCAR generation (default: auto = CONTCAR then POSCAR)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Archive and regenerate existing ZPE directories even when OUTCAR is complete.",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit each prepared ZPE/run.sh with sbatch after setup succeeds.",
    )

    args = parser.parse_args()
    incar_updates = {
        "IBRION": args.ibrion,
        "NSW": args.nsw,
        "NFREE": args.nfree,
        "POTIM": args.potim,
        "ISYM": args.isym,
    }

    updated = []
    failed = []

    for directory in args.dirs:
        if not os.path.isdir(directory):
            failed.append(f"{directory} (directory not found)")
            continue

        print(f"\n=== {directory} ===")
        try:
            setup_directory(directory, args.source, incar_updates, force=args.force)
            if args.submit:
                submit_zpe_job(directory)
            updated.append(directory)
        except subprocess.CalledProcessError as exc:
            message = exc.stderr.strip() or exc.stdout.strip() or str(exc)
            failed.append(f"{directory} ({message})")
            print(f"Error in {directory}: {message}")
        except Exception as exc:
            failed.append(f"{directory} ({exc})")
            print(f"Error in {directory}: {exc}")

    if updated:
        print("\nPrepared ZPE directories: " + ", ".join(updated))
    if failed:
        print("Skipped or failed: " + "; ".join(failed))
    if not updated:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
