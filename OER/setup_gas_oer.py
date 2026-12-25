#!/usr/bin/env python3
import argparse
import os
import re
import shutil
from datetime import datetime
from typing import Dict, Sequence, Tuple

from setup_oer import (
    AUTO_ZPE_HOOK_END,
    AUTO_ZPE_HOOK_START,
    modify_incar,
    remove_auto_zpe_hook,
    write_default_run_script,
)


DEFAULT_GAS_DIRECTORIES = ["H2", "H2O"]
DEFAULT_TEMPLATE_DIRECTORY = "M"
DEFAULT_VACUUM = 15.0
DEFAULT_GAS_RUN_PROFILE = "short"
WORKFLOW_BACKUP_DIRNAME = "_workflow_backups"
OUTCAR_COMPLETION_MARKERS = (
    "General timing and accounting informations for this job",
    "General timing and accounting informations for this job:",
)
RELAX_CONVERGENCE_MARKERS = (
    "reached required accuracy - stopping structural energy minimisation",
    "aborting loop because EDIFF is reached",
)

COMMON_GAS_INCAR_UPDATES = {
    "IBRION": "2",
    "NSW": "200",
    "ISIF": "2",
    "ISMEAR": "0",
    "SIGMA": "0.05",
    "ISYM": "0",
}
DEFAULT_GAS_ZPE_INCAR_UPDATES = {
    "IBRION": "5",
    "NSW": "1",
    "NFREE": "2",
    "POTIM": "0.015",
    "ISYM": "0",
}

MOLECULE_TAGS_TO_REMOVE = [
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

MOLECULES: Dict[str, Dict[str, object]] = {
    "H2": {
        "species": ["H"],
        "counts": [2],
        "ispin": "1",
        "coords": [
            (-0.37, 0.0, 0.0),
            (0.37, 0.0, 0.0),
        ],
    },
    "H2O": {
        "species": ["O", "H"],
        "counts": [1, 2],
        "ispin": "1",
        "coords": [
            (0.0, 0.0, 0.0),
            (-0.75695, 0.0, 0.58588),
            (0.75695, 0.0, 0.58588),
        ],
    },
}


def find_template_file(filename: str, template_dir: str) -> str:
    """Find a template file in the gas setup root."""
    candidates = [os.path.join(template_dir, filename), filename]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"Missing template {filename}. Expected {template_dir}/{filename} or ./{filename}."
    )


def find_run_template(template_dir: str) -> str:
    """Find the preferred run script for gas calculations."""
    candidates = [
        os.path.join(template_dir, "run_mol.sh"),
        "run_mol.sh",
        os.path.join(template_dir, "run.sh"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"Missing molecule run script. Expected {template_dir}/run_mol.sh, ./run_mol.sh or {template_dir}/run.sh."
    )


def backup_existing_file(path: str, suffix: str = ".gas_setup.bak") -> None:
    """Create a one-time backup before overwriting a file."""
    if os.path.exists(path):
        backup_path = path + suffix
        if not os.path.exists(backup_path):
            shutil.copy2(path, backup_path)


def calculation_finished(directory: str) -> bool:
    """Return True when an existing relaxation has a usable finished OUTCAR/CONTCAR."""
    contcar_path = os.path.join(directory, "CONTCAR")
    outcar_path = os.path.join(directory, "OUTCAR")
    if not os.path.exists(contcar_path) or os.path.getsize(contcar_path) == 0:
        return False
    if not os.path.exists(outcar_path):
        return False

    completed = False
    converged = False
    try:
        with open(outcar_path, "r", errors="ignore") as handle:
            for line in handle:
                stripped = line.strip()
                if any(marker in stripped for marker in OUTCAR_COMPLETION_MARKERS):
                    completed = True
                if any(marker in stripped for marker in RELAX_CONVERGENCE_MARKERS):
                    converged = True
    except OSError:
        return False

    return completed and converged


def archive_existing_directory_contents(directory: str) -> str:
    """Archive existing calculation contents before rewriting a gas directory."""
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


def write_poscar(
    path: str,
    name: str,
    species: Sequence[str],
    counts: Sequence[int],
    coordinates: Sequence[Tuple[float, float, float]],
    vacuum: float,
) -> None:
    """Write a simple cubic-box molecular POSCAR in cartesian coordinates."""
    center = vacuum / 2.0
    with open(path, "w") as f:
        f.write(f"{name} isolated molecule\n")
        f.write("1.0\n")
        f.write(f"{vacuum:16.10f} 0.0000000000 0.0000000000\n")
        f.write(f"0.0000000000 {vacuum:16.10f} 0.0000000000\n")
        f.write(f"0.0000000000 0.0000000000 {vacuum:16.10f}\n")
        f.write(" ".join(species) + "\n")
        f.write(" ".join(str(value) for value in counts) + "\n")
        f.write("Cartesian\n")
        for x, y, z in coordinates:
            f.write(
                f"{center + x:16.10f} {center + y:16.10f} {center + z:16.10f}\n"
            )


def write_gamma_kpoints(path: str) -> None:
    """Write a Gamma-point KPOINTS file for isolated molecules."""
    with open(path, "w") as f:
        f.write("Gamma-only mesh for isolated molecule\n")
        f.write("0\n")
        f.write("Gamma\n")
        f.write("1 1 1\n")
        f.write("0 0 0\n")


def write_molecule_run_script(path: str, job_name: str = "run") -> None:
    """Write the standard molecule SLURM script."""
    with open(path, "w") as f:
        f.write("#!/bin/bash\n")
        f.write("#SBATCH --account=YOUR_ACCOUNT\n")
        f.write("#SBATCH --time=02:00:00\n")
        f.write(f"#SBATCH --job-name={job_name}\n")
        f.write("#SBATCH --cpus-per-task=1\n")
        f.write("#SBATCH --ntasks=48\n")
        f.write(f"#SBATCH --output=o_{job_name}.%j\n")
        f.write(f"#SBATCH --error=e_{job_name}.%j\n\n")
        f.write("srun vasp_std\n")
        f.write("exit\n")
    os.chmod(path, 0o755)


def copy_template_inputs(
    target_dir: str,
    template_dir: str,
    run_profile: str = DEFAULT_GAS_RUN_PROFILE,
    run_type: str = None,
    run_time: str = None,
) -> None:
    """Copy template INCAR and run.sh from the surface reference directory."""
    incar_template = find_template_file("INCAR", template_dir)
    try:
        run_template = find_run_template(template_dir)
    except FileNotFoundError:
        run_template = None

    incar_path = os.path.join(target_dir, "INCAR")
    run_path = os.path.join(target_dir, "run.sh")

    backup_existing_file(incar_path)
    backup_existing_file(run_path)

    shutil.copy2(incar_template, incar_path)
    if run_template:
        shutil.copy2(run_template, run_path)
    else:
        if run_type is None and run_time is None:
            write_molecule_run_script(run_path)
        else:
            write_default_run_script(
                run_path,
                profile=run_profile,
                calc_type=run_type,
                time=run_time,
            )
    remove_auto_zpe_hook(run_path)


def remove_incar_tags(incar_path: str, tags: Sequence[str]) -> None:
    """Remove selected INCAR tags entirely."""
    if not os.path.exists(incar_path):
        raise FileNotFoundError(f"INCAR file not found: {incar_path}")

    patterns = [
        re.compile(rf"^\s*{re.escape(tag)}\s*=", re.IGNORECASE) for tag in tags
    ]

    with open(incar_path, "r") as f:
        lines = f.readlines()

    filtered_lines = []
    removed_tags = []
    for line in lines:
        if any(pattern.match(line) for pattern in patterns):
            removed_tags.append(line.split("=", 1)[0].strip())
            continue
        filtered_lines.append(line)

    with open(incar_path, "w") as f:
        f.writelines(filtered_lines)

    if removed_tags:
        print(
            "Removed molecule-specific slab tags from {}: {}".format(
                incar_path, ", ".join(removed_tags)
            )
        )


def update_gas_incar(target_dir: str, gas_name: str) -> None:
    """Apply gas-phase INCAR updates while preserving the template functional."""
    incar_path = os.path.join(target_dir, "INCAR")
    remove_incar_tags(incar_path, MOLECULE_TAGS_TO_REMOVE)

    for tag, value in COMMON_GAS_INCAR_UPDATES.items():
        modify_incar(tag, value, incar_path)

    molecule = MOLECULES[gas_name]
    modify_incar("ISPIN", molecule["ispin"], incar_path)


def update_gas_zpe_incar(incar_path: str) -> None:
    """Apply molecule ZPE INCAR tags."""
    remove_incar_tags(incar_path, MOLECULE_TAGS_TO_REMOVE)
    modify_incar("ISPIN", "1", incar_path)
    for tag, value in DEFAULT_GAS_ZPE_INCAR_UPDATES.items():
        modify_incar(tag, value, incar_path)


def prepare_gas_zpe_directory(target_dir: str, force: bool = False) -> None:
    """Prepare the molecule ZPE folder alongside the relaxation folder."""
    zpe_dir = os.path.join(target_dir, "ZPE")
    if os.path.exists(os.path.join(zpe_dir, "OUTCAR")) and not force:
        print(f"  Reusing existing ZPE calculation in {zpe_dir}")
        return

    os.makedirs(zpe_dir, exist_ok=True)
    for filename in ["INCAR", "KPOINTS", "run.sh"]:
        source = os.path.join(target_dir, filename)
        target = os.path.join(zpe_dir, filename)
        if os.path.exists(source):
            shutil.copy2(source, target)

    source_structure = os.path.join(target_dir, "CONTCAR")
    if not os.path.exists(source_structure) or os.path.getsize(source_structure) == 0:
        source_structure = os.path.join(target_dir, "POSCAR")
    if os.path.exists(source_structure):
        shutil.copy2(source_structure, os.path.join(zpe_dir, "POSCAR"))

    run_path = os.path.join(zpe_dir, "run.sh")
    if os.path.exists(run_path):
        remove_auto_zpe_hook(run_path)
        os.chmod(run_path, 0o755)

    incar_path = os.path.join(zpe_dir, "INCAR")
    if os.path.exists(incar_path):
        update_gas_zpe_incar(incar_path)


def molecule_zpe_hook_text() -> str:
    """Return the run.sh hook that submits molecule ZPE after relaxation."""
    return "\n".join(
        [
            AUTO_ZPE_HOOK_START,
            "vasp_status=$?",
            'if [ "$vasp_status" -eq 0 ] && [ -s CONTCAR ]; then',
            "    mkdir -p ZPE",
            "    cp CONTCAR ZPE/POSCAR",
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
            '    echo "Relaxation failed or CONTCAR missing; ZPE was not submitted"',
            "fi",
            'exit "$vasp_status"',
            AUTO_ZPE_HOOK_END,
        ]
    )


def install_molecule_zpe_hook(run_path: str) -> None:
    """Install the automatic molecule ZPE submission hook in run.sh."""
    with open(run_path, "r") as f:
        lines = remove_trailing_exit(f.read()).splitlines()

    insert_at = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if "vasp_std" in stripped or "vasp_gam" in stripped or "vasp_ncl" in stripped:
            insert_at = index + 1

    hook_lines = molecule_zpe_hook_text().splitlines()
    if insert_at is None:
        lines.extend(hook_lines)
    else:
        lines[insert_at:insert_at] = hook_lines

    with open(run_path, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    os.chmod(run_path, 0o755)


def remove_trailing_exit(script_text: str) -> str:
    """Remove the final exit from a run script before adding the ZPE hook."""
    cleaned = script_text.rstrip()
    cleaned = re.sub(r"\n\s*exit(?:\s+\S+)?\s*$", "", cleaned)
    return cleaned + "\n"


def prepare_gas_directory(
    target_dir: str,
    gas_name: str,
    template_dir: str,
    vacuum: float,
    run_profile: str = DEFAULT_GAS_RUN_PROFILE,
    run_type: str = None,
    run_time: str = None,
    force: bool = False,
) -> None:
    """Create one gas reference directory."""
    if not force and calculation_finished(target_dir):
        print(f"\nReusing finished gas calculation in {target_dir}")
        prepare_gas_zpe_directory(target_dir, force=False)
        contcar_path = os.path.join(target_dir, "CONTCAR")
        zpe_poscar_path = os.path.join(target_dir, "ZPE", "POSCAR")
        if os.path.exists(contcar_path) and os.path.getsize(contcar_path) > 0:
            shutil.copy2(contcar_path, zpe_poscar_path)
        run_path = os.path.join(target_dir, "run.sh")
        if os.path.exists(run_path):
            remove_auto_zpe_hook(run_path)
            install_molecule_zpe_hook(run_path)
        print("  Use --force to archive and regenerate it.")
        return

    molecule = MOLECULES[gas_name]
    os.makedirs(target_dir, exist_ok=True)
    backup_dir = archive_existing_directory_contents(target_dir)

    write_poscar(
        os.path.join(target_dir, "POSCAR"),
        gas_name,
        molecule["species"],
        molecule["counts"],
        molecule["coords"],
        vacuum,
    )
    write_gamma_kpoints(os.path.join(target_dir, "KPOINTS"))
    copy_template_inputs(
        target_dir,
        template_dir,
        run_profile=run_profile,
        run_type=run_type,
        run_time=run_time,
    )
    update_gas_incar(target_dir, gas_name)
    prepare_gas_zpe_directory(target_dir, force=force)
    install_molecule_zpe_hook(os.path.join(target_dir, "run.sh"))

    print(f"\nPrepared {target_dir}")
    if backup_dir:
        print(f"  Archived previous contents: {backup_dir}")
    print(f"  Molecule: {gas_name}")
    print(f"  Vacuum: {vacuum:.1f} A")
    print(f"  Species: {' '.join(molecule['species'])}")
    print("  Prepared ZPE scaffold and installed automatic ZPE submission hook")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Set up H2 and H2O gas-reference calculations for OER."
    )
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=DEFAULT_GAS_DIRECTORIES,
        choices=sorted(MOLECULES.keys()),
        help="Gas reference directories to generate (default: H2 H2O)",
    )
    parser.add_argument(
        "--template-dir",
        default=DEFAULT_TEMPLATE_DIRECTORY,
        help="Directory providing the template INCAR and run.sh (default: M)",
    )
    parser.add_argument(
        "--vacuum",
        type=float,
        default=DEFAULT_VACUUM,
        help=f"Cubic vacuum box length in Angstrom (default: {DEFAULT_VACUUM})",
    )
    parser.add_argument(
        "--run-profile",
        choices=["long", "longa", "short"],
        default=DEFAULT_GAS_RUN_PROFILE,
        help="Profile used when run.sh must be auto-generated (default: short)",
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
    parser.add_argument(
        "--force",
        action="store_true",
        help="Archive and regenerate existing gas directories even when the relaxation finished.",
    )

    args = parser.parse_args()

    updated = []
    failed = []

    for gas_name in args.dirs:
        try:
            prepare_gas_directory(
                gas_name,
                gas_name,
                args.template_dir,
                args.vacuum,
                run_profile=args.run_profile,
                run_type=args.run_type,
                run_time=args.run_time,
                force=args.force,
            )
            updated.append(gas_name)
        except Exception as exc:
            failed.append(f"{gas_name} ({exc})")
            print(f"Error in {gas_name}: {exc}")

    if updated:
        print("\nPrepared gas reference directories: " + ", ".join(updated))
    if failed:
        print("Skipped or failed: " + "; ".join(failed))
    if not updated:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
