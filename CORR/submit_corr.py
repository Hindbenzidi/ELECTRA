#!/usr/bin/env python3
"""Submit the CO2RR relaxation jobs with sbatch.

Run from the folder that holds the adsorbate sub-directories. Every directory
needs INCAR, KPOINTS, POTCAR, POSCAR and run.sh. The job name is
<prefix>_<directory>.

Usage:
    submit_corr.py --prefix NAME [--dirs CO CO2 ...] [--dry-run] [--yes]
"""
import argparse
import os
import subprocess
import sys
from typing import List, Optional

REQUIRED_FILES = ["INCAR", "KPOINTS", "POTCAR", "POSCAR", "run.sh"]
EXCLUDED_DIRS = {"logs", "ZPE", "__pycache__"}


def find_structure_dirs(explicit: Optional[List[str]] = None) -> List[str]:
    """Return directories to submit: the given ones, or every sub-directory with a POSCAR."""
    if explicit:
        return explicit
    return sorted(
        d
        for d in os.listdir(".")
        if os.path.isdir(d)
        and not d.startswith((".", "_"))
        and d not in EXCLUDED_DIRS
        and os.path.exists(os.path.join(d, "POSCAR"))
    )


def submit_job(directory: str, job_name: str, dry_run: bool) -> bool:
    """Submit run.sh in the given directory."""
    print(f"\nSubmitting job in {directory}:")
    print(f"  Job name: {job_name}")

    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(directory, f))]
    if missing:
        print(f"  \u2717 Missing required files: {', '.join(missing)}")
        return False

    command = ["sbatch", f"--job-name={job_name}", "run.sh"]
    if dry_run:
        print("  (dry run) " + " ".join(command))
        return True
    try:
        result = subprocess.run(command, cwd=directory, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        print(f"  \u2717 Error submitting job: {exc.stderr.strip()}")
        return False
    except FileNotFoundError:
        print("  \u2717 sbatch not found (is SLURM available on this machine?)")
        return False
    print("  \u2713 Job submitted successfully")
    if result.stdout:
        print(f"  Output: {result.stdout.strip()}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--prefix", help="Job name prefix (asked for if omitted)")
    parser.add_argument("--dirs", nargs="*", help="Directories to submit (default: all with a POSCAR)")
    parser.add_argument("--dry-run", action="store_true", help="Show the commands without submitting")
    parser.add_argument("--yes", action="store_true", help="Do not ask for confirmation")
    args = parser.parse_args()

    prefix = args.prefix or input("Job name prefix: ").strip()
    if not prefix:
        print("Error: job name prefix cannot be empty")
        sys.exit(1)

    directories = [d for d in find_structure_dirs(args.dirs) if os.path.isdir(d)]
    if not directories:
        print("No directories to submit.")
        sys.exit(1)

    print("Will submit: " + ", ".join(directories))
    if not args.dry_run and not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Cancelled.")
        sys.exit(0)

    success = sum(submit_job(d, f"{prefix}_{d}", args.dry_run) for d in directories)
    print(f"\nSubmission complete: {success}/{len(directories)} jobs {'checked' if args.dry_run else 'submitted'}")
    if success < len(directories):
        sys.exit(1)


if __name__ == "__main__":
    main()
