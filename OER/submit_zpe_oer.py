#!/usr/bin/env python3
import os
import re
import sys
import subprocess
JOB_NAME_IGNORE_PARTS = {"surfaces", "surface", "sites"}


def sanitize_job_name_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def compact_job_name_part(value: str) -> str:
    part = sanitize_job_name_part(value)
    lower = part.lower()
    if lower.startswith("hkl_"):
        tokens = [token for token in part.split("_")[1:] if token]
        return "h" + "".join(tokens)
    if lower.startswith("term_"):
        tokens = [token for token in part.split("_")[1:] if token]
        if not tokens:
            return "term"
        return "t" + "_".join(tokens)
    part = re.sub(r"^\d+_", "", part)
    part = part.replace("_surface_", "_")
    part = part.replace("_surfaces_", "_")
    part = part.replace("_surfaces", "")
    part = part.replace("surface_", "")
    part = part.replace("_surface", "")
    part = re.sub(r"_+", "_", part).strip("_")
    return part or sanitize_job_name_part(value)


def is_hkl_job_name_part(value: str) -> bool:
    cleaned = sanitize_job_name_part(value).lower()
    return cleaned.startswith("hkl_") or re.fullmatch(r"h\d+(?:_?\d+)*", cleaned) is not None


def is_term_job_name_part(value: str) -> bool:
    cleaned = sanitize_job_name_part(value).lower()
    return (
        cleaned.startswith("term_")
        or cleaned == "term"
        or re.fullmatch(r"t\d+[a-z0-9_-]*", cleaned) is not None
    )


def build_job_name(base_dir: str, directory: str, job_suffix: str = "", max_length: int = 64) -> str:
    raw_parts = [part for part in os.path.abspath(base_dir).split(os.sep) if part]
    compact_parts = []
    for raw_part in raw_parts:
        cleaned = sanitize_job_name_part(raw_part)
        lowered = cleaned.lower()
        if not cleaned:
            continue
        if lowered in JOB_NAME_IGNORE_PARTS or lowered.endswith("_surfaces"):
            continue
        compact_parts.append(compact_job_name_part(raw_part))

    site_part = compact_parts[-1] if compact_parts and compact_parts[-1].isdigit() else ""
    term_part = next(
        (
            compact_job_name_part(raw_part)
            for raw_part in reversed(raw_parts)
            if is_term_job_name_part(raw_part)
        ),
        "",
    )
    hkl_part = next(
        (
            compact_job_name_part(raw_part)
            for raw_part in reversed(raw_parts)
            if is_hkl_job_name_part(raw_part)
        ),
        "",
    )
    material_part = ""
    for part in compact_parts:
        if part == site_part or part == term_part or part == hkl_part:
            continue
        material_part = part

    context_parts = [part for part in [material_part, hkl_part, term_part, site_part] if part]
    context = "_".join(context_parts[-4:])
    calc_part = sanitize_job_name_part(directory)
    suffix_part = sanitize_job_name_part(job_suffix.lstrip("_")) if job_suffix else ""
    job_name = "_".join(part for part in [context, calc_part, suffix_part] if part)
    if not job_name:
        job_name = calc_part or "job"
    if len(job_name) > max_length:
        job_name = job_name[-max_length:]
    return job_name


class ZPERunner:
    def __init__(self):
        self.main_dirs = ["MO", "MOH", "MOOH"]
        self.script_dir = os.path.dirname(os.path.abspath(__file__))

    def print_step(self, message: str) -> None:
        """Print formatted step header"""
        print("\n" + "=" * 80)
        print(f"Step: {message}")
        print("=" * 80)

    def validate_zpe_dirs(self) -> bool:
        """Check if ZPE directories are properly set up"""
        required_files = ["POSCAR", "INCAR", "KPOINTS", "POTCAR", "run.sh"]
        all_valid = True

        for main_dir in self.main_dirs:
            zpe_dir = os.path.join(main_dir, "ZPE")
            if not os.path.exists(zpe_dir):
                print(f"✗ ZPE directory not found in {main_dir}")
                all_valid = False
                continue

            print(f"\nChecking {zpe_dir}:")
            for file in required_files:
                file_path = os.path.join(zpe_dir, file)
                if not os.path.exists(file_path):
                    print(f"✗ Missing {file}")
                    all_valid = False
                else:
                    print(f"✓ Found {file}")

        return all_valid

    def submit_jobs(self) -> None:
        """Submit ZPE calculation jobs"""
        for main_dir in self.main_dirs:
            zpe_dir = os.path.join(main_dir, "ZPE")
            if not os.path.exists(zpe_dir):
                print(f"Skipping {main_dir}: ZPE directory not found")
                continue

            job_name = build_job_name(os.getcwd(), main_dir, job_suffix="_ZPE")
            current_dir = os.getcwd()

            try:
                os.chdir(zpe_dir)
                print(f"\nSubmitting job in {zpe_dir}")
                result = subprocess.run(
                    ["sbatch", f"--job-name={job_name}", "run.sh"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                print(f"✓ Submitted job: {job_name}")
                if result.stdout:
                    print(result.stdout)
            except subprocess.CalledProcessError as e:
                print(f"✗ Error submitting job in {zpe_dir}: {e.stderr}")
            except FileNotFoundError:
                print("✗ sbatch not found (is SLURM available on this machine?)")
            finally:
                os.chdir(current_dir)

    def run_workflow(self) -> None:
        """Run the complete ZPE workflow"""
        try:
            # Step 1: Setup ZPE calculations
            self.print_step("Setting up ZPE calculations")
            try:
                setup_script = os.path.join(self.script_dir, "setup_zpe_oer.py")
                subprocess.run([sys.executable, setup_script], check=True)
            except subprocess.CalledProcessError as e:
                print(f"Error in ZPE setup: {e}")
                sys.exit(1)
            except FileNotFoundError:
                print(f"Error: setup_zpe_oer.py not found at {setup_script}")
                sys.exit(1)

            # Step 2: Validate setup
            self.print_step("Validating ZPE directories")
            if not self.validate_zpe_dirs():
                print("\nZPE setup validation failed. Please check the errors above.")
                sys.exit(1)

            # Step 4: Submit jobs
            self.print_step("Submitting Jobs")
            self.submit_jobs()

            print("\nZPE workflow completed successfully!")

        except Exception as e:
            print(f"\nError in workflow: {e}")
            sys.exit(1)


def main():
    runner = ZPERunner()  # Changed to ZPERunner
    runner.run_workflow()  # Using run_workflow instead of run


if __name__ == "__main__":
    main()
