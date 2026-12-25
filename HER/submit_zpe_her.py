#!/usr/bin/env python3
import os
import sys
import subprocess
from typing import Optional, List

class ZPERunner:
    def __init__(self):
        self.main_dirs = ["clean", "MH", "MH2O", "MOH-H"]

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
            if main_dir == "clean":  # Skip validation for clean directory
                continue
                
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

    def get_user_input(self) -> str:
        """Get the job name prefix from the user"""
        while True:
            job_prefix = input(
                "\nEnter job name prefix (will append _MH_ZPE, _MH2O_ZPE, etc.): "
            ).strip()
            if job_prefix:
                break
            print("Job prefix cannot be empty")

        return job_prefix

    def submit_jobs(self, job_prefix: str) -> None:
        """Submit ZPE calculation jobs"""
        for main_dir in self.main_dirs:
            if main_dir == "clean":  # Skip job submission for clean directory
                continue
                
            zpe_dir = os.path.join(main_dir, "ZPE")
            if not os.path.exists(zpe_dir):
                print(f"Skipping {main_dir}: ZPE directory not found")
                continue

            job_name = f"{job_prefix}_{main_dir}_ZPE"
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
            setup_script = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "setup_zpe_her.py"
            )
            try:
                subprocess.run([sys.executable, setup_script], check=True)
            except subprocess.CalledProcessError as e:
                print(f"Error in ZPE setup: {e}")
                sys.exit(1)
            except FileNotFoundError:
                print(f"Error: setup_zpe_her.py not found at {setup_script}")
                sys.exit(1)

            # Step 2: Validate setup
            self.print_step("Validating ZPE directories")
            if not self.validate_zpe_dirs():
                print("\nZPE setup validation failed. Please check the errors above.")
                sys.exit(1)

            # Step 3: Get user input for job submission
            self.print_step("Job Submission Setup")
            job_prefix = self.get_user_input()

            # Step 4: Submit jobs
            self.print_step("Submitting Jobs")
            self.submit_jobs(job_prefix)

            print("\nZPE workflow completed successfully!")

        except Exception as e:
            print(f"\nError in workflow: {e}")
            sys.exit(1)


def main():
    runner = ZPERunner()  # Changed to ZPERunner
    runner.run_workflow()  # Using run_workflow instead of run


if __name__ == "__main__":
    main()
