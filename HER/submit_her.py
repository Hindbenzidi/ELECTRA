#!/usr/bin/env python3
import os
import sys
import subprocess
from typing import List

def submit_job(directory: str, job_name: str) -> bool:
    """Submit job in specified directory"""
    current_dir = os.getcwd()
    try:
        os.chdir(directory)
        print(f"\nSubmitting job in {directory}:")
        print(f"  Job name: {job_name}")
        
        # Check for required files
        required_files = ["INCAR", "KPOINTS", "POTCAR", "POSCAR", "run.sh"]
        missing_files = [f for f in required_files if not os.path.exists(f)]
        if missing_files:
            print(f"  ✗ Missing required files: {', '.join(missing_files)}")
            return False
        
        result = subprocess.run(
            ["sbatch", f"--job-name={job_name}", "run.sh"],
            check=True,
            capture_output=True,
            text=True
        )
        print(f"  ✓ Job submitted successfully")
        if result.stdout:
            print(f"  Output: {result.stdout.strip()}")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Error submitting job: {e.stderr}")
        return False
    except FileNotFoundError:
        print("  ✗ sbatch not found (is SLURM available on this machine?)")
        return False
    finally:
        os.chdir(current_dir)

def main():
    # Get job name prefix
    print("\nEnter job name prefix (will append _clean, _MH, _MH2O, _MOH-H):")
    job_prefix = input().strip()
    if not job_prefix:
        print("Error: Job name prefix cannot be empty")
        sys.exit(1)
    
    # Submit jobs
    directories = ["clean", "MH", "MH2O", "MOH-H"]
    success_count = 0
    
    for directory in directories:
        if not os.path.exists(directory):
            print(f"\n✗ Directory {directory} not found, skipping...")
            continue
            
        job_name = f"{job_prefix}_{directory}"
        if submit_job(directory, job_name):
            success_count += 1
    
    print(f"\nSubmission complete: {success_count}/{len(directories)} jobs submitted successfully")

if __name__ == "__main__":
    main()