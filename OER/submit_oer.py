#!/usr/bin/env python3
import os
import re
import sys
import subprocess
from typing import List

REQUIRED_INPUTS = ["POSCAR", "INCAR", "KPOINTS", "POTCAR", "run.sh"]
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


def build_job_name(
    base_dir: str,
    directory: str,
    job_suffix: str = "",
    extra_prefix: str = "",
    max_length: int = 64,
) -> str:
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
    prefix_part = sanitize_job_name_part(extra_prefix)
    job_name = "_".join(
        part for part in [prefix_part, context, calc_part, suffix_part] if part
    )
    if not job_name:
        job_name = calc_part or "job"
    if len(job_name) > max_length:
        job_name = job_name[-max_length:]
    return job_name

def submit_job(directory: str, job_name: str) -> bool:
    """Submit job in specified directory"""
    current_dir = os.getcwd()
    try:
        os.chdir(directory)
        print(f"\nSubmitting job in {directory}:")
        print(f"  Job name: {job_name}")
        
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
    print("\nEnter optional job name prefix (will append _M, _MO, _MOH, _MOOH). Leave empty to use M/MO/MOH/MOOH:")
    job_prefix = input().strip()
    
    # Submit jobs
    directories = ["M", "MO", "MOH", "MOOH"]
    for directory in directories:
        if not os.path.exists(directory):
            print(f"\n✗ Directory {directory} not found, skipping...")
            continue

        missing_inputs = [
            filename for filename in REQUIRED_INPUTS
            if not os.path.exists(os.path.join(directory, filename))
        ]
        if missing_inputs:
            print(
                f"\n✗ Directory {directory} is missing required inputs: "
                + ", ".join(missing_inputs)
                + ". Skipping..."
            )
            continue
            
        job_name = build_job_name(os.getcwd(), directory, extra_prefix=job_prefix)
        submit_job(directory, job_name)

if __name__ == "__main__":
    main()
