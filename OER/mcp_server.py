#!/usr/bin/env python3
"""MCP server exposing the OER workflow scripts as callable tools.

Run with: python3 mcp_server.py
Connect from Claude Code with: claude mcp add oer-toolkit -- python3 /path/to/mcp_server.py
"""
import contextlib
import io
import os
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.mcpserver import MCPServer

import oer_site_analysis as osa
import validate_oer_structure as validate_structure
import submit_oer

server = MCPServer(name="oer-toolkit", instructions="Tools for inspecting, validating, submitting, and analyzing OER (oxygen evolution reaction) VASP calculations.")


@server.tool()
def oer_status(site_dir: str) -> dict:
    """Report which OER structures (M, MO, MOH, MOOH) exist under site_dir, whether required VASP inputs are present, and OUTCAR convergence status for each."""
    required_inputs = submit_oer.REQUIRED_INPUTS
    structures = ["M", "MO", "MOH", "MOOH"]
    result = {}
    for name in structures:
        struct_dir = os.path.join(site_dir, name)
        if not os.path.isdir(struct_dir):
            result[name] = {"exists": False}
            continue
        missing_inputs = [f for f in required_inputs if not os.path.exists(os.path.join(struct_dir, f))]
        outcar_status = osa.parse_outcar_status(Path(struct_dir) / "OUTCAR")
        result[name] = {
            "exists": True,
            "missing_inputs": missing_inputs,
            "outcar": outcar_status,
        }
    return result


@server.tool()
def oer_validate_structure(site_dir: str) -> str:
    """Run structure validation (atom-count checks for MO/MOH/MOOH against the parent POSCAR) in site_dir and return the captured report text."""
    current_dir = os.getcwd()
    buffer = io.StringIO()
    try:
        os.chdir(site_dir)
        with contextlib.redirect_stdout(buffer):
            validate_structure.validate_structures()
    finally:
        os.chdir(current_dir)
    return buffer.getvalue()


@server.tool()
def oer_site_report(site_dir: str, temperature: float = 298.15) -> dict:
    """Build and write the full OER site report (geometry validity, reaction steps, overpotential, adsorption energies) for a single site directory. Writes results/site_result.json and results/summary.txt as a side effect."""
    return osa.write_site_report(site_dir, temperature)


@server.tool()
def oer_site_ranking(parent_dir: str, site_dirs: List[str], temperature: float = 298.15) -> List[dict]:
    """Rank multiple OER site directories by overpotential and trustworthiness. Writes a ranking table under parent_dir/oer_reports/."""
    return osa.write_site_ranking(parent_dir, site_dirs, temperature)


@server.tool()
def oer_volcano_analysis(site_dirs: List[str]) -> List[dict]:
    """Compute OER reaction free-energy steps, overpotential, and rate-limiting step for each given site directory (each must contain M/MO/MOH/MOOH/H2/H2O subdirectories with completed OUTCARs). Does not generate a plot; use the site_result.json data for plotting separately."""
    import oer_volcano as ov

    logger = ov.DebugLogger()
    analyzer = ov.OERVolcanoAnalyzer(logger)
    results = []
    for site_dir in site_dirs:
        data = analyzer.process_system(site_dir)
        if data is None:
            results.append({"site_dir": site_dir, "error": "failed to process (missing directory or OUTCAR energy)"})
        else:
            results.append({"site_dir": site_dir, **data})
    return results


@server.tool()
def oer_export_table(site_dirs: List[str], output: Optional[str] = None, write_csv: bool = True) -> List[str]:
    """Export OER site_result.json/process_result.json/geometry_check.json for one or more site directories into an Excel workbook (and per-sheet CSVs). output is only valid when exactly one site_dir is given."""
    import export_oer_site_table as export_table

    if output and len(site_dirs) != 1:
        raise ValueError("output can only be used with one site directory")
    written = []
    for site_dir_text in site_dirs:
        site_dir = Path(site_dir_text).resolve()
        output_path = Path(output).resolve() if output else None
        result_path = export_table.export_site(site_dir, output=output_path, write_csv=write_csv)
        written.append(str(result_path))
    return written


@server.tool()
def oer_submit_job(base_dir: str, directory: str, job_prefix: str = "") -> dict:
    """Submit a SLURM job for one OER structure directory (M, MO, MOH, or MOOH) under base_dir, with `sbatch run.sh`. This launches a real compute job."""
    target_dir = os.path.join(base_dir, directory)
    if not os.path.exists(target_dir):
        raise FileNotFoundError(f"Directory not found: {target_dir}")

    missing_inputs = [
        filename for filename in submit_oer.REQUIRED_INPUTS
        if not os.path.exists(os.path.join(target_dir, filename))
    ]
    if missing_inputs:
        raise FileNotFoundError(f"{target_dir} is missing required inputs: {', '.join(missing_inputs)}")

    job_name = submit_oer.build_job_name(base_dir, directory, extra_prefix=job_prefix)
    submitted = submit_oer.submit_job(target_dir, job_name)
    return {"directory": target_dir, "job_name": job_name, "submitted": submitted}


if __name__ == "__main__":
    server.run()
