#!/usr/bin/env python3
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

from oer_site_analysis import (
    analyze_site_structures,
    inspect_calculation_directories,
    inspect_zpe_consistency,
    load_state,
    update_state,
    write_geometry_report,
    write_site_ranking,
    write_site_report,
)
from prepare_oer import (
    METAL_SPECIFIC_DEFAULTS,
    get_metal_site_info,
    rank_supported_surface_sites,
    read_poscar,
    select_default_site_index,
)
from setup_zpe_oer import update_zpe_incar
from setup_oer import install_auto_zpe_hook, install_local_zpe_helper, remove_auto_zpe_hook


DEFAULT_OER_SUBMIT_DIRS = ["M", "MO", "MOH", "MOOH"]
DEFAULT_OER_SETUP_DIRS = ["M", "MO", "MOH", "MOOH"]
DEFAULT_GAS_REFERENCE_DIRS = ["H2", "H2O"]
DEFAULT_VIEW_DIRS = ["M", "MO", "MOH", "MOOH", "H2", "H2O"]
DEFAULT_SUBMIT_DIRS = ["M", "MO", "MOH", "MOOH", "H2", "H2O"]
DEFAULT_ZPE_SURFACE_DIRS = ["MO", "MOH", "MOOH"]
DEFAULT_ZPE_GAS_DIRS = ["H2", "H2O"]
DEFAULT_ZPE_DIRS = DEFAULT_ZPE_SURFACE_DIRS + DEFAULT_ZPE_GAS_DIRS
DEFAULT_RELAX_CHECK_DIRS = ["MO", "MOH", "MOOH"]
DEFAULT_SURFACE_RUN_PROFILE = "long"
DEFAULT_GAS_RUN_PROFILE = "short"
DEFAULT_THERMAL_TEMPERATURE = "298.15"
DEFAULT_THERMAL_PRESSURE_ATM = "1.0"
DEFAULT_ZPE_INCAR_UPDATES = {
    "NSW": "1",
    "IBRION": "5",
    "NFREE": "2",
    "POTIM": "0.015",
    "ISYM": "0",
}
ZPE_SCAFFOLD_FILES = ["INCAR", "KPOINTS", "run.sh"]
BASE_INPUT_FILES = ["POSCAR", "INCAR", "KPOINTS", "run.sh"]  # POTCAR is never copied; supply your own
REQUIRED_CALCULATION_INPUTS = ["POSCAR", "INCAR", "KPOINTS", "POTCAR", "run.sh"]
JOB_NAME_IGNORE_PARTS = {"surfaces", "surface", "sites"}
SITE_WORKSPACE_ARCHIVE_ITEMS = [
    "POSCAR",
    "M",
    "MO",
    "MOH",
    "MOOH",
    "H2",
    "H2O",
    "results",
    "analysis",
    "reports",
    "oer_state.json",
]
SITE_WORKSPACE_BACKUP_DIRNAME = "_workflow_backups"


class WorkflowManager:
    def __init__(self):
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.scripts = {
            "prepare": "prepare_oer.py",
            "setup_oer": "setup_oer.py",
            "setup_gas": "setup_gas_oer.py",
            "setup_zpe": "setup_zpe_oer.py",
            "generate_thermal": "generate_thermal_oer.py",
            "process": "process_oer.py",
        }
        self.workflow_root = os.path.abspath(os.getcwd())
        self.default_site_dir = None

    def infer_site_metal_and_preference(
        self, site_index: str, base_dir: Optional[str] = None
    ) -> Tuple[Optional[str], Optional[str]]:
        """Infer the selected site's metal type and preferred motif from the JSON-backed defaults."""
        root_dir = os.path.abspath(base_dir or os.getcwd())
        poscar_path = os.path.join(root_dir, "POSCAR")
        if not os.path.exists(poscar_path):
            return None, None

        try:
            _, lattice, atom_types, atom_counts, coordinates = read_poscar(poscar_path)
            metal_type, _ = get_metal_site_info(
                int(site_index), atom_types, atom_counts, coordinates
            )
        except Exception:
            return None, None

        preference = METAL_SPECIFIC_DEFAULTS.get(metal_type, {}).get("site")
        return metal_type, preference

    def infer_prepare_mode_from_site_preference(self, site_preference: Optional[str]) -> str:
        if not site_preference:
            return "auto"

        normalized = site_preference.strip().lower()
        if normalized in {"bridge", "bridge/binuclear", "binuclear"}:
            return "bridge"
        return "auto"

    def print_step(self, message: str) -> None:
        print("\n" + "=" * 80)
        print("Step: {}".format(message))
        print("=" * 80)

    def sanitize_job_name_part(self, value: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")
        return cleaned

    def compact_job_name_part(self, value: str) -> str:
        part = self.sanitize_job_name_part(value)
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
        return part or self.sanitize_job_name_part(value)

    def is_hkl_job_name_part(self, value: str) -> bool:
        cleaned = self.sanitize_job_name_part(value).lower()
        return cleaned.startswith("hkl_") or re.fullmatch(r"h\d+(?:_?\d+)*", cleaned) is not None

    def is_term_job_name_part(self, value: str) -> bool:
        cleaned = self.sanitize_job_name_part(value).lower()
        return (
            cleaned.startswith("term_")
            or cleaned == "term"
            or re.fullmatch(r"t\d+[a-z0-9_-]*", cleaned) is not None
        )

    def build_job_name(
        self,
        base_dir: str,
        directory: str,
        job_suffix: str = "",
        max_length: int = 64,
    ) -> str:
        raw_parts = [part for part in os.path.abspath(base_dir).split(os.sep) if part]
        compact_parts = []
        for raw_part in raw_parts:
            cleaned = self.sanitize_job_name_part(raw_part)
            lowered = cleaned.lower()
            if not cleaned:
                continue
            if lowered in JOB_NAME_IGNORE_PARTS or lowered.endswith("_surfaces"):
                continue
            compact_parts.append(self.compact_job_name_part(raw_part))

        site_part = compact_parts[-1] if compact_parts and compact_parts[-1].isdigit() else ""
        term_part = next(
            (
                self.compact_job_name_part(raw_part)
                for raw_part in reversed(raw_parts)
                if self.is_term_job_name_part(raw_part)
            ),
            "",
        )
        hkl_part = next(
            (
                self.compact_job_name_part(raw_part)
                for raw_part in reversed(raw_parts)
                if self.is_hkl_job_name_part(raw_part)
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
        calc_part = self.sanitize_job_name_part(directory)
        suffix_part = self.sanitize_job_name_part(job_suffix.lstrip("_")) if job_suffix else ""
        job_name = "_".join(
            part for part in [context, calc_part, suffix_part] if part
        )
        if not job_name:
            job_name = calc_part or "job"
        if len(job_name) > max_length:
            job_name = job_name[-max_length:]
        return job_name

    def print_intro(self) -> None:
        self.print_step("OER Workflow Wizard")
        print("Current directory: {}".format(os.getcwd()))
        print("\nThe workflow can now operate on one surface folder or many detected surface folders.")
        print("For each selected surface it creates site folders named by the VESTA index.")
        print("Example: 58/M, 58/MO, 58/MOH, 58/MOOH")
        print(
            "H2/H2O references are handled in a separate gas stage and are stored per parent surface folder."
        )
        print("\nChoose a merged stage from the menu below.")

    def script_path(self, key: str) -> str:
        return os.path.join(self.script_dir, self.scripts[key])

    def ask_choice(
        self,
        prompt: str,
        options: Sequence[Tuple[str, str]],
        default: Optional[str] = None,
    ) -> str:
        print("\n" + prompt)
        for value, label in options:
            suffix = " [default]" if value == default else ""
            print("  {}. {}{}".format(value, label, suffix))

        valid_values = {value for value, _ in options}
        while True:
            answer = input("\nEnter choice: ").strip()
            if not answer and default is not None:
                return default
            if answer in valid_values:
                return answer
            print("Please choose one of: {}".format(", ".join(sorted(valid_values))))

    def ask_yes_no(self, prompt: str, default: bool = True) -> bool:
        suffix = "[Y/n]" if default else "[y/N]"
        while True:
            answer = input("\n{} {} ".format(prompt, suffix)).strip().lower()
            if not answer:
                return default
            if answer in {"y", "yes"}:
                return True
            if answer in {"n", "no"}:
                return False
            print("Please answer y or n.")

    def ask_text(
        self,
        prompt: str,
        default: Optional[str] = None,
        allow_empty: bool = False,
    ) -> str:
        label = prompt
        if default not in (None, ""):
            label += " [{}]".format(default)
        while True:
            answer = input("\n{}: ".format(label)).strip()
            if answer:
                return answer
            if default is not None:
                return default
            if allow_empty:
                return ""
            print("A value is required.")

    def parse_float_list(self, raw_value: str) -> List[float]:
        tokens = [token for token in raw_value.replace(",", " ").split() if token]
        values = []
        seen = set()
        for token in tokens:
            value = float(token)
            if value in seen:
                continue
            values.append(value)
            seen.add(value)
        return values

    def ask_directories(self, prompt: str, default_dirs: Sequence[str]) -> List[str]:
        answer = self.ask_text(prompt, " ".join(default_dirs))
        directories = [item for item in answer.split() if item]
        return directories if directories else list(default_dirs)

    def ask_vesta_index(self, allow_auto: bool = True, base_dir: Optional[str] = None) -> str:
        while True:
            prompt = "VESTA site index"
            if allow_auto:
                prompt += " (press Enter for auto)"
            answer = self.ask_text(prompt, default="" if allow_auto else None, allow_empty=allow_auto)
            if not answer and allow_auto:
                root_dir = os.path.abspath(base_dir or os.getcwd())
                poscar_path = os.path.join(root_dir, "POSCAR")
                if not os.path.exists(poscar_path):
                    print("POSCAR not found in the current directory for automatic site selection.")
                    continue
                try:
                    _, lattice, atom_types, atom_counts, coordinates = read_poscar(poscar_path)
                    ranked_sites = rank_supported_surface_sites(
                        atom_types, atom_counts, coordinates, lattice
                    )
                    selected_index = select_default_site_index(
                        atom_types, atom_counts, coordinates, lattice
                    )
                    metal_type, _ = get_metal_site_info(
                        selected_index, atom_types, atom_counts, coordinates
                    )
                except Exception as exc:
                    print("Automatic site selection failed: {}".format(exc))
                    continue

                selected_entry = next(
                    (item for item in ranked_sites if int(item["index"]) == selected_index),
                    None,
                )
                if selected_entry:
                    print(
                        "Auto-selected {} site at index {} (coordination={}, side={}).".format(
                            metal_type,
                            selected_index,
                            selected_entry["coordination"],
                            selected_entry["surface_side"],
                        )
                    )
                else:
                    print(
                        "Auto-selected {} site at index {}.".format(
                            metal_type, selected_index
                        )
                    )
                return str(selected_index)
            try:
                value = int(answer)
            except ValueError:
                print("Please enter an integer site index.")
                continue
            if value < 1:
                print("VESTA index must be >= 1.")
                continue
            return str(value)

    def looks_like_surface_directory(self, path: str) -> bool:
        base_name = os.path.basename(os.path.abspath(path))
        if base_name in set(DEFAULT_GAS_REFERENCE_DIRS) | {"ZPE"}:
            return False
        return os.path.isfile(os.path.join(path, "POSCAR"))

    def detect_surface_directories(self, base_dir: Optional[str] = None) -> List[str]:
        root = os.path.abspath(base_dir or os.getcwd())
        candidates = []
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if not os.path.isdir(path):
                continue
            if self.looks_like_site_directory(path):
                continue
            if self.looks_like_surface_directory(path):
                candidates.append(name)
        return candidates

    def ask_all_or_selected(self, label: str, candidates: Sequence[str]) -> List[str]:
        if not candidates:
            return []
        if len(candidates) == 1:
            return [candidates[0]]

        print("\nAvailable {}:".format(label))
        for name in candidates:
            print("  - {}".format(name))

        choice = self.ask_choice(
            f"Use all detected {label} or only selected ones?",
            [("1", "All"), ("2", "Selected")],
            default="1",
        )
        if choice == "1":
            return list(candidates)
        selected = self.ask_text(
            f"Enter {label} names separated by spaces", " ".join(candidates[:1])
        ).split()
        return [name for name in selected if name in candidates]

    def ask_surface_directories(self, prompt: str) -> List[str]:
        candidates = self.detect_surface_directories()
        if candidates:
            selected = self.ask_all_or_selected("surface folders", candidates)
            return [os.path.abspath(os.path.join(os.getcwd(), name)) for name in selected]

        current_dir = os.getcwd()
        if self.looks_like_site_directory(current_dir):
            parent_dir = os.path.abspath(os.path.dirname(current_dir))
            if self.looks_like_surface_directory(parent_dir):
                print("\nUsing parent surface folder: {}".format(parent_dir))
                return [parent_dir]
        if self.looks_like_surface_directory(current_dir):
            print("\nUsing current surface folder: {}".format(current_dir))
            return [os.path.abspath(current_dir)]

        print("No surface folders with POSCAR were found from {}".format(current_dir))
        return []

    def ask_site_directories_multi(self, prompt: str) -> List[str]:
        current_dir = os.getcwd()
        if self.looks_like_site_directory(current_dir):
            print("\nUsing current site folder: {}".format(current_dir))
            self.default_site_dir = current_dir
            return [os.path.abspath(current_dir)]

        candidates = self.detect_site_directories()
        if not candidates:
            print("No site folders found in {}".format(current_dir))
            return []

        selected = self.ask_all_or_selected("site folders", candidates)
        result = [os.path.abspath(os.path.join(current_dir, name)) for name in selected]
        if result:
            self.default_site_dir = result[0]
        return result

    def get_parent_surface_dir(self, site_dir: str) -> str:
        return os.path.abspath(os.path.dirname(site_dir))

    def find_gas_template_dir(self, surface_dir: Optional[str] = None) -> Optional[str]:
        candidates = []

        current_dir = os.path.abspath(surface_dir or self.workflow_root)
        if os.path.exists(os.path.join(current_dir, "INCAR")):
            candidates.append(current_dir)
        if os.path.isdir(os.path.join(current_dir, "M")):
            candidates.append(os.path.join(current_dir, "M"))

        for site_name in self.detect_site_directories(current_dir):
            candidates.append(os.path.join(current_dir, site_name, "M"))

        seen = set()
        for candidate in candidates:
            candidate = os.path.abspath(candidate)
            if candidate in seen:
                continue
            seen.add(candidate)
            if (
                os.path.isdir(candidate)
                and os.path.exists(os.path.join(candidate, "INCAR"))
                and (
                    os.path.exists(os.path.join(candidate, "run.sh"))
                    or os.path.exists(os.path.join(candidate, "run_mol.sh"))
                )
            ):
                return candidate
        return None

    def ask_surface_candidates_only(self, base_dir: Optional[str] = None) -> List[str]:
        root = os.path.abspath(base_dir or os.getcwd())
        candidates = []
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if not os.path.isdir(path):
                continue
            if self.looks_like_site_directory(path):
                continue
            if self.looks_like_surface_directory(path):
                candidates.append(os.path.abspath(path))
        return candidates

    def archive_existing_site_workspace(self, site_dir: str) -> Optional[str]:
        if not os.path.isdir(site_dir):
            return None

        existing_items = [
            name
            for name in SITE_WORKSPACE_ARCHIVE_ITEMS
            if os.path.exists(os.path.join(site_dir, name))
        ]
        if not existing_items:
            return None

        backup_root = os.path.join(site_dir, SITE_WORKSPACE_BACKUP_DIRNAME)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = os.path.join(backup_root, timestamp)
        os.makedirs(backup_dir, exist_ok=True)

        for name in existing_items:
            source = os.path.join(site_dir, name)
            target = os.path.join(backup_dir, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.move(source, target)

        print("\nArchived existing site workspace to {}".format(backup_dir))
        for name in existing_items:
            print("  - moved {}".format(name))
        return backup_dir

    def detect_site_directories(self, base_dir: Optional[str] = None) -> List[str]:
        root = os.path.abspath(base_dir or os.getcwd())
        candidates = []
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if not os.path.isdir(path):
                continue
            if any(
                os.path.isdir(os.path.join(path, subdir))
                for subdir in ["M", "MO", "MOH", "MOOH"]
            ):
                candidates.append(name)
        return candidates

    def looks_like_site_directory(self, path: str) -> bool:
        return any(
            os.path.isdir(os.path.join(path, subdir))
            for subdir in ["M", "MO", "MOH", "MOOH"]
        )

    def ask_site_directory(self, prompt: str) -> str:
        candidates = self.detect_site_directories()

        default = None
        if self.default_site_dir and os.path.isdir(self.default_site_dir):
            if os.path.dirname(self.default_site_dir) == os.getcwd():
                default = os.path.basename(self.default_site_dir)
            else:
                default = self.default_site_dir
        elif self.looks_like_site_directory(os.getcwd()):
            default = "."
        elif candidates:
            default = candidates[0]

        if candidates:
            print("\nAvailable site folders:")
            for name in candidates:
                print("  - {}".format(name))

        while True:
            answer = self.ask_text(prompt, default)
            path = answer if os.path.isabs(answer) else os.path.join(os.getcwd(), answer)
            path = os.path.abspath(path)
            if os.path.isdir(path):
                self.default_site_dir = path
                return path
            print("Directory not found: {}".format(path))

    def create_site_workspace(self, index_name: str, source_dir: Optional[str] = None) -> str:
        source_dir = os.path.abspath(source_dir or os.getcwd())
        source_poscar = os.path.join(source_dir, "POSCAR")
        if not os.path.exists(source_poscar):
            raise FileNotFoundError("POSCAR not found in the current directory")

        site_index = int(index_name)
        try:
            _, _, atom_types, atom_counts, coordinates = read_poscar(source_poscar)
            metal_type, _ = get_metal_site_info(
                site_index, atom_types, atom_counts, coordinates
            )
            site_folder_name = "site_{:03d}_{}".format(site_index, metal_type)
        except Exception:
            site_folder_name = "site_{:03d}".format(site_index)

        site_dir = os.path.join(source_dir, site_folder_name)
        backup_dir = self.archive_existing_site_workspace(site_dir)
        m_dir = os.path.join(site_dir, "M")
        os.makedirs(m_dir, exist_ok=True)

        copied = []
        shutil.copy2(source_poscar, os.path.join(site_dir, "POSCAR"))
        copied.append("{}/POSCAR".format(site_folder_name))

        for filename in BASE_INPUT_FILES:
            source = os.path.join(source_dir, filename)
            if not os.path.exists(source):
                continue
            shutil.copy2(source, os.path.join(m_dir, filename))
            copied.append("{}/M/{}".format(site_folder_name, filename))

        missing_base_inputs = [
            filename
            for filename in BASE_INPUT_FILES
            if not os.path.exists(os.path.join(source_dir, filename))
        ]

        print("\nPrepared site workspace: {}".format(site_dir))
        print("Copied base files:")
        for item in copied:
            print("  - {}".format(item))
        if missing_base_inputs:
            print("Missing base files in source directory:")
            for item in missing_base_inputs:
                print("  - {}".format(item))

        self.default_site_dir = site_dir
        self.record_stage(
            site_dir,
            "workspace_created",
            "completed",
            details={
                "copied_files": copied,
                "missing_base_files": missing_base_inputs,
                "source_dir": source_dir,
                "site_index": site_index,
                "site_folder_name": site_folder_name,
                "archived_workspace": backup_dir,
            },
        )
        return site_dir

    def record_stage(
        self,
        site_dir: str,
        stage_name: str,
        status: str,
        details: Optional[dict] = None,
        structure_updates: Optional[dict] = None,
    ) -> None:
        try:
            update_state(
                site_dir,
                stage_name,
                status,
                details=details,
                structure_updates=structure_updates,
            )
        except Exception as exc:
            print("Warning: could not update workflow state: {}".format(exc))

    def print_geometry_summary(self, analyses: dict) -> None:
        print("\nGeometry summary:")
        for name in sorted(analyses):
            item = analyses[name]
            line = "  {}: valid={}, binding={}".format(
                name, item.get("valid", False), item.get("binding_type", "unknown")
            )
            if item.get("anchor_matches_target") is not None:
                line += ", target_match={}".format(item.get("anchor_matches_target"))
            print(line)
            key_distances = item.get("key_distances", {})
            if key_distances:
                print(
                    "    distances: "
                    + ", ".join(
                        "{}={:.3f} A".format(key, value)
                        for key, value in key_distances.items()
                    )
                )
            if item.get("reasons"):
                print("    notes: " + "; ".join(item["reasons"]))

    def print_status_summary(self, title: str, inspections: dict) -> None:
        print("\n{}:".format(title))
        for name in sorted(inspections):
            item = inspections[name]
            line = "  {}: ready={}".format(name, item.get("ready", False))
            if item.get("final_energy") is not None:
                line += ", E={:.6f} eV".format(item["final_energy"])
            print(line)
            if item.get("reasons"):
                print("    notes: " + "; ".join(item["reasons"]))

    def run_post_relaxation_check(
        self,
        site_dir: str,
        directories: Sequence[str],
        prefer_contcar: bool = True,
    ) -> Tuple[dict, bool]:
        analyses = analyze_site_structures(
            site_dir, directories, prefer_contcar=prefer_contcar, zpe=False
        )
        self.print_geometry_summary(analyses)
        write_geometry_report(site_dir, analyses)

        structure_updates = {}
        for name, item in analyses.items():
            structure_updates[name] = {
                "post_relaxation_check": {
                    "valid": item.get("valid", False),
                    "binding_type": item.get("binding_type"),
                    "source_path": item.get("source_path"),
                    "reasons": item.get("reasons", []),
                }
            }

        all_valid = all(item.get("valid", False) for item in analyses.values())
        self.record_stage(
            site_dir,
            "post_relaxation_check",
            "completed" if all_valid else "warning",
            details={
                "checked_directories": list(directories),
                "all_valid": all_valid,
                "prefer_contcar": prefer_contcar,
            },
            structure_updates=structure_updates,
        )
        return analyses, all_valid

    def run_python_script(
        self,
        key: str,
        args: Optional[Sequence[str]] = None,
        cwd: Optional[str] = None,
    ) -> bool:
        script_path = self.script_path(key)
        cmd = [sys.executable, script_path]
        if args:
            cmd.extend(args)

        self.print_step("Running {}".format(os.path.basename(script_path)))
        print("Working directory: {}".format(cwd or os.getcwd()))
        print("Command: {}".format(" ".join(cmd)))

        try:
            subprocess.run(cmd, check=True, cwd=cwd)
            return True
        except subprocess.CalledProcessError as exc:
            print(
                "Error: {} exited with status {}".format(
                    os.path.basename(script_path), exc.returncode
                )
            )
            return False
        except FileNotFoundError:
            print("Error: script not found: {}".format(script_path))
            return False

    def pick_structure_file(
        self,
        base_dir: str,
        directory: str,
        zpe: bool,
        prefer_contcar: bool,
    ) -> Optional[str]:
        if zpe:
            zpe_poscar = os.path.join(base_dir, directory, "ZPE", "POSCAR")
            return zpe_poscar if os.path.exists(zpe_poscar) else None

        if directory == "M":
            m_contcar = os.path.join(base_dir, "M", "CONTCAR")
            m_poscar = os.path.join(base_dir, "M", "POSCAR")
            if prefer_contcar and os.path.exists(m_contcar) and os.path.getsize(m_contcar) > 0:
                return m_contcar
            return m_poscar if os.path.exists(m_poscar) else None

        contcar = os.path.join(base_dir, directory, "CONTCAR")
        poscar = os.path.join(base_dir, directory, "POSCAR")
        if prefer_contcar and os.path.exists(contcar) and os.path.getsize(contcar) > 0:
            return contcar
        return poscar if os.path.exists(poscar) else None

    def open_structures_with_ase(self, paths: Sequence[str]) -> bool:
        if not paths:
            print("No structure files selected for ASE viewing.")
            return False

        candidate_commands = []
        ase_executable = shutil.which("ase")
        if ase_executable:
            candidate_commands.append([ase_executable, "gui", *paths])
        candidate_commands.append([sys.executable, "-m", "ase", "gui", *paths])

        for cmd in candidate_commands:
            try:
                subprocess.run(cmd, check=True)
                return True
            except FileNotFoundError:
                continue
            except subprocess.CalledProcessError as exc:
                print(
                    "ASE viewer failed for {} structure(s): {}".format(
                        len(paths), exc
                    )
                )
                return False

        print("ASE GUI is not available in the current environment.")
        return False

    def view_structures(
        self,
        base_dir: str,
        directories: Sequence[str],
        zpe: bool,
        prefer_contcar: bool,
    ) -> None:
        stage_label = "ZPE" if zpe else "Calculation"
        self.print_step("Viewing {} Structures with ASE".format(stage_label))
        selected_paths = []

        for directory in directories:
            path = self.pick_structure_file(base_dir, directory, zpe, prefer_contcar)
            if path is None:
                print("Skipping {}: structure file not found".format(directory))
                continue
            selected_paths.append(path)

        if not selected_paths:
            print("No structure files found for ASE viewing.")
            return

        analyzable = [
            directory for directory in directories if directory in {"MO", "MOH", "MOOH", "H2", "H2O"}
        ]
        if analyzable:
            analyses = analyze_site_structures(
                base_dir, analyzable, prefer_contcar=prefer_contcar, zpe=zpe
            )
            self.print_geometry_summary(analyses)
            if not zpe and any(name in analyses for name in DEFAULT_RELAX_CHECK_DIRS):
                write_geometry_report(base_dir, analyses)

        print("Opening {} structure(s) together in ASE:".format(len(selected_paths)))
        for path in selected_paths:
            print("  - {}".format(path))
        self.open_structures_with_ase(selected_paths)

    def submit_jobs(
        self,
        base_dir: str,
        directories: Sequence[str],
        job_suffix: str = "",
        target_subdir: str = "",
    ) -> bool:
        any_success = False
        for directory in directories:
            workdir = os.path.join(base_dir, directory, target_subdir) if target_subdir else os.path.join(base_dir, directory)
            if not os.path.isdir(workdir):
                print("Skipping {}: directory not found".format(workdir))
                continue

            missing_inputs = [
                filename
                for filename in REQUIRED_CALCULATION_INPUTS
                if not os.path.exists(os.path.join(workdir, filename))
            ]
            if missing_inputs:
                print(
                    "Skipping {}: missing required inputs {}".format(
                        workdir, ", ".join(missing_inputs)
                    )
                )
                continue

            job_name = self.build_job_name(base_dir, directory, job_suffix)
            try:
                print("\nSubmitting job in {}".format(workdir))
                print("  Job name: {}".format(job_name))
                result = subprocess.run(
                    ["sbatch", "--job-name={}".format(job_name), "run.sh"],
                    check=True,
                    capture_output=True,
                    text=True,
                    cwd=workdir,
                )
                print("  Submitted successfully")
                if result.stdout.strip():
                    print("  Output: {}".format(result.stdout.strip()))
                any_success = True
            except subprocess.CalledProcessError as exc:
                stderr = exc.stderr.strip() if exc.stderr else str(exc)
                print("  Submission failed: {}".format(stderr))
            except FileNotFoundError:
                print("  sbatch not found (is SLURM available on this machine?)")
                return any_success

        return any_success

    def configure_oer_setup_args(self) -> List[str]:
        preset_choice = self.ask_choice(
            "Choose the OER setup preset",
            [
                ("1", "OER: standard relaxation"),
                ("2", "OER_Preopt: pre-optimization"),
                ("3", "OER_ZPE: OER ZPE-style setup"),
            ],
            default="1",
        )
        preset_map = {"1": "OER", "2": "OER_Preopt", "3": "OER_ZPE"}
        directories = self.ask_directories(
            "Directories to set up", DEFAULT_OER_SETUP_DIRS
        )

        args = ["--apply-oer", preset_map[preset_choice], "--run-profile", DEFAULT_SURFACE_RUN_PROFILE]
        if directories:
            args.extend(["--dirs"] + directories)
        return args

    def configure_prepare_args(self, site_index: str, base_dir: Optional[str] = None) -> Tuple[List[str], dict]:
        metal_type, site_preference = self.infer_site_metal_and_preference(
            site_index, base_dir=base_dir
        )
        selected_mode = self.infer_prepare_mode_from_site_preference(site_preference)

        args = [site_index]
        metadata = {
            "mode": selected_mode,
            "bridge_partner_index": None,
            "metal_type": metal_type,
            "config_site_preference": site_preference,
            "motif_selected_automatically": True,
        }
        if metal_type and site_preference:
            print(
                "\nUsing adsorption motif from config for site {} ({}): {}".format(
                    site_index, metal_type, site_preference
                )
            )
        elif metal_type:
            print(
                "\nUsing default adsorption motif for site {} ({}): {}".format(
                    site_index, metal_type, selected_mode
                )
            )
        else:
            print(
                "\nUsing default adsorption motif for site {}: {}".format(
                    site_index, selected_mode
                )
            )

        if selected_mode == "bridge":
            args.extend(["--mode", "bridge"])
        return args, metadata

    def configure_gas_setup_args(self) -> Tuple[List[str], List[str]]:
        directories = self.ask_directories(
            "Gas reference directories to generate", DEFAULT_GAS_REFERENCE_DIRS
        )
        vacuum = self.ask_text("Vacuum box length in Angstrom", "15.0")

        args = ["--dirs"] + directories
        args.extend(["--run-profile", DEFAULT_GAS_RUN_PROFILE])
        args.extend(["--vacuum", vacuum])
        return args, directories

    def configure_zpe_args(
        self, default_dirs: Optional[Sequence[str]] = None
    ) -> Tuple[List[str], List[str]]:
        directories = self.ask_zpe_directories("prepare", default_dirs=default_dirs)
        updates = dict(DEFAULT_ZPE_INCAR_UPDATES)

        if self.ask_yes_no("Customize ZPE INCAR tags?", False):
            for tag in ["NSW", "IBRION", "NFREE", "POTIM", "ISYM"]:
                updates[tag] = self.ask_text(tag, updates[tag])

        args = ["--dirs"] + directories
        args.extend(["--source", "CONTCAR"])
        args.extend(["--nsw", updates["NSW"]])
        args.extend(["--ibrion", updates["IBRION"]])
        args.extend(["--nfree", updates["NFREE"]])
        args.extend(["--potim", updates["POTIM"]])
        args.extend(["--isym", updates["ISYM"]])
        return args, directories

    def build_zpe_args(
        self,
        directories: Sequence[str],
        updates: Optional[dict] = None,
    ) -> Tuple[List[str], List[str]]:
        resolved_directories = list(directories)
        resolved_updates = dict(updates or DEFAULT_ZPE_INCAR_UPDATES)

        args = ["--dirs"] + resolved_directories
        args.extend(["--source", "CONTCAR"])
        args.extend(["--nsw", resolved_updates["NSW"]])
        args.extend(["--ibrion", resolved_updates["IBRION"]])
        args.extend(["--nfree", resolved_updates["NFREE"]])
        args.extend(["--potim", resolved_updates["POTIM"]])
        args.extend(["--isym", resolved_updates["ISYM"]])
        return args, resolved_directories

    def configure_thermal_args(
        self, default_dirs: Optional[Sequence[str]] = None
    ) -> Tuple[List[str], List[str]]:
        directories = (
            list(default_dirs) if default_dirs is not None else list(DEFAULT_ZPE_DIRS)
        )

        args = ["--dirs"] + directories
        args.extend(
            [
                "--temperature",
                DEFAULT_THERMAL_TEMPERATURE,
                "--pressure-atm",
                DEFAULT_THERMAL_PRESSURE_ATM,
                "--overwrite",
            ]
        )
        return args, directories

    def ask_zpe_directories(
        self,
        action_label: str,
        default_dirs: Optional[Sequence[str]] = None,
    ) -> List[str]:
        defaults = list(default_dirs) if default_dirs is not None else list(DEFAULT_ZPE_DIRS)
        return self.ask_directories(
            f"Directories to {action_label} for ZPE", defaults
        )

    def prepare_zpe_scaffolds(self, base_dir: str, directories: Sequence[str]) -> dict:
        self.print_step("Preparing ZPE Scaffolds")
        summary = {
            "prepared_directories": [],
            "warnings": {},
        }
        for directory in directories:
            parent_dir = os.path.join(base_dir, directory)
            if not os.path.isdir(parent_dir):
                print("Skipping {}: directory not found".format(parent_dir))
                summary["warnings"][directory] = ["directory not found"]
                continue

            zpe_dir = os.path.join(parent_dir, "ZPE")
            os.makedirs(zpe_dir, exist_ok=True)
            print("\nPreparing {}".format(zpe_dir))
            missing_files = []

            for filename in ZPE_SCAFFOLD_FILES:
                source = os.path.join(parent_dir, filename)
                target = os.path.join(zpe_dir, filename)
                if not os.path.exists(source):
                    print("  Missing {}, skipped".format(source))
                    missing_files.append(filename)
                    continue
                shutil.copy2(source, target)
                print("  Copied {}".format(filename))

            zpe_run = os.path.join(zpe_dir, "run.sh")
            if os.path.exists(zpe_run):
                remove_auto_zpe_hook(zpe_run)

            parent_run = os.path.join(parent_dir, "run.sh")
            if os.path.exists(parent_run):
                install_local_zpe_helper(parent_dir)
                install_auto_zpe_hook(parent_run)
                print("  Installed automatic ZPE hook in parent run.sh")

            structure_source = os.path.join(parent_dir, "CONTCAR")
            if not os.path.exists(structure_source) or os.path.getsize(structure_source) == 0:
                structure_source = os.path.join(parent_dir, "POSCAR")
            if os.path.exists(structure_source):
                shutil.copy2(structure_source, os.path.join(zpe_dir, "POSCAR"))
                print("  Created POSCAR from {}".format(os.path.basename(structure_source)))
            else:
                print("  POSCAR not created: parent POSCAR/CONTCAR missing")
                missing_files.append("POSCAR/CONTCAR")

            zpe_incar = os.path.join(zpe_dir, "INCAR")
            if os.path.exists(zpe_incar):
                update_zpe_incar(zpe_incar, DEFAULT_ZPE_INCAR_UPDATES)
                print(
                    "  Updated ZPE INCAR tags: "
                    + ", ".join(
                        f"{tag}={value}"
                        for tag, value in DEFAULT_ZPE_INCAR_UPDATES.items()
                    )
                )

            summary["prepared_directories"].append(directory)
            if missing_files:
                summary["warnings"][directory] = missing_files

        summary["all_complete"] = not summary["warnings"]
        return summary

    def stage_prepare_oer(self) -> None:
        index_name = self.ask_vesta_index()
        try:
            site_dir = self.create_site_workspace(index_name)
        except Exception as exc:
            print("Error preparing site workspace: {}".format(exc))
            return

        prepare_args, metadata = self.configure_prepare_args(index_name)
        if self.run_python_script("prepare", prepare_args, cwd=site_dir):
            self.record_stage(
                site_dir,
                "prepare_oer_structures",
                "completed",
                details={"prepare_args": prepare_args, **metadata},
            )
        else:
            self.record_stage(
                site_dir,
                "prepare_oer_structures",
                "failed",
                details={"prepare_args": prepare_args, **metadata},
            )

    def stage_setup_oer(self) -> None:
        site_dir = self.ask_site_directory("Site folder for OER setup")
        setup_args = self.configure_oer_setup_args()
        if not self.run_python_script("setup_oer", setup_args, cwd=site_dir):
            self.record_stage(site_dir, "setup_oer_inputs", "failed", details={"args": setup_args})
            return
        self.record_stage(site_dir, "setup_oer_inputs", "completed", details={"args": setup_args})

    def stage_setup_gas(self) -> None:
        site_dir = self.ask_site_directory("Site folder for gas-reference setup")
        setup_args, directories = self.configure_gas_setup_args()
        if not self.run_python_script("setup_gas", setup_args, cwd=site_dir):
            self.record_stage(site_dir, "setup_gas_references", "failed", details={"args": setup_args})
            return
        self.record_stage(
            site_dir,
            "setup_gas_references",
            "completed",
            details={"args": setup_args, "directories": directories},
        )

        if self.ask_yes_no("Show gas structures with ASE now?", True):
            self.view_structures(site_dir, directories, zpe=False, prefer_contcar=False)

        if self.ask_yes_no("Submit gas-reference jobs now?", False):
            self.submit_jobs(
                site_dir, directories, job_suffix="", target_subdir=""
            )

    def stage_view_structures(self) -> None:
        site_dir = self.ask_site_directory("Site folder to view")
        directories = self.ask_directories(
            "Directories to view with ASE", DEFAULT_VIEW_DIRS
        )
        prefer_contcar = self.ask_yes_no(
            "Use CONTCAR when available instead of POSCAR?", False
        )
        self.view_structures(site_dir, directories, zpe=False, prefer_contcar=prefer_contcar)

    def stage_submit_jobs(self) -> None:
        site_dir = self.ask_site_directory("Site folder for job submission")
        directories = self.ask_directories(
            "Directories to submit", DEFAULT_SUBMIT_DIRS
        )

        if self.ask_yes_no("Show structures with ASE before submission?", True):
            prefer_contcar = self.ask_yes_no(
                "Use CONTCAR when available instead of POSCAR?", False
            )
            self.view_structures(site_dir, directories, zpe=False, prefer_contcar=prefer_contcar)

        if self.submit_jobs(site_dir, directories, job_suffix="", target_subdir=""):
            self.record_stage(
                site_dir,
                "submit_jobs",
                "completed",
                details={"directories": directories},
            )
        else:
            self.record_stage(
                site_dir,
                "submit_jobs",
                "failed",
                details={"directories": directories},
            )

    def stage_prepare_zpe_scaffold(self) -> None:
        site_dir = self.ask_site_directory("Site folder for ZPE scaffolds")
        directories = self.ask_zpe_directories("prepare scaffolds")
        summary = self.prepare_zpe_scaffolds(site_dir, directories)
        self.record_stage(
            site_dir,
            "prepare_zpe_scaffolds",
            "completed" if summary.get("all_complete", False) else "warning",
            details={"directories": directories, **summary},
        )

    def stage_prepare_zpe(self) -> None:
        site_dir = self.ask_site_directory("Site folder for ZPE setup")
        setup_args, directories = self.configure_zpe_args()
        surface_dirs = [directory for directory in directories if directory in DEFAULT_RELAX_CHECK_DIRS]
        if surface_dirs:
            analyses, all_valid = self.run_post_relaxation_check(
                site_dir, surface_dirs, prefer_contcar=True
            )
            if not all_valid and not self.ask_yes_no(
                "Some relaxed structures failed the chemistry check. Continue with ZPE setup anyway?",
                False,
            ):
                self.record_stage(
                    site_dir,
                    "prepare_zpe",
                    "blocked",
                    details={"directories": directories, "failed_check": analyses},
                )
                return
        if not self.run_python_script("setup_zpe", setup_args, cwd=site_dir):
            self.record_stage(site_dir, "prepare_zpe", "failed", details={"args": setup_args})
            return
        self.record_stage(
            site_dir,
            "prepare_zpe",
            "completed",
            details={"args": setup_args, "directories": directories},
        )

        if self.ask_yes_no("Show ZPE structures with ASE now?", True):
            self.view_structures(site_dir, directories, zpe=True, prefer_contcar=False)

        if self.ask_yes_no("Submit ZPE jobs now?", False):
            if self.submit_jobs(site_dir, directories, job_suffix="_ZPE", target_subdir="ZPE"):
                self.record_stage(
                    site_dir,
                    "submit_zpe",
                    "completed",
                    details={"directories": directories},
                )
            else:
                self.record_stage(
                    site_dir,
                    "submit_zpe",
                    "failed",
                    details={"directories": directories},
                )

    def stage_view_zpe(self) -> None:
        site_dir = self.ask_site_directory("Site folder to view ZPE structures")
        directories = self.ask_zpe_directories("view")
        self.view_structures(site_dir, directories, zpe=True, prefer_contcar=False)

    def stage_submit_zpe(self) -> None:
        site_dir = self.ask_site_directory("Site folder for ZPE submission")
        directories = self.ask_zpe_directories("submit")

        if self.ask_yes_no("Show ZPE structures with ASE before submission?", True):
            self.view_structures(site_dir, directories, zpe=True, prefer_contcar=False)

        if self.submit_jobs(site_dir, directories, job_suffix="_ZPE", target_subdir="ZPE"):
            self.record_stage(
                site_dir,
                "submit_zpe",
                "completed",
                details={"directories": directories},
            )
        else:
            self.record_stage(
                site_dir,
                "submit_zpe",
                "failed",
                details={"directories": directories},
            )

    def stage_process_oer(self) -> None:
        site_dir = self.ask_site_directory("Site folder for OER processing")
        gas_root = self.get_parent_surface_dir(site_dir)
        print(
            "\nRequired for analysis inside {} with shared H2/H2O from {}: M, MO, MOH, MOOH, H2O, and H2.".format(
                site_dir, gas_root
            )
        )

        calc_status = inspect_calculation_directories(
            site_dir,
            ["M", "MO", "MOH", "MOOH"],
            require_relax_convergence=True,
        )
        self.print_status_summary("Calculation readiness", calc_status)
        if not all(item.get("ready", False) for item in calc_status.values()):
            if not self.ask_yes_no(
                "Some required calculations are incomplete or unconverged. Continue anyway?",
                False,
            ):
                self.record_stage(
                    site_dir,
                    "process_oer",
                    "blocked",
                    details={"calculation_readiness": calc_status},
                )
                return

        gas_status = inspect_calculation_directories(
            gas_root,
            ["H2", "H2O"],
            require_relax_convergence=True,
        )
        self.print_status_summary("Shared gas calculation readiness", gas_status)
        if not all(item.get("ready", False) for item in gas_status.values()):
            if not self.ask_yes_no(
                "Some shared gas calculations are incomplete or unconverged. Continue anyway?",
                False,
            ):
                self.record_stage(
                    site_dir,
                    "process_oer",
                    "blocked",
                    details={"gas_calculation_readiness": gas_status, "gas_root": gas_root},
                )
                return

        if self.ask_yes_no("Run post-relaxation chemistry check on MO/MOH/MOOH first?", True):
            analyses, all_valid = self.run_post_relaxation_check(
                site_dir, DEFAULT_RELAX_CHECK_DIRS, prefer_contcar=True
            )
            if not all_valid and not self.ask_yes_no(
                "Some relaxed structures failed the chemistry check. Continue with OER processing anyway?",
                False,
            ):
                self.record_stage(
                    site_dir,
                    "process_oer",
                    "blocked",
                    details={"failed_check": analyses},
                )
                return

        if self.ask_yes_no(
            "Generate thermal_vaspkit.dat automatically from finished ZPE jobs before processing?",
            True,
        ):
            surface_thermal_args, surface_thermal_dirs = self.configure_thermal_args(
                default_dirs=DEFAULT_ZPE_SURFACE_DIRS
            )
            gas_thermal_args, gas_thermal_dirs = self.configure_thermal_args(
                default_dirs=DEFAULT_ZPE_GAS_DIRS
            )
            surface_zpe_status = inspect_zpe_consistency(
                site_dir, surface_thermal_dirs, expect_thermal=False
            )
            gas_zpe_status = inspect_zpe_consistency(
                gas_root, gas_thermal_dirs, expect_thermal=False
            )
            self.print_status_summary("Surface ZPE readiness", surface_zpe_status)
            self.print_status_summary("Shared gas ZPE readiness", gas_zpe_status)
            if not all(item.get("ready", False) for item in surface_zpe_status.values()) or not all(
                item.get("ready", False) for item in gas_zpe_status.values()
            ):
                if not self.ask_yes_no(
                    "Some ZPE inputs are stale or incomplete. Continue with thermal generation anyway?",
                    False,
                ):
                    self.record_stage(
                        site_dir,
                        "generate_thermal",
                        "blocked",
                        details={
                            "surface_directories": surface_thermal_dirs,
                            "surface_zpe_readiness": surface_zpe_status,
                            "gas_directories": gas_thermal_dirs,
                            "gas_zpe_readiness": gas_zpe_status,
                            "gas_root": gas_root,
                        },
                    )
                    return
            gas_thermal_ok = self.run_python_script("generate_thermal", gas_thermal_args, cwd=gas_root)
            surface_thermal_ok = self.run_python_script(
                "generate_thermal", surface_thermal_args, cwd=site_dir
            )
            if gas_thermal_ok and surface_thermal_ok:
                self.record_stage(
                    site_dir,
                    "generate_thermal",
                    "completed",
                    details={
                        "surface_args": surface_thermal_args,
                        "surface_directories": surface_thermal_dirs,
                        "gas_args": gas_thermal_args,
                        "gas_directories": gas_thermal_dirs,
                        "gas_root": gas_root,
                    },
                )
            else:
                self.record_stage(
                    site_dir,
                    "generate_thermal",
                    "failed",
                    details={
                        "surface_args": surface_thermal_args,
                        "surface_directories": surface_thermal_dirs,
                        "surface_success": surface_thermal_ok,
                        "gas_args": gas_thermal_args,
                        "gas_directories": gas_thermal_dirs,
                        "gas_success": gas_thermal_ok,
                        "gas_root": gas_root,
                    },
                )
                if not self.ask_yes_no(
                    "Thermal generation failed. Continue to OER processing anyway?",
                    False,
                ):
                    return
        else:
            surface_zpe_status = inspect_zpe_consistency(
                site_dir, DEFAULT_ZPE_SURFACE_DIRS, expect_thermal=True
            )
            gas_zpe_status = inspect_zpe_consistency(
                gas_root, DEFAULT_ZPE_GAS_DIRS, expect_thermal=True
            )
            self.print_status_summary("Surface ZPE and thermal consistency", surface_zpe_status)
            self.print_status_summary("Shared gas ZPE and thermal consistency", gas_zpe_status)
            if not all(item.get("ready", False) for item in surface_zpe_status.values()) or not all(
                item.get("ready", False) for item in gas_zpe_status.values()
            ):
                if not self.ask_yes_no(
                    "Existing ZPE/thermal files are stale or incomplete. Continue anyway?",
                    False,
                ):
                    self.record_stage(
                        site_dir,
                        "process_oer",
                        "blocked",
                        details={
                            "surface_zpe_readiness": surface_zpe_status,
                            "gas_zpe_readiness": gas_zpe_status,
                            "gas_root": gas_root,
                        },
                    )
                    return

        process_args = ["--gas-root", gas_root, "--no-additional-temperatures"]
        if not self.run_python_script("process", process_args, cwd=site_dir):
            self.record_stage(site_dir, "process_oer", "failed", details={"args": process_args})
            return

        self.record_stage(site_dir, "process_oer", "completed", details={"args": process_args})
        write_site_report(site_dir)
        print(
            "\nWrote site summary: {}".format(
                os.path.join(site_dir, "results", "summary.txt")
            )
        )
        print("Wrote site result JSON: {}".format(os.path.join(site_dir, "results", "site_result.json")))

        parent_dir = os.path.dirname(site_dir)
        sibling_dirs = [
            os.path.join(parent_dir, name) for name in self.detect_site_directories(parent_dir)
        ]
        if sibling_dirs and self.ask_yes_no(
            "Build ranking table across sibling site folders?", True
        ):
            rows = write_site_ranking(parent_dir, sibling_dirs, temperature=298.15)
            print(
                "Wrote ranking table: {}".format(
                    os.path.join(parent_dir, "oer_reports", "site_ranking_298.15K.tsv")
                )
            )
            if rows:
                print("\nTop ranked sites:")
                for row in rows[:5]:
                    print(
                        "  {site}: eta={overpotential}, geometry_valid={geometry_valid}, rls={rate_limiting_step}".format(
                            **row
                        )
                    )

    def stage_surface_workflow(self) -> None:
        surface_dirs = self.ask_surface_directories("Surface folders for OER setup")
        if not surface_dirs:
            return

        setup_args = self.configure_oer_setup_args()
        submit_now = self.ask_yes_no("Submit surface jobs after setup?", True)
        submit_dirs = (
            self.ask_directories("Directories to submit", DEFAULT_OER_SUBMIT_DIRS)
            if submit_now
            else []
        )

        multiple_surfaces = len(surface_dirs) > 1
        for surface_dir in surface_dirs:
            print("\nProcessing surface folder: {}".format(surface_dir))
            if multiple_surfaces:
                _, lattice, atom_types, atom_counts, coordinates = read_poscar(
                    os.path.join(surface_dir, "POSCAR")
                )
                auto_index = select_default_site_index(
                    atom_types, atom_counts, coordinates, lattice
                )
                metal_type, _ = get_metal_site_info(
                    auto_index, atom_types, atom_counts, coordinates
                )
                print(
                    "Auto-selected {} site at index {} for {}.".format(
                        metal_type, auto_index, surface_dir
                    )
                )
                index_name = str(auto_index)
            else:
                previous_cwd = os.getcwd()
                try:
                    os.chdir(surface_dir)
                    index_name = self.ask_vesta_index(allow_auto=True, base_dir=surface_dir)
                finally:
                    os.chdir(previous_cwd)

            try:
                site_dir = self.create_site_workspace(index_name, source_dir=surface_dir)
            except Exception as exc:
                print("Error preparing site workspace in {}: {}".format(surface_dir, exc))
                continue

            prepare_args, metadata = self.configure_prepare_args(
                index_name, base_dir=surface_dir
            )
            if self.run_python_script("prepare", prepare_args, cwd=site_dir):
                self.record_stage(
                    site_dir,
                    "prepare_oer_structures",
                    "completed",
                    details={"prepare_args": prepare_args, **metadata},
                )
            else:
                self.record_stage(
                    site_dir,
                    "prepare_oer_structures",
                    "failed",
                    details={"prepare_args": prepare_args, **metadata},
                )
                continue

            if not self.run_python_script("setup_oer", setup_args, cwd=site_dir):
                self.record_stage(
                    site_dir, "setup_oer_inputs", "failed", details={"args": setup_args}
                )
                continue
            self.record_stage(
                site_dir, "setup_oer_inputs", "completed", details={"args": setup_args}
            )

            if submit_now:
                status = "completed" if self.submit_jobs(
                    site_dir, submit_dirs, job_suffix="", target_subdir=""
                ) else "failed"
                self.record_stage(
                    site_dir,
                    "submit_jobs",
                    status,
                    details={"directories": submit_dirs},
                )

    def stage_surface_zpe_workflow(self) -> None:
        site_dirs = self.ask_site_directories_multi("Site folders for ZPE workflow")
        if not site_dirs:
            return

        updates = dict(DEFAULT_ZPE_INCAR_UPDATES)
        if self.ask_yes_no("Customize ZPE INCAR tags?", False):
            for tag in ["NSW", "IBRION", "NFREE", "POTIM", "ISYM"]:
                updates[tag] = self.ask_text(tag, updates[tag])

        setup_args, directories = self.build_zpe_args(
            DEFAULT_ZPE_SURFACE_DIRS, updates=updates
        )
        submit_now = self.ask_yes_no("Submit surface ZPE jobs after setup?", False)

        for site_dir in site_dirs:
            print("\nPreparing surface ZPE for {}".format(site_dir))
            surface_dirs = [
                directory for directory in directories if directory in DEFAULT_RELAX_CHECK_DIRS
            ]
            if surface_dirs:
                analyses, all_valid = self.run_post_relaxation_check(
                    site_dir, surface_dirs, prefer_contcar=True
                )
                if not all_valid and not self.ask_yes_no(
                    "Some relaxed structures failed the chemistry check. Continue with ZPE setup anyway?",
                    False,
                ):
                    self.record_stage(
                        site_dir,
                        "prepare_zpe",
                        "blocked",
                        details={"directories": directories, "failed_check": analyses},
                    )
                    continue

            if not self.run_python_script("setup_zpe", setup_args, cwd=site_dir):
                self.record_stage(
                    site_dir, "prepare_zpe", "failed", details={"args": setup_args}
                )
                continue
            self.record_stage(
                site_dir,
                "prepare_zpe",
                "completed",
                details={"args": setup_args, "directories": directories},
            )

            if submit_now:
                status = "completed" if self.submit_jobs(
                    site_dir,
                    directories,
                    job_suffix="_ZPE",
                    target_subdir="ZPE",
                ) else "failed"
                self.record_stage(
                    site_dir,
                    "submit_zpe",
                    status,
                    details={"directories": directories},
                )

    def stage_gas_workflow(self) -> None:
        surface_dirs = self.ask_surface_directories("Surface folders for gas workflow")
        if not surface_dirs:
            return

        setup_args, directories = self.configure_gas_setup_args()
        submit_relax = self.ask_yes_no("Submit H2/H2O relaxation jobs after setup?", True)

        print(
            "\nGas setup will prepare H2/H2O ZPE scaffolds automatically. "
            "The parent molecule run.sh submits ZPE/run.sh after relaxation finishes."
        )

        for surface_dir in surface_dirs:
            gas_template_dir = self.find_gas_template_dir(surface_dir)
            if gas_template_dir is None:
                print(
                    "\nSkipping {} because no gas template was found there. "
                    "Prepare surface inputs first, or place INCAR and run.sh in that folder.".format(
                        surface_dir
                    )
                )
                continue

            surface_setup_args = list(setup_args) + ["--template-dir", gas_template_dir]

            print("\nPreparing shared gas references in {}".format(surface_dir))
            print("Using gas templates from: {}".format(gas_template_dir))

            if not self.run_python_script("setup_gas", surface_setup_args, cwd=surface_dir):
                self.record_stage(
                    surface_dir,
                    "setup_gas_references",
                    "failed",
                    details={"args": surface_setup_args, "template_dir": gas_template_dir},
                )
                continue

            self.record_stage(
                surface_dir,
                "setup_gas_references",
                "completed",
                details={"args": surface_setup_args, "template_dir": gas_template_dir},
            )

            if submit_relax:
                status = "completed" if self.submit_jobs(
                    surface_dir,
                    directories,
                    job_suffix="",
                    target_subdir="",
                ) else "failed"
                self.record_stage(
                    surface_dir,
                    "submit_gas_references",
                    status,
                    details={"directories": directories},
                )

    def stage_process_oer_multi(self) -> None:
        site_dirs = self.ask_site_directories_multi("Site folders for OER processing")
        if not site_dirs:
            return

        available_styles = ["default", "publication", "colorblind"]
        style_choice = self.ask_choice(
            "Choose the plotting style for processing",
            [(str(i + 1), style) for i, style in enumerate(available_styles)],
            default="2",
        )
        selected_style = available_styles[int(style_choice) - 1]
        potential_text = self.ask_text(
            "Applied potentials in V for extra OER plots (space-separated, empty for none)",
            "",
        )
        requested_potentials = self.parse_float_list(potential_text)
        generate_thermal = self.ask_yes_no(
            "Generate thermal_vaspkit.dat automatically before processing?", True
        )
        surface_thermal_args = (
            self.configure_thermal_args(default_dirs=DEFAULT_ZPE_SURFACE_DIRS)[0]
            if generate_thermal
            else None
        )
        gas_thermal_args = (
            self.configure_thermal_args(default_dirs=DEFAULT_ZPE_GAS_DIRS)[0]
            if generate_thermal
            else None
        )
        gas_thermal_processed_roots = set()

        for site_dir in site_dirs:
            site_dir = os.path.abspath(site_dir)
            gas_root = self.get_parent_surface_dir(site_dir)
            print("\nProcessing site folder: {}".format(site_dir))
            print("Using shared gas references from parent surface folder: {}".format(gas_root))

            calc_status = inspect_calculation_directories(
                site_dir,
                ["M", "MO", "MOH", "MOOH"],
                require_relax_convergence=True,
            )
            self.print_status_summary("Surface calculation readiness", calc_status)
            if not all(item.get("ready", False) for item in calc_status.values()):
                print(
                    "Warning: some surface calculations are not ready in {}. "
                    "Continuing with partial OER processing and reporting the missing structures.".format(
                        site_dir
                    )
                )

            gas_status = inspect_calculation_directories(
                gas_root,
                ["H2", "H2O"],
                require_relax_convergence=True,
            )
            self.print_status_summary("Shared gas calculation readiness", gas_status)
            if not all(item.get("ready", False) for item in gas_status.values()):
                print(
                    "Warning: shared gas calculations are not fully ready in {}. "
                    "Continuing with partial OER processing and reporting the missing references.".format(
                        gas_root
                    )
                )

            analyses, all_valid = self.run_post_relaxation_check(
                site_dir, DEFAULT_RELAX_CHECK_DIRS, prefer_contcar=True
            )
            if not all_valid:
                print(
                    "Warning: some structures failed the chemistry check in {}. "
                    "Continuing with partial OER processing and reporting the issues.".format(
                        site_dir
                    )
                )

            if generate_thermal:
                if gas_thermal_args is not None and gas_root not in gas_thermal_processed_roots:
                    self.run_python_script("generate_thermal", gas_thermal_args, cwd=gas_root)
                    gas_thermal_processed_roots.add(gas_root)
                if surface_thermal_args is not None:
                    self.run_python_script("generate_thermal", surface_thermal_args, cwd=site_dir)

            process_args = [
                "--gas-root",
                gas_root,
                "--style",
                selected_style,
                "--no-additional-temperatures",
            ]
            if requested_potentials:
                process_args.extend(
                    ["--potential"] + [str(value) for value in requested_potentials]
                )
            if not self.run_python_script("process", process_args, cwd=site_dir):
                self.record_stage(site_dir, "process_oer", "failed", details={"args": process_args})
                continue

            self.record_stage(site_dir, "process_oer", "completed", details={"args": process_args})
            write_site_report(site_dir)
            print(
                "\nWrote site summary: {}".format(
                    os.path.join(site_dir, "results", "summary.txt")
                )
            )

        parent_groups = {}
        for site_dir in site_dirs:
            parent_groups.setdefault(self.get_parent_surface_dir(site_dir), []).append(site_dir)

        for parent_dir, grouped_site_dirs in parent_groups.items():
            rows = write_site_ranking(parent_dir, grouped_site_dirs, temperature=298.15)
            if rows:
                print(
                    "\nWrote ranking table: {}".format(
                        os.path.join(parent_dir, "oer_reports", "site_ranking_298.15K.tsv")
                    )
                )

    def main_menu(self) -> str:
        return self.ask_choice(
            "Which stage do you want?",
            [
                ("1", "Surface workflow: prepare sites and OER inputs"),
                ("2", "Gas workflow: prepare and submit H2/H2O and their ZPE per surface"),
                ("3", "Process OER and write reports for selected site folders"),
                ("0", "Exit"),
            ],
            default="1",
        )

    def run(self) -> None:
        self.print_intro()

        while True:
            choice = self.main_menu()

            if choice == "1":
                self.stage_surface_workflow()
            elif choice == "2":
                self.stage_gas_workflow()
            elif choice == "3":
                self.stage_process_oer_multi()
            elif choice == "0":
                print("\nExiting OER workflow.")
                return

            if not self.ask_yes_no("Do you want to run another stage?", False):
                print("\nExiting OER workflow.")
                return


def main() -> None:
    WorkflowManager().run()


if __name__ == "__main__":
    main()
