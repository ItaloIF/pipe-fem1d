from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.cases import load_case_manifest


def _batch_summary_path(manifest_path: str | Path) -> Path:
    path = Path(manifest_path).resolve()
    return path.with_name(f"{path.stem}_results.csv")


def _count_batch_outcomes(results: list[dict[str, object]]) -> dict[str, int]:
    counts = {
        "failed": 0,
        "stopped_by_strain_limit": 0,
        "stopped_other": 0,
        "completed": 0,
    }
    for item in results:
        status = (item.get("status") or {}).get("name")
        stop_reason = ((item.get("results") or {}).get("stop") or {}).get("reason")
        if status == "failed":
            counts["failed"] += 1
        elif status == "stopped":
            if stop_reason == "strain_limit":
                counts["stopped_by_strain_limit"] += 1
            else:
                counts["stopped_other"] += 1
        elif status == "completed":
            counts["completed"] += 1
    return counts


def _print_batch_summary(results: list[dict[str, object]], manifest_path: str | Path) -> None:
    status_counts = Counter(item["status"]["name"] for item in results)
    status_summary = ", ".join(
        f"{status}={count}" for status, count in sorted(status_counts.items())
    )
    outcome_counts = _count_batch_outcomes(results)
    any_strain_limit = any(
        ((item.get("analysis") or {}).get("fail_strain") or {}).get("type") is not None
        for item in results
    )
    print(f"Ran {len(results)} cases: {status_summary}.")
    if any_strain_limit:
        print(
            "Outcome counts: "
            f"failed={outcome_counts['failed']}, "
            f"stopped_by_strain_limit={outcome_counts['stopped_by_strain_limit']}, "
            f"completed_without_reaching_limit={outcome_counts['completed']}"
            + (
                f", stopped_other={outcome_counts['stopped_other']}"
                if outcome_counts["stopped_other"]
                else ""
            )
            + "."
        )
    else:
        print(
            "Outcome counts: "
            f"failed={outcome_counts['failed']}, "
            f"completed={outcome_counts['completed']}"
            + (
                f", stopped_other={outcome_counts['stopped_other']}"
                if outcome_counts["stopped_other"]
                else ""
            )
            + "."
        )
    print(f"Summary saved to {_batch_summary_path(manifest_path)}")


def _ground_motion_sort_key(path: Path) -> tuple[float, str]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return (float("inf"), path.name)

    pgv = payload.get("pgv_cm_s")
    try:
        pgv_value = float(pgv)
    except (TypeError, ValueError):
        pgv_value = float("-inf")
    return (-pgv_value, path.name)


def _json_files_in_dir(directory: str | Path, *, label: str) -> list[Path]:
    dir_path = Path(directory).resolve()
    if not dir_path.is_dir():
        raise ValueError(f"{label} directory does not exist: {dir_path}")

    files = [
        path.resolve()
        for path in dir_path.iterdir()
        if path.is_file() and path.suffix.lower() == ".json" and path.name != "catalog.json"
    ]
    if not files:
        raise ValueError(f"{label} directory does not contain any JSON files: {dir_path}")
    if label == "gm":
        files.sort(key=_ground_motion_sort_key)
    else:
        files.sort()
    return files


def _resolve_direct_paths(file_arg: str | None, dir_arg: str | None, *, label: str) -> list[Path]:
    if file_arg and dir_arg:
        raise ValueError(f"Use either --{label}-file or --{label}-dir, not both.")
    if file_arg:
        return [Path(file_arg).resolve()]
    if dir_arg:
        return _json_files_in_dir(dir_arg, label=label)
    raise ValueError(f"Direct mode requires either --{label}-file or --{label}-dir.")


def _ground_motion_path_from_csv_row(row: dict[str, str], source_dir: Path) -> Path:
    json_file = (row.get("json_file") or "").strip()
    if json_file:
        return (source_dir / json_file).resolve()

    gm_id = (row.get("gm_id") or row.get("id") or "").strip()
    if gm_id:
        name = gm_id if gm_id.endswith(".json") else f"{gm_id}.json"
        return (source_dir / name).resolve()

    record_id = (row.get("record_id") or "").strip()
    rotation = (row.get("rotation_deg") or "").strip()
    if record_id.startswith("gm_"):
        name = record_id if record_id.endswith(".json") else f"{record_id}.json"
        return (source_dir / name).resolve()
    if record_id and rotation:
        rotation_deg = int(float(rotation))
        return (source_dir / f"gm_{record_id}_rot{rotation_deg:03d}.json").resolve()

    raise ValueError("CSV row must contain json_file, gm_id, or record_id with rotation_deg.")


def _resolve_gm_csv_paths(csv_arg: str | None, source_dir_arg: str | None) -> list[Path]:
    if not csv_arg and not source_dir_arg:
        return []
    if not csv_arg or not source_dir_arg:
        raise ValueError("Use --gm-csv and --gm-source-dir together.")

    csv_path = Path(csv_arg).resolve()
    source_dir = Path(source_dir_arg).resolve()
    if not csv_path.is_file():
        raise ValueError(f"gm CSV file does not exist: {csv_path}")
    if not source_dir.is_dir():
        raise ValueError(f"gm source directory does not exist: {source_dir}")

    files: list[Path] = []
    seen: set[Path] = set()
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"gm CSV does not contain a header row: {csv_path}")
        for line_number, row in enumerate(reader, start=2):
            try:
                path = _ground_motion_path_from_csv_row(row, source_dir)
            except ValueError as exc:
                raise ValueError(f"{csv_path}:{line_number}: {exc}") from exc
            if not path.is_file():
                raise ValueError(f"{csv_path}:{line_number}: ground-motion JSON not found: {path}")
            if path not in seen:
                files.append(path)
                seen.add(path)

    if not files:
        raise ValueError(f"gm CSV does not contain any ground-motion records: {csv_path}")
    return files


def _shuffle_direct_cases(
    cases: list[object],
    *,
    enabled: bool,
    seed: int | None = None,
) -> list[object]:
    if not enabled or len(cases) <= 1:
        return cases

    shuffled = list(cases)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    return shuffled


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FEM1D analysis from either a manifest or direct ground-motion/pipeline file or directory inputs."
    )
    parser.add_argument("manifest", nargs="?", help="Optional manifest JSON path for batch mode.")
    parser.add_argument("--jobs", type=int, default=1, help="Number of worker processes for batch mode.")
    parser.add_argument("--gm-file", help="Ground-motion metadata JSON file from data/ground_motions.")
    parser.add_argument("--gm-dir", help="Directory of ground-motion metadata JSON files.")
    parser.add_argument("--gm-csv", help="CSV listing ground motions to select from --gm-source-dir.")
    parser.add_argument(
        "--gm-source-dir",
        help="Directory containing full ground-motion metadata JSON files referenced by --gm-csv.",
    )
    parser.add_argument("--pipe-file", help="Pipeline JSON file from data/pipelines.")
    parser.add_argument("--pipe-dir", help="Directory of pipeline JSON files.")
    parser.add_argument(
        "--random",
        action="store_true",
        help="Shuffle the direct-mode case pair order before running. Default behavior stays deterministic.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        help="Optional random seed for --random so the shuffled direct-mode order can be reproduced.",
    )
    parser.add_argument("--case-id", help="Optional explicit case identifier.")
    parser.add_argument("--model-type", default="line_1d", help="Model type to run. Default: line_1d.")
    parser.add_argument("--output-dir", default="out", help="Root directory where analysis outputs will be written.")
    parser.add_argument(
        "--wave-velocity",
        type=float,
        help="Travelling-wave velocity in m/s for direct mode. If omitted, use avs30_mps from the ground-motion file.",
    )
    parser.add_argument("--analysis-dt", type=float, default=0.01, help="Analysis time step in seconds.")
    parser.add_argument("--analysis-config-id", type=int, default=1, help="Analysis configuration identifier.")
    parser.add_argument("--ground-id", type=int, default=1, help="Ground spring catalog identifier.")
    parser.add_argument("--save-recorders", action="store_true", help="Write OpenSees recorder files.")
    parser.add_argument("--save-model", action="store_true", help="Write data/model.pkl for debugging.")
    parser.add_argument(
        "--quiet-opensees",
        action="store_true",
        help="Suppress OpenSees terminal output. By default, no per-case OpenSees log files are written.",
    )
    parser.add_argument(
        "--save-opensees-log",
        action="store_true",
        help="With --quiet-opensees, keep OpenSees output in per-case log files for debugging.",
    )
    parser.add_argument(
        "--discard-opensees-log",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--fail-strain-type",
        help="Optional pipe type to monitor for early stop, e.g. jSS.",
    )
    parser.add_argument(
        "--fail-strain-limit",
        type=float,
        help="Optional absolute strain limit for early stop when --fail-strain-type is set.",
    )
    parser.add_argument(
        "--no-save-max-strain",
        action="store_true",
        help="Disable max-strain collection during the analysis.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip cases whose result JSON already exists and include the existing result in the batch summary.",
    )
    args = parser.parse_args()

    from source.cases import CaseManifest
    from source.runner import build_case_from_files, run_case, run_manifest

    if args.manifest:
        if any((
            args.gm_file,
            args.gm_dir,
            args.gm_csv,
            args.gm_source_dir,
            args.pipe_file,
            args.pipe_dir,
            args.case_id,
            args.random,
            args.random_seed is not None,
        )):
            parser.error("Manifest mode cannot be combined with direct input arguments.")
        if (args.fail_strain_type is None) != (args.fail_strain_limit is None):
            parser.error("Use --fail-strain-type and --fail-strain-limit together.")
        manifest = load_case_manifest(args.manifest)
        if args.fail_strain_type is not None:
            for case in manifest.cases:
                case.fail_strain_type = args.fail_strain_type
                case.fail_strain_limit = args.fail_strain_limit
        if args.save_model:
            for case in manifest.cases:
                case.save_model = True
        if args.quiet_opensees:
            for case in manifest.cases:
                case.quiet_opensees = True
                case.save_opensees_log = False
        if args.save_opensees_log:
            for case in manifest.cases:
                case.save_opensees_log = True
        results = run_manifest(manifest, jobs=args.jobs, skip_existing=args.skip_existing)
        _print_batch_summary(results, manifest.path)
        return

    if (args.fail_strain_type is None) != (args.fail_strain_limit is None):
        parser.error("Use --fail-strain-type and --fail-strain-limit together.")

    try:
        gm_direct_count = sum(value is not None for value in (args.gm_file, args.gm_dir, args.gm_csv))
        if gm_direct_count != 1:
            raise ValueError("Direct mode requires exactly one of --gm-file, --gm-dir, or --gm-csv.")
        if args.gm_csv:
            gm_files = _resolve_gm_csv_paths(args.gm_csv, args.gm_source_dir)
        else:
            if args.gm_source_dir:
                raise ValueError("--gm-source-dir requires --gm-csv.")
            gm_files = _resolve_direct_paths(args.gm_file, args.gm_dir, label="gm")
        pipe_files = _resolve_direct_paths(args.pipe_file, args.pipe_dir, label="pipe")
    except ValueError as exc:
        parser.error(str(exc))

    if args.case_id and (len(gm_files) != 1 or len(pipe_files) != 1):
        parser.error("--case-id can only be used when direct inputs resolve to exactly one case.")
    if not args.random and args.random_seed is not None:
        parser.error("--random-seed requires --random.")

    if len(gm_files) == 1 and len(pipe_files) == 1:
        existing_case = build_case_from_files(
            gm_files[0],
            pipe_files[0],
            case_id=args.case_id,
            model_type=args.model_type,
            output_root=Path(args.output_dir),
            wave_velocity_mps=args.wave_velocity,
            analysis_dt_s=args.analysis_dt,
            analysis_config_id=args.analysis_config_id,
            ground_id=args.ground_id,
            save_recorders=args.save_recorders,
            save_model=args.save_model,
            save_max_strain=not args.no_save_max_strain,
            quiet_opensees=args.quiet_opensees,
            save_opensees_log=args.save_opensees_log,
            fail_strain_type=args.fail_strain_type,
            fail_strain_limit=args.fail_strain_limit,
        )
        result_file = (
            (existing_case.output_root / existing_case.case_id / "result.json")
            if existing_case.save_recorders or existing_case.save_model
            else existing_case.output_root / f"{existing_case.case_id}.json"
        )
        existing_result = None
        if args.skip_existing and result_file.is_file():
            try:
                existing_result = json.loads(result_file.read_text())
            except json.JSONDecodeError:
                existing_result = None
        if existing_result is not None:
            print(f"Skipped existing case {existing_case.case_id}.")
            print(f"Result already exists at {result_file}")
            return
        result = run_case(existing_case)
        print(f"Completed case {result['case_id']} with status {result['status']['name']}.")
        print(f"Result saved to {result['result_file']}")
        if args.quiet_opensees:
            log_file = result["analysis"]["opensees_log_file"]
            if log_file:
                print(f"OpenSees log saved to {log_file}")
            else:
                print("OpenSees output discarded.")
        return

    cases = [
        build_case_from_files(
            gm_file,
            pipe_file,
            model_type=args.model_type,
            output_root=Path(args.output_dir),
            wave_velocity_mps=args.wave_velocity,
            analysis_dt_s=args.analysis_dt,
            analysis_config_id=args.analysis_config_id,
            ground_id=args.ground_id,
            save_recorders=args.save_recorders,
            save_model=args.save_model,
            save_max_strain=not args.no_save_max_strain,
            quiet_opensees=args.quiet_opensees,
            save_opensees_log=args.save_opensees_log,
            fail_strain_type=args.fail_strain_type,
            fail_strain_limit=args.fail_strain_limit,
        )
        for gm_file in gm_files
        for pipe_file in pipe_files
    ]
    cases = _shuffle_direct_cases(cases, enabled=args.random, seed=args.random_seed)
    manifest_path = Path(args.output_dir).resolve() / "direct_cases.json"
    manifest = CaseManifest(path=manifest_path, cases=cases)
    results = run_manifest(manifest, jobs=args.jobs, skip_existing=args.skip_existing)
    _print_batch_summary(results, manifest.path)


if __name__ == "__main__":
    main()
