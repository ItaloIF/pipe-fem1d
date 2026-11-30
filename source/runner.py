from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import openseespy.opensees as ops
from tqdm import tqdm

from source.cases import CaseManifest, SimulationCase
from source.catalog import build_default_pipe_types
from source.configurations import configurations_to_elements, merge_joints_diffs_to_SS
from source.line_models import build_line_model, ground_motion_line_1D, recorder_line_1D
from tools.analysis import analysis_configurations, analysis_variable_dt
from tools.units import cm, m, sec

RESULT_SCHEMA_VERSION = "pipeline_case_result.v2"
STRAIN_SUMMARY_THRESHOLDS = (0.005, 0.010, 0.012, 0.015, 0.020, 0.022)


def _progress_counts() -> dict[str, int]:
    return {
        "failed": 0,
        "stopped_limit": 0,
        "stopped_other": 0,
        "completed": 0,
    }


def _update_progress_counts(counts: dict[str, int], result: dict[str, object]) -> None:
    status = (result.get("status") or {}).get("name")
    stop_reason = ((result.get("results") or {}).get("stop") or {}).get("reason")
    if status == "failed":
        counts["failed"] += 1
    elif status == "stopped":
        if stop_reason == "strain_limit":
            counts["stopped_limit"] += 1
        else:
            counts["stopped_other"] += 1
    elif status == "completed":
        counts["completed"] += 1


def _set_progress_postfix(progress, counts: dict[str, int]) -> None:
    postfix = {
        "failed": counts["failed"],
        "stopped_limit": counts["stopped_limit"],
        "completed": counts["completed"],
    }
    if counts["stopped_other"]:
        postfix["stopped_other"] = counts["stopped_other"]
    progress.set_postfix(postfix)


def _convert_wave_units(wave_array: np.ndarray, wave_unit: str) -> np.ndarray:
    unit = wave_unit.lower()
    if unit == "cm":
        return wave_array * cm
    if unit == "mm":
        return wave_array
    if unit == "m":
        return wave_array * m
    raise ValueError(f"Unsupported wave unit: {wave_unit}")


def _result_path(case: SimulationCase) -> Path:
    if case.save_recorders or case.save_model:
        return case.output_root / case.case_id / "result.json"
    return case.output_root / f"{case.case_id}.json"


def _opensees_log_path(case: SimulationCase) -> Path:
    if case.save_recorders or case.save_model:
        return case.output_root / case.case_id / "opensees.log"
    return case.output_root / f"{case.case_id}.opensees.log"


def _existing_result(case: SimulationCase) -> dict[str, object] | None:
    result_path = _result_path(case)
    if not result_path.is_file():
        return None
    try:
        return json.loads(result_path.read_text())
    except json.JSONDecodeError:
        return None


def _build_model_sequence(case: SimulationCase) -> tuple[list[str], list[float]]:
    if case.model_type != "line_1d":
        raise ValueError(f"Unsupported model_type: {case.model_type}")

    if case.analysis_lengths_m is not None:
        lengths = [float(length_m) * m for length_m in case.analysis_lengths_m]
        return list(case.elements), lengths

    pipes, lengths = configurations_to_elements(
        case.elements,
        element_length=case.element_length_m * m,
        joint_length=case.joint_length_m * m,
    )
    if case.merge_joints_to_ss:
        pipes, lengths = merge_joints_diffs_to_SS(pipes, lengths)
    return pipes, lengths


def _count_values(values: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _length_by_type_m(pipes: list[str], lengths: list[float]) -> dict[str, float]:
    totals: Counter[str] = Counter()
    for pipe, length in zip(pipes, lengths):
        totals[pipe] += float(length) / m
    return {pipe: totals[pipe] for pipe in sorted(totals)}


def _element_metadata_by_id(model: dict[str, Any]) -> dict[int, dict[str, Any]]:
    metadata_by_id = {}
    for metadata_list in model.get("element_metadata", {}).values():
        for item in metadata_list:
            metadata_by_id[int(item["element_id"])] = item
    return metadata_by_id


def _compact_element(element: dict[str, Any] | None) -> dict[str, Any] | None:
    if element is None:
        return None

    keep_keys = (
        "element_id",
        "pipe_type",
        "pipe_index",
        "half",
        "x_mid_m",
        "x_start_m",
        "x_end_m",
        "segment_center_m",
        "segment_x_start_m",
        "segment_x_end_m",
        "length_m",
    )
    return {key: element[key] for key in keep_keys if key in element}


def _enrich_stop_info(stop_info: dict[str, Any] | None, model: dict[str, Any]) -> dict[str, Any] | None:
    if stop_info is None:
        return None

    enriched = {
        key: stop_info.get(key)
        for key in ("reason", "pipe_type", "strain_limit", "element_id", "strain")
        if key in stop_info
    }
    element_id = enriched.get("element_id")
    if element_id is not None:
        element = _element_metadata_by_id(model).get(int(element_id))
        if element is not None:
            enriched["element"] = _compact_element(element)
    return enriched


def _summarize_max_strain(model: dict[str, Any]) -> dict[str, dict[str, Any]]:
    max_strain = model.get("max_strain")
    if not isinstance(max_strain, dict):
        return {}

    summary = {}
    element_metadata = model.get("element_metadata", {})
    for pipe_type, values in sorted(max_strain.items()):
        values = [float(value) for value in values]
        metadata = element_metadata.get(pipe_type, [])
        if not values:
            continue

        max_index = max(range(len(values)), key=values.__getitem__)
        n_values = len(values)
        counts = {
            f"{threshold:.3f}": sum(1 for value in values if value >= threshold)
            for threshold in STRAIN_SUMMARY_THRESHOLDS
        }
        summary[pipe_type] = {
            "count": n_values,
            "max": values[max_index],
            "mean": sum(values) / n_values,
            "max_index": max_index,
            "max_element": _compact_element(metadata[max_index] if max_index < len(metadata) else None),
            "count_ge": counts,
            "fraction_ge": {
                threshold: count / n_values
                for threshold, count in counts.items()
            },
        }
    return summary


def _summarize_model(
    case: SimulationCase,
    pipe_types: dict[str, dict[str, Any]],
    pipes: list[str],
    lengths: list[float],
    model: dict[str, Any],
) -> dict[str, Any]:
    return {
        "analysis_pipe_count": len(pipes),
        "analysis_pipe_counts": _count_values(pipes),
        "truss_element_count": sum(len(element_ids) for element_ids in model.get("elements", {}).values()),
        "truss_element_counts": {
            pipe_type: len(element_ids)
            for pipe_type, element_ids in sorted(model.get("elements", {}).items())
            if element_ids
        },
        "total_length_m": sum(float(length) for length in lengths) / m,
        "length_by_type_m": _length_by_type_m(pipes, lengths),
    }


def _ground_motion_result_info(case: SimulationCase) -> dict[str, Any]:
    return {
        "id": case.metadata.get("gm_id"),
        "record_id": case.metadata.get("record_id"),
        "rotation_deg": case.metadata.get("rotation_deg"),
        "metadata_file": case.metadata.get("gm_file"),
        "wave_file": str(case.wave_file),
        "dt_s": case.wave_dt_s,
        "velocity_mps": case.wave_velocity_mps,
        "velocity_source": case.metadata.get("wave_velocity_source"),
        "avs30_mps": case.metadata.get("avs30_mps", case.metadata.get("vs30_mps")),
    }


def _pipeline_result_info(case: SimulationCase, model_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": case.metadata.get("pipe_id"),
        "metadata_file": case.metadata.get("pipe_file"),
        "diameter_name": case.diameter_name,
        "base_segment_count": case.metadata.get("pipe_n_segments"),
        "base_counts": case.metadata.get("pipe_base_element_counts"),
        "analysis_pipe_count": model_summary["analysis_pipe_count"],
        "analysis_pipe_counts": model_summary["analysis_pipe_counts"],
        "truss_element_count": model_summary["truss_element_count"],
        "truss_element_counts": model_summary["truss_element_counts"],
        "total_length_m": model_summary["total_length_m"],
        "length_by_type_m": model_summary["length_by_type_m"],
    }


def run_case(case: SimulationCase) -> dict[str, object]:
    started_at = time.time()
    wave_array = np.load(case.wave_file)
    wave_array = _convert_wave_units(wave_array.astype(float), case.wave_unit)
    wave_dt = case.wave_dt_s * sec
    wave_vel = case.wave_velocity_mps * m / sec
    tmax = wave_array.size * wave_dt - wave_dt

    pipe_types = build_default_pipe_types(
        diameter_name=case.diameter_name,
        ground_id=case.ground_id,
        element_length_m=case.element_length_m,
        joint_length_m=case.joint_length_m,
    )
    pipes, lengths = _build_model_sequence(case)

    model = build_line_model(
        case.case_id,
        pipe_types,
        pipes,
        lengths,
        output_root=case.output_root,
        create_output_dirs=case.save_recorders or case.save_model,
        save_model=case.save_model,
    )
    opensees_log_file = None
    if case.quiet_opensees:
        if case.save_opensees_log:
            opensees_log_file = _opensees_log_path(case)
            opensees_log_file.parent.mkdir(parents=True, exist_ok=True)
            ops.logFile(str(opensees_log_file), "-append", "-noEcho")
        else:
            ops.logFile(os.devnull, "-noEcho")
    if case.save_recorders:
        recorder_line_1D(model)

    ground_motion_line_1D(model["pipes"], wave_array, wave_dt, wave_vel)
    analysis_configurations(case.analysis_config_id)

    status_code, last_time, stop_info = analysis_variable_dt(
        model=model,
        dt=case.analysis_dt_s * sec,
        tmax=tmax,
        variable_dt=True,
        tqdm_flag=False,
        save_strain=case.save_max_strain,
        fail_strain_type=case.fail_strain_type,
        fail_strain_limit=case.fail_strain_limit,
    )

    if status_code == 1:
        status = "stopped"
    elif status_code == 0:
        status = "completed"
    else:
        status = "failed"

    result_path = _result_path(case)
    model_summary = _summarize_model(case, pipe_types, pipes, lengths, model)
    result = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "case_id": case.case_id,
        "result_file": str(result_path),
        "status": {
            "name": status,
            "code": status_code,
            "last_time_s": last_time,
            "processing_time_s": time.time() - started_at,
        },
        "inputs": {
            "ground_motion": _ground_motion_result_info(case),
            "pipeline": _pipeline_result_info(case, model_summary),
        },
        "analysis": {
            "model_type": case.model_type,
            "config_id": case.analysis_config_id,
            "dt_s": case.analysis_dt_s,
            "tmax_s": tmax,
            "ground_id": case.ground_id,
            "variable_dt": True,
            "save_recorders": case.save_recorders,
            "save_model": case.save_model,
            "quiet_opensees": case.quiet_opensees,
            "save_opensees_log": case.save_opensees_log,
            "opensees_log_file": str(opensees_log_file) if opensees_log_file is not None else None,
            "fail_strain": (
                {
                    "type": case.fail_strain_type,
                    "limit": case.fail_strain_limit,
                }
                if case.fail_strain_type is not None and case.fail_strain_limit is not None
                else None
            ),
        },
        "results": {
            "stop": _enrich_stop_info(stop_info, model),
            "max_strain": _summarize_max_strain(model),
        },
    }

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2))
    return result


def _run_case_payload(case: SimulationCase) -> dict[str, object]:
    return run_case(case)


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).resolve().read_text())


def _default_case_id(gm_meta: dict[str, Any], pipe_meta: dict[str, Any]) -> str:
    gm_id = str(gm_meta.get("gm_id", "ground_motion"))
    pipe_id = str(pipe_meta.get("pipe_id", Path(pipe_meta.get("file", "pipe")).stem))
    return f"{gm_id}__{pipe_id}"


def build_case_from_files(
    gm_file: str | Path,
    pipe_file: str | Path,
    *,
    case_id: str | None = None,
    model_type: str = "line_1d",
    output_root: str | Path = "out",
    wave_velocity_mps: float | None = None,
    analysis_dt_s: float = 0.01,
    analysis_config_id: int = 1,
    ground_id: int = 1,
    save_recorders: bool = False,
    save_model: bool = False,
    save_max_strain: bool = True,
    quiet_opensees: bool = False,
    save_opensees_log: bool = False,
    fail_strain_type: str | None = None,
    fail_strain_limit: float | None = None,
    merge_joints_to_ss: bool = False,
) -> SimulationCase:
    gm_path = Path(gm_file).resolve()
    pipe_path = Path(pipe_file).resolve()
    gm_meta = _load_json(gm_path)
    pipe_meta = _load_json(pipe_path)

    derived = pipe_meta.get("derived", {})
    analysis_elements = derived.get("analysis_elements")
    analysis_lengths_m = derived.get("analysis_lengths_m")
    if not analysis_elements or not analysis_lengths_m:
        raise ValueError(
            f"Pipeline file {pipe_path} does not contain derived.analysis_elements and "
            "derived.analysis_lengths_m."
        )

    resolved_case_id = case_id or _default_case_id(gm_meta, pipe_meta)
    wave_path = gm_path.with_suffix(".npy")
    if not wave_path.is_file():
        raise FileNotFoundError(f"Ground-motion wave file not found beside metadata JSON: {wave_path}")
    output_path = Path(output_root).resolve()
    resolved_wave_velocity = wave_velocity_mps
    if resolved_wave_velocity is None:
        gm_vs30 = gm_meta.get("avs30_mps", gm_meta.get("vs30_mps"))
        if gm_vs30 is None:
            raise ValueError(
                f"Ground-motion file {gm_path} does not contain avs30_mps or vs30_mps. "
                "Pass --wave-velocity explicitly."
            )
        resolved_wave_velocity = float(gm_vs30)

    metadata = {
        "gm_id": gm_meta.get("gm_id"),
        "pipe_id": pipe_meta.get("pipe_id"),
        "gm_file": str(gm_path),
        "pipe_file": str(pipe_path),
        "record_id": gm_meta.get("record_id"),
        "rotation_deg": gm_meta.get("rotation_deg"),
        "avs30_mps": gm_meta.get("avs30_mps", gm_meta.get("vs30_mps")),
        "wave_velocity_source": "gm_file.avs30_mps" if wave_velocity_mps is None else "cli",
        "pipe_base_element_counts": _count_values([str(value) for value in pipe_meta.get("elements", [])]),
        "pipe_n_segments": pipe_meta.get("n_segments"),
        "fail_strain_type": fail_strain_type,
        "fail_strain_limit": fail_strain_limit,
        "save_model": save_model,
    }

    return SimulationCase(
        case_id=resolved_case_id,
        wave_file=wave_path,
        wave_dt_s=float(gm_meta["wave_dt_s"]),
        wave_velocity_mps=float(resolved_wave_velocity),
        elements=[str(value) for value in analysis_elements],
        model_type=model_type,
        diameter_name=str(pipe_meta.get("diameter_name", "50")),
        analysis_dt_s=float(analysis_dt_s),
        element_length_m=float(pipe_meta.get("element_length_m", 5.5)),
        joint_length_m=float(pipe_meta.get("joint_length_m", 0.09)),
        analysis_lengths_m=[float(value) for value in analysis_lengths_m],
        wave_unit=str(gm_meta.get("units", "cm")),
        analysis_config_id=int(analysis_config_id),
        ground_id=int(ground_id),
        merge_joints_to_ss=bool(merge_joints_to_ss),
        save_recorders=bool(save_recorders),
        save_model=bool(save_model),
        save_max_strain=bool(save_max_strain),
        quiet_opensees=bool(quiet_opensees),
        save_opensees_log=bool(save_opensees_log),
        fail_strain_type=fail_strain_type,
        fail_strain_limit=fail_strain_limit,
        output_root=output_path,
        metadata=metadata,
    )


def run_case_from_files(
    gm_file: str | Path,
    pipe_file: str | Path,
    *,
    case_id: str | None = None,
    model_type: str = "line_1d",
    output_root: str | Path = "out",
    wave_velocity_mps: float | None = None,
    analysis_dt_s: float = 0.01,
    analysis_config_id: int = 1,
    ground_id: int = 1,
    save_recorders: bool = False,
    save_model: bool = False,
    save_max_strain: bool = True,
    quiet_opensees: bool = False,
    save_opensees_log: bool = False,
    fail_strain_type: str | None = None,
    fail_strain_limit: float | None = None,
    merge_joints_to_ss: bool = False,
) -> dict[str, object]:
    case = build_case_from_files(
        gm_file,
        pipe_file,
        case_id=case_id,
        model_type=model_type,
        output_root=output_root,
        wave_velocity_mps=wave_velocity_mps,
        analysis_dt_s=analysis_dt_s,
        analysis_config_id=analysis_config_id,
        ground_id=ground_id,
        save_recorders=save_recorders,
        save_model=save_model,
        save_max_strain=save_max_strain,
        quiet_opensees=quiet_opensees,
        save_opensees_log=save_opensees_log,
        fail_strain_type=fail_strain_type,
        fail_strain_limit=fail_strain_limit,
        merge_joints_to_ss=merge_joints_to_ss,
    )
    return run_case(case)


def run_manifest(
    manifest: CaseManifest,
    jobs: int = 1,
    *,
    skip_existing: bool = False,
) -> list[dict[str, object]]:
    total_cases = len(manifest.cases)
    if jobs == 1:
        results = []
        progress_counts = _progress_counts()
        with tqdm(total=total_cases, desc="Cases", disable=total_cases <= 1) as progress:
            for case in manifest.cases:
                result = _existing_result(case) if skip_existing else None
                if result is None:
                    result = run_case(case)
                results.append(result)
                _update_progress_counts(progress_counts, result)
                progress.update(1)
                _set_progress_postfix(progress, progress_counts)
    else:
        results = [None] * total_cases
        progress_counts = _progress_counts()
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            future_to_index = {}
            with tqdm(total=total_cases, desc="Cases", disable=total_cases <= 1) as progress:
                if skip_existing:
                    for index, case in enumerate(manifest.cases):
                        result = _existing_result(case)
                        if result is None:
                            future_to_index[executor.submit(_run_case_payload, case)] = index
                        else:
                            results[index] = result
                            _update_progress_counts(progress_counts, result)
                            progress.update(1)
                    _set_progress_postfix(progress, progress_counts)
                else:
                    future_to_index = {
                        executor.submit(_run_case_payload, case): index
                        for index, case in enumerate(manifest.cases)
                    }

                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    result = future.result()
                    results[index] = result
                    _update_progress_counts(progress_counts, result)
                    progress.update(1)
                    _set_progress_postfix(progress, progress_counts)

    summary_path = manifest.path.with_name(f"{manifest.path.stem}_results.csv")
    summary_rows = []
    for item in results:
        status_info = item.get("status") or {}
        inputs = item.get("inputs") or {}
        gm_info = inputs.get("ground_motion") or {}
        pipe_info = inputs.get("pipeline") or {}
        analysis = item.get("analysis") or {}
        fail_strain = analysis.get("fail_strain") or {}
        results_info = item.get("results") or {}
        max_strain = results_info.get("max_strain") or {}
        stop_info = results_info.get("stop") or {}
        stop_element = stop_info.get("element") or {}
        row = {
            "case_id": item.get("case_id"),
            "result_file": item.get("result_file"),
            "status": status_info.get("name"),
            "status_code": status_info.get("code"),
            "last_time_s": status_info.get("last_time_s"),
            "processing_time_s": status_info.get("processing_time_s"),
            "gm_id": gm_info.get("id"),
            "record_id": gm_info.get("record_id"),
            "rotation_deg": gm_info.get("rotation_deg"),
            "pipe_id": pipe_info.get("id"),
            "diameter_name": pipe_info.get("diameter_name"),
            "analysis_config_id": analysis.get("config_id"),
            "analysis_dt_s": analysis.get("dt_s"),
            "fail_strain_type": fail_strain.get("type"),
            "fail_strain_limit": fail_strain.get("limit"),
            "stop_reason": stop_info.get("reason"),
            "stop_pipe_type": stop_info.get("pipe_type"),
            "stop_element_id": stop_info.get("element_id"),
            "stop_strain": stop_info.get("strain"),
            "stop_x_mid_m": stop_element.get("x_mid_m"),
            "stop_pipe_index": stop_element.get("pipe_index"),
        }
        for strain_key, strain_summary in max_strain.items():
            row[f"max_{strain_key}"] = strain_summary.get("max")
            row[f"mean_{strain_key}"] = strain_summary.get("mean")
            row[f"count_{strain_key}"] = strain_summary.get("count")
        summary_rows.append(row)

    if summary_rows:
        with summary_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    return results
