from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SimulationCase:
    case_id: str
    wave_file: Path
    wave_dt_s: float
    wave_velocity_mps: float
    elements: list[str]
    model_type: str = "line_1d"
    diameter_name: str = "50"
    analysis_dt_s: float = 0.01
    element_length_m: float = 5.5
    joint_length_m: float = 0.09
    analysis_lengths_m: list[float] | None = None
    wave_unit: str = "cm"
    analysis_config_id: int = 1
    ground_id: int = 1
    merge_joints_to_ss: bool = True
    save_recorders: bool = False
    save_model: bool = False
    save_max_strain: bool = True
    quiet_opensees: bool = False
    save_opensees_log: bool = False
    fail_strain_type: str | None = None
    fail_strain_limit: float | None = None
    output_root: Path = Path("out")
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CaseManifest:
    path: Path
    cases: list[SimulationCase]


def _merge_defaults(defaults: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    merged = dict(defaults)
    merged.update(item)
    return merged


def _normalize_elements(raw_elements: Any) -> list[str]:
    if isinstance(raw_elements, list):
        return [str(value) for value in raw_elements]
    if isinstance(raw_elements, str):
        if "," in raw_elements:
            return [value.strip() for value in raw_elements.split(",") if value.strip()]
        return [value.strip() for value in raw_elements.split() if value.strip()]
    raise TypeError("elements must be a list[str] or a comma/space-separated string")


def _normalize_lengths(raw_lengths: Any) -> list[float] | None:
    if raw_lengths is None:
        return None
    if isinstance(raw_lengths, list):
        return [float(value) for value in raw_lengths]
    raise TypeError("analysis_lengths_m must be a list[float]")


def load_case_manifest(path: str | Path) -> CaseManifest:
    manifest_path = Path(path).resolve()
    payload = json.loads(manifest_path.read_text())
    defaults = payload.get("defaults", {})
    cases: list[SimulationCase] = []

    for item in payload.get("cases", []):
        data = _merge_defaults(defaults, item)
        wave_file = (manifest_path.parent / data["wave_file"]).resolve()
        output_root = (manifest_path.parent / data.get("output_root", "out")).resolve()
        case = SimulationCase(
            case_id=str(data["case_id"]),
            wave_file=wave_file,
            wave_dt_s=float(data["wave_dt_s"]),
            wave_velocity_mps=float(data["wave_velocity_mps"]),
            elements=_normalize_elements(data["elements"]),
            model_type=str(data.get("model_type", "line_1d")),
            diameter_name=str(data.get("diameter_name", "50")),
            analysis_dt_s=float(data.get("analysis_dt_s", 0.01)),
            element_length_m=float(data.get("element_length_m", 5.5)),
            joint_length_m=float(data.get("joint_length_m", 0.09)),
            analysis_lengths_m=_normalize_lengths(data.get("analysis_lengths_m")),
            wave_unit=str(data.get("wave_unit", "cm")),
            analysis_config_id=int(data.get("analysis_config_id", 1)),
            ground_id=int(data.get("ground_id", 1)),
            merge_joints_to_ss=bool(data.get("merge_joints_to_ss", True)),
            save_recorders=bool(data.get("save_recorders", False)),
            save_model=bool(data.get("save_model", False)),
            save_max_strain=bool(data.get("save_max_strain", True)),
            quiet_opensees=bool(data.get("quiet_opensees", False)),
            save_opensees_log=bool(data.get("save_opensees_log", False)),
            fail_strain_type=str(data["fail_strain_type"]) if data.get("fail_strain_type") is not None else None,
            fail_strain_limit=float(data["fail_strain_limit"]) if data.get("fail_strain_limit") is not None else None,
            output_root=output_root,
            metadata=dict(data.get("metadata", {})),
        )
        cases.append(case)

    return CaseManifest(path=manifest_path, cases=cases)
