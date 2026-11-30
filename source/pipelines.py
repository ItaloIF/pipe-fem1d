from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from source.configurations import (
    configurations_to_elements,
    generate_random_pipeline_config,
    merge_joints_diffs_to_SS,
)


@dataclass(slots=True)
class PipelineGenerationSpec:
    count: int
    n_segments: int
    diameter_name: str
    material_dists: dict[str, dict[str, Any]] | None = None
    output_dir: Path = Path("data/pipelines")
    seed: int | None = None
    dataset_prefix: str = "pipe"
    element_length_m: float = 5.5
    joint_length_m: float = 0.09
    full_ss: bool = False


def _pipeline_id(dataset_prefix: str, index: int) -> str:
    return f"{dataset_prefix}_{index + 1:05d}"


def build_pipeline_derivatives(
    elements: list[str],
    element_length_m: float,
    joint_length_m: float,
    merge_joints: bool = True,
) -> dict[str, object]:
    elements_with_joints, lengths_with_joints = configurations_to_elements(
        elements,
        element_length=element_length_m,
        joint_length=joint_length_m,
    )

    if merge_joints:
        analysis_elements, analysis_lengths = merge_joints_diffs_to_SS(
            elements_with_joints,
            lengths_with_joints,
        )
    else:
        analysis_elements, analysis_lengths = elements_with_joints, lengths_with_joints

    return {
        "analysis_elements": analysis_elements,
        "analysis_lengths_m": analysis_lengths,
    }


def generate_pipeline_catalog(spec: PipelineGenerationSpec) -> list[dict[str, Any]]:
    if spec.seed is not None:
        random.seed(spec.seed)
        np.random.seed(spec.seed)

    if spec.material_dists is None and not spec.full_ss:
        raise ValueError("material_dists is required unless full_ss is enabled")

    output_dir = spec.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for index in range(spec.count):
        if spec.full_ss:
            elements = ["SS"] * spec.n_segments
        else:
            elements = generate_random_pipeline_config(spec.material_dists, spec.n_segments, check_valid=True)
        pipe_id = _pipeline_id(spec.dataset_prefix, index)
        derived = build_pipeline_derivatives(
            elements,
            element_length_m=spec.element_length_m,
            joint_length_m=spec.joint_length_m,
            merge_joints=True,
        )
        realized_rates = {
            "SS_rate": elements.count("SS") / spec.n_segments,
            "PE_rate": elements.count("PE") / spec.n_segments,
            "OT_rate": elements.count("OT") / spec.n_segments,
        }
        metadata = {
            "pipe_id": pipe_id,
            "elements": elements,
            "diameter_name": spec.diameter_name,
            "n_segments": spec.n_segments,
            "element_length_m": spec.element_length_m,
            "joint_length_m": spec.joint_length_m,
            "generator_rules": {
                "ss_min_block_size": 3,
                "randomized_block_shuffle": True,
                "full_ss": spec.full_ss,
            },
            "joint_generation": {
                "enabled": True,
                "function": "source.configurations.configurations_to_elements",
                "rules": [
                    "add one joint between each pair of adjacent base segments",
                    "if adjacent materials are equal, use j<material>",
                    "if adjacent materials differ and at least one is PE, use jPE",
                    "otherwise use jOT",
                ],
            },
            "joint_merge": {
                "enabled": True,
                "function": "source.configurations.merge_joints_diffs_to_SS",
                "rules": [
                    "keep SS and jSS explicitly in the analysis sequence",
                    "when SS is next to PE or OT, carry the connecting joint length into the non-SS side",
                    "for consecutive PE or OT regions, split the intermediate joint length between neighbors",
                    "drop non-SS joint labels from the final analysis sequence after their lengths are merged",
                ],
            },
            "derived": derived,
            "realized_material_rates": realized_rates,
            "seed": spec.seed,
            "generated_by": "source.pipelines.generate_pipeline_catalog",
        }
        file_path = output_dir / f"{pipe_id}.json"
        file_path.write_text(json.dumps(metadata, indent=2))
        entries.append(
            {
                "pipe_id": pipe_id,
                "file": file_path.name,
                "n_segments": spec.n_segments,
                "diameter_name": spec.diameter_name,
                "element_length_m": spec.element_length_m,
                "joint_length_m": spec.joint_length_m,
                "realized_material_rates": realized_rates,
                "seed": spec.seed,
            }
        )

    catalog_path = output_dir / "catalog.json"
    catalog_path.write_text(json.dumps({"pipelines": entries}, indent=2))
    return entries
