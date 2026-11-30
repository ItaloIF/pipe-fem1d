from __future__ import annotations

import copy
import math

from tools.units import cm, cm3, kgf, m, mm, mm2

STEEL_SECTIONS = {
    "20": {"outer_diameter_mm": 27.2, "thickness_mm": 2.8, "length_m": 5.5},
    "25": {"outer_diameter_mm": 34.0, "thickness_mm": 3.2, "length_m": 5.5},
    "30": {"outer_diameter_mm": 42.7, "thickness_mm": 3.5, "length_m": 5.5},
    "40": {"outer_diameter_mm": 48.6, "thickness_mm": 3.5, "length_m": 5.5},
    "50": {"outer_diameter_mm": 60.5, "thickness_mm": 3.8, "length_m": 5.5},
    "80": {"outer_diameter_mm": 89.1, "thickness_mm": 4.2, "length_m": 5.5},
    "100": {"outer_diameter_mm": 114.3, "thickness_mm": 4.5, "length_m": 5.5},
    "150": {"outer_diameter_mm": 165.2, "thickness_mm": 5.0, "length_m": 5.5},
    "200": {"outer_diameter_mm": 216.3, "thickness_mm": 5.8, "length_m": 5.5},
}

PE_SECTIONS = {
    "30": {"outer_diameter_mm": 42.0, "thickness_mm": 3.9, "length_m": 5.0},
    "50": {"outer_diameter_mm": 60.0, "thickness_mm": 5.5, "length_m": 5.5},
    "75": {"outer_diameter_mm": 89.0, "thickness_mm": 8.1, "length_m": 5.5},
    "100": {"outer_diameter_mm": 114.0, "thickness_mm": 10.4, "length_m": 5.5},
    "150": {"outer_diameter_mm": 165.0, "thickness_mm": 15.0, "length_m": 5.5},
    "200": {"outer_diameter_mm": 216.0, "thickness_mm": 19.7, "length_m": 5.5},
}

GROUND_SPRINGS = {
    1: {
        "k_elastic": 0.6 * kgf / cm3,
        "deformation_yield": 0.3 * cm,
        "description": "Miyajima et al. 1989 - plastic",
    }
}


def _compute_pipeline_section_mm(outer_diameter_mm: float, thickness_mm: float) -> dict[str, float]:
    inner_diameter_mm = outer_diameter_mm - 2 * thickness_mm
    return {
        "outer_diameter_mm": outer_diameter_mm,
        "inner_diameter_mm": inner_diameter_mm,
        "outer_radius_mm": outer_diameter_mm / 2,
        "inner_radius_mm": inner_diameter_mm / 2,
        "thickness_mm": thickness_mm,
        "area_mm2": math.pi * (outer_diameter_mm - thickness_mm) * thickness_mm,
        "moment_of_inertia_mm4": (math.pi / 64) * (outer_diameter_mm**4 - inner_diameter_mm**4),
    }


def get_section_catalog() -> dict[str, dict[str, dict[str, float]]]:
    catalog = {"ST": {}, "PE": {}}
    for name, section in STEEL_SECTIONS.items():
        catalog["ST"][name] = _compute_pipeline_section_mm(
            outer_diameter_mm=section["outer_diameter_mm"],
            thickness_mm=section["thickness_mm"],
        )
    for name, section in PE_SECTIONS.items():
        catalog["PE"][name] = _compute_pipeline_section_mm(
            outer_diameter_mm=section["outer_diameter_mm"],
            thickness_mm=section["thickness_mm"],
        )
    return catalog


def get_ground_spring_data() -> dict[int, dict[str, float]]:
    data = copy.deepcopy(GROUND_SPRINGS)
    for spring in data.values():
        spring["stress_plastic"] = spring["k_elastic"] * spring["deformation_yield"]
    return data


def build_default_pipe_types(
    diameter_name: str = "50",
    ground_id: int = 1,
    element_length_m: float = 5.5,
    joint_length_m: float = 0.09,
) -> dict[str, dict[str, float | str | int]]:
    pipe_types = {
        "SS": {"matID": 101, "groundID": ground_id, "length": element_length_m * m, "pLabel": "Steel", "pColor": "tab:blue"},
        "jSS": {"matID": 102, "groundID": ground_id, "length": joint_length_m * m, "pLabel": "Steel Joint", "pColor": "tab:red"},
        "OT": {"matID": 101, "groundID": ground_id, "length": element_length_m * m, "pLabel": "Other Metal", "pColor": "tab:gray"},
        "jOT": {"matID": 101, "groundID": ground_id, "length": joint_length_m * m, "pLabel": "Metal Joint", "pColor": "tab:orange"},
        "PE": {"matID": 103, "groundID": ground_id, "length": element_length_m * m, "pLabel": "PE", "pColor": "tab:green"},
        "jPE": {"matID": 103, "groundID": ground_id, "length": joint_length_m * m, "pLabel": "PE Joint", "pColor": "tab:brown"},
    }
    return add_geometry_to_pipe_types(pipe_types, diameter_name)


def add_geometry_to_pipe_types(
    pipe_types: dict[str, dict[str, float | str | int]],
    diameter_name: str,
    section_catalog: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict[str, dict[str, float | str | int]]:
    catalog = get_section_catalog() if section_catalog is None else section_catalog
    for pipe_name, pipe_data in pipe_types.items():
        if pipe_name in {"SS", "jSS", "OT", "jOT"}:
            material_key = "ST"
        elif pipe_name in {"PE", "jPE"}:
            material_key = "PE"
        else:
            raise ValueError(f"Unknown pipe type: {pipe_name}")

        geometry = catalog[material_key][str(diameter_name)]
        pipe_data["d_int"] = geometry["inner_diameter_mm"] * mm
        pipe_data["d_ext"] = geometry["outer_diameter_mm"] * mm
        pipe_data["area"] = geometry["area_mm2"] * mm2

    return pipe_types
