from __future__ import annotations

import numpy as np
import openseespy.opensees as ops

from source.catalog import get_ground_spring_data
from tools.units import IDSpringBase


def get_spring_data() -> dict[int, dict[str, float]]:
    return get_ground_spring_data()


def _make_spring_material(spring_id: int, ground_id: int, diameter: float, length: float) -> None:
    data = get_ground_spring_data()
    if ground_id not in data:
        raise ValueError(f"Ground ID not implemented yet: {ground_id}")

    epsy = data[ground_id]["deformation_yield"]
    e_elastic = data[ground_id]["k_elastic"] * np.pi * diameter * length
    ops.uniaxialMaterial("ElasticPP", spring_id, e_elastic, epsy, -epsy)


def define_ground_spring_materials(pipe_types: dict[str, dict[str, float | int]]) -> None:
    for pipe_data in pipe_types.values():
        if "springID" not in pipe_data:
            continue
        _make_spring_material(
            spring_id=int(pipe_data["springID"]),
            ground_id=int(pipe_data["groundID"]),
            diameter=float(pipe_data["d_ext"]),
            length=float(pipe_data["length"]),
        )


def define_ground_springs_for_sequence(
    pipes: list[str],
    pipe_types: dict[str, dict[str, float | int]],
    lengths: list[float],
) -> list[int]:
    cache: dict[tuple[int, float, float], int] = {}
    spring_ids: list[int] = []

    for pipe_name, length in zip(pipes, lengths):
        pipe_data = pipe_types[pipe_name]
        key = (int(pipe_data["groundID"]), float(pipe_data["d_ext"]), float(length))
        if key not in cache:
            spring_id = IDSpringBase + len(cache) + 1
            _make_spring_material(spring_id, key[0], key[1], key[2])
            cache[key] = spring_id
        spring_ids.append(cache[key])

    return spring_ids


def define_ground_spring_by_length(lengths, diameter, groundID=1):
    spring_ids = {}
    for length in lengths:
        key = (int(groundID), float(diameter), float(length))
        if key not in spring_ids:
            spring_id = IDSpringBase + len(spring_ids) + 1
            _make_spring_material(spring_id, int(groundID), float(diameter), float(length))
            spring_ids[key] = spring_id
    return {key[2]: value for key, value in spring_ids.items()}


def make_springs(pipe_types: dict[str, dict[str, float | int]]) -> None:
    define_ground_spring_materials(pipe_types)
