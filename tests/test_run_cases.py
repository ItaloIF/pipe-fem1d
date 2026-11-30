from pathlib import Path

import pytest

from scripts.run_cases import (
    _count_batch_outcomes,
    _json_files_in_dir,
    _resolve_direct_paths,
    _resolve_gm_csv_paths,
    _shuffle_direct_cases,
)


def test_json_files_in_dir_excludes_catalog_and_sorts(tmp_path: Path):
    (tmp_path / "catalog.json").write_text("{}")
    second = tmp_path / "b_case.json"
    first = tmp_path / "a_case.json"
    second.write_text("{}")
    first.write_text("{}")

    files = _json_files_in_dir(tmp_path, label="gm")

    assert files == [first.resolve(), second.resolve()]


def test_ground_motion_dir_sorts_by_pgv_descending(tmp_path: Path):
    low = tmp_path / "low.json"
    high = tmp_path / "high.json"
    missing = tmp_path / "missing.json"
    low.write_text('{"pgv_cm_s": 2.5}')
    high.write_text('{"pgv_cm_s": 8.0}')
    missing.write_text("{}")

    files = _json_files_in_dir(tmp_path, label="gm")

    assert files == [high.resolve(), low.resolve(), missing.resolve()]


def test_json_files_in_dir_requires_json_files(tmp_path: Path):
    with pytest.raises(ValueError, match="does not contain any JSON files"):
        _json_files_in_dir(tmp_path, label="pipe")


def test_resolve_direct_paths_requires_exactly_one_source(tmp_path: Path):
    input_file = tmp_path / "single.json"
    input_file.write_text("{}")

    with pytest.raises(ValueError, match="either --gm-file or --gm-dir, not both"):
        _resolve_direct_paths(str(input_file), str(tmp_path), label="gm")

    with pytest.raises(ValueError, match="requires either --pipe-file or --pipe-dir"):
        _resolve_direct_paths(None, None, label="pipe")

    assert _resolve_direct_paths(str(input_file), None, label="gm") == [input_file.resolve()]


def test_resolve_gm_csv_paths_uses_json_file_column(tmp_path: Path):
    source_dir = tmp_path / "ground_motions"
    source_dir.mkdir()
    first = source_dir / "gm_a_rot000.json"
    second = source_dir / "gm_b_rot030.json"
    first.write_text("{}")
    second.write_text("{}")
    csv_path = tmp_path / "records.csv"
    csv_path.write_text(
        "gm_id,record_id,rotation_deg,json_file\n"
        "ignored,ignored,0,gm_b_rot030.json\n"
        "ignored,ignored,0,gm_a_rot000.json\n"
    )

    files = _resolve_gm_csv_paths(str(csv_path), str(source_dir))

    assert files == [second.resolve(), first.resolve()]


def test_resolve_gm_csv_paths_uses_gm_id_column(tmp_path: Path):
    source_dir = tmp_path / "ground_motions"
    source_dir.mkdir()
    gm_file = source_dir / "gm_example_rot060.json"
    gm_file.write_text("{}")
    csv_path = tmp_path / "records.csv"
    csv_path.write_text("gm_id\n" "gm_example_rot060\n")

    files = _resolve_gm_csv_paths(str(csv_path), str(source_dir))

    assert files == [gm_file.resolve()]


def test_count_batch_outcomes_distinguishes_strain_limit_stops():
    results = [
        {"status": {"name": "failed"}, "results": {"stop": None}},
        {"status": {"name": "completed"}, "results": {"stop": None}},
        {"status": {"name": "stopped"}, "results": {"stop": {"reason": "strain_limit"}}},
        {"status": {"name": "stopped"}, "results": {"stop": {"reason": "manual"}}},
    ]

    counts = _count_batch_outcomes(results)

    assert counts == {
        "failed": 1,
        "stopped_by_strain_limit": 1,
        "stopped_other": 1,
        "completed": 1,
    }


def test_shuffle_direct_cases_keeps_default_order():
    cases = ["a", "b", "c", "d"]

    shuffled = _shuffle_direct_cases(cases, enabled=False)

    assert shuffled == cases


def test_shuffle_direct_cases_uses_seeded_random_order():
    cases = ["a", "b", "c", "d", "e"]

    shuffled = _shuffle_direct_cases(cases, enabled=True, seed=7)

    assert shuffled == ["e", "a", "d", "b", "c"]
    assert sorted(shuffled) == sorted(cases)
