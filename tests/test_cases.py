import json
from pathlib import Path

from source.cases import load_case_manifest


def test_load_case_manifest_resolves_defaults(tmp_path: Path):
    wave_file = tmp_path / "wave.npy"
    wave_file.write_bytes(b"test")
    manifest_path = tmp_path / "cases.json"
    manifest_path.write_text(
        json.dumps(
            {
                "defaults": {
                    "wave_dt_s": 0.001,
                    "wave_velocity_mps": 175.0,
                    "output_root": "out",
                },
                "cases": [
                    {
                        "case_id": "case_0001",
                        "wave_file": "wave.npy",
                        "elements": ["SS", "PE", "OT"],
                    }
                ],
            }
        )
    )

    manifest = load_case_manifest(manifest_path)

    assert manifest.cases[0].case_id == "case_0001"
    assert manifest.cases[0].wave_file == wave_file.resolve()
    assert manifest.cases[0].elements == ["SS", "PE", "OT"]
    assert manifest.cases[0].quiet_opensees is False
    assert manifest.cases[0].save_opensees_log is False


def test_load_case_manifest_reads_quiet_opensees_default(tmp_path: Path):
    wave_file = tmp_path / "wave.npy"
    wave_file.write_bytes(b"test")
    manifest_path = tmp_path / "cases.json"
    manifest_path.write_text(
        json.dumps(
            {
                "defaults": {
                    "wave_dt_s": 0.001,
                    "wave_velocity_mps": 175.0,
                    "output_root": "out",
                    "quiet_opensees": True,
                    "save_opensees_log": False,
                },
                "cases": [
                    {
                        "case_id": "case_0001",
                        "wave_file": "wave.npy",
                        "elements": ["SS", "PE", "OT"],
                    }
                ],
            }
        )
    )

    manifest = load_case_manifest(manifest_path)

    assert manifest.cases[0].quiet_opensees is True
    assert manifest.cases[0].save_opensees_log is False
