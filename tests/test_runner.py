import json
from pathlib import Path

import numpy as np

from source.runner import build_case_from_files


def test_build_case_uses_wave_file_beside_ground_motion_json(tmp_path: Path):
    gm_file = tmp_path / "gm_example_rot000.json"
    wave_file = tmp_path / "gm_example_rot000.npy"
    wrong_wave_file = tmp_path / "wrong.npy"
    pipe_file = tmp_path / "pipe_00001.json"

    np.save(wave_file, np.array([0.0, 1.0]))
    np.save(wrong_wave_file, np.array([9.0]))
    gm_file.write_text(
        json.dumps(
            {
                "gm_id": "gm_example_rot000",
                "wave_file": str(wrong_wave_file),
                "wave_dt_s": 0.01,
                "units": "cm",
                "avs30_mps": 200.0,
            }
        )
    )
    pipe_file.write_text(
        json.dumps(
            {
                "pipe_id": "pipe_00001",
                "derived": {
                    "analysis_elements": ["SS"],
                    "analysis_lengths_m": [5.5],
                },
            }
        )
    )

    case = build_case_from_files(gm_file, pipe_file)

    assert case.wave_file == wave_file.resolve()
