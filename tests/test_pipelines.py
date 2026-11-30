import json

from source.pipelines import PipelineGenerationSpec, generate_pipeline_catalog


def test_generate_pipeline_catalog_full_ss(tmp_path):
    entries = generate_pipeline_catalog(
        PipelineGenerationSpec(
            count=1,
            n_segments=6,
            diameter_name="50",
            material_dists=None,
            output_dir=tmp_path,
            dataset_prefix="full_ss",
            full_ss=True,
        )
    )

    assert len(entries) == 1
    assert entries[0]["pipe_id"] == "full_ss_00001"
    assert entries[0]["realized_material_rates"] == {
        "SS_rate": 1.0,
        "PE_rate": 0.0,
        "OT_rate": 0.0,
    }

    payload = json.loads((tmp_path / "full_ss_00001.json").read_text())
    assert payload["elements"] == ["SS"] * 6
    assert payload["generator_rules"]["full_ss"] is True

    catalog = json.loads((tmp_path / "catalog.json").read_text())
    assert catalog["pipelines"][0]["pipe_id"] == "full_ss_00001"
