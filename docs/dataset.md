# From simulation results to ML inputs

The paper combines explicitly simulated outcomes with inferred no-damage labels
from full-SS screening. The full workflow requires prepared ground-motion
metadata, randomized pipeline configurations, FEM summary CSVs, and record SI.
Those full inputs are not bundled. Do not invent missing simulations as zeros.

1. Prepare displacement arrays (`.npy`) and JSON metadata. The historical
   waveform-processing dependency and record archive are external to this release.
2. Screen every motion on an all-SS pipeline with the 0.022 joint strain limit.
3. Apply motions that reach the limit or fail numerically to the mixed-material
   configurations. Other motion/configuration pairs receive inferred zero labels
   under the paper's screening assumption.
4. Export FEM summaries and run the preserved `scripts/build_ml_dataset.py`.
5. Train with `damage_strict` in the companion ML repository. It removes null
   strict labels and weights inferred zeros by 0.5 during training only.

Inspect every command's arguments before running a large job:

```bash
python scripts/generate_pipelines.py --help
python scripts/run_cases.py --help
python scripts/summarize_pipeline_results.py --help
python scripts/build_ml_dataset.py --help
```

Example builder invocation after obtaining the required complete inputs:

```bash
python scripts/build_ml_dataset.py   --ground-motion-dir data/ground_motions   --pipe-dir data/pipelines_1000   --record-si-csv data/record_si.csv   --fem-summary-dir out   --record-component 00   --output-dir out/ml_dataset_v2 --seed 42
```

The builder expects files matching `strain_*_summary.csv` in
its summary directory; these historical names are retained for compatibility.
Inspect its input validation when using a differently organized study.

Output: `motions.parquet`, `pipes.parquet`, `motion_splits.parquet`,
`fem_outcomes.parquet`, `training_shards/split=*/`, and metadata JSON files.
The writer retains numerical failures as null `damage_strict` rows by default.
This preserves the rectangular motion × pipe table; the ML reader excludes
those rows from the strict training/evaluation population. The legacy
`damage_conservative` column is included for compatibility and is not the
manuscript target. Do not use `--strict-only` with the companion rectangular
pair-grid validator.

Splits are by rotated motion instance, not by earthquake or original record;
related records/orientations can occur across splits. Preserved splits must not
be described as earthquake-disjoint generalization tests.

## Download the complete training dataset

The complete numerical learning dataset is available at
[Zenodo DOI 10.5281/zenodo.24673559](https://doi.org/10.5281/zenodo.24673559).
It contains all 33,996,000 motion–pipeline pairs, including every inferred
no-damage case, with the original features, labels, catalogues, and split
assignments. It is not a sampled subset.

After downloading `pipe-ml-training-data-v0.1.0.zip`, run these commands from
the installed companion `pipe-damage-ml` repository:

```bash
pipe-ml prepare-data --archive /path/to/pipe-ml-training-data-v0.1.0.zip
pipe-ml train --config configs/paper/LGB-3.yaml --name lgb3-full
```

The importer validates the archive and installs it at `data/ml_dataset_v2`,
matching the paper configurations. All simulated and inferred labels are in
the training shards; the separate `fem_outcomes.parquet` table produced by the
builder is unnecessary for retraining and is omitted from the training-only
deposit. Private observations needed for field calibration are not included.
