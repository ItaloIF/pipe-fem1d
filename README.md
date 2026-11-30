# pipe-fem1d

One-dimensional OpenSeesPy simulation of the axial earthquake response of buried,
mixed-material gas pipelines. Companion to **Earthquake Damage Prediction for
Screw-Jointed Steel Gas Pipelines Using One-Dimensional Finite Element Simulation,
Machine Learning, and Actual Damage Data**.

This compact release preserves the research solver, material laws, traveling-wave
loading, strain-based stopping rule, and dataset builder. Two synthetic examples
run without measured waveforms or private utility data. The companion
[pipe-damage-ml](https://github.com/italoif/pipe-damage-ml) repository trains
classifiers and calibrates their probabilities to damage rates. That GitHub URL
is a proposed publication destination until the repository is created.

## Quick start

Python 3.10 or newer; validation used Python 3.12 on Linux. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/run_cases.py examples/synthetic/cases.json
python -m pytest -q
```

`small` should complete without reaching the damage threshold; `large` should
stop when an SS joint reaches an absolute axial strain of 0.022. Both are
artificial waveforms, not historical earthquake records. Results are written to
`examples/synthetic/results/` and `examples/synthetic/cases_results.csv`.

Generate another copy in a new directory with:

```bash
python scripts/make_example.py --output out/my-example
python scripts/run_cases.py out/my-example/cases.json
```

The examples use 90 steel segments, 5.5 m each, and 89 joints of 0.09 m
(total 503.01 m; nominal reference length in the probability model is 0.5 km).
Use `SS`, `PE`, and `OT` in a manifest's `elements` list for mixed-material cases.
`jSS` denotes an explicitly modeled screw joint, inserted by model assembly.

## Inputs and results

A manifest contains `defaults` plus a `cases` list. Waveform and output paths
are relative to the manifest. Each displacement array is a one-dimensional
NumPy `.npy` array; specify its sampling interval, units, and propagation speed.
The example also supplies CSV versions for inspection.

| Input | Meaning | Unit |
|---|---|---|
| `wave_file` | Ground displacement history, not acceleration | Set by `wave_unit` |
| `wave_dt_s` | Displacement sampling interval | s |
| `wave_velocity_mps` | Apparent axial propagation velocity | m/s |
| `analysis_dt_s` | Initial solver time step | s |
| `diameter_name` | Nominal section name; paper uses `50` | nominal mm |
| `fail_strain_type` / `fail_strain_limit` | Paper setting: `jSS` / `0.022` | dimensionless |

Result JSON files contain input settings, model details, convergence status,
maximum strains, and stopping reason. Interpret them with the strict paper policy:

- `completed`: damage label 0.
- `stopped` with `results.stop.reason == "strain_limit"`: damage label 1.
- Numerical failure or another incomplete outcome: no strict label; do not treat it as physical damage.

`--skip-existing` deliberately reuses existing results; omit it after changing inputs.
See [the numerical model](docs/model.md) and [the dataset workflow](docs/dataset.md).

## Layout

| Directory | Contents |
|---|---|
| `source/` | Cases, material catalogs, pipeline generation, assembly, and runner |
| `tools/` | Material and soil laws, units, wave delays, and adaptive solver |
| `scripts/` | Runnable simulation, generation, plotting, and dataset utilities |
| `examples/synthetic/` | Two public displacement histories and a manifest |
| `tests/` | Independent configuration and runner checks |

## Data, citation, and license

The complete numerical machine-learning dataset is archived on Zenodo:
**[10.5281/zenodo.24673559](https://doi.org/10.5281/zenodo.24673559)**.
It contains all 33,996,000 motion–pipeline pairs, including 32,673,000 inferred
no-damage cases, together with input features, labels, catalogues, and the
original training/validation/test assignments. Excluding 20,247 numerical
failures with null strict labels leaves 33,975,753 eligible learning pairs.

The training-only archive supports classifier retraining without rerunning FEM.
It does not include pretrained models, calibration artifacts, synthetic simulation
examples, raw waveforms, or private field observations. The synthetic simulation
inputs are bundled in this repository under `examples/synthetic/`.
Historical per-step response histories and detailed CSV summaries are not bundled.
Measured waveform preprocessing and the original local `tkcore` database adapter
are outside this minimal code release.
Obtain original K-NET/KiK-net records from [NIED](https://www.kyoshin.bosai.go.jp/)
and cite [NIED K-NET, KiK-net](https://doi.org/10.17598/NIED.0004).

Additional simulation data and restricted network/damage data may be requested
from [the corresponding author](mailto:24wd6301@student.gs.chiba-u.jp), subject
to availability and data-owner permission. No private network geometries or
observed damage locations are included.

Code: [MIT](LICENSE). Example data: [CC BY 4.0](DATA_LICENSE.txt).
`CITATION.cff` is a draft using the account handle; update all author metadata and
the article/release DOI before publication. See [release notes](docs/release.md).

For the direct dependency versions used in local validation, see
`requirements-tested.txt`. Install with `pip install -c requirements-tested.txt -e ".[dev]"`
when matching that Python 3.12/Linux environment. The normal install above resolves
compatible versions; the full original research environment is not bundled.
