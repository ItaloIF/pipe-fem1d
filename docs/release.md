# Release scope and provenance

Source: the author's `pipelines` project, extracted for the November 2026 manuscript.
The research material laws, wave loading, solver, and label threshold are retained.
A public synthetic example, Python packaging, documentation, and CI were added.
Ground motions are ordered by descending PGV and ascending filename for ties;
this corrects an existing runner-test mismatch without changing case physics.

Excluded: local database/waveform adapters, real waveform files, utility GIS
converters and inventories, historic output trees, environment directories, and
Git history. The code repository is a methods/example release. The companion
[Zenodo archive](https://doi.org/10.5281/zenodo.24673559) contains the complete
numerical learning dataset for retraining, including all inferred no-damage
cases. The deposit is training data only: private field observations, saved
models, calibration artifacts, simulation examples, and historical solver
histories remain outside it.

The author-only release-notes directory outside this repository records source
hashes and the complete extraction audit. This repository's source and bundled
example checksums are listed in `SOURCE_SHA256SUMS.txt`; the Zenodo package has
its own checksums for the training dataset and accompanying documentation.
