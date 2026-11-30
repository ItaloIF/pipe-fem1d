# Release scope and provenance

Source: the author's `pipelines` project, extracted for the November 2026 manuscript.
The research material laws, wave loading, solver, and label threshold are retained.
A public synthetic example, Python packaging, documentation, and CI were added.
Ground motions are ordered by descending PGV and ascending filename for ties;
this corrects an existing runner-test mismatch without changing case physics.

Excluded: local database/waveform adapters, real waveform files, utility GIS
converters and inventories, historic output trees, environment directories, and
Git history. The code repository is a methods/example release. The companion Zenodo
archive now contains the complete numerical learning dataset for retraining;
private field observations and historical solver histories remain outside it.

The author-only release-notes directory outside this repository records source
hashes and the complete extraction audit. Public example data have SHA-256
checksums in the companion Zenodo package.
