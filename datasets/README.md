# Datasets

Datasets are grouped first by the controlled robot and then by lifecycle. The
directory name describes the data contract, not the model that happens to
consume it.

| Area | Meaning |
|---|---|
| `raw/` | Immutable simulator or human-operated captures. |
| `reference/` | Small canonical trajectories used for replay and validation. |
| `curated/` | Versioned, training-ready releases and their inspection samples. |
| `work/` | Regenerable local intermediate outputs; ignored by Git. |

Currently published data is under
[`mathscavator9000`](mathscavator9000/README.md). Add another robot directory
only when its policy controls that robot. A scene containing multiple machines
is still a single-robot dataset when actions and labels target only one robot.

Each curated release includes a `manifest.json` describing provenance, schema,
splits, selection gates, consumers, checksums, licensing status, and artifact
distribution. Inspection samples preserve the schema but are not substitutes
for complete training data.
