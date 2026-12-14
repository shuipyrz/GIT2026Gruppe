# Graph Assembly

Build an independent field graph for each Manifest row whose
`validation_status` is `Success`:

```powershell
python -m machine_learning.graph_assembly.assemble_graphs
```

The module reuses `feature_extraction.extract_features` and
`edge_features.extract_edge_features`; each dataset remains a separate graph.
It writes compressed arrays under `output/samples/`, with
`graph_metadata.json` and `graph_assembly_report.csv`.

Each NPZ contains `x` (N x 412), `edge_index` (2 x E), `edge_attr` (E x 6),
`y` (N), and `label_mask` (N). Labels map `L01` through `L10` to integer
classes 0 through 9. `Suggested` and `Confirmed` labels are included;
`Review`, inactive, and blank labels remain graph nodes with `y=-1` and
`label_mask=false`. `graph_metadata.json` records dataset ID, node order,
feature names, inferred field types, label mappings, and an input fingerprint.
The fingerprint covers the validated file, active annotations, model name, and
feature dimensions. Successful unchanged graphs are skipped. Changed inputs
are reassembled. A failed refresh moves any old NPZ out of `samples/` into
`output/stale/`, and records the error in the Manifest and report.

Retry only failed graphs:

```powershell
python -m machine_learning.graph_assembly.assemble_graphs --retry-failed
```

Retry one failed dataset:

```powershell
python -m machine_learning.graph_assembly.assemble_graphs --retry-failed --dataset-id <dataset-id>
```

`--dataset-id <dataset-id>` can also select one dataset directly. Load samples
through `load_graph_sample` in
`machine_learning.graph_assembly.assemble_graphs`.
