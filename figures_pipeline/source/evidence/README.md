# Historical figure evidence

The numerical exports here support the nine archived panels in `draw.py`. See [the map](../../../REPRODUCIBILITY_MAP.md) for current manuscript numbers. Historical table and figure labels in the exports identify their sources.

- `manifest.csv` records origins and hashes. Source line numbers refer to the archived run. Use function names when lines have moved.
- `architecture.md`, `circuit_notes.md`, `circuit_ops.csv` and `head_params.csv` document the circuit and readouts. Reflection-odd terms of the quantum base have sine orders 1–5. The generator bound is six.
- `cases.csv` and `cases_meta.csv` contain four native-angle examples including scan 78942. The diagram and molecule in `example/` are illustrative.
- `export_evidence.py` requires the companion files and writes reconstructed exports to scratch space. No prediction or training is run. `checks.md` records historical checks.
