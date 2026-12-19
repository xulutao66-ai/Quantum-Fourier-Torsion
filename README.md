# Joint design of graph encoders and quantum Fourier readouts for torsion screening

Code and source data for the study prepared for *npj Quantum Information*. See the [figure and table map](REPRODUCIBILITY_MAP.md) for Figs. 1–9, Supplementary Figs. S1–S16 and Tables S1–S8.

## Offline review

Run from the repository root with Python 3.12, without `-O`. Use an empty virtual environment and install `python -m pip install -r requirements.txt`. Versions are from the CPU study and the release checks. The commands below need no database, checkpoints, GPU, quantum hardware or network after installation.

```bash
python verify_release.py
python benchmark_70k/01_data_and_cache/scripts/verify_splits.py
python benchmark_70k/03_src_benchmarks_and_eval/k5_spectrum_audit/check_records.py
python benchmark_70k/03_src_benchmarks_and_eval/k5_spectrum_audit/verify_codebase_qfh_spectrum.py --random-only --no-write
python benchmark_70k/03_src_benchmarks_and_eval/check_study_data.py

# Optional historical plots only
python figures_pipeline/source/draw.py
python figures_pipeline/source/check.py
```

Expect 70,152 scans, zero cross-split overlap, 25 few-shot and 12 frozen control runs, a positive fifth harmonic and a sixth at numerical roundoff. The study check reads portable arrays and seed records in [source_data](benchmark_70k/05_results_and_figures/source_data). It recomputes ensemble errors, the 21 paired contrasts in Table S4, the external intersection and Top-3 results. It also compares timing summaries. These checks use stored predictions. They do not train models or measure latency.

The last two commands reproduce an earlier nine-plot collection with historical numbering and K6 few-shot controls. Use the map for the final paper. See `figures_pipeline/QA.txt`, `figures/`, `svg/` and `preview/` inside that directory. Rendering uses Inkscape if available, otherwise svglib/ReportLab with embedded DejaVu fonts. Typography and decorative shading can differ. PyMuPDF checks embedded fonts and text bounds. Poppler's `pdffonts` adds a second check when installed. Only `check.py --legacy-documents` needs the old main, supplementary and gallery PDF/log pairs in `figures_pipeline/`.

## What is being compared

Six data rotations give a frequency bound of six. The final sequential CNOT ring, local rotations and mean of local Pauli-Z expectations restrict the reachable QFH order to **five**. An order-six term would require flipping all three second-layer encoding qubits together. Back-propagating a local observable through the final ring permits at most two X/Y flips on those wires. The old 24-point preflight tested the maximum over 1–6 and leakage over 7–12. The independent 128-point audit records individual bins 1–8 and the tail through 64. See [spectra and controls](benchmark_70k/05_results_and_figures/rebuttal_suite/k5_spectrum_audit/README_K5_AUDIT.md).

Fig. 3b,c, Fig. S11 and Table S8A pair a **K5 FourierMLP** (18 hidden units, 1,147 head parameters) with the two-scale global and dynamic QFH. Frozen FourierMLP, including Fig. 7, uses K6. Fig. 2 and the matched full-scale continuation retain their original bounded K6 classical controls. Frozen K5 controls and the earlier few-shot K6 comparison are additional records. **No 56k V2 end-to-end K5 run was performed.** Bounded classical K denotes the expansion before tanh. The nonlinear output can have higher harmonics. The 3D projection and residual retain orders 6 and 11. In historical `resource_raw_metrics.json` the two `max_fourier_harmonic_kmax` values count encoding gates. Use `generator_frequency_upper_bound` and the separate reachable-order field in new profiler outputs. The original FFT JSON is preserved. Its historical explanation concerns the number of X/Y flips on encoding wires, not total Pauli-string weight.

## Reproduction with external inputs

See [Data and workflow](DATA_AND_WORKFLOW.md) for official CSV/HDF5 ingestion, optional split reconstruction, training order and artifact dependencies. To rerun the full spectrum and K5 statistics without training, with the companion files restored at the paths in [ZENODO_FILES.csv](ZENODO_FILES.csv), use

```bash
python verify_release.py --companion
python benchmark_70k/03_src_benchmarks_and_eval/k5_spectrum_audit/verify_codebase_qfh_spectrum.py
python benchmark_70k/03_src_benchmarks_and_eval/k5_spectrum_audit/check_records.py --recompute
```

The last command rebuilds the two K5 CSVs and both summary JSONs, including the 5,000-resample comparisons. It checks exact agreement except for timestamps and elapsed time. Platform-specific floating-point differences can affect this strict check.

The companion inventory describes separate local files. No public download or DOI is supplied. Skip this block unless you have those files. The full verifier fails on missing inputs. The spectrum and K5 checks write to scratch space. Use a separate working copy for training and rebuilding reports, which can replace generated summaries. Historical JSON paths describe the study machine layout. Scripts resolve current inputs from the repository tree.

## Attribution

Original code is covered by [MIT](LICENSE). THEMol reference data and derived examples retain the source terms, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [ByteDance-Seed THEMol, pinned release](https://huggingface.co/datasets/ByteDance-Seed/THEMol/tree/e5a26d2e8febc8fa7284abf0dd0e3ca031798e43/TorsionScan) and Liang et al., *THEMol dataset: torsion, Hessian, and energy of molecules*, arXiv:2605.14973 (2026). Split manifests, relative test energies and derived tables document selection, unit conversion and aggregation. The full raw data are excluded. Third-party software, model files and other reference records retain their own terms.
