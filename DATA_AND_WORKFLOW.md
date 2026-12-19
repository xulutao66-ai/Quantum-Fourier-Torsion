# Data and workflow

For offline checks see README.md. The commands below require external inputs. Use a disposable checkout for each long run. Run commands at the root. Full ingestion and profiling use POSIX APIs. Linux or macOS is appropriate for those stages. The recorded host ran macOS 12.7.6 x86_64, Python 3.12.16, PyTorch 2.14.1 and two CPU threads. Set OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS and VECLIB_MAXIMUM_THREADS to 2 before running. Use UTF-8. The lightweight checks are separate from model training.

## Inputs

1. For offline review use the bundled `benchmark_70k/01_data_and_cache/splits/themol_70k_scaffold_splits_v2.csv`. Its companion 200-scan manifest is a stratified subset of test, with 25 scans per chirality × barrier-quartile stratum.
2. For archived model and K5 checks restore the companion files by `restore_path` from `ZENODO_FILES.csv`. Validate with `python verify_release.py --companion`. Use only trusted checkpoints. This mode does not require SQLite.
3. To reconstruct inputs from THEMol use the original pipeline below. The study database is a local intermediate. The official files are `TorsionScan/torsion_dataset.csv` and `torsion_0.h5` through `torsion_49.h5` at revision `e5a26d2e8febc8fa7284abf0dd0e3ca031798e43`. The upstream index covers 4,192,791 scans. `THEMol_Torsion_Master/manifest.py` holds original byte lengths and SHA-256 values. `source.py` requests byte ranges and verifies complete downloads. `chemistry.py` checks mappings and decodes frames. `master.py` builds the SQLite structures and DFT targets. Network access, range support, substantial bandwidth and temporary disk space are required. The builder reserves 15 GB beyond working space.

### Study snapshot

The original pilot ran concurrently after a separate 200-record cache import. The order of worker completion can change SQLite IDs. The builder now looks up the 1,000 official pilot IDs (201–1200) by UUID and source index in `reference/pilot_ids.csv`. IDs 1–200 are reserved. No Stage 7 cache is needed for the indexed cohort. Use a new database, as older partial builds may have different IDs. For a clean database, run

```bash
python THEMol_Torsion_Master/master.py preflight
python THEMol_Torsion_Master/master.py run --limit 100000
python THEMol_Torsion_Master/master.py status
python THEMol_Torsion_Master/master.py verify
```

Resume interrupted official ingestion with `master.py resume --limit 100000`. The limit counts official records. The historical snapshot contained 100,000 index-verified scans plus 100 cache-only records after overlaps. The latter are excluded by the indexed-only filter. The official pilot samples 20 records per shard. Do not extrapolate from the first 100,000 consecutive CSV rows. Matching row IDs and UUIDs is essential. The exact online rebuild has not been validated for this release.

The released initialization restores the 1,371-row `a2_reference` table in rowid order from the study SQLite snapshot instead of recomputing it with the historic Stage 6 environment. `reference/a2_reference.json` includes original source digests and four hex-encoded binary keys. `folds.csv` and the external manifest supply exclusion checks. Only the required external-manifest digest was extracted from the historical model-freeze record. No trainable parameters are initialized from these records.

### Optional split rebuild

With the study database in `THEMol_Torsion_Master/` run

```bash
python benchmark_70k/01_data_and_cache/scripts/build_themol_70k_splits.py
python benchmark_70k/01_data_and_cache/scripts/build_scaffold_splits.py
python benchmark_70k/01_data_and_cache/scripts/fix_scaffold_splits.py
```

These write to `benchmark_70k/06_logs_and_scratch/splits/`. The first script selects indexed, compatible, novel scans without fatal flags and checks protected graphs. The second verifies the cohort digest, identity, non-ring axis and 24 valid points, constructs Bemis–Murcko groups and uses graph keys for acyclic molecules. The last balances whole groups and nested training subsets. Compare the rebuilt v2 CSV with the locked digest in `verify_splits.py`. Model code always reads the locked copy. The input builder checks scan UUIDs, uses native measured radians and multiplies relative kcal/mol by 4.184.

## Training and evaluation order

The shell variables below shorten paths and are also used in the map. Each command can be run separately once its prerequisites exist. For a fresh run start without the companion checkpoints to prevent resuming archived jobs. Keep the original release intact for comparison. Stop on a failed guardrail. A time limit can require resuming the same command before advancing.

```bash
M=benchmark_70k/02_src_models_and_training
E=benchmark_70k/03_src_benchmarks_and_eval
Q=$E/k5_spectrum_audit
python $M/build_feature_cache.py
python $M/train_backbone.py
python $M/run_overnight.py --max-hours 6.5
python $M/run_step4_overnight.py --max-hours 6.5
python $E/run_step5_final_test.py --unseal-test
python $E/run_step6_external.py
python $M/v2_3dlite/run_v2_10k_pilot.py
python $M/v2_3dlite/run_v21_10k_pilot.py
python $M/v2_3dlite/extract_3dlite_full_cache.py --workers 2
python $M/v2_3dlite/run_v2_56k_3seed.py --workers 2
python $E/eval_v2_final_blind_test.py --workers 2
python $M/v2_3dlite_qfh/run_v2_qfh_pipeline.py
python $E/run_phase1_audits.py
python $E/run_phase2_fewshot.py
python $E/run_phase3_fair_controls.py
python $Q/run_k5_audit_all.py --disable-battery-guard
# Optional historical report with K6 few-shot references
python $E/build_rebuttal_master_report.py
python $E/profile_computational_resources.py
```

The 10k V2.1 pilot is the three-conformer validation ablation. It does not feed the principal one-conformer model. Step 5 explicitly opens test data. Step 6 and the profiler require OpenFF Toolkit 0.19.0, Interchange 0.5.5, openff-forcefields 2026.11.0 and OpenMM 8.6.1 from the study's conda-forge environment. Install these in the primary environment. Create the separate worker with `conda env create -p benchmark_70k/.conda_ext -f environment_external.yml`. AIMNet2 needs access to its own model files. Keep the official `torsion_1.h5` under `THEMol_Torsion_Master/.shard/` for Step 6 even if the builder has removed its temporary download. The bundled source data arrays allow analysis without rerunning the external methods. No external model weights are distributed.

To restore shard 1 after ingestion, run `(cd THEMol_Torsion_Master && python -c "from pathlib import Path; from source import Transport; Transport().download('torsion_1.h5', Path('.shard'))")` after creating `THEMol_Torsion_Master/.shard/`. The worker calls `AIMNet2Calculator("aimnet2")`. Its external weights and download mechanism must be available independently. The large runs and external installations have not been tested from scratch in this release.

## K5 prerequisites

Paths below are relative to `benchmark_70k/`. The optional inventory lists the listed binary inputs and archived per-run files. A fresh pipeline generates them as follows.

| Producer | Files | Consumer |
|---|---|---|
| build_feature_cache | `01_data_and_cache/cache/core_2d/themol_70k_features.pt` | Full FFT, training, nested subsets |
| Steps 3–5 | `04_checkpoints/V1_QFH_and_Heads/head_{FourierMLPHead,SymPhysQFHHeadDynAmp}_train_full_s*_best.pt` and `01_data_and_cache/cache/z_cache_step3/` (42), `z_cache_step4/` (43,44) | Frozen K6 and QFH references, frozen train/val latents |
| V2 blind evaluation | `01_data_and_cache/cache/v2_3dlite/cache_3dlite_test_7016.pt` | Stage B FFT |
| QFH pipeline | `04_checkpoints/V2_QFH/GrappaGPS3DLiteQFH_stageB_s*_best.pt` and `01_data_and_cache/cache/v2_qfh_stage_a/` | FFT and historical V2 controls |
| Phase 2 | `04_checkpoints/Rebuttal_Controls/phase2_fewshot_runs/`, 75 JSON/NPZ pairs | Three reference arms × five sizes × five seeds |
| Phase 3 | `04_checkpoints/Rebuttal_Controls/phase3_runs/`, three `v1_z_test_s*.pt`, 12 Exp 2A NPZs, six global QFH weights, bundled `05_results_and_figures/rebuttal_suite/phase3_exp2a_summary.json` | FFT and frozen references |
| Unified K5 runner | `06_logs_and_scratch/k5_spectrum_audit_work/`, 37 JSON/NPZ pairs in `runs/` and 12 frozen best weights in `ckpts/` | Resume, paired statistics and summary regeneration |

`python $Q/run_k5_audit_all.py --disable-battery-guard` can train missing controls. It uses scratch `results/` and checks all twelve identities before skipping Stage 0. Fresh random-only runs cannot qualify. The 37 JSONs also appear under the frozen K5 `per_seed/` for offline checks. Few-shot final weights were not archived. The unified runner supersedes the separate initial K5 scripts. Its optional migration accepts compatible frozen runs only. The cancelled V2 K5 launcher is excluded.

## Deposit preparation for maintainers

`CHECKPOINTS_SHA256_MANIFEST.csv` preserves the original set of 105 PT files, including test latent tensors. Eight have host paths in warm-start metadata. Never upload these originals directly. Run `python prepare_deposit.py STUDY_WORKSPACE NEW_EMPTY_PATH` with the original project root and a destination that does not exist. The tool checks source hashes, copies only listed files, reduces absolute metadata references to filenames and verifies unchanged tensor payloads. The publication digests are in `ZENODO_FILES.csv`. Use `restore_path` as the archive path, including for K5 files relocated from the experimental tree. The optional Stage 7 records and derived files need redistribution and licence review before deposit. Exclude the study database, official HDF5 shards, scratch logs and private backups.
