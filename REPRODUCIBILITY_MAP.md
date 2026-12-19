# Manuscript evidence map

Numbers follow the inclusion order in main.tex and supplementary.tex. Use the [workflow](DATA_AND_WORKFLOW.md) for prerequisites and execution order. Paths below use these roots.

- Results and source_data under `benchmark_70k/05_results_and_figures/`. Phase JSONs and k5_spectrum_audit live in its rebuttal_suite directory.
- Evidence CSVs under `figures_pipeline/source/evidence/`. Master tables numbered 1–17 under `manuscript/tables_and_figures/csv_tables/` are intermediate exports.
- Model and evaluation scripts under `benchmark_70k/02_src_models_and_training/` and `benchmark_70k/03_src_benchmarks_and_eval/`.

| Main figure (PDF stem) | Numerical sources and code |
|---|---|
| 1 Geometry | profiles.npz, phase1_summary.json, calibration.csv, tables 1 and 11. eval_v2_final_blind_test.py and run_v2_qfh_pipeline.py |
| 2 Readouts | frozen.csv, calibration.csv, phase3_exp2a_summary.json and Step 5 final_test_summary.json. run_phase3_fair_controls.py and run_step5_final_test.py |
| 3 Learning | a uses scaling.csv and table 2. b,c use fewshot_matched.csv, fewshot_k5_summary.json and paired_seed_diffs. run_phase2_fewshot.py supplies the QFH arms and run_k5_audit_all.py supplies FourierMLP K5 |
| 4 Screening | external.csv, top3.csv, profiles.npz and phase1_summary.json. run_step6_external.py and run_phase1_audits.py. Common clean intersection of 138 scans in 126 groups |
| 5 Cost | resources.csv, grid.csv and resource_profile/resource_raw_metrics.json. profile_computational_resources.py |
| 6 Fig1 and Algorithm 1 | Scan 78942 in cases.csv and rbf_78942 in profiles.npz. extract_3dlite_cache.py, models.py and run_phase1_audits.py. Hybrid shortlist 60°, 75°, −165° |
| 7 Motivation | cases.csv and cases_meta.csv, scan 78942. Frozen K6 FourierMLP (60 epochs) and QFH DynAmp (100). E(−60°) minus E(+60°) is +23.23 for DFT, −1.29 and +0.95 kJ/mol for the heads. Structural views require source geometries |
| 8 Fig2 | heads.py, architecture.md and head_params.csv. DynAmp uses 32 inputs, 12 hidden units, 24 rotation angles and a 281-parameter gate |
| 9 Fig3 | heads.py, circuit_ops.csv, circuit_notes.md and spectrum_verification.json. verify_codebase_qfh_spectrum.py checks the quantum base before geometric correction |

| Supplementary figure | Tables and sources |
|---|---|
| S1 Subgroups | S1B. Table 8, Step 5 and V2 blind test summaries |
| S2 Spans | S5A and calibration.csv. Eleven 625-scan bins below the 98th percentile |
| S3 Diagnostics | S5A,B. phase1_summary.json, exp4_macrocycle_and_severe_error and Step 6 part6a_full_test |
| S4 Continuation | S3A. continuation.csv, table 17 and phase3_summary.json, exp2b_v2_fair_continuation |
| S5 Paired | S4A,B. paired_ci.csv and Phase 1 and 3 group bootstrap records. Use the JSONs for all 21 intervals |
| S6 Validation | S3B. Tables 9 and 10, v2_10k_pilot_summary.json, v21_10k_pilot_summary.json and stageA/stageB seed records |
| S7 Controls | S5C and table 3. frozen.csv, Step 5, including the exploratory 10k warm start |
| S8 Bounded | S2. Table 16, phase3_exp2a_summary.json, frozen.csv and calibration.csv |
| S9 Quartiles | S5C. Step 5, table 8 and calibration.csv |
| S10 Profiles | cases.csv and cases_meta.csv. Scans 15011, 72018, 83115 and 78942 |
| S11 FewShot | S8A. Same K5 runs as Fig. 3b,c. S1A and S5B cover Fig. 3a |
| S12 External | S6A,B. external.csv, external_benchmark_summary.json and profiles.npz validity masks. See coverage below |
| S13 Cohorts | S8B. top3.csv, table 13 and Phase 1 material subsets |
| S14 Runtime | S7A. resources.csv and resource_summary.csv |
| S15 Scaling | S7A,B. grid.csv and batch.csv, 30 scans for grid scaling |
| S16 Resources | S7B. resources.csv and resource_raw_metrics.json. Two threads, 15 warm-ups, batch 1, 200 scans except 30 for GFN2-xTB. Estimated energy uses 15 W TDP |

## Reading the study data

Run `python benchmark_70k/03_src_benchmarks_and_eval/check_study_data.py` for the portable checks. To regenerate source_data in a disposable checkout with verified companion inputs, run `python benchmark_70k/03_src_benchmarks_and_eval/export_study_data.py`.

- Read profiles.npz with NumPy and allow_pickle=False. The ids vector follows test rows of the locked split. Angles are in radians and energies in kJ/mol, with 24 native columns. rbf_78942 holds eight raw channels in native order. Match angles by ID. The three seed profiles per system are minimum-aligned. Subtract the minimum again after averaging. This removes any per-seed constant. Archived ensemble arrays retain the original evaluation precision.
- v1 uses 42/43/44 and 25 epochs at full scale. v2 uses 42/123/2026 and 40 epochs. v2_qfh and the V2_Classical_Cont and V2_ClassDyn_Control arrays use the latter seed order after 60 frozen and 12 joint epochs. Active counts are 232,086 for V1, 243,705 for V2 and 244,452 with either dynamic head.
- External arrays follow stratified_test_200_dft3d.csv order. Use test_pos to select targets and each method’s _ok mask for validity. OpenFF Sage on DFT geometries has **199 valid of 200 attempted** in the Step 6 per-seed record and array. Its MAE is 7.5828. The historical external.csv incorrectly counts 200 valid for this row. The graph-drive valid counts are 199/198/199 for MMFF94s/Sage/AIMNet2. S6 uses screening and single-point timings. S7 uses a separate serial profiler.
- Low MAE pools all eligible angle errors within RT at 298.15 K. Table S4 uses first minus second and 5,000 paired group draws with seed 42. A reduction reverses both the sign and interval endpoints. JSD is in bits.
- fewshot_ids.csv lists the exact shared training IDs by size. fewshot_matched.csv has 75 runs across three heads, five sizes and seeds 42/43/44/123/2026, each trained for 100 epochs. Use population SD across the five paired differences. The 5,000-draw K5 bootstrap is an additional analysis.
- Historical fewshot.csv, F4_fewshot_paired.csv, T4A_fewshot.csv, table 15, Phase 2 and the old plotting and table generators retain K6 FourierMLP. They do not reproduce the final K5 comparison or final layouts. No full-scale K5 continuation was run.
- For the four 60-epoch classical frozen heads, run_overnight.py and run_step4_overnight.py specify 0.003. Methods and the old frozen.csv label say 0.002. The separate 60-epoch K5 control uses 0.002. The 100-epoch matched frozen comparison uses grouped rates 0.003/0.01. Original records are preserved.
