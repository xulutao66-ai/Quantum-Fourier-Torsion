# Automated Integrity & Verification Report (`checks.md`)

All checks below were executed programmatically against the exported files in `A2_Local_Evidence/`.

- **PASS** — **Split Manifest & Val/Test Disambiguation**: `themol_70k_scaffold_splits_v2.csv` SHA-256 prefix `54dbfc619d5133ad`; train=56,120 / val=7,016 (6,147 groups) / test=7,016 (5,990 groups); pairwise graph & scaffold overlap = 0.
- **PASS** — **Unique Primary Keys (All 15 CSVs)**: 0 duplicate primary keys across all 15 CSV files.
- **PASS** — **Numeric CSV Cell Hygiene (UTF-8, Pure Numbers, Blank Nulls)**: All numeric columns across all 15 CSVs parse cleanly via float() with zero units, zero thousand commas, and zero NaN/Inf tokens (1082 intentional blank cells).
- **PASS** — **Cases Alignment, Point Index Permutation & MAE Recomputation**: 96 rows (4x24), strictly sorted native angles, exact 0..23 point_index permutation, 100% MAE match: id=15011(span=12.87, MLP=2.0706/2.07, DynAmp=1.9578/1.96); id=72018(span=25.81, MLP=2.9313/2.93, DynAmp=2.6605/2.66); id=83115(span=62.79, MLP=5.3282/5.33, DynAmp=4.9579/4.96); id=78942(span=41.49, MLP=6.7918/6.79, DynAmp=6.7673/6.77)
- **PASS** — **Quantum Circuit Gate Count Audit (`circuit_ops.csv`)**: 42 physical gates verified: 6 data RZ (3 on q0,1,2 + 3 on q1,2,3) + 12 var RY + 12 var RZ + 12 sequential ring CNOTs (0->1->2->3->0); depth 20 (gate-level) / 11 (layer-grouped).
- **PASS** — **Head Parameter Audit & ChiralGate 281 vs 273 Reconciliation (`head_params.csv`)**: SymPhysQFHHead=1139, SymPhysQFHHeadDynAmp=1143 (+4), FourierMLPHead=1139, OutputFastKANHead=1129, ImplicitPeriodicFiLMHead=1136, LatentZ4Head=1128, BoundedClassical(global/dynamp)=1141/1143. ChiralGate=281 (gate_net.net.0.weight[8x33]=264, gate_net.net.0.bias[8]=8, gate_net.net.2.weight[1x8]=8, gate_net.net.2.bias[1]=1): the +8 over a plain 32->8->1 MLP with biases (256+8+8+1=273) are the 8 input weights from the concatenated 1-dim `chiral_flag` (`nn.Linear(32+1, 8)` in `heads.py:L43,L51`).
- **PASS** — **Paired Bootstrap CI Bounds & Direction (`paired_ci.csv`)**: All 179 archived paired bootstrap rows satisfy ci95_low <= delta <= ci95_high and 0 <= p_boot <= 1 (negative_delta_better convention).
- **PASS** — **Rounding & Historical Number Conflict Audit**: Few-shot N=500 DynAmp-Classical unrounded diff = 8.8341 - 9.1786 = -0.3445 (rounds to -0.34; displayed 2-dp values 8.83 - 9.18 = -0.35). LegacyAxisGNN 10k exact 3-seed aggregate = 6.9055 (banker's rounding to 3 dp = 6.905 matching Table S1; half-up = 6.906). V2 Classical vs V1 chiral win rate = 63.1% vs V2-QFH 63.2%.
- **PASS** — **Privacy, Relative-Path & Excluded-Artifact Audit**: Zero private absolute user-home paths, zero credentials, zero model weights/DBs/old archives inside `A2_Local_Evidence/`.

## Overall Status: **ALL CHECKS PASSED**
