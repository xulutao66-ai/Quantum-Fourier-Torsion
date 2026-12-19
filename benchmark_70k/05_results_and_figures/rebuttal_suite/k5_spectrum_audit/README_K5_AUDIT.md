# Exact Harmonic Cutoff Audit ($k_{\max} = 5$) and Matched Classical Controls

## 1. Summary of Finding

The 4-qubit, 2-layer data-reuploading quantum Fourier head (`SymPhysQFHHead`, `SymPhysQFHHeadSingleScalar`, and `SymPhysQFHHeadDynAmp`) encodes the torsion angle $\phi$ via six $R_Z(\phi)$ data gates (three in Layer 1 on $\{q_0, q_1, q_2\}$ and three in Layer 2 on $\{q_1, q_2, q_3\}$), yielding a **generator frequency upper bound of 6**.

However, because Layer 2 is followed by a single sequential ring-CNOT cascade ($q_0 \to q_1 \to q_2 \to q_3 \to q_0$), single-qubit $R_Z/R_Y$ rotations, and the single-body observable $\hat{O} = \frac{1}{4}\sum_{q=0}^{3} Z_q$, no term in $U_{\mathrm{tail}}^\dagger \hat{O} U_{\mathrm{tail}}$ flips all three qubits $\{q_1, q_2, q_3\}$ simultaneously (a weight-3 $X/Y$ operator is required to couple $|000\rangle \leftrightarrow |111\rangle$). Consequently, the $k = 6$ Fourier coefficient vanishes **identically** for all variational parameters, and the **exact reachable harmonic order is $k_{\max} = 5$**.

### Why the Original Preflight Checks Did Not Flag $k = 6$
All three original preflight checks (`verify_qfh_spectrum_and_gradients` in `heads.py`, `verify_model_axis_and_fft` in `rebuttal_models.py`, and `verify_qfh_fft_and_axis_symmetry` in `model_3dlite_qfh.py`) asserted only:
1. $\max_{k \in \{1,\dots,6\}} |c_k| > 10^{-4}$ (aggregate slice `fft_mag[:, 1:7].max()`), and
2. $\max_{k \in \{7,\dots,12\}} |c_k| < 10^{-5}$.

Because $k \in \{1,\dots,5\}$ carry $\mathcal{O}(10^{-2}\text{--}10^{-1})$ amplitude, the aggregate slice always passed without enforcing a per-harmonic lower bound on $k = 6$.

---

## 2. 128-Point Uniform-Grid FFT Verification (`spectrum_verification.json`)

Evaluated directly on the repository's real QFH implementations using 128-point uniform-grid `rfft` magnitudes normalized by $1/128$ (in `complex64` and promoted `complex128` statevector precision; wrapper equivalence max diff `1.033e-06`).

### 2.1 Random Parameters (100 random latent vectors $\mathbf{z}_m$)

| Circuit Module | Precision | `k=1` | `k=2` | `k=3` | `k=4` | `k=5` | `k=6` | `k=7` | `k=8` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SymPhysQFHHead` | `complex64` | `1.08e-01` | `4.19e-02` | `1.88e-02` | `6.33e-02` | `2.92e-02` | `2.47e-08` | `3.05e-08` | `2.61e-08` |
| `SymPhysQFHHead` | `complex128` | `1.08e-01` | `4.19e-02` | `1.88e-02` | `6.33e-02` | `2.92e-02` | **`6.37e-17`** | `5.59e-17` | `5.37e-17` |
| `SymPhysQFHHeadSingleScalar` | `complex64` | `1.08e-01` | `4.19e-02` | `1.88e-02` | `6.33e-02` | `2.92e-02` | `2.47e-08` | `3.05e-08` | `2.61e-08` |
| `SymPhysQFHHeadSingleScalar` | `complex128` | `1.08e-01` | `4.19e-02` | `1.88e-02` | `6.33e-02` | `2.92e-02` | **`6.37e-17`** | `5.59e-17` | `5.37e-17` |
| `SymPhysQFHHeadDynAmp` | `complex64` | `5.03e-02` | `2.68e-02` | `2.81e-02` | `3.55e-02` | `1.57e-02` | `3.57e-08` | `3.75e-08` | `3.78e-08` |
| `SymPhysQFHHeadDynAmp` | `complex128` | `5.03e-02` | `2.68e-02` | `2.81e-02` | `3.55e-02` | `1.57e-02` | **`7.86e-17`** | `5.29e-17` | `7.84e-17` |

### 2.2 Locked Trained Checkpoints (first 64 held-out test molecules)

All 12 locked quantum checkpoints (`V1_SymPhysQFHHeadDynAmp` s42/43/44, `V1_SymPhysQFH_2Scalar_100ep` s42/43/44, `V1_SymPhysQFH_1Scalar_100ep` s42/43/44, and `V2_QFH_DynAmp_StageB` s42/123/2026) satisfy the exact same cutoff:
- $k = 5$ max amplitude: `7.59e-03` to `4.32e-02` (clearly non-zero).
- $k = 6$ max amplitude in `complex64`: `7.05e-09` to `1.54e-08` (float32 rounding floor).
- $k = 6$ max amplitude in `complex128`: **`1.16e-17` to `2.77e-17`** (floating-point roundoff).

Independent checkpoint-free verification can be run directly from the repository root:
```bash
python3 benchmark_70k/03_src_benchmarks_and_eval/k5_spectrum_audit/verify_codebase_qfh_spectrum.py --random-only --no-write
```

---

For bounded heads K denotes the Fourier expansion before tanh. The final nonlinear response can have higher harmonics. The 60-epoch K5 and K6 FourierMLP learning rates differ.

## 3. Matched $k_{\max} = 5$ Classical Controls on Frozen 56k V1 Representations

Source files: `frozen_v1_k5_summary.csv`, `frozen_v1_k5_summary.json`. All metrics evaluated on the full held-out blind test set (`n = 7,016`, 3 seeds `42/43/44`, mean $\pm$ SD). Parameter counts are matched within $\pm 15$ of the original `1,139–1,143` budget (`k5_control_heads.py`).

| Head Arm | $k_{\max}$ | Params | Schedule | Curve MAE (kJ/mol) | Low MAE `1RT` | Barrier MAE | Q4 MAE | Chiral MAE | Median Span | JSD 298K |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `BoundedClassical_Global_k5` | 5 | 1,149 | 100 ep (`3e-3`/`1e-2`) | 5.3020 ± 0.0155 | 1.9491 ± 0.0134 | 7.160 ± 0.053 | 7.579 | 6.1149 | 0.9168 | 0.2144 |
| `BoundedClassical_DynAmp_k5` | 5 | 1,152 | 100 ep (`3e-3`/`1e-2`) | 5.3136 ± 0.0283 | 1.9483 ± 0.0093 | 7.095 ± 0.106 | 7.578 | 6.1360 | 0.9223 | 0.2145 |
| `FourierMLP_k5_100ep` | 5 | 1,147 | 100 ep (`3e-3`/`1e-2`) | 5.3564 ± 0.0181 | 1.9958 ± 0.0143 | 7.281 ± 0.079 | 7.748 | 6.1771 | 0.9024 | 0.2161 |
| `FourierMLP_k5_60ep` | 5 | 1,147 | 60 ep (`2e-3` cosine) | 5.3642 ± 0.0191 | 2.0083 ± 0.0204 | 7.431 ± 0.109 | 7.774 | 6.1821 | 0.8976 | 0.2174 |
| `BoundedClassical_Global` *(arch. ref.)* | 6 | 1,141 | 100 ep (`3e-3`/`1e-2`) | 5.2923 ± 0.0229 | 1.9829 ± 0.0170 | 7.029 ± 0.077 | 7.558 | 6.1073 | 0.9209 | 0.2155 |
| `BoundedClassical_DynAmp` *(arch. ref.)* | 6 | 1,143 | 100 ep (`3e-3`/`1e-2`) | 5.3105 ± 0.0271 | 1.9698 ± 0.0102 | 6.979 ± 0.121 | 7.568 | 6.1288 | 0.9293 | 0.2150 |
| `FourierMLP` *(arch. ref., Step 5)* | 6 | 1,139 | 60 ep (`3e-3` cosine) | 5.3254 ± 0.0213 | 2.0167 ± 0.0120 | 7.050 ± 0.036 | 7.675 | 6.1520 | 0.9154 | 0.2160 |
| `SymPhysQFH_2Scalar_100ep` *(arch. ref.)* | 5 | 1,139 | 100 ep (`3e-3`/`1e-2`) | 5.6566 ± 0.0800 | 2.2206 ± 0.0868 | 8.431 ± 0.296 | 8.164 | 6.4241 | 0.8797 | 0.2317 |
| `SymPhysQFH_1Scalar_100ep` *(arch. ref.)* | 5 | 1,138 | 100 ep (`3e-3`/`1e-2`) | 5.6581 ± 0.0943 | 2.1743 ± 0.1132 | 8.279 ± 0.372 | 8.240 | 6.4328 | 0.8804 | 0.2299 |
| `SymPhysQFHHeadDynAmp` *(arch. ref.)* | 5 | 1,143 | 100 ep (`3e-3`/`1e-2`) | 5.3818 ± 0.0123 | 2.0000 ± 0.0664 | 7.802 ± 0.159 | 7.752 | 6.1962 | 0.8840 | 0.2176 |

Key scaffold-grouped paired bootstrap differences (`B = 5,000`, `G = 5,990`, A − B, negative favors A):
- `SymPhysQFHHeadDynAmp` vs `BoundedClassical_Global_k5`: Curve MAE `+0.0798` [`+0.0698`, `+0.0902`], `1RT` `+0.0508` [`+0.0400`, `+0.0615`], Barrier MAE `+0.6418`.
- `SymPhysQFHHeadDynAmp` vs `BoundedClassical_DynAmp_k5`: Curve MAE `+0.0682` [`+0.0580`, `+0.0791`], `1RT` `+0.0516` [`+0.0410`, `+0.0621`], Barrier MAE `+0.7067`.
- `SymPhysQFHHeadDynAmp` vs `FourierMLP_k5_100ep`: Curve MAE `+0.0254` [`+0.0169`, `+0.0340`], `1RT` `+0.0041` [`-0.0059`, `+0.0142`], Barrier MAE `+0.5215`.
- `BoundedClassical_Global_k5` vs `k=6`: Curve MAE `+0.0097` [`+0.0037`, `+0.0157`], `1RT` `-0.0337` [`-0.0411`, `-0.0262`].
- `BoundedClassical_DynAmp_k5` vs `k=6`: Curve MAE `+0.0031` [`-0.0017`, `+0.0079`], `1RT` `-0.0215` [`-0.0291`, `-0.0138`].

---

## 4. 2D Few-Shot From-Scratch Matched $k_{\max} = 5$ Classical Controls

Source files: `fewshot_k5_results.csv`, `fewshot_k5_summary.json`. Uses the exact same deterministic nested scaffold-grouped subsets (`N_train in {50, 100, 250, 500, 1000}`), identical 5 paired seeds (`42, 43, 44, 123, 2026`), 100 epochs, and full blind test set (`n = 7,016`). Values below are 5-seed mean $\pm$ population SD (sample SD in `fewshot_k5_summary.json`).

### 4.1 Curve MAE (kJ/mol) and Paired Seed Differences

| $N_{\mathrm{train}}$ | `FourierMLP` ($k=6$) | `FourierMLP` ($k=5$, 1,147p) | `QFH Global` ($k=5$) | `QFH DynAmp` ($k=5$) | $\Delta(\text{QFH\_G} - \text{MLP}_{k5})$ (wins) | $\Delta(\text{QFH\_D} - \text{MLP}_{k5})$ (wins) | $\Delta(\text{MLP}_{k5} - \text{MLP}_{k6})$ (wins) |
|---:|---:|---:|---:|---:|---|---|---|
| `50` | 11.3890 ± 0.1138 | 11.6459 ± 0.1772 | 10.9729 ± 0.3224 | 11.2354 ± 0.2128 | `-0.6729` (`5/5`) | `-0.4105` (`5/5`) | `+0.2569` (`0/5`) |
| `100` | 11.0036 ± 0.1462 | 11.1122 ± 0.1403 | 10.2912 ± 0.1886 | 11.0619 ± 0.3695 | `-0.8210` (`5/5`) | `-0.0503` (`2/5`) | `+0.1086` (`0/5`) |
| `250` | 10.4156 ± 0.3131 | 10.4606 ± 0.3060 | 9.9359 ± 0.2724 | 9.9913 ± 0.5118 | `-0.5247` (`5/5`) | `-0.4693` (`4/5`) | `+0.0450` (`2/5`) |
| `500` | 9.1786 ± 0.2266 | 9.0568 ± 0.1838 | 9.5639 ± 0.2484 | 8.8341 ± 0.1103 | `+0.5071` (`0/5`) | `-0.2227` (`3/5`) | `-0.1217` (`3/5`) |
| `1000` | 8.1705 ± 0.0426 | 8.2319 ± 0.2308 | 9.1903 ± 0.1946 | 8.2336 ± 0.0589 | `+0.9584` (`0/5`) | `+0.0017` (`1/5`) | `+0.0614` (`4/5`) |

*(Note: At $N=1000$, `FourierMLP (k=5)` vs `k=6` has 4/5 seed wins for $k=5$ alongside one higher-error seed `42` (`8.6887`), producing the positive mean difference `+0.0614`.)*

### 4.2 Scaffold-Grouped Paired Bootstrap (`B = 5,000`, `G = 5,990` groups; A − B, negative favors A)

| $N_{\mathrm{train}}$ | Comparison | Curve MAE $\Delta$ [95% CI] | `P_boot` | Low MAE `1RT` $\Delta$ [95% CI] | Barrier MAE $\Delta$ | Chiral MAE $\Delta$ |
|---:|---|---|---:|---|---:|---:|
| `50` | `QFH_Global` vs `MLP_k5` | `-0.6729` [`-0.7292`, `-0.6148`] | `1.0000` | `+1.0749` [`+1.0007`, `+1.1477`] | `-3.5506` | `-0.9387` |
| `50` | `QFH_DynAmp` vs `MLP_k5` | `-0.4105` [`-0.4438`, `-0.3772`] | `1.0000` | `+0.6822` [`+0.6376`, `+0.7251`] | `-1.7812` | `-0.5253` |
| `100` | `QFH_Global` vs `MLP_k5` | `-0.8210` [`-0.8734`, `-0.7692`] | `1.0000` | `-0.8444` [`-0.9176`, `-0.7735`] | `-1.5906` | `-0.8235` |
| `100` | `QFH_DynAmp` vs `MLP_k5` | `-0.0503` [`-0.0741`, `-0.0267`] | `1.0000` | `-0.0939` [`-0.1542`, `-0.0320`] | `-0.4821` | `-0.0062` |
| `250` | `QFH_Global` vs `MLP_k5` | `-0.5247` [`-0.5560`, `-0.4920`] | `1.0000` | `-1.0816` [`-1.1833`, `-0.9721`] | `+0.5969` | `-0.5522` |
| `250` | `QFH_DynAmp` vs `MLP_k5` | `-0.4693` [`-0.5076`, `-0.4305`] | `1.0000` | `-0.4365` [`-0.5035`, `-0.3721`] | `-1.6323` | `-0.6036` |
| `500` | `QFH_Global` vs `MLP_k5` | `+0.5071` [`+0.4664`, `+0.5484`] | `0.0000` | `-0.5091` [`-0.5663`, `-0.4568`] | `+4.0180` | `+0.6974` |
| `500` | `QFH_DynAmp` vs `MLP_k5` | `-0.2227` [`-0.2624`, `-0.1823`] | `1.0000` | `-0.0799` [`-0.1334`, `-0.0294`] | `-0.7323` | `-0.5024` |
| `1000` | `QFH_Global` vs `MLP_k5` | `+0.9584` [`+0.8663`, `+1.0415`] | `0.0000` | `+0.1235` [`+0.0369`, `+0.2011`] | `+6.3046` | `+1.2926` |
| `1000` | `QFH_DynAmp` vs `MLP_k5` | `+0.0017` [`-0.0285`, `+0.0314`] | `0.4624` | `+0.1233` [`+0.0727`, `+0.1730`] | `+0.0219` | `-0.0883` |

---

## 5. Objective Interpretation

- **Exact order confirmation:** The implemented 4-qubit QFH circuits have a generator upper bound of 6, but an exact reachable harmonic order of **$k_{\max} = 5$** across both random parameters and all 12 trained checkpoints (`complex128` $k=6$ amplitude $\le 7.86 \times 10^{-17}$).
- **Small-data regime (2D from-scratch):** Restricting `FourierMLP` to the exact matched order $k_{\max} = 5$ slightly increases its curve MAE relative to $k=6$ at $N=50$ (`+0.2569`), $N=100$ (`+0.1086`), and $N=250$ (`+0.0450`), so the curve-MAE advantage of the quantum readouts is preserved or widened in these regimes (e.g., `QFH Global` vs `FourierMLP (k=5)`: `-0.6729` at $N=50$, `-0.8210` at $N=100$, `-0.5247` at $N=250$; all `5/5` seed wins). At $N=500$, `QFH DynAmp`'s advantage narrows from `-0.3444` (vs $k=6$) to `-0.2227` kJ/mol (vs $k=5$, `3/5` seed wins, 95% bootstrap CI [`-0.2624`, `-0.1823`]). At $N=1000$, `QFH DynAmp` and `FourierMLP (k=5)` are effectively tied in curve MAE (`+0.0017`, 95% CI [`-0.0285`, `+0.0314`]).
- **Large-data frozen regime (56k V1):** Reducing the bounded classical controls to $k_{\max} = 5$ leaves them ahead of `SymPhysQFHHeadDynAmp` on curve MAE (`5.3020` / `5.3136` vs `5.3818` kJ/mol), low-energy `1RT` MAE (`1.9491` / `1.9483` vs `2.0000`), and barrier MAE (`7.160` / `7.095` vs `7.802`).
- **Scope note:** A 56k V2 matched end-to-end continuation control with `ClassicDynAmpFourierHead (k_max=5)` was not executed in this audit release.
