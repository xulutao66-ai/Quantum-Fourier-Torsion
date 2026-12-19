# Code-Verified Model Architectures, Dataflow & Post-Processing Order

All statements below are verified directly against the archived source code (no prose-only assumptions). Source excerpts with exact line numbers are included in `code/`.

---

## 1. Execution Granularity: Once-Per-Bond (Molecule) vs Per-Angle ($M$ Query Angles)

| Stage | Granularity | Tensor Shape | Source Reference |
|---|---|---|---|
| 2D Graph Featurization (32-dim node, 10-dim directed edge, SPD $[0..8]$, `side_id`, `hop_to_axis`) | Once per bond | `x: [N_tot, 32]`, `edge_attr: [E_tot, 10]`, `spd_padded: [B, Nmax, Nmax]` | `benchmark_70k/02_src_models_and_training/build_feature_cache.py` |
| 2D Backbone `GrappaGPS` -> molecular latent $\mathbf{z}_m$ | Once per bond | `z_m: [B, 32]` | `benchmark_70k/02_src_models_and_training/models.py:L287-L360` |
| Single RDKit ETKDGv3 Conformer + $\le 80$-step MMFF94s/UFF relaxation | Once per bond (V2.0 / V2.0-QFH only) | `coords: [N_atoms, 3]` | `benchmark_70k/02_src_models_and_training/v2_3dlite/extract_3dlite_cache.py:L253-L315` |
| Rodrigues Rigid Rotation of Side-B + 3D-Lite Radar (`19 raw + 19 rel = 38`) | **Per query angle** ($P=M$, default $24$) | `radar_3d: [B, P, 38]` | `extract_3dlite_cache.py:L103-L250` |
| 3D-Lite Radar Encoder `radar_enc([r_norm, z_ctx])` -> `h_3d` | **Per query angle** | `h_3d: [B, P, 48]` | `model_3dlite.py:L140-L144` |
| Native-Angle Fourier Basis $\cos(k\phi_m), \sin(k\phi_m)$ ($k=1..6$ and $k=1..11$) | **Per query angle** | `basis: [B, 12, P]`, `basis11: [B, 22, P]` | `models.py:L23-L30`, `model_3dlite.py:L147,L182` |
| Quantum Circuit Block 0 (`RY, RZ, RingCNOT`) | Once per bond (`P=1` broadcast) | `state: [B, 1, 16]` `complex64` | `heads.py:L241-L249,L327-L334` |
| Quantum Circuit Data L1 -> Block 1 -> Data L2 -> RingCNOT -> Block 2 -> $\langle\hat{O}\rangle$ | **Per query angle** ($2P$ for $+\phi$ and $-\phi$) | `state: [B, 2*P, 16]` `complex64` | `heads.py:L251-L283,L336-L374` |

---

## 2. Shared 2D Backbone Directed Dataflow (`GrappaGPS`, `models.py:L193-L371`)

1. **Input Encoding**:
   - `x [N_tot, 32]` -> `node_enc` (`Linear(32,64) + LN + SiLU`) -> `h0 [N_tot, 64]`.
   - `edge_attr [E_tot, 10]` -> `edge_enc` (`Linear(10,64) + LN + SiLU`) -> `e0 [E_tot, 64]`.
   - `m_e = edge_init(cat([h0[src], e0])) [E_tot, 64]`.
2. **3-Layer Non-Backtracking Residual D-MPNN (`L318-L324`)**:
   - Directed edges are stored in adjacent opposite pairs `(2k, 2k+1)`, so `rev_idx = arange(E_tot) ^ 1`.
   - For each of 3 layers: `msg_in = (agg_node[src] - m_e[rev_idx]) / max(deg[src]-1, 1)`, `m_e = m_e + SiLU(LN(upd_lin(cat([m_e, msg_in, e0]))))`.
   - Node aggregation: `h = h0 + SiLU(LN(node_dmpnn_upd(cat([h0, mean_in(m_e)])))) [N_tot, 64]`.
3. **2-Layer Pre-LN SPD-Biased Graph Transformer (`L129-L191, L326-L332`)**:
   - Pack `h` into padded `[B, Nmax, 64]` (`pad_mask [B, Nmax]`).
   - 2 layers of 4-head attention (`head_dim = 16`), adding learned `spd_bias(spd_pad)` (`Embedding(9, 4)`) to attention logits, followed by 2-layer `SiLU` FFN (`64 -> 128 -> 64`) and `post_gps_norm`.
4. **1-4 Cross-Axis Steric Pooling (`L334-L345`)**:
   - `h_s = steric_proj(cat([h, hop_emb(clamp(hop_to_axis, 0, 6))])) [N_tot, 64]`, `w_s = sigmoid(steric_weight(h_s))`.
   - Over `near_mask = (1 <= hop_to_axis <= 2)`, pool `side_id == 0` -> `u_j [B, 64]` and `side_id == 1` -> `u_k [B, 64]` (each concatenating mean pool and weighted bulk pool `/4.0`).
   - Axis-symmetric interaction: `h_steric = steric_interact_mlp(cat([u_j + u_k, u_j * u_k, |u_j - u_k|])) [B, 64]`.
5. **Exact Forward/Reverse Axis-Reversal Symmetrization -> `z_m` (`L347-L360`)**:
   - `h_graph [B, 64]` (mean node pool), `q_h = h[torsion_global] [B, 4, 64]`, `tb = torsion_bonds [B, 3, 10]`, `q_charge = meta[:, 0:1]`.
   - Construct forward vector `in_fwd = [h_i, h_j, h_k, h_l, u_j, u_k, h_steric, h_graph, b_ij, b_jk, b_kl, q_charge]` (`543` dims) and reverse vector `in_rev = [h_l, h_k, h_j, h_i, u_k, u_j, h_steric, h_graph, b_kl, b_jk, b_ij, q_charge]`.
   - **`z_m = 0.5 * (readout_mlp(in_fwd) + readout_mlp(in_rev)) [B, 32]`** (`543 -> 128 -> 64 -> 32`).
   - Because `in_fwd` and `in_rev` swap under `(i,j,k,l) <-> (l,k,j,i)`, `z_m` is invariant to numerical precision (`0.00e+00`).

---

## 3. Exact Distinction Between V1 Frozen Readouts, V2.0 (`GrappaGPS3DLite`), and V2.0-QFH (`GrappaGPS3DLiteQFHDynAmp`)

### A. V1 Native & V1 Frozen Readout Heads (`models.py:L362-L371`, `heads.py`, `rebuttal_models.py`)
- **V1 `GrappaGPS` native head**: `c_even = head_even(z_m) [B, 6]`, `c_odd = head_odd(z_m) [B, 6]`, `gate = sigmoid(gate_net([z_m, has_chiral]))` (`33 -> 16 -> 1`), `pred_raw = einsum([c_even, gate*c_odd], fourier_basis(angles_rad, 6))`.
- **V1 Frozen Readout Suite** (all ~1,128–1,143 params, consuming frozen `z_m [B, 32]`, `has_chiral [B, 1]`, `angles_rad [B, 24]`):
  - Shared frontend: `z = LayerNorm(32)(z_m)` (`64` params) + `gate = ChiralGate(z, has_chiral)` (`Linear(33,8)+SiLU+Linear(8,1)` = `281` params).
  - **Classical**: `FourierMLPHead` (`1,139`), `OutputFastKANHead` (`1,129`), `ImplicitPeriodicFiLMHead` (`1,136`), `BoundedClassicalFourierHead` (`tanh` in `[-1,1]`, `global=1,141`, `dynamp=1,143`).
  - **Quantum**: `LatentZ4Head` (`1,128`), `SymPhysQFHHead` (`2-scalar`, `1,139`), `SymPhysQFHHeadSingleScalar` (`1-scalar`, `1,138`), `SymPhysQFHHeadDynAmp` (`bottleneck 32->12->24` + `amp_proj 32->2`, `1,143`).

### B. V2.0 `GrappaGPS3DLite` (`model_3dlite.py:L42-L200`, `243,705` active params)
- **Critical verification — Does 3D geometry enter `z_m`?**
  - **NO.** `z_m [B, 32]` is produced **exclusively** by the 2D `GrappaGPS` backbone (`L130-L131`).
  - 3D geometry enters **after** `z_m` via a parallel radar fusion module conditioned on `z_m`:
    1. Standardize `radar_3d [B, P, 38]` with frozen train-only buffers `(feat_mean, feat_std)` -> clamp `[-8, 8]` -> `radar_in_norm` -> multiply by `split_valid [B, 1, 1]`.
    2. Tile `z_ctx = z_ctx_proj(z_m) [B, P, 32]` and concatenate `[r_norm, z_ctx] [B, P, 70]` -> 2-layer `radar_enc` -> `h_3d [B, P, 48]` (masked by `split_valid`).
- **Pathway (a) — $k=1..6$ Native-Angle Fourier Projection Fusion (`L147-L174`)**:
  - `f_h = harm_feat(h_3d) [B, P, 16]`.
  - Project onto `cos_b, sin_b` (`k=1..6`, fixed scaling `2.0 / 24.0`): `proj_cos, proj_sin [B, 6, 16]` -> `cos_proj_head / sin_proj_head` -> `dc_even, dc_odd [B, 6]` (masked by `split_valid`).
  - **3D-Aware Chiral Gate (`L160-L163`)**: `odd_strength_3d = proj_sin.abs().mean(dim=(1,2)) * split_valid`; `gate_3d = sigmoid(gate_3d_net([z_m, has_chiral, odd_strength_3d, split_valid]))` (`35 -> 16 -> 1`).
  - **Achiral Protection & Chiral Bypass (`L168-L174`)**:
    - `c_even = backbone.head_even(z_m) + dc_even`
    - `c_odd  = gate_3d * (backbone.head_odd(z_m) + dc_odd) + (odd_3d_direct_scale * has_chiral * split_valid) * dc_odd`
    - Direct 3D odd bypass (`odd_3d_direct_scale`, init `0.5`) is **strictly multiplied by `has_chiral * split_valid`**, preventing single-conformer mirror asymmetry from leaking into achiral molecules!
    - `pred_fourier = einsum([c_even, c_odd], basis_6) [B, P]`.
- **Pathway (b) — High-Order Pointwise Residual up to $k=11$ (`L176-L190`)**:
  - `pw_gate = sigmoid(pointwise_gate_net([z_m, mean_p(h_3d)])) [B, 1]`.
  - `delta_e_3d = pointwise_head(h_3d) [B, P]` -> subtract per-scan mean `de_ctr`.
  - Project `de_ctr` onto `fourier_basis(angles_rad, 11)` (`cos11`, `sin11` with `2.0 / 24.0`) -> reconstruct `delta_even` (pure cosine, $k=1..11$) and `delta_odd` (pure sine, $k=1..11$).
  - `delta_e_sym = delta_even + gate_3d * delta_odd` (protects achiral parity even for $k=7..11$!).
  - **`pred_raw = pred_fourier + (split_valid * pw_gate * pointwise_scale) * delta_e_sym`**.
- **Non-Splittable Bond (Macrocycle) Fallback (`split_valid == 0`)**:
  - `r_norm`, `h_3d`, `dc_even`, `dc_odd`, `odd_strength_3d`, the chiral bypass, and the pointwise residual all vanish identically -> clean 2D fallback using `backbone.head_even(z_m)` and `gate_3d * backbone.head_odd(z_m)` (`21/7,016 = 0.30%` of blind test).

### C. V2.0-QFH `GrappaGPS3DLiteQFHDynAmp` (`model_3dlite_qfh.py:L41-L208`, `244,452` active params)
- **Exact Component Replacement**:
  - Freezes and **disconnects** V2.0's classical 2D linear base heads (`backbone.head_even` & `backbone.head_odd`, `396` params excluded from active count).
  - Keeps V2.0's entire 2D backbone -> `z_m [B, 32]` AND V2.0's entire 3D-Lite correction term `E_3d_corr(phi)`:
    - `e_3d_harm`: `dc_even` + `(gate_3d + odd_3d_direct_scale * has_chiral * split_valid) * dc_odd` on $k=1..6$.
    - `e_3d_corr = e_3d_harm + (split_valid * pw_gate * pointwise_scale) * delta_e_sym` (up to $k=11$; strictly `0` when `split_valid == 0`).
  - Replaces the 2D base curve with `pred_qfh = qfh_head(z_m, has_chiral, angles_rad)["pred_raw"]` (`SymPhysQFHHeadDynAmp`, `1,143` params, generator bound 6, reachable $k_{\max}=5$, molecule-conditioned positive amplitude `softplus(amp_proj(z_norm(z_m))) + 0.5`).
  - **Final sum (`L196`)**: `pred_raw = pred_qfh + e_3d_corr`.
  - **Two-Stage Schedule**:
    - Stage A (`60 epochs`, frozen `v2_net`): trains ONLY `qfh_head` (`1,143` params); achiral gate L1 regularizer applies to `gate_qfh`.
    - Stage B (`12 epochs`, unfrozen): trains all `244,452` active params (`backbone lr=3e-4`, `qfh_head lr=2e-3`); achiral gate L1 regularizer applies to `0.5 * (gate_qfh + gate_3d)`.
  - **Macrocycle fallback (`split_valid == 0`)**: `e_3d_corr == 0` -> exact 2D quantum fallback `pred_raw = pred_qfh`.

---

## 4. Exact Post-Processing Order: Zero-Gauge, 3-Seed Ensembling, and Top-3 Pre-Screening

1. **Zero-Gauge Alignment (`models.py:L33-L45`)**:
   - Training (first 70% epochs): shift-equivariant Boltzmann softmin `base = sum_p softmax(-E/tau)_p * E_p` with `tau` linearly annealed `1.0 -> 0.0`.
   - Evaluation (and final 30% epochs): exact minimum subtraction `E_zg = pred_raw - amin(pred_raw, dim=-1, keepdim=True)`.
2. **3-Seed Ensemble Order — CRITICAL DISTINCTION**:
   - **V1, V2.0 Classical, V2.0-QFH-DynAmp, and Exp 2B Continuation Ensembles** (`eval_v2_final_blind_test.py:L543,L595`, `run_v2_qfh_pipeline.py:L1144`):
     1) Collect raw unshifted predictions `raw_s1, raw_s2, raw_s3 [N, 24]`.
     2) Average in raw space FIRST: `ens_raw = (raw_s1 + raw_s2 + raw_s3) / 3.0`.
     3) Apply exact Zero-Gauge AFTER averaging: `ens_zg = ens_raw - amin(ens_raw, dim=-1, keepdim=True)`.
   - **Step 5 Frozen V1 Representative Curves Only (`cases.csv` primary V1 columns, `run_step5_final_test.py:L1398`)**:
     - Averages already-Zero-Gauge-aligned single-seed curves: `avg_curve = (pred_zg_s42 + pred_zg_s43 + pred_zg_s44) / 3.0` (hence minimum can be slightly `> 0.0` if seeds disagree on argmin).
3. **Top-3/24 Pre-Screening Sorting & Tie-Breaking (`run_phase1_audits.py:L256-L272`)**:
   - Given `pred_kj [N, 24]` (Zero-Gauge aligned `float64`) and `t_zg = targ_kj - min(targ_kj)`:
   - For each valid scan `i`: `top3 = np.argsort(pred_kj[i])[:3]` (NumPy default `kind='quicksort'` on continuous `float64` energies; no explicit tie perturbation; ties are negligible on continuous floats).
   - `best_true = float(t_zg[i, top3].min())`.
   - **Hit ($\le 1RT$)**: `1.0` if `best_true <= 2.478957` kJ/mol ($R \cdot 298.15\,\mathrm{K}$), else `0.0`.
   - **Top-3 Regret**: `best_true` (kJ/mol above the scan's true global DFT minimum `0.0`).
