#!/usr/bin/env python3
"""Phase 3 (Exp 2A & Exp 2B): Equal-Budget Fair Bounded & Continuation Controls.

Exp 2A (V1 56k Frozen GrappaGPS, 3 seeds 42/43/44, unified 100 epochs, bs=256, grouped LR 3e-3 / 1e-2):
  1. SymPhysQFHHeadSingleScalar (1,138 params): exact 1-scalar shared global scale (+ % exceeding 2|s| per quartile)
  2. SymPhysQFHHead (1,139 params): 2-scalar even/odd global scale (+ val/test diagnostics & % exceeding 2|s_even|)
  3. BoundedClassicalFourierHead(mode='global', 1,141 params): classical pre-tanh K6, bounded [-1,1], global scale
  4. BoundedClassicalFourierHead(mode='dynamp', 1,143 params): classical pre-tanh K6, bounded [-1,1], dynamic amplitude
  + Exact layer-by-layer parameter breakdown of SymPhysQFHHead (1,139) vs SymPhysQFHHeadDynAmp (1,143).

Exp 2B (V2.0 56k Same Starting Checkpoints s42/123/2026, identical Stage A 60ep + Stage B 12ep):
  1. V2.0-Classical-Cont: original 396-param 2D base head continued for Stage A (60ep) + Stage B (12ep)
  2. V2.0-ClassDyn-Control: 1,143-param ClassicDynAmpFourierHead trained for Stage A (60ep) + Stage B (12ep)
  3. Direct side-by-side comparison vs existing V2.0-QFH-DynAmp (Stage B locked) on blind test (n=7,016)
     with per-seed paired diffs, 3-seed Ensemble diffs, scaffold-group bootstrap (B=5,000), and CPU latency.

Built-in atomic saves and [RESUME SKIP] per arm & seed.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EVAL_DIR = Path(__file__).resolve().parent
BENCH_DIR = EVAL_DIR.parent
ROOT_DIR = BENCH_DIR.parent
SRC_MODELS_DIR = BENCH_DIR / "02_src_models_and_training"
V2_SRC_DIR = SRC_MODELS_DIR / "v2_3dlite"
QFH_SRC_DIR = SRC_MODELS_DIR / "v2_3dlite_qfh"
SUITE_DIR = BENCH_DIR / "05_results_and_figures" / "rebuttal_suite"
V2_DIR = BENCH_DIR / "04_checkpoints" / "V2_3DLite"
QFH_DIR = BENCH_DIR / "04_checkpoints" / "V2_QFH"
PAPER_TAB = ROOT_DIR / "manuscript" / "tables_and_figures" / "csv_tables"

for p in (SRC_MODELS_DIR, V2_SRC_DIR, QFH_SRC_DIR, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_v2_final_blind_test import compute_thermo_metrics_exact
from extract_3dlite_full_cache import atomic_torch_save
from heads import SymPhysQFHHead, SymPhysQFHHeadDynAmp
from model_3dlite import GrappaGPS3DLite
from models import align_zero_gauge, fourier_basis
from rebuttal_models import (
    BoundedClassicalFourierHead,
    ClassicDynAmpFourierHead,
    GrappaGPS3DLiteClassDyn,
    SymPhysQFHHeadSingleScalar,
    layer_param_breakdown,
    qfh_two_scalar_param_groups,
    verify_model_axis_and_fft,
)
from run_overnight import now_iso
from run_phase1_audits import load_test_group_keys, scaffold_group_paired_bootstrap, write_csv_atomic
from run_v2_10k_pilot import collate_3dlite
from run_v2_56k_3seed import (
    V1_56K_SOURCES,
    atomic_write_json,
    collect_val_targets_meta,
    compute_metrics_from_raw,
    predict_raw_on_batches,
)
from run_v2_qfh_pipeline import compute_loss_stage_a_cached
from train_backbone import CACHE_FILE, collate_indices, compute_composite_loss, load_cache, make_model, seed_everything

P3_DIR = BENCH_DIR / "04_checkpoints" / "Rebuttal_Controls" / "phase3_runs"
V1_Z_CACHES = {
    42: BENCH_DIR / "01_data_and_cache" / "cache" / "z_cache_step3" / "GrappaGPS_train_full_s42_zm.pt",
    43: BENCH_DIR / "01_data_and_cache" / "cache" / "z_cache_step4" / "GrappaGPS_train_full_s43_zm.pt",
    44: BENCH_DIR / "01_data_and_cache" / "cache" / "z_cache_step4" / "GrappaGPS_train_full_s44_zm.pt",
}
V2_FULL_CACHE = BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite" / "cache_3dlite_full_val.pt"
V2_TEST_CACHE = BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite" / "cache_3dlite_test_7016.pt"
V2_QFH_PRED_PT = BENCH_DIR / "05_results_and_figures" / "v2_3dlite_qfh" / "v2_qfh_test_per_mol_predictions.pt"
V2_SEEDS = (42, 123, 2026)


@torch.no_grad()
def get_or_extract_v1_z_test(
    seed: int, cache: Dict[str, torch.Tensor], test_idx: np.ndarray
) -> torch.Tensor:
    out_p = P3_DIR / f"v1_z_test_s{seed}.pt"
    if out_p.is_file():
        return torch.load(out_p, map_location="cpu", weights_only=True)["z_test"]
    ck_path = dict((s, p) for s, p, _ in V1_56K_SOURCES)[seed]
    bb = make_model("GrappaGPS")
    bb.load_state_dict(torch.load(ck_path, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    bb.eval()

    node_ptr = cache["node_ptr"].numpy()
    sizes = node_ptr[test_idx + 1] - node_ptr[test_idx]
    order = np.argsort(sizes, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    s_idx = test_idx[order]
    zs = []
    for s in range(0, len(s_idx), 128):
        b = collate_indices(cache, s_idx[s : s + 128], need_spd=True)
        zs.append(bb(b)["z_m"].detach().cpu())
    z_test = torch.cat(zs, dim=0)[inv].to(torch.float32)
    atomic_torch_save({"z_test": z_test}, out_p)
    return z_test


def compute_head_loss(
    out: Dict[str, Optional[torch.Tensor]],
    targets_kj: torch.Tensor,
    angle_order: torch.Tensor,
    has_chiral: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    pred = align_zero_gauge(out["pred_raw"], tau=tau)
    l1 = (pred - targets_kj).abs().mean()
    wb = torch.exp(-targets_kj.clamp(min=0.0) / 10.0)
    wb = wb / wb.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    l_boltz = (wb * (pred - targets_kj).abs()).sum(dim=-1).mean()
    l_span = F.smooth_l1_loss(pred.amax(-1) - pred.amin(-1), targets_kj.amax(-1) - targets_kj.amin(-1), beta=5.0)
    po = torch.gather(pred, 1, angle_order)
    to = torch.gather(targets_kj, 1, angle_order)
    l_cd = ((torch.roll(po, -1, dims=1) - po) - (torch.roll(to, -1, dims=1) - to)).abs().mean()
    tot = l1 + 0.5 * l_boltz + 0.15 * l_span + 0.25 * l_cd
    gate = out.get("gate")
    if gate is not None:
        ach = has_chiral.squeeze(-1) < 0.5
        if ach.any():
            tot = tot + 0.05 * gate[ach].abs().mean()
    return tot


def run_exp2a_v1_bounded_controls(cache: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Exp 2A: V1 56k frozen 100-epoch equal-budget controls across 3 seeds (42, 43, 44)."""
    print("\n=== [PHASE 3 / EXP 2A] V1 56k Equal-Budget Bounded Controls (100 ep, 3 seeds) ===", flush=True)
    P3_DIR.mkdir(parents=True, exist_ok=True)
    split_code = cache["split_code"].numpy()
    test_idx = np.nonzero(split_code == 2)[0]
    ids_test = cache["ids"][test_idx].numpy()
    gcodes_test, _ = load_test_group_keys(ids_test)

    t_idx_t = torch.as_tensor(test_idx, dtype=torch.long)
    test_targs = cache["targets_kj"][t_idx_t].float()
    test_ang_rad = cache["angles_rad"][t_idx_t].float()
    test_ang_deg = np.rad2deg(test_ang_rad.numpy())
    test_chiral = cache["meta"][t_idx_t, 1:2].float()
    test_chiral_b = (test_chiral.squeeze(-1).numpy() >= 0.5)
    test_true_span = (test_targs.amax(-1) - test_targs.amin(-1)).numpy()
    q25, q50, q75 = [float(x) for x in np.quantile(test_true_span, [0.25, 0.50, 0.75])]
    q_masks = {
        "Q1": test_true_span < q25,
        "Q2": (test_true_span >= q25) & (test_true_span < q50),
        "Q3": (test_true_span >= q50) & (test_true_span < q75),
        "Q4": test_true_span >= q75,
    }

    # Exact parameter breakdown audit for SymPhysQFHHead (1,139) vs SymPhysQFHHeadDynAmp (1,143)
    param_audit = {
        "SymPhysQFHHead_2Scalar": layer_param_breakdown(SymPhysQFHHead(32)),
        "SymPhysQFHHeadSingleScalar": layer_param_breakdown(SymPhysQFHHeadSingleScalar(32)),
        "SymPhysQFHHeadDynAmp": layer_param_breakdown(SymPhysQFHHeadDynAmp(32, bottleneck=12)),
        "BoundedClassicalFourierHead_global": layer_param_breakdown(BoundedClassicalFourierHead(32, mode="global")),
        "BoundedClassicalFourierHead_dynamp": layer_param_breakdown(BoundedClassicalFourierHead(32, mode="dynamp")),
    }
    print(
        "[EXP 2A PARAM AUDIT] "
        + ", ".join(f"{k}={v['TOTAL']}" for k, v in param_audit.items()),
        flush=True,
    )

    arms = [
        ("BoundedClassical_Global", lambda: BoundedClassicalFourierHead(32, mode="global"), False),
        ("BoundedClassical_DynAmp", lambda: BoundedClassicalFourierHead(32, mode="dynamp"), False),
        ("SymPhysQFH_1Scalar_100ep", lambda: SymPhysQFHHeadSingleScalar(32), True),
        ("SymPhysQFH_2Scalar_100ep", lambda: SymPhysQFHHead(32), True),
    ]

    arm_summaries: Dict[str, Any] = {}
    arm_avg_ps: Dict[str, Dict[str, np.ndarray]] = {}
    t16_rows: List[Dict[str, Any]] = []

    for arm_name, ctor, is_qfh in arms:
        seed_test_ms, seed_val_ms, seed_ps_list = [], [], []
        scale_records: List[Dict[str, Any]] = []

        for seed in (42, 43, 44):
            ck_p = P3_DIR / f"exp2a_{arm_name}_s{seed}_best.pt"
            js_p = P3_DIR / f"exp2a_{arm_name}_s{seed}_summary.json"
            ps_p = P3_DIR / f"exp2a_{arm_name}_s{seed}_test_ps.npz"

            if ck_p.is_file() and js_p.is_file() and ps_p.is_file():
                print(f"[RESUME SKIP Exp 2A] {arm_name} s{seed}", flush=True)
                sres = json.loads(js_p.read_text(encoding="utf-8"))
                seed_test_ms.append(sres["test_metrics"])
                seed_val_ms.append(sres["val_best"])
                if "scale_audit" in sres:
                    scale_records.append(sres["scale_audit"])
                with np.load(ps_p) as z:
                    seed_ps_list.append({k: z[k] for k in z.files})
                continue

            zc = torch.load(V1_Z_CACHES[seed], map_location="cpu", weights_only=True)
            tr_idx = zc["train_idx"].long()
            va_idx = zc["val_idx"].long()
            z_tr, z_va = zc["z_train"].float(), zc["z_val"].float()
            z_te = get_or_extract_v1_z_test(seed, cache, test_idx)

            tr_targs = cache["targets_kj"][tr_idx].float()
            tr_ang = cache["angles_rad"][tr_idx].float()
            tr_ord = cache["angle_order"][tr_idx]
            tr_chi = cache["meta"][tr_idx, 1:2].float()

            va_targs = cache["targets_kj"][va_idx].float()
            va_ang = cache["angles_rad"][va_idx].float()
            va_ang_deg = np.rad2deg(va_ang.numpy())
            va_chi = cache["meta"][va_idx, 1:2].float()

            seed_everything(seed)
            head = ctor()
            if is_qfh:
                u_ang = torch.linspace(-math.pi, math.pi, 25)[:-1].unsqueeze(0).expand(16, 24)
                with torch.no_grad():
                    fft_m = torch.fft.rfft(head.eval_circuit_raw(z_tr[:16], u_ang), dim=-1).abs() / 24.0
                    assert float(fft_m[:, 7:].max().item()) < 1e-5, f"FFT check failed for {arm_name}"

            pg = head.param_groups(3e-3, 1e-2) if hasattr(head, "param_groups") else qfh_two_scalar_param_groups(head, 3e-3, 1e-2)
            opt = torch.optim.AdamW(pg, weight_decay=1e-4)
            epochs = 100
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            anneal_ep = int(round(0.7 * epochs))
            rng = np.random.default_rng(seed)
            n_tr = z_tr.shape[0]
            bs = 256

            best_val_mae = float("inf")
            best_ep = -1
            best_val_m = None
            best_sd = None
            t_s0 = time.perf_counter()

            for ep in range(epochs):
                tau = max(0.0, 1.0 - ep / anneal_ep) if ep < anneal_ep else 0.0
                head.train()
                perm = torch.from_numpy(rng.permutation(n_tr).astype(np.int64))
                for s in range(0, n_tr, bs):
                    bi = perm[s : s + bs]
                    opt.zero_grad(set_to_none=True)
                    out = head(z_tr[bi], tr_chi[bi], tr_ang[bi])
                    loss = compute_head_loss(out, tr_targs[bi], tr_ord[bi], tr_chi[bi], tau=tau)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"NaN loss in Exp 2A {arm_name} s{seed} ep={ep+1}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0)
                    opt.step()
                sched.step()

                if ((ep + 1) % 10 == 0) or (ep + 1 == epochs):
                    head.eval()
                    with torch.no_grad():
                        pv = torch.cat([head(z_va[s:s+256], va_chi[s:s+256], va_ang[s:s+256])["pred_raw"] for s in range(0, z_va.shape[0], 256)], dim=0)
                    vm, _ = compute_thermo_metrics_exact(pv.numpy(), va_targs.numpy(), va_ang_deg)
                    if vm["curve_MAE"] < best_val_mae:
                        best_val_mae = vm["curve_MAE"]
                        best_ep = ep + 1
                        best_val_m = vm
                        best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

            assert best_sd is not None and best_val_m is not None
            head.load_state_dict(best_sd, strict=True)
            head.eval()

            # Evaluate val-locked checkpoint on test (n=7,016)
            with torch.no_grad():
                pt = torch.cat([head(z_te[s:s+256], test_chiral[s:s+256], test_ang_rad[s:s+256])["pred_raw"] for s in range(0, z_te.shape[0], 256)], dim=0)
            tm, tps = compute_thermo_metrics_exact(pt.numpy(), test_targs.numpy(), test_ang_deg)
            tm["chiral_MAE"] = round(float(tps["scan_mae"][test_chiral_b].mean()), 4)
            tm["achiral_MAE"] = round(float(tps["scan_mae"][~test_chiral_b].mean()), 4)
            tm["Q4_curve_MAE"] = round(float(tps["scan_mae"][q_masks["Q4"]].mean()), 4)

            # Record learned global scalar(s) and exact % of test scans exceeding 2|s| per quartile
            scale_audit: Dict[str, Any] = {}
            if hasattr(head, "energy_scale") and head.energy_scale is not None:
                sc = head.energy_scale.detach().cpu().numpy().tolist()
                s_even = abs(float(sc[0]))
                bound_2s = 2.0 * s_even
                scale_audit = {
                    "learned_scales": [round(float(x), 4) for x in sc],
                    "physical_upper_bound_2s_kj": round(bound_2s, 3),
                    "pct_test_exceeding_2s_all": round(100.0 * float((test_true_span > bound_2s).mean()), 2),
                    "pct_exceeding_2s_by_quartile": {
                        qk: round(100.0 * float((test_true_span[qm] > bound_2s).mean()), 2)
                        for qk, qm in q_masks.items()
                    },
                }
                scale_records.append(scale_audit)

            atomic_torch_save({"head_state_dict": best_sd, "best_epoch": best_ep, "test_metrics": tm}, ck_p)
            ps_save = {
                "scan_mae": tps["scan_mae"], "low_mae_mol": tps["low_mae_mol"],
                "low_err_sum": tps["low_err_sum"], "low_cnt": tps["low_cnt"],
                "barrier_err": tps["barrier_err"], "jsd": tps["jsd"],
            }
            np.savez_compressed(ps_p, **ps_save)
            sres = {
                "arm": arm_name, "seed": seed, "params": sum(p.numel() for p in head.parameters()),
                "best_epoch": best_ep, "elapsed_sec": round(time.perf_counter() - t_s0, 1),
                "val_best": best_val_m, "test_metrics": tm, "scale_audit": scale_audit,
            }
            atomic_write_json(js_p, sres)
            seed_test_ms.append(tm)
            seed_val_ms.append(best_val_m)
            seed_ps_list.append(ps_save)
            print(
                f"  [Exp2A {arm_name} s{seed}] ep={best_ep} val={best_val_mae:.4f} | "
                f"TEST MAE={tm['curve_MAE']:.4f} 1RT={tm['low_mae_1RT']:.4f} "
                f"barrier={tm['barrier_MAE']:.3f} span_med={tm['span_ratio_median']:.3f} ({sres['elapsed_sec']:.0f}s)",
                flush=True,
            )

        agg = {"n_seeds": 3, "params": param_audit[
            {
                "BoundedClassical_Global": "BoundedClassicalFourierHead_global",
                "BoundedClassical_DynAmp": "BoundedClassicalFourierHead_dynamp",
                "SymPhysQFH_1Scalar_100ep": "SymPhysQFHHeadSingleScalar",
                "SymPhysQFH_2Scalar_100ep": "SymPhysQFHHead_2Scalar",
            }[arm_name]
        ]["TOTAL"]}
        for mk in ("curve_MAE", "curve_RMSE", "low_mae_1RT", "barrier_MAE", "Q4_curve_MAE", "span_ratio_median", "curve_bias", "boltzmann_JSD_298K", "chiral_MAE", "achiral_MAE"):
            vals = [float(x[mk]) for x in seed_test_ms]
            agg[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{mk}_std"] = round(float(np.std(vals)), 4)
        agg["val_curve_MAE_mean"] = round(float(np.mean([float(x["curve_MAE"]) for x in seed_val_ms])), 4)
        agg["scale_audit_per_seed"] = scale_records
        arm_summaries[arm_name] = agg
        arm_avg_ps[arm_name] = {
            "scan_mae": np.mean([p["scan_mae"] for p in seed_ps_list], axis=0),
            "low_mae_mol": np.mean([p["low_mae_mol"] for p in seed_ps_list], axis=0),
            "low_err_sum": np.mean([p["low_err_sum"] for p in seed_ps_list], axis=0),
            "low_cnt": seed_ps_list[0]["low_cnt"],
            "barrier_err": np.mean([p["barrier_err"] for p in seed_ps_list], axis=0),
            "jsd": np.mean([p["jsd"] for p in seed_ps_list], axis=0),
        }
        t16_rows.append({"arm": arm_name, **{k: v for k, v in agg.items() if k != "scale_audit_per_seed"}})

    # Paired scaffold-group bootstrap (B=5,000) for key Exp 2A comparisons
    exp2a_boot = {}
    for lbl, a, b in (
        ("BoundedClassical_DynAmp_vs_Global", "BoundedClassical_DynAmp", "BoundedClassical_Global"),
        ("QFH_2Scalar_100ep_vs_1Scalar_100ep", "SymPhysQFH_2Scalar_100ep", "SymPhysQFH_1Scalar_100ep"),
        ("BoundedClassical_DynAmp_vs_QFH_2Scalar_100ep", "BoundedClassical_DynAmp", "SymPhysQFH_2Scalar_100ep"),
    ):
        pa, pb = arm_avg_ps[a], arm_avg_ps[b]
        exp2a_boot[lbl] = {
            "curve_MAE": scaffold_group_paired_bootstrap(pa["scan_mae"], pb["scan_mae"], gcodes_test, 5000, 42),
            "MAE_1RT": scaffold_group_paired_bootstrap(
                pa["low_mae_mol"], pb["low_mae_mol"], gcodes_test, 5000, 42,
                a_num=pa["low_err_sum"], b_num=pb["low_err_sum"], cnt=pb["low_cnt"],
            ),
            "barrier_MAE": scaffold_group_paired_bootstrap(pa["barrier_err"], pb["barrier_err"], gcodes_test, 5000, 42),
        }

    write_csv_atomic(PAPER_TAB / "table16_v1_56k_fair_bounded_controls.csv", list(t16_rows[0].keys()), t16_rows)
    return {"param_breakdown": param_audit, "arms": arm_summaries, "bootstrap": exp2a_boot}


def run_exp2b_v2_fair_continuation(cache: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Exp 2B: V2.0 56k same starting checkpoints, identical Stage A (60ep) + Stage B (12ep)."""
    print("\n=== [PHASE 3 / EXP 2B] V2.0 56k Fair Continuation Controls (Stage A 60ep + Stage B 12ep) ===", flush=True)
    full_pack = torch.load(V2_FULL_CACHE, map_location="cpu", weights_only=True)
    sel_idx = full_pack["cache_indices"].numpy()
    sel_split = full_pack["split_code"].numpy()
    idx_to_pos = {int(ci): p for p, ci in enumerate(sel_idx.tolist())}
    train_idx = sel_idx[sel_split == 0]
    val_idx = sel_idx[sel_split == 1]

    node_ptr = cache["node_ptr"].numpy()
    val_sizes = node_ptr[val_idx + 1] - node_ptr[val_idx]
    val_sorted = val_idx[np.argsort(val_sizes, kind="stable")]
    val_batches = [
        collate_3dlite(cache, full_pack["radar_3d"], full_pack["split_valid"], idx_to_pos, val_sorted[s : s + 128])
        for s in range(0, len(val_sorted), 128)
    ]
    val_meta = collect_val_targets_meta(val_batches)
    sym_batch = collate_3dlite(cache, full_pack["radar_3d"], full_pack["split_valid"], idx_to_pos, train_idx[:32])

    # Test batches (read-only reuse of cache_3dlite_test_7016.pt)
    test_pack = torch.load(V2_TEST_CACHE, map_location="cpu", weights_only=True)
    test_idx = test_pack["cache_indices"].numpy()
    t_idx_to_pos = {int(ci): p for p, ci in enumerate(test_idx.tolist())}
    t_sizes = node_ptr[test_idx + 1] - node_ptr[test_idx]
    t_order = np.argsort(t_sizes, kind="stable")
    t_inv = np.empty_like(t_order)
    t_inv[t_order] = np.arange(len(t_order))
    test_sorted = test_idx[t_order]
    test_batches = [
        collate_3dlite(cache, test_pack["radar_3d"], test_pack["split_valid"], t_idx_to_pos, test_sorted[s : s + 128])
        for s in range(0, len(test_sorted), 128)
    ]
    test_meta = collect_val_targets_meta(test_batches)
    test_targs_orig = cache["targets_kj"][torch.as_tensor(test_idx, dtype=torch.long)].float().numpy()
    test_ang_deg_orig = np.rad2deg(cache["angles_rad"][torch.as_tensor(test_idx, dtype=torch.long)].float().numpy())
    test_chiral_orig = (cache["meta"][torch.as_tensor(test_idx, dtype=torch.long), 1].numpy() >= 0.5)
    gcodes_test, _ = load_test_group_keys(cache["ids"][test_idx].numpy())

    def run_arm_seed(arm_type: str, seed: int) -> Tuple[Dict[str, Any], np.ndarray]:
        ck_p = P3_DIR / f"exp2b_{arm_type}_s{seed}_stageB_best.pt"
        js_p = P3_DIR / f"exp2b_{arm_type}_s{seed}_summary.json"
        pr_p = P3_DIR / f"exp2b_{arm_type}_s{seed}_test_pred.npy"

        if ck_p.is_file() and js_p.is_file() and pr_p.is_file():
            print(f"[RESUME SKIP Exp 2B] {arm_type} s{seed}", flush=True)
            return json.loads(js_p.read_text(encoding="utf-8")), np.load(pr_p)

        v2_ckpt_path = V2_DIR / f"GrappaGPS3DLite_train_full_s{seed}_best.pt"
        sa_cache = torch.load(BENCH_DIR / "01_data_and_cache/cache/v2_qfh_stage_a" / f"stage_a_frozen_s{seed}.pt", map_location="cpu", weights_only=True)
        seed_everything(seed)
        t_s0 = time.perf_counter()

        if arm_type == "V2_Classical_Cont":
            ck0 = torch.load(v2_ckpt_path, map_location="cpu", weights_only=True)
            model = GrappaGPS3DLite(feat_mean=ck0["feat_mean"], feat_std=ck0["feat_std"], dropout=0.05)
            model.load_state_dict(ck0["model_state_dict"], strict=True)
            # Stage A: Freeze everything except classical 2D linear base head (head_even, head_odd = 396 params)
            for p in model.parameters():
                p.requires_grad = False
            for p in list(model.backbone.head_even.parameters()) + list(model.backbone.head_odd.parameters()):
                p.requires_grad = True

            # Precompute cached Stage A (60 ep, bs=256, lr=3e-3 matching V2-QFH Stage A budget)
            opt_a = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-4)
            sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=60, eta_min=1e-5)
            rng = np.random.default_rng(seed)
            n_tr = sa_cache["tr_z_m"].shape[0]
            best_a_mae = float("inf")
            best_a_sd = None
            for ep in range(60):
                tau = max(0.0, 1.0 - ep / 42.0) if ep < 42 else 0.0
                model.train()
                perm = torch.from_numpy(rng.permutation(n_tr).astype(np.int64))
                for s in range(0, n_tr, 256):
                    bi = perm[s : s + 256]
                    opt_a.zero_grad(set_to_none=True)
                    zm = sa_cache["tr_z_m"][bi]
                    ang = sa_cache["tr_angles_rad"][bi]
                    g3d = sa_cache["tr_gate_3d"][bi]
                    ce, co = model.backbone.head_even(zm), model.backbone.head_odd(zm)
                    e2d = torch.einsum("bc,bcp->bp", torch.cat([ce, g3d * co], dim=-1), fourier_basis(ang, 6))
                    loss, _ = compute_loss_stage_a_cached(
                        {"pred_raw": e2d, "gate": None}, sa_cache["tr_e_3d_corr"][bi],
                        sa_cache["tr_targets_kj"][bi], sa_cache["tr_angle_order"][bi], sa_cache["tr_has_chiral"][bi], tau=tau,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 10.0)
                    opt_a.step()
                sched_a.step()
                if ((ep + 1) % 10 == 0) or (ep + 1 == 60):
                    model.eval()
                    with torch.no_grad():
                        zv, av, gv = sa_cache["va_z_m"], sa_cache["va_angles_rad"], sa_cache["va_gate_3d"]
                        pv = torch.einsum("bc,bcp->bp", torch.cat([model.backbone.head_even(zv), gv * model.backbone.head_odd(zv)], dim=-1), fourier_basis(av, 6)) + sa_cache["va_e_3d_corr"]
                    vm = compute_metrics_from_raw(pv, val_meta, 0.0)
                    if vm["curve_MAE"] < best_a_mae:
                        best_a_mae = vm["curve_MAE"]
                        best_a_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            assert best_a_sd is not None
            model.load_state_dict(best_a_sd, strict=True)

            # Stage B: Unfreeze all (backbone lr=3e-4, head_even/odd lr=2e-3, 12 ep, bs=128)
            for p in model.parameters():
                p.requires_grad = True
            head_set = set(model.backbone.head_even.parameters()) | set(model.backbone.head_odd.parameters())
            bb_params = [p for p in model.parameters() if p not in head_set]
            opt_b = torch.optim.AdamW([{"params": bb_params, "lr": 3e-4}, {"params": list(head_set), "lr": 2e-3}], weight_decay=1e-4)
        else:
            # V2_ClassDyn_Control (1,143-param ClassicDynAmpFourierHead)
            model = GrappaGPS3DLiteClassDyn(dropout=0.05)
            model.load_v2_checkpoint(v2_ckpt_path)
            model.freeze_backbone_for_stage_a()
            opt_a = torch.optim.AdamW(model.dyn_head.param_groups(3e-3, 1e-2), weight_decay=1e-4)
            sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=60, eta_min=1e-5)
            rng = np.random.default_rng(seed)
            n_tr = sa_cache["tr_z_m"].shape[0]
            best_a_mae = float("inf")
            best_a_sd = None
            for ep in range(60):
                tau = max(0.0, 1.0 - ep / 42.0) if ep < 42 else 0.0
                model.dyn_head.train()
                perm = torch.from_numpy(rng.permutation(n_tr).astype(np.int64))
                for s in range(0, n_tr, 256):
                    bi = perm[s : s + 256]
                    opt_a.zero_grad(set_to_none=True)
                    out_h = model.dyn_head(sa_cache["tr_z_m"][bi], sa_cache["tr_has_chiral"][bi], sa_cache["tr_angles_rad"][bi])
                    loss, _ = compute_loss_stage_a_cached(
                        out_h, sa_cache["tr_e_3d_corr"][bi], sa_cache["tr_targets_kj"][bi],
                        sa_cache["tr_angle_order"][bi], sa_cache["tr_has_chiral"][bi], tau=tau,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.dyn_head.parameters(), 10.0)
                    opt_a.step()
                sched_a.step()
                if ((ep + 1) % 10 == 0) or (ep + 1 == 60):
                    model.dyn_head.eval()
                    with torch.no_grad():
                        pv = torch.cat([
                            model.dyn_head(sa_cache["va_z_m"][s:s+256], sa_cache["va_has_chiral"][s:s+256], sa_cache["va_angles_rad"][s:s+256])["pred_raw"] + sa_cache["va_e_3d_corr"][s:s+256]
                            for s in range(0, sa_cache["va_z_m"].shape[0], 256)
                        ], dim=0)
                    vm = compute_metrics_from_raw(pv, val_meta, 0.0)
                    if vm["curve_MAE"] < best_a_mae:
                        best_a_mae = vm["curve_MAE"]
                        best_a_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            assert best_a_sd is not None
            model.load_state_dict(best_a_sd, strict=True)
            model.unfreeze_for_stage_b()
            opt_b = torch.optim.AdamW(model.stage_b_param_groups(3e-4, 2e-3), weight_decay=1e-4)

        preflight = verify_model_axis_and_fft(model, sym_batch, is_3dlite=True, qfh_module=None)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=12, eta_min=1e-5)
        rng_b = np.random.default_rng(seed + 1000)
        best_b_mae = float("inf")
        best_b_ep = -1
        best_b_val = None
        best_b_sd = None

        for ep in range(12):
            tau = max(0.0, 1.0 - ep / 8.0) if ep < 8 else 0.0
            model.train()
            perm = rng_b.permutation(train_idx)
            for s in range(0, len(perm), 128):
                b = collate_3dlite(cache, full_pack["radar_3d"], full_pack["split_valid"], idx_to_pos, perm[s : s + 128])
                opt_b.zero_grad(set_to_none=True)
                out = model(b)
                loss, _ = compute_composite_loss(out, b, tau=tau, achiral_gate_l1=0.05)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"NaN loss in Exp 2B {arm_type} s{seed} ep={ep+1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 10.0)
                opt_b.step()
            sched_b.step()
            if ((ep + 1) % 3 == 0) or (ep + 1 == 12):
                raw_v, g_v, ms_v = predict_raw_on_batches(model, val_batches)
                vm = compute_metrics_from_raw(raw_v, val_meta, ms_v, g_v)
                if vm["curve_MAE"] < best_b_mae:
                    best_b_mae = vm["curve_MAE"]
                    best_b_ep = ep + 1
                    best_b_val = vm
                    best_b_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [Exp2B {arm_type} s{seed}] ep={ep+1:02d}/12 val_MAE={vm['curve_MAE']:.4f} 1RT={vm['low_mae_1RT']:.4f}", flush=True)

        assert best_b_sd is not None and best_b_val is not None
        model.load_state_dict(best_b_sd, strict=True)
        post_pre = verify_model_axis_and_fft(model, sym_batch, is_3dlite=True, qfh_module=None)
        raw_t, _, ms_t = predict_raw_on_batches(model, test_batches)
        pred_t_orig = align_zero_gauge(raw_t, tau=0.0)[t_inv].numpy()
        np.save(pr_p, pred_t_orig.astype(np.float32))
        atomic_torch_save({"model_state_dict": best_b_sd, "best_epoch": best_b_ep, "val_best": best_b_val}, ck_p)

        sres = {
            "arm": arm_type, "seed": seed,
            "stageA_best_val_MAE": round(best_a_mae, 4),
            "stageB_best_epoch": best_b_ep,
            "stageB_best_val": best_b_val,
            "nn_ms_per_scan_cpu": round(ms_t, 3),
            "preflight": post_pre,
            "elapsed_min": round((time.perf_counter() - t_s0) / 60.0, 2),
        }
        atomic_write_json(js_p, sres)
        return sres, pred_t_orig

    # Run both classical continuation controls across all 3 seeds + load locked V2.0-QFH-DynAmp
    preds_by_arm: Dict[str, np.ndarray] = {}
    nn_ms_by_arm: Dict[str, float] = {}
    for arm_type in ("V2_Classical_Cont", "V2_ClassDyn_Control"):
        s_preds, s_ms = [], []
        for s in V2_SEEDS:
            sr, pt = run_arm_seed(arm_type, s)
            s_preds.append(pt)
            s_ms.append(float(sr["nn_ms_per_scan_cpu"]))
        preds_by_arm[arm_type] = np.stack(s_preds, axis=0)  # [3, 7016, 24]
        nn_ms_by_arm[arm_type] = round(float(np.mean(s_ms)), 3)

    qfp = torch.load(V2_QFH_PRED_PT, map_location="cpu", weights_only=True)
    preds_by_arm["V2_QFH_DynAmp"] = qfp["v2_qfh_seed_preds_zg"].numpy()
    nn_ms_by_arm["V2_QFH_DynAmp"] = 1.04

    # Evaluate per-seed Mean±Std and 3-seed Ensemble on exact blind test (n=7,016)
    arm_eval: Dict[str, Any] = {}
    t17_rows: List[Dict[str, Any]] = []
    for arm_name, s_arr in preds_by_arm.items():
        seed_ms, seed_ps = [], []
        for k in range(3):
            m, ps = compute_thermo_metrics_exact(s_arr[k], test_targs_orig, test_ang_deg_orig)
            m["chiral_MAE"] = round(float(ps["scan_mae"][test_chiral_orig].mean()), 4)
            m["achiral_MAE"] = round(float(ps["scan_mae"][~test_chiral_orig].mean()), 4)
            seed_ms.append(m)
            seed_ps.append(ps)
        ens_pred = s_arr.mean(axis=0)
        ens_pred = ens_pred - ens_pred.min(axis=1, keepdims=True)
        em, eps = compute_thermo_metrics_exact(ens_pred, test_targs_orig, test_ang_deg_orig)
        em["chiral_MAE"] = round(float(eps["scan_mae"][test_chiral_orig].mean()), 4)
        em["achiral_MAE"] = round(float(eps["scan_mae"][~test_chiral_orig].mean()), 4)

        ms_agg = {}
        for mk in ("curve_MAE", "curve_RMSE", "low_mae_1RT", "barrier_MAE", "chiral_MAE", "achiral_MAE", "boltzmann_JSD_298K"):
            vals = [float(x[mk]) for x in seed_ms]
            ms_agg[mk] = round(float(np.mean(vals)), 4)
            ms_agg[f"{mk}_std"] = round(float(np.std(vals)), 4)

        avg_ps = {
            "scan_mae": np.mean([p["scan_mae"] for p in seed_ps], axis=0),
            "low_mae_mol": np.mean([p["low_mae_mol"] for p in seed_ps], axis=0),
            "low_err_sum": np.mean([p["low_err_sum"] for p in seed_ps], axis=0),
            "low_cnt": seed_ps[0]["low_cnt"],
            "barrier_err": np.mean([p["barrier_err"] for p in seed_ps], axis=0),
            "jsd": np.mean([p["jsd"] for p in seed_ps], axis=0),
        }
        arm_eval[arm_name] = {"mean_std": ms_agg, "ensemble": em, "avg_ps": avg_ps, "ens_ps": eps, "nn_ms_per_scan": nn_ms_by_arm[arm_name]}
        for mode_l, d in (("3seed_mean", ms_agg), ("3seed_ensemble", em)):
            t17_rows.append({
                "arm": f"{arm_name}_{mode_l}",
                "curve_MAE": d["curve_MAE"], "curve_RMSE": d["curve_RMSE"], "MAE_1RT": d["low_mae_1RT"],
                "barrier_MAE": d["barrier_MAE"], "chiral_MAE": d["chiral_MAE"], "achiral_MAE": d["achiral_MAE"],
                "JSD_298K": d["boltzmann_JSD_298K"], "nn_ms_per_scan_cpu": nn_ms_by_arm[arm_name],
            })

    exp2b_boot = {}
    for mode_k, ps_key in (("Ensemble", "ens_ps"), ("SingleMean", "avg_ps")):
        for a, b in (("V2_QFH_DynAmp", "V2_Classical_Cont"), ("V2_QFH_DynAmp", "V2_ClassDyn_Control"), ("V2_ClassDyn_Control", "V2_Classical_Cont")):
            pa, pb = arm_eval[a][ps_key], arm_eval[b][ps_key]
            exp2b_boot[f"{a}_vs_{b}_{mode_k}"] = {
                "curve_MAE": scaffold_group_paired_bootstrap(pa["scan_mae"], pb["scan_mae"], gcodes_test, 5000, 42),
                "MAE_1RT": scaffold_group_paired_bootstrap(
                    pa["low_mae_mol"], pb["low_mae_mol"], gcodes_test, 5000, 42,
                    a_num=pa["low_err_sum"], b_num=pb["low_err_sum"], cnt=pb["low_cnt"],
                ),
                "barrier_MAE": scaffold_group_paired_bootstrap(pa["barrier_err"], pb["barrier_err"], gcodes_test, 5000, 42),
                "chiral_MAE": scaffold_group_paired_bootstrap(pa["scan_mae"][test_chiral_orig], pb["scan_mae"][test_chiral_orig], gcodes_test[test_chiral_orig], 5000, 42),
                "JSD_298K": scaffold_group_paired_bootstrap(pa["jsd"], pb["jsd"], gcodes_test, 5000, 42),
            }

    write_csv_atomic(PAPER_TAB / "table17_v2_56k_fair_continuation_controls.csv", list(t17_rows[0].keys()), t17_rows)
    return {
        "arms": {k: {"mean_std": v["mean_std"], "ensemble": v["ensemble"], "nn_ms_per_scan": v["nn_ms_per_scan"]} for k, v in arm_eval.items()},
        "bootstrap": exp2b_boot,
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    cache = load_cache(CACHE_FILE)
    exp2a = run_exp2a_v1_bounded_controls(cache)
    atomic_write_json(SUITE_DIR / "phase3_exp2a_summary.json", {"finished_at": now_iso(), "exp2a": exp2a})
    exp2b = run_exp2b_v2_fair_continuation(cache)
    summary = {
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "exp2a_v1_bounded_controls": exp2a,
        "exp2b_v2_fair_continuation": exp2b,
    }
    atomic_write_json(SUITE_DIR / "phase3_summary.json", summary)
    print(f"[PHASE 3 DONE] Saved phase3_summary.json + table16/17 CSVs in {summary['elapsed_min']:.2f} min", flush=True)


if __name__ == "__main__":
    main()
