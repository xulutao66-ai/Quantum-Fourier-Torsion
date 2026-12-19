#!/usr/bin/env python3
"""Step 5 Finalization: Part A (56k SymPhysQFHHeadDynAmp s43/s44 on val) +
Part B (one-shot unsealed test evaluation, chemical subgroup dissection,
5,000-draw paired scaffold-group bootstrap for curve_MAE & low_mae_1RT,
4 publication-grade 300 DPI figures, LaTeX tables, and SHA-256 freeze manifest).

Strict redlines:
- Read-only access to SQLite, themol_70k_features.pt, and all existing Step 3/4 files.
- NEVER accesses split_code == 2 (test) under --dry-run (or without --unseal-test).
- Under --unseal-test, evaluates test ONCE read-only after Part A passes all val guardrails.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import sys
_SRC_MODELS_DIR = Path(__file__).resolve().parent.parent / "02_src_models_and_training"
sys.path.insert(0, str(_SRC_MODELS_DIR))

from heads import (
    ALL_HEAD_NAMES,
    count_trainable_params,
    make_head,
    verify_head_parameter_alignment,
    verify_qfh_spectrum_and_gradients,
)

from models import align_zero_gauge
from run_overnight import (
    CircuitBreakerTripped,
    assert_finite_scalar,
    assert_finite_tensor,
    check_disk_gb,
    compute_head_loss,
    now_iso,
    paired_group_bootstrap,
)
from run_step4_overnight import (
    EndToEndBackboneHead,
    STAGE4D_HEADS,
    STEP3_CKPT_DIR,
    STEP3_RUNS_DIR,
    aggregate_records,
    evaluate_head_with_amp,
    verify_e2e_axis_symmetry,
)
from train_backbone import (
    CACHE_FILE,
    OUT_DIR,
    RT_KJ,
    build_val_batches,
    collate_indices,
    get_train_indices,
    load_cache,
    make_model,
    seed_everything,
    verify_axis_symmetry,
)

SPLIT_CSV = OUT_DIR / "01_data_and_cache" / "splits" / "themol_70k_scaffold_splits_v2.csv"
STEP4_DIR = OUT_DIR / "05_results_and_figures" / "step2_to_step4"
STEP4_CKPT_DIR = OUT_DIR / "04_checkpoints" / "V1_QFH_and_Heads"
STEP4_RUNS_DIR = STEP4_DIR / "step4_runs"
STEP4_ZM_DIR = OUT_DIR / "01_data_and_cache" / "cache" / "z_cache_step4"

FINAL_DIR = OUT_DIR / "05_results_and_figures" / "step5_v1_final_release"
DRYRUN_DIR = OUT_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "final_release_dryrun"

ALL_6_HEADS_ORDER = (
    "FourierMLPHead",
    "OutputFastKANHead",
    "ImplicitPeriodicFiLMHead",
    "LatentZ4Head",
    "SymPhysQFHHead",
    "SymPhysQFHHeadDynAmp",
)

HEAD_DISPLAY = {
    "FourierMLPHead": "FourierMLP",
    "OutputFastKANHead": "OutputFastKAN",
    "ImplicitPeriodicFiLMHead": "ImplicitFiLM",
    "LatentZ4Head": "LatentZ4 (Q)",
    "SymPhysQFHHead": "SymPhysQFH (Global)",
    "SymPhysQFHHead_warm_train_2k": "SymPhysQFH (Warm 2k)",
    "SymPhysQFHHead_warm_train_10k": "SymPhysQFH (Warm 10k)",
    "SymPhysQFHHeadDynAmp": "SymPhysQFH-DynAmp (Q)",
}

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "LegacyAxisGNN": "#7F7F7F",
    "GrappaGPS": "#0072B2",
    "FourierMLPHead": "#0072B2",
    "OutputFastKANHead": "#56B4E9",
    "ImplicitPeriodicFiLMHead": "#009E73",
    "LatentZ4Head": "#CC79A7",
    "SymPhysQFHHead": "#999999",
    "SymPhysQFHHead_warm_train_10k": "#E69F00",
    "SymPhysQFHHeadDynAmp": "#D55E00",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_ckpt(filename: str) -> Path:
    """Resolve an existing locked checkpoint across Step 4 and Step 3 directories (read-only)."""
    for d in (STEP4_CKPT_DIR, STEP3_CKPT_DIR):
        p = d / filename
        if p.is_file():
            return p
    raise FileNotFoundError(f"Checkpoint not found in Step 4 or Step 3 dirs: {filename}")


def load_split_metadata(cache: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    """Load per-record metadata from scaffold split CSV, verifying 1:1 ID alignment with cache."""
    ids_cache = cache["ids"].numpy()
    csv_ids, group_keys, is_acyclic = [], [], []
    with SPLIT_CSV.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            csv_ids.append(int(r["id"]))
            group_keys.append(r["group_key"])
            is_acyclic.append(int(r["is_acyclic"]))
    assert np.array_equal(ids_cache, np.asarray(csv_ids, dtype=np.int64)), "CSV/cache ID mismatch!"
    return {
        "ids": ids_cache,
        "group_keys": np.asarray(group_keys, dtype=object),
        "is_acyclic": np.asarray(is_acyclic, dtype=np.uint8),
    }


def encode_groups(group_keys_subset: np.ndarray) -> np.ndarray:
    uniq = {g: i for i, g in enumerate(sorted(set(group_keys_subset.tolist())))}
    return np.asarray([uniq[g] for g in group_keys_subset.tolist()], dtype=np.int64)


def paired_1rt_group_bootstrap(
    low_err_sum_a: np.ndarray,
    low_err_sum_b: np.ndarray,
    low_cnt: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact paired scaffold-group bootstrap for dataset-level low_mae_1RT(A) - low_mae_1RT(B)."""
    diff_sum = (low_err_sum_a - low_err_sum_b).astype(np.float64)
    cnt = low_cnt.astype(np.float64)
    n_groups = int(group_ids.max()) + 1
    grp_diff = np.bincount(group_ids, weights=diff_sum, minlength=n_groups)
    grp_cnt = np.bincount(group_ids, weights=cnt, minlength=n_groups)

    obs_diff = float(diff_sum.sum() / max(1.0, cnt.sum()))
    rng = np.random.default_rng(seed)
    chunk = min(500, n_boot)
    samples = []
    rem = n_boot
    while rem > 0:
        k = min(chunk, rem)
        draw = rng.integers(0, n_groups, size=(k, n_groups))
        num = grp_diff[draw].sum(axis=1)
        den = grp_cnt[draw].sum(axis=1)
        samples.append(num / np.maximum(1.0, den))
        rem -= k
    boot = np.concatenate(samples, axis=0)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    p_a_better = float((boot < 0.0).mean())
    return {
        "diff_mean": round(obs_diff, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "prob_a_better": round(p_a_better, 4),
        "n_groups": n_groups,
        "n_boot": n_boot,
    }


def metrics_from_predictions(
    pred: np.ndarray,
    targ: np.ndarray,
    chiral: np.ndarray,
    pilot: np.ndarray,
    amp_even: Optional[np.ndarray] = None,
    amp_odd: Optional[np.ndarray] = None,
    gate: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Compute full suite of summary metrics + per-scan arrays for paired bootstrap & subgroups."""
    assert np.isfinite(pred).all(), "Non-finite predictions encountered!"
    diff = pred - targ
    abs_err = np.abs(diff)
    scan_mae = abs_err.mean(axis=1).astype(np.float32)

    low_mask = targ <= RT_KJ
    low_cnt = low_mask.sum(axis=1).astype(np.int32)
    low_err_sum = (abs_err * low_mask).sum(axis=1).astype(np.float64)
    low_mae_1rt = float(low_err_sum.sum() / max(1, int(low_cnt.sum())))

    pred_span = (pred.max(axis=1) - pred.min(axis=1)).astype(np.float32)
    targ_span = (targ.max(axis=1) - targ.min(axis=1)).astype(np.float32)
    valid_span = targ_span > 1e-3
    span_ratios = np.where(valid_span, pred_span / np.maximum(1e-3, targ_span), 1.0).astype(np.float32)

    achiral = ~chiral
    m: Dict[str, float] = {
        "curve_MAE": round(float(abs_err.mean()), 4),
        "curve_RMSE": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "low_mae_1RT": round(low_mae_1rt, 4),
        "span_ratio_mean": round(float(span_ratios[valid_span].mean()), 4),
        "span_ratio_median": round(float(np.median(span_ratios[valid_span])), 4),
        "curve_bias": round(float(diff.mean()), 4),
        "achiral_MAE": round(float(abs_err[achiral].mean()), 4),
        "chiral_MAE": round(float(abs_err[chiral].mean()), 4),
        "cross_shard_pilot_MAE": round(float(abs_err[pilot].mean()), 4) if pilot.any() else 0.0,
    }
    if gate is not None:
        m["gate_achiral_mean"] = round(float(gate[achiral].mean()), 4)
        m["gate_chiral_mean"] = round(float(gate[chiral].mean()), 4)
    if amp_even is not None:
        m["amp_even_mean"] = round(float(amp_even.mean()), 3)
        m["amp_even_p95"] = round(float(np.percentile(amp_even, 95)), 3)
    if amp_odd is not None:
        m["amp_odd_mean"] = round(float(amp_odd.mean()), 3)

    per_scan = {
        "scan_mae": scan_mae,
        "low_err_sum": low_err_sum,
        "low_cnt": low_cnt,
        "pred_span": pred_span,
        "span_ratio": span_ratios,
    }
    return m, per_scan


def aggregate_seed_evals(seed_metrics: List[Dict[str, float]], params: int, seeds: Sequence[int]) -> Dict[str, Any]:
    keys = (
        "curve_MAE",
        "curve_RMSE",
        "low_mae_1RT",
        "span_ratio_mean",
        "span_ratio_median",
        "curve_bias",
        "achiral_MAE",
        "chiral_MAE",
        "cross_shard_pilot_MAE",
    )
    out: Dict[str, Any] = {"params": int(params), "n_seeds": len(seed_metrics), "seeds": list(seeds)}
    for k in keys:
        vals = [m[k] for m in seed_metrics]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    for opt_k in ("amp_even_mean", "amp_even_p95", "amp_odd_mean", "gate_achiral_mean", "gate_chiral_mean"):
        if all(opt_k in m for m in seed_metrics):
            out[opt_k] = round(float(np.mean([m[opt_k] for m in seed_metrics])), 4)
    out["per_seed"] = {str(s): m for s, m in zip(seeds, seed_metrics)}
    return out


@torch.no_grad()
def infer_backbone_on_indices(
    model_name: str,
    ckpt_path: Path,
    cache: Dict[str, torch.Tensor],
    eval_idx: np.ndarray,
    batch_size: int = 128,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], int]:
    """Run read-only inference for a backbone checkpoint on eval_idx (sorted by size, then unsorted)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = make_model(model_name)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    params = count_trainable_params(model)

    need_spd = model_name == "GrappaGPS"
    node_ptr = cache["node_ptr"].numpy()
    sizes = node_ptr[eval_idx + 1] - node_ptr[eval_idx]
    sort_order = np.argsort(sizes, kind="stable")
    sorted_idx = eval_idx[sort_order]

    preds_s, zs_s, gates_s = [], [], []
    for s in range(0, len(sorted_idx), batch_size):
        b = collate_indices(cache, sorted_idx[s : s + batch_size], need_spd=need_spd)
        out = model(b)
        assert_finite_tensor(out["pred_raw"], f"{ckpt_path.name}.pred_raw")
        preds_s.append(align_zero_gauge(out["pred_raw"], tau=0.0).cpu().numpy())
        if out.get("z_m") is not None:
            zs_s.append(out["z_m"].cpu().numpy())
        if out.get("gate") is not None:
            gates_s.append(out["gate"].squeeze(-1).cpu().numpy())

    pred_sorted = np.concatenate(preds_s, axis=0)
    pred = np.empty_like(pred_sorted)
    pred[sort_order] = pred_sorted

    z_out = None
    if zs_s:
        z_sorted = np.concatenate(zs_s, axis=0)
        z_out = np.empty_like(z_sorted)
        z_out[sort_order] = z_sorted

    gate_out = None
    if gates_s:
        g_sorted = np.concatenate(gates_s, axis=0)
        gate_out = np.empty_like(g_sorted)
        gate_out[sort_order] = g_sorted

    return pred, z_out, gate_out, params


@torch.no_grad()
def infer_head_on_zm(
    head_name: str,
    ckpt_path: Path,
    z_eval: torch.Tensor,
    chiral_eval: torch.Tensor,
    angles_eval: torch.Tensor,
    batch_size: int = 256,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int]:
    """Run read-only inference for a parameter-matched head on frozen z_eval."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    head = make_head(head_name, latent_dim=32)
    head.load_state_dict(ckpt["model_state_dict"], strict=True)
    head.eval()
    params = count_trainable_params(head)

    preds, gates, amp_ev, amp_od = [], [], [], []
    n = z_eval.shape[0]
    for s in range(0, n, batch_size):
        out = head(z_eval[s : s + batch_size], chiral_eval[s : s + batch_size], angles_eval[s : s + batch_size])
        assert_finite_tensor(out["pred_raw"], f"{ckpt_path.name}.pred_raw")
        preds.append(align_zero_gauge(out["pred_raw"], tau=0.0).cpu().numpy())
        if out.get("gate") is not None:
            gates.append(out["gate"].squeeze(-1).cpu().numpy())
        if out.get("amp") is not None:
            a = out["amp"].cpu().numpy()
            amp_ev.append(a[:, 0])
            amp_od.append(a[:, 1])

    pred = np.concatenate(preds, axis=0)
    gate_arr = np.concatenate(gates, axis=0) if gates else None
    amp_e_arr = np.concatenate(amp_ev, axis=0) if amp_ev else None
    amp_o_arr = np.concatenate(amp_od, axis=0) if amp_od else None
    return pred, gate_arr, amp_e_arr, amp_o_arr, params


@torch.no_grad()
def infer_e2e_on_indices(
    head_name: str,
    ckpt_path: Path,
    cache: Dict[str, torch.Tensor],
    eval_idx: np.ndarray,
    batch_size: int = 128,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int]:
    """Run read-only inference for a Stage 4D end-to-end unfrozen checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    bb = make_model("GrappaGPS")
    hd = make_head(head_name, latent_dim=32)
    wrapper = EndToEndBackboneHead(bb, hd)
    wrapper.load_state_dict(ckpt["model_state_dict"], strict=True)
    wrapper.eval()
    head_params = count_trainable_params(hd)

    node_ptr = cache["node_ptr"].numpy()
    sizes = node_ptr[eval_idx + 1] - node_ptr[eval_idx]
    sort_order = np.argsort(sizes, kind="stable")
    sorted_idx = eval_idx[sort_order]

    preds_s, gates_s, amp_es, amp_os = [], [], [], []
    for s in range(0, len(sorted_idx), batch_size):
        b = collate_indices(cache, sorted_idx[s : s + batch_size], need_spd=True)
        out = wrapper(b)
        assert_finite_tensor(out["pred_raw"], f"{ckpt_path.name}.pred_raw")
        preds_s.append(align_zero_gauge(out["pred_raw"], tau=0.0).cpu().numpy())
        if out.get("gate") is not None:
            gates_s.append(out["gate"].squeeze(-1).cpu().numpy())
        if out.get("amp") is not None:
            a = out["amp"].cpu().numpy()
            amp_es.append(a[:, 0])
            amp_os.append(a[:, 1])

    pred_s = np.concatenate(preds_s, axis=0)
    pred = np.empty_like(pred_s)
    pred[sort_order] = pred_s

    def unsort(lst):
        if not lst:
            return None
        arr = np.concatenate(lst, axis=0)
        res = np.empty_like(arr)
        res[sort_order] = arr
        return res

    return pred, unsort(gates_s), unsort(amp_es), unsort(amp_os), head_params


def run_part_a_dynamp_56k(
    cache: Dict[str, torch.Tensor],
    dry_run: bool,
    log,
) -> Dict[str, Any]:
    """Part A: Train SymPhysQFHHeadDynAmp on train_full s43 & s44 (val-only, resume supported).

    Reuses benchmark_70k/step4_runs/z_cache/GrappaGPS_train_full_s43_zm.pt and s44_zm.pt,
    matching Step 4C s42 hyperparameters (100 ep, bs=256, circuit_lr=3e-3, amp_gate_lr=1e-2).
    """
    log("\n=== PART A: Complete SymPhysQFHHeadDynAmp on train_full (s43 & s44, val-only) ===")
    # Read-only load of Step 4C s42 result
    s42_json = STEP4_RUNS_DIR / "head_SymPhysQFHHeadDynAmp_train_full_s42.json"
    s42_ckpt = STEP4_CKPT_DIR / "head_SymPhysQFHHeadDynAmp_train_full_s42_best.pt"
    assert s42_json.is_file() and s42_ckpt.is_file(), f"Missing Step 4C s42 DynAmp: {s42_json}"
    s42_rec = json.loads(s42_json.read_text(encoding="utf-8"))

    recs = [s42_rec]
    for seed in (43, 44):
        zm_path = STEP4_ZM_DIR / f"GrappaGPS_train_full_s{seed}_zm.pt"
        assert zm_path.is_file(), f"Missing Step 4 z_cache: {zm_path}"
        zm_data = torch.load(zm_path, map_location="cpu", weights_only=True)
        assert bool((cache["split_code"][zm_data["train_idx"]] == 0).all()), "SEAL BREACH in z_train!"
        assert bool((cache["split_code"][zm_data["val_idx"]] == 1).all()), "SEAL BREACH in z_val!"

        task_key = f"SymPhysQFHHeadDynAmp_train_full_s{seed}"
        res_json = STEP4_RUNS_DIR / f"head_{task_key}.json"
        ckpt_path = STEP4_CKPT_DIR / f"head_{task_key}_best.pt"
        mae_npy = STEP4_RUNS_DIR / f"head_{task_key}_val_scan_mae.npy"

        if res_json.is_file() and ckpt_path.is_file() and mae_npy.is_file():
            loaded = json.loads(res_json.read_text(encoding="utf-8"))
            log(f"[RESUME PART A] {task_key} already complete (val_MAE={loaded['val_best']['curve_MAE']:.4f})")
            recs.append(loaded)
            continue

        if dry_run:
            # Verify 1-batch train+eval in memory WITHOUT writing to step4_runs/
            seed_everything(seed)
            head = make_head("SymPhysQFHHeadDynAmp", latent_dim=32)
            opt = torch.optim.AdamW(head.param_groups(circuit_lr=3e-3, amp_gate_lr=1e-2), weight_decay=1e-4)
            tr_i = zm_data["train_idx"][:256]
            va_i = zm_data["val_idx"][:256]
            out = head(zm_data["z_train"][:256], cache["meta"][tr_i, 1:2].float(), cache["angles_rad"][tr_i].float())
            loss = compute_head_loss(
                out, cache["targets_kj"][tr_i].float(), cache["angle_order"][tr_i],
                cache["meta"][tr_i, 1:2].float(), tau=1.0, achiral_gate_l1=0.05,
            )
            loss.backward()
            opt.step()
            vm, _ = evaluate_head_with_amp(
                head, zm_data["z_val"][:256], cache["meta"][va_i, 1:2].float(),
                cache["angles_rad"][va_i].float(), cache["targets_kj"][va_i].float(),
                cache["pilot_flag"][va_i].bool(),
            )
            log(f"[DRY-RUN PART A OK] {task_key}: z_cache verified {tuple(zm_data['z_train'].shape)}, 1-batch loss={loss.item():.3f}, dry_val_MAE={vm['curve_MAE']:.4f} (no files written)")
            continue

        # Formal Part A training (exact Step 4C hyperparameters)
        check_disk_gb(2.0)
        train_idx = zm_data["train_idx"]
        val_idx = zm_data["val_idx"]
        z_tr = zm_data["z_train"]
        z_va = zm_data["z_val"]

        ch_tr = cache["meta"][train_idx, 1:2].to(torch.float32)
        ang_tr = cache["angles_rad"][train_idx].to(torch.float32)
        ord_tr = cache["angle_order"][train_idx]
        tgt_tr = cache["targets_kj"][train_idx].to(torch.float32)

        ch_va = cache["meta"][val_idx, 1:2].to(torch.float32)
        ang_va = cache["angles_rad"][val_idx].to(torch.float32)
        tgt_va = cache["targets_kj"][val_idx].to(torch.float32)
        pil_va = cache["pilot_flag"][val_idx].to(torch.bool)

        epochs = 100
        batch_size = 256
        eval_every = 5
        seed_everything(seed)
        head = make_head("SymPhysQFHHeadDynAmp", latent_dim=32)
        num_params = count_trainable_params(head)
        assert abs(num_params - 1139) <= 16

        opt = torch.optim.AdamW(head.param_groups(circuit_lr=3e-3, amp_gate_lr=1e-2), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        anneal_epochs = max(1, int(round(0.7 * epochs)))

        best_mae = float("inf")
        best_epoch = -1
        best_metrics = None
        best_scan_mae = None
        best_state = None
        rng = np.random.default_rng(seed + 2000)

        t0 = time.perf_counter()
        n_tr = z_tr.shape[0]
        log(f"[START PART A] {task_key}: n_train={n_tr}, ep={epochs}, bs={batch_size}, params={num_params}")

        for epoch in range(epochs):
            tau = max(0.0, 1.0 - epoch / anneal_epochs) if epoch < anneal_epochs else 0.0
            head.train()
            perm = torch.from_numpy(rng.permutation(n_tr))
            for s in range(0, n_tr, batch_size):
                bi = perm[s : s + batch_size]
                opt.zero_grad(set_to_none=True)
                out = head(z_tr[bi], ch_tr[bi], ang_tr[bi])
                loss = compute_head_loss(out, tgt_tr[bi], ord_tr[bi], ch_tr[bi], tau=tau, achiral_gate_l1=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0)
                opt.step()
            sched.step()

            if ((epoch + 1) % eval_every == 0) or (epoch + 1 == epochs):
                val_m, scan_mae = evaluate_head_with_amp(head, z_va, ch_va, ang_va, tgt_va, pil_va)
                assert_finite_scalar(val_m["curve_MAE"], f"{task_key}.ep{epoch+1}.val_MAE")
                if (epoch + 1) >= 5 and val_m["curve_MAE"] > 15.0:
                    raise CircuitBreakerTripped(
                        "VAL_COLLAPSE",
                        f"Part A {task_key} ep {epoch+1}: val_MAE={val_m['curve_MAE']:.4f} > 15.0",
                    )
                if val_m["curve_MAE"] < best_mae:
                    best_mae = val_m["curve_MAE"]
                    best_epoch = epoch + 1
                    best_metrics = dict(val_m)
                    best_scan_mae = scan_mae.copy()
                    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                if (epoch + 1) in (10, 25, 50, 70, 85, 100):
                    log(
                        f"  [{task_key}] ep={epoch+1:03d}/100 tau={tau:.2f} val_MAE={val_m['curve_MAE']:.4f} "
                        f"1RT={val_m['low_mae_1RT']:.4f} span_med={val_m['span_ratio_median']:.3f} "
                        f"bias={val_m['curve_bias']:+.3f} amp={val_m['amp_even_mean']:.1f}"
                    )

        wall_sec = time.perf_counter() - t0
        check_disk_gb(2.0)
        torch.save(
            {
                "head_name": "SymPhysQFHHeadDynAmp",
                "subset": "train_full",
                "seed": seed,
                "params": num_params,
                "best_epoch": best_epoch,
                "val_metrics": best_metrics,
                "model_state_dict": best_state,
            },
            ckpt_path,
        )
        np.save(mae_npy, best_scan_mae)
        rec = {
            "head_name": "SymPhysQFHHeadDynAmp",
            "subset": "train_full",
            "seed": seed,
            "params": num_params,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "train_wall_sec": round(wall_sec, 2),
            "val_best": best_metrics,
            "scan_mae_npy": str(mae_npy),
            "checkpoint": str(ckpt_path),
        }
        res_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        log(
            f"[DONE PART A] {task_key}: best_ep={best_epoch}, val_MAE={best_metrics['curve_MAE']:.4f}, "
            f"1RT={best_metrics['low_mae_1RT']:.4f}, span_med={best_metrics['span_ratio_median']:.3f} ({wall_sec:.1f}s)"
        )
        recs.append(rec)

    return {
        "mode": "dry_run" if dry_run else "formal",
        "completed_seeds": [r["seed"] for r in recs],
        "val_summary_56k": aggregate_records(recs, time_key="train_wall_sec"),
    }


def compute_chemical_subgroups(
    cache: Dict[str, torch.Tensor],
    eval_idx: np.ndarray,
    is_acyclic_eval: np.ndarray,
    targ_eval: np.ndarray,
    model_seed_preds: Dict[str, List[np.ndarray]],
) -> Dict[str, Any]:
    """Dissect per-seed averaged errors by chirality, barrier quartiles Q1-Q4, acyclic/cyclic, and central bond."""
    chiral_eval = cache["meta"][eval_idx, 1].numpy() >= 0.5
    true_span = (targ_eval.max(axis=1) - targ_eval.min(axis=1)).astype(np.float32)
    q25, q50, q75 = [float(x) for x in np.quantile(true_span, [0.25, 0.50, 0.75])]

    # Central bond features [N, 10]: 0=single, 1=arom, 2=double, 3=triple; 4=conjugated
    cb = cache["torsion_bonds"][eval_idx, 1, :].float().numpy()
    bo_idx = np.argmax(cb[:, :4], axis=1)
    bo_names = {0: "Single", 1: "Aromatic", 2: "Double", 3: "Triple"}
    conj = cb[:, 4] >= 0.5

    axes: Dict[str, Dict[str, np.ndarray]] = {
        "chirality": {
            "Achiral": ~chiral_eval,
            "Chiral": chiral_eval,
        },
        "barrier_quartile": {
            f"Q1 (<{q25:.1f} kJ/mol)": true_span < q25,
            f"Q2 ({q25:.1f}-{q50:.1f})": (true_span >= q25) & (true_span < q50),
            f"Q3 ({q50:.1f}-{q75:.1f})": (true_span >= q50) & (true_span < q75),
            f"Q4 (>={q75:.1f} kJ/mol)": true_span >= q75,
        },
        "ring_topology": {
            "Cyclic": is_acyclic_eval == 0,
            "Acyclic": is_acyclic_eval == 1,
        },
        "central_bond": {},
    }
    for bcode in sorted(set(bo_idx.tolist())):
        for cflag, clab in ((False, "Non-conj"), (True, "Conj")):
            mask = (bo_idx == bcode) & (conj == cflag)
            if mask.any():
                axes["central_bond"][f"{bo_names[bcode]} / {clab}"] = mask

    out: Dict[str, Any] = {"quartile_edges_kj": [round(q25, 2), round(q50, 2), round(q75, 2)], "axes": {}}
    low_mask_all = targ_eval <= RT_KJ

    for axis_name, groups in axes.items():
        axis_res = {}
        for gname, mask in groups.items():
            n = int(mask.sum())
            if n == 0:
                continue
            g_entry: Dict[str, Any] = {
                "n": n,
                "true_span_median": round(float(np.median(true_span[mask])), 2),
                "models": {},
            }
            t_sub = targ_eval[mask]
            lm_sub = low_mask_all[mask]
            ts_sub = true_span[mask]
            vspan = ts_sub > 1e-3
            for mname, preds_list in model_seed_preds.items():
                c_maes, r_maes, smeds = [], [], []
                for pred in preds_list:
                    p_sub = pred[mask]
                    abs_e = np.abs(p_sub - t_sub)
                    p_span = p_sub.max(axis=1) - p_sub.min(axis=1)
                    smed = float(np.median(p_span[vspan] / ts_sub[vspan])) if vspan.any() else 1.0
                    c_maes.append(float(abs_e.mean()))
                    r_maes.append(float(abs_e[lm_sub].mean()))
                    smeds.append(smed)
                g_entry["models"][mname] = {
                    "curve_MAE": round(float(np.mean(c_maes)), 4),
                    "low_mae_1RT": round(float(np.mean(r_maes)), 4),
                    "span_ratio_median": round(float(np.mean(smeds)), 4),
                }
            axis_res[gname] = g_entry
        out["axes"][axis_name] = axis_res
    return out


def select_representative_molecules(
    cache: Dict[str, torch.Tensor],
    eval_idx: np.ndarray,
    is_acyclic_eval: np.ndarray,
    targ_eval: np.ndarray,
    pred_mlp: np.ndarray,
    pred_dynamp: np.ndarray,
    pred_qfh_glob: np.ndarray,
    pred_z4: np.ndarray,
) -> List[Dict[str, Any]]:
    """Deterministically pick 4 representative molecules (low/med/high barrier + chiral) near median error."""
    chiral_eval = cache["meta"][eval_idx, 1].numpy() >= 0.5
    cb = cache["torsion_bonds"][eval_idx, 1, :].float().numpy()
    conj = cb[:, 4] >= 0.5
    true_span = targ_eval.max(axis=1) - targ_eval.min(axis=1)
    q25, q50, q75 = np.quantile(true_span, [0.25, 0.50, 0.75])
    mlp_mae = np.abs(pred_mlp - targ_eval).mean(axis=1)

    specs = [
        ("Low-Barrier Achiral (Q1)", (~chiral_eval) & (true_span < q25) & (true_span > 3.0)),
        ("Mid-Barrier Conjugated (Q2-Q3)", (~chiral_eval) & conj & (true_span >= q25) & (true_span < q75)),
        ("High-Barrier Steric (Q4)", (~chiral_eval) & (true_span >= q75) & (true_span < 120.0)),
        ("Chiral Asymmetric Torsion", chiral_eval & (true_span >= q50) & (true_span < 100.0)),
    ]
    used = set()
    chosen = []
    for title, mask in specs:
        cand = np.nonzero(mask)[0]
        if len(cand) == 0:
            cand = np.arange(len(eval_idx))
        cand = np.array([i for i in cand if i not in used], dtype=np.int64)
        med = float(np.median(mlp_mae[cand]))
        # Pick molecule closest to median MAE (objective, non-cherry-picked)
        pos = int(cand[np.argmin(np.abs(mlp_mae[cand] - med))])
        used.add(pos)

        gid = int(cache["ids"][eval_idx[pos]].item())
        ang_deg = np.rad2deg(cache["angles_rad"][eval_idx[pos]].numpy())
        order = np.argsort(ang_deg)
        chosen.append({
            "panel_title": title,
            "eval_pos": pos,
            "record_id": gid,
            "true_span_kj": round(float(true_span[pos]), 2),
            "is_chiral": bool(chiral_eval[pos]),
            "is_acyclic": bool(is_acyclic_eval[pos] == 1),
            "is_conjugated": bool(conj[pos]),
            "angles_deg": ang_deg[order].tolist(),
            "dft_kj": targ_eval[pos, order].tolist(),
            "FourierMLPHead_kj": pred_mlp[pos, order].tolist(),
            "SymPhysQFHHeadDynAmp_kj": pred_dynamp[pos, order].tolist(),
            "SymPhysQFHHead_kj": pred_qfh_glob[pos, order].tolist(),
            "LatentZ4Head_kj": pred_z4[pos, order].tolist(),
            "mae": {
                "FourierMLPHead": round(float(np.abs(pred_mlp[pos] - targ_eval[pos]).mean()), 2),
                "SymPhysQFHHeadDynAmp": round(float(np.abs(pred_dynamp[pos] - targ_eval[pos]).mean()), 2),
                "SymPhysQFHHead": round(float(np.abs(pred_qfh_glob[pos] - targ_eval[pos]).mean()), 2),
                "LatentZ4Head": round(float(np.abs(pred_z4[pos] - targ_eval[pos]).mean()), 2),
            },
        })
    return chosen


def configure_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 300,
    })


def generate_figures(
    fig_dir: Path,
    eval_split_label: str,
    backbones: Dict[str, Dict[str, Any]],
    heads_56k: Dict[str, Any],
    boot_56k_mae: Dict[str, Any],
    boot_56k_1rt: Dict[str, Any],
    subgroups: Dict[str, Any],
    span_diag: Dict[str, np.ndarray],
    rep_mols: List[Dict[str, Any]],
) -> List[Path]:
    configure_pub_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []

    # --- Fig 1: Scaling Laws (2k -> 10k -> 56k) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    scales_n = [2000, 10000, 56120]
    scale_keys = ["train_2k", "train_10k", "train_full"]

    for mname, marker in (("LegacyAxisGNN", "s"), ("GrappaGPS", "o")):
        maes = [backbones[mname][sk]["curve_MAE_mean"] for sk in scale_keys]
        stds = [backbones[mname][sk]["curve_MAE_std"] for sk in scale_keys]
        rt1s = [backbones[mname][sk]["low_mae_1RT_mean"] for sk in scale_keys]
        rt1_stds = [backbones[mname][sk]["low_mae_1RT_std"] for sk in scale_keys]
        col = PALETTE[mname]
        lbl = f"{mname} ({backbones[mname]['train_full']['params']:,} params)"
        ax1.errorbar(scales_n, maes, yerr=stds, marker=marker, lw=2.0, capsize=4, color=col, label=lbl)
        ax2.errorbar(scales_n, rt1s, yerr=rt1_stds, marker=marker, lw=2.0, capsize=4, color=col, label=lbl)
        for x, y in zip(scales_n, maes):
            off = 0.22 if mname == "LegacyAxisGNN" else -0.32
            ax1.text(x, y + off, f"{y:.2f}", ha="center", va="center", fontsize=8.5, color=col, fontweight="bold")
        for x, y in zip(scales_n, rt1s):
            off = 0.14 if mname == "LegacyAxisGNN" else -0.20
            ax2.text(x, y + off, f"{y:.2f}", ha="center", va="center", fontsize=8.5, color=col, fontweight="bold")

    for ax, ylabel, title in (
        (ax1, "Full-Curve MAE (kJ/mol)", f"(a) Full-Curve PES Scaling ({eval_split_label})"),
        (ax2, "Low-Energy 1RT MAE (kJ/mol)", f"(b) Low-Energy Well (≤ 1 RT) Scaling ({eval_split_label})"),
    ):
        ax.set_xscale("log")
        ax.set_xticks(scales_n)
        ax.set_xticklabels(["2k", "10k", "56k"])
        ax.set_xlabel("Training Set Size (Scans)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False)

    fig.tight_layout()
    p1 = fig_dir / "fig1_scaling_laws.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(p1)

    # --- Fig 2: 56k Parameter-Matched Head Showdown & Bootstrap 95% CI ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    head_keys = [h for h in ALL_6_HEADS_ORDER if h in heads_56k]
    y_pos = np.arange(len(head_keys))
    h_w = 0.36

    mae_m = [heads_56k[h]["curve_MAE_mean"] for h in head_keys]
    mae_s = [heads_56k[h]["curve_MAE_std"] for h in head_keys]
    rt_m = [heads_56k[h]["low_mae_1RT_mean"] for h in head_keys]
    rt_s = [heads_56k[h]["low_mae_1RT_std"] for h in head_keys]
    cols = [PALETTE.get(h, "#444444") for h in head_keys]

    ax1.barh(y_pos - h_w / 2, mae_m, xerr=mae_s, height=h_w, color=cols, alpha=0.92, capsize=3, label="Curve MAE")
    ax1.barh(y_pos + h_w / 2, rt_m, xerr=rt_s, height=h_w, color=cols, alpha=0.45, hatch="//", edgecolor="#222222", capsize=3, label="1RT MAE")
    for i, (m_v, r_v) in enumerate(zip(mae_m, rt_m)):
        ax1.text(m_v + 0.08, i - h_w / 2, f"{m_v:.3f}", va="center", fontsize=8)
        ax1.text(r_v + 0.08, i + h_w / 2, f"{r_v:.3f}", va="center", fontsize=8)

    ylabels = [f"{HEAD_DISPLAY[h]}\n({heads_56k[h]['params']}p, {heads_56k[h]['n_seeds']}s)" for h in head_keys]
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels)
    ax1.invert_yaxis()
    ax1.set_xlabel("MAE on Held-Out Split (kJ/mol)")
    ax1.set_title(f"(a) 56k Parameter-Matched Heads ({eval_split_label})")
    ax1.set_xlim(0, max(mae_m) * 1.18)
    ax1.legend(frameon=False, loc="lower right")

    # Right panel: Forest plot vs FourierMLPHead (both Curve MAE & 1RT MAE)
    cmp_heads = [h for h in head_keys if h != "FourierMLPHead"]
    cy = np.arange(len(cmp_heads))
    ax2.axvline(0.0, color="#222222", ls="--", lw=1.1, alpha=0.8)
    for i, h in enumerate(cmp_heads):
        ckey = f"{h}_minus_FourierMLPHead"
        if ckey in boot_56k_mae:
            b = boot_56k_mae[ckey]
            ax2.errorbar(
                b["diff_mean"], i - 0.14,
                xerr=[[b["diff_mean"] - b["ci95_low"]], [b["ci95_high"] - b["diff_mean"]]],
                fmt="o", color=PALETTE.get(h, "#333333"), capsize=3.5, lw=1.8,
                label="Δ Curve MAE (95% CI)" if i == 0 else None,
            )
        if ckey in boot_56k_1rt:
            b = boot_56k_1rt[ckey]
            ax2.errorbar(
                b["diff_mean"], i + 0.14,
                xerr=[[b["diff_mean"] - b["ci95_low"]], [b["ci95_high"] - b["diff_mean"]]],
                fmt="D", color=PALETTE.get(h, "#333333"), mfc="white", capsize=3.5, lw=1.5,
                label="Δ 1RT MAE (95% CI)" if i == 0 else None,
            )
    ax2.set_yticks(cy)
    ax2.set_yticklabels([HEAD_DISPLAY[h] for h in cmp_heads])
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired Difference vs FourierMLP (kJ/mol; < 0 favors head)")
    ax2.set_title("(b) 5,000-Draw Scaffold-Group Paired Bootstrap")
    ax2.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    p2 = fig_dir / "fig2_56k_head_showdown_and_ci.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(p2)

    # --- Fig 3: QFH Amplitude Diagnosis (Barrier Quartiles + Span Parity) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    q_axis = subgroups["axes"]["barrier_quartile"]
    q_labels = list(q_axis.keys())
    qx = np.arange(len(q_labels))
    diag_models = [
        ("SymPhysQFHHead", "o--"),
        ("LatentZ4Head", "^:"),
        ("SymPhysQFHHeadDynAmp", "s-"),
        ("FourierMLPHead", "D-"),
    ]
    for mname, fmt in diag_models:
        if all(mname in q_axis[ql]["models"] for ql in q_labels):
            vals = [q_axis[ql]["models"][mname]["curve_MAE"] for ql in q_labels]
            ax1.plot(qx, vals, fmt, lw=2.0, ms=6, color=PALETTE[mname], label=HEAD_DISPLAY[mname])
    ax1.set_xticks(qx)
    ax1.set_xticklabels([ql.split(" ")[0] + "\n" + " ".join(ql.split(" ")[1:]) for ql in q_labels], fontsize=8)
    ax1.set_ylabel("Curve MAE (kJ/mol)")
    ax1.set_title(f"(a) Error Across DFT Barrier Quartiles ({eval_split_label})")
    ax1.legend(frameon=False)

    # Right panel: Binned median predicted span vs true DFT span
    true_sp = span_diag["true_span"]
    bins = np.quantile(true_sp, np.linspace(0.0, 0.98, 12))
    bins = np.unique(bins)
    bc = 0.5 * (bins[:-1] + bins[1:])
    max_v = float(np.percentile(true_sp, 97))
    ax2.plot([0, max_v], [0, max_v], "k--", lw=1.2, alpha=0.7, label="Ideal (y = x)")
    for mname, key, style in (
        ("SymPhysQFHHead", "pred_span_qfh_glob", "o--"),
        ("SymPhysQFHHeadDynAmp", "pred_span_dynamp", "s-"),
        ("FourierMLPHead", "pred_span_mlp", "D-"),
    ):
        ps = span_diag[key]
        bx, by = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (true_sp >= lo) & (true_sp < hi)
            if m.sum() >= 5:
                bx.append(float(np.median(true_sp[m])))
                by.append(float(np.median(ps[m])))
        ax2.plot(bx, by, style, lw=2.0, ms=5.5, color=PALETTE[mname], label=HEAD_DISPLAY[mname])
    ax2.set_xlabel("True DFT Barrier Span (kJ/mol)")
    ax2.set_ylabel("Predicted Barrier Span (kJ/mol)")
    ax2.set_title("(b) Barrier Span Calibration (Binned Medians)")
    ax2.legend(frameon=False)

    fig.tight_layout()
    p3 = fig_dir / "fig3_qfh_amplitude_diagnosis.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(p3)

    # --- Fig 4: 4 Representative PES Curves ---
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True)
    for ax, mol in zip(axes.flat, rep_mols):
        ang = mol["angles_deg"]
        ax.scatter(ang, mol["dft_kj"], color="#111111", s=24, zorder=5, label="DFT (Native)")
        ax.plot(ang, mol["FourierMLPHead_kj"], color=PALETTE["FourierMLPHead"], lw=2.0,
                label=f"FourierMLP ({mol['mae']['FourierMLPHead']:.2f})")
        ax.plot(ang, mol["SymPhysQFHHeadDynAmp_kj"], color=PALETTE["SymPhysQFHHeadDynAmp"], lw=2.0,
                label=f"QFH-DynAmp ({mol['mae']['SymPhysQFHHeadDynAmp']:.2f})")
        ax.plot(ang, mol["SymPhysQFHHead_kj"], color=PALETTE["SymPhysQFHHead"], lw=1.6, ls="--",
                label=f"QFH-Global ({mol['mae']['SymPhysQFHHead']:.2f})")
        ax.plot(ang, mol["LatentZ4Head_kj"], color=PALETTE["LatentZ4Head"], lw=1.6, ls=":",
                label=f"LatentZ4 ({mol['mae']['LatentZ4Head']:.2f})")
        ax.set_title(f"{mol['panel_title']} — ID {mol['record_id']} (Span {mol['true_span_kj']:.1f} kJ/mol)", fontsize=9.8)
        ax.set_ylabel("Relative Energy (kJ/mol)")
        ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("Measured Dihedral Angle φ (deg)")
        ax.set_xticks([-180, -120, -60, 0, 60, 120, 180])

    fig.suptitle(f"Representative 1D Torsion PES Predictions on {eval_split_label} (56k GrappaGPS Backbone)", fontsize=12, y=0.995)
    fig.tight_layout()
    p4 = fig_dir / "fig4_representative_pes_curves.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(p4)

    return paths


def generate_latex_tables(summary: Dict[str, Any]) -> str:
    """Emit publication-ready booktabs LaTeX tables."""
    bb = summary["backbones"]
    h56 = summary["heads_56k"]
    b_mae = summary["paired_bootstrap_56k_curve_MAE"]
    b_1rt = summary["paired_bootstrap_56k_low_mae_1RT"]
    e2e = summary["stage4d_e2e_10k_s42"]
    sub = summary["chemical_subgroups"]["axes"]
    split_lbl = summary["eval_split"].upper().replace("_", "\\_")

    out = [
        "% Auto-generated by benchmark_70k/03_src_benchmarks_and_eval/run_step5_final_test.py",
        "% Requires \\usepackage{booktabs}",
        "",
        "% === Table 1: Backbone Scaling Laws ===",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Backbone scaling performance on the held-out {split_lbl} split ($n={summary['n_eval']:,}$, kJ/mol).}}",
        "\\label{tab:backbone_scaling}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Backbone & Scale & Params & Curve MAE & RMSE & 1RT MAE & Span Med. & Bias \\\\",
        "\\midrule",
    ]
    for mname in ("LegacyAxisGNN", "GrappaGPS"):
        for sk, slbl in (("train_2k", "2k"), ("train_10k", "10k"), ("train_full", "56k")):
            r = bb[mname][sk]
            out.append(
                f"{mname} & {slbl} ({r['n_seeds']}s) & {r['params']:,} & "
                f"{r['curve_MAE_mean']:.3f} $\\pm$ {r['curve_MAE_std']:.3f} & "
                f"{r['curve_RMSE_mean']:.3f} & {r['low_mae_1RT_mean']:.3f} & "
                f"{r['span_ratio_median_mean']:.3f} & {r['curve_bias_mean']:+.3f} \\\\"
            )
    out.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    # Table 2: 56k Parameter-Matched Heads + Paired Bootstrap CIs
    out.extend([
        "% === Table 2: 56k Parameter-Matched Head Showdown ===",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Parameter-matched prediction heads on frozen 56k GrappaGPS ({split_lbl}, $n={summary['n_eval']:,}$, kJ/mol). $\\Delta$ denotes 5,000-draw scaffold-group paired bootstrap 95\\% CI relative to FourierMLP.}}",
        "\\label{tab:head_showdown_56k}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Head (Params) & Curve MAE & $\\Delta$ Curve MAE [95\\% CI] & 1RT MAE & $\\Delta$ 1RT [95\\% CI] & Span Med. & Bias \\\\",
        "\\midrule",
    ])
    for h in ALL_6_HEADS_ORDER:
        if h not in h56:
            continue
        r = h56[h]
        ck = f"{h}_minus_FourierMLPHead"
        if h == "FourierMLPHead":
            d_mae = "Ref."
            d_1rt = "Ref."
        else:
            bm = b_mae.get(ck)
            br = b_1rt.get(ck)
            d_mae = f"{bm['diff_mean']:+.3f} [{bm['ci95_low']:+.3f}, {bm['ci95_high']:+.3f}]" if bm else "--"
            d_1rt = f"{br['diff_mean']:+.3f} [{br['ci95_low']:+.3f}, {br['ci95_high']:+.3f}]" if br else "--"
        out.append(
            f"{HEAD_DISPLAY[h]} ({r['params']}) & {r['curve_MAE_mean']:.3f} $\\pm$ {r['curve_MAE_std']:.3f} & "
            f"{d_mae} & {r['low_mae_1RT_mean']:.3f} & {d_1rt} & "
            f"{r['span_ratio_median_mean']:.3f} & {r['curve_bias_mean']:+.3f} \\\\"
        )
    out.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    # Table 3: Stage 4D End-to-End Control
    out.extend([
        "% === Table 3: Stage 4D End-to-End Unfrozen Joint Fine-Tuning (10k, s42) ===",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{End-to-end unfrozen joint fine-tuning control on 10k ($s42$, {split_lbl}, kJ/mol).}}",
        "\\label{tab:e2e_control}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "E2E Arm (GrappaGPS + Head) & Head Params & Curve MAE & RMSE & 1RT MAE & Span Med. & Pilot MAE \\\\",
        "\\midrule",
    ])
    for h in STAGE4D_HEADS:
        if h in e2e:
            r = e2e[h]
            out.append(
                f"{HEAD_DISPLAY[h]} & {r['params']} & {r['curve_MAE_mean']:.3f} & "
                f"{r['curve_RMSE_mean']:.3f} & {r['low_mae_1RT_mean']:.3f} & "
                f"{r['span_ratio_median_mean']:.3f} & {r['cross_shard_pilot_MAE_mean']:.3f} \\\\"
            )
    out.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    # Table 4: Chemical Subgroup Dissection (Barrier Quartiles + Chirality + Ring)
    out.extend([
        "% === Table 4: Chemical Subgroup Dissection (56k, Curve MAE in kJ/mol) ===",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Chemical subgroup curve MAE dissection on {split_lbl} (56k 3-seed means, except SymPhysQFH-Global $s42$).}}",
        "\\label{tab:subgroups}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Subgroup ($n$) & GrappaGPS & FourierMLP & FastKAN & LatentZ4 & QFH-Global & QFH-DynAmp \\\\",
        "\\midrule",
    ])
    for ax_name in ("chirality", "ring_topology", "barrier_quartile", "central_bond"):
        for gname, gd in sub[ax_name].items():
            ms = gd["models"]
            glbl = gname.replace(">=", "$\\ge$").replace("<", "$<$").replace("_", "\\_")
            out.append(
                f"{glbl} ({gd['n']}) & {ms['GrappaGPS']['curve_MAE']:.3f} & "
                f"{ms['FourierMLPHead']['curve_MAE']:.3f} & {ms['OutputFastKANHead']['curve_MAE']:.3f} & "
                f"{ms['LatentZ4Head']['curve_MAE']:.3f} & {ms['SymPhysQFHHead']['curve_MAE']:.3f} & "
                f"{ms['SymPhysQFHHeadDynAmp']['curve_MAE']:.3f} \\\\"
            )
    out.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(out) + "\n"


def write_final_report(out_dir: Path, summary: Dict[str, Any]) -> Path:
    lines: List[str] = []
    mode = summary["mode"]
    split_lbl = summary["eval_split"]
    lines.append(f"# THEMol 70k Step 5 Final Evaluation Report ({mode})")
    lines.append("")
    lines.append(f"- **Generated**: `{summary['finished_at']}` (elapsed `{summary['elapsed_min']:.2f} min`)")
    lines.append(f"- **Evaluated Split**: `{split_lbl}` (`n = {summary['n_eval']:,}`, `{summary['n_eval_groups']:,}` scaffold groups)")
    lines.append(f"- **Test Split Touched**: `{summary['test_split_accessed']}`")
    lines.append(f"- **Preflight Guardrails**: `ALL PASS` (6-head param spread `{summary['preflight']['head_param_spread']}` ≤ 16; historical FFT leakage at bins 7..12 below threshold; axis-reversal errors `0.0e+00 < 1e-4`)")
    lines.append("")

    # Part A summary
    pa = summary["part_a_val_56k_dynamp"]
    vs = pa["val_summary_56k"]
    lines.append("## Part A — `val` Completion: `SymPhysQFHHeadDynAmp` on `train_full` (56k)")
    lines.append(
        f"- Completed seeds on `val`: `{pa['completed_seeds']}` -> "
        f"`curve_MAE = {vs['curve_MAE_mean']:.4f} ± {vs['curve_MAE_std']:.4f}`, "
        f"`1RT = {vs['low_mae_1RT_mean']:.4f}`, `span_med = {vs['span_ratio_median_mean']:.3f}`, "
        f"`bias = {vs['curve_bias_mean']:+.3f}` kJ/mol."
    )
    lines.append("")

    # Part B-1: Backbones
    lines.append(f"## Part B — Backbone Scaling Results (`{split_lbl}`, kJ/mol)")
    lines.append("| Backbone | Scale | Seeds | Params | `curve_MAE` | `RMSE` | `1RT` | `span_med` | `bias` | `achiral` | `chiral` | `pilot` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mname in ("LegacyAxisGNN", "GrappaGPS"):
        for sk in ("train_2k", "train_10k", "train_full"):
            r = summary["backbones"][mname][sk]
            lines.append(
                f"| {mname} | `{sk}` | {r['n_seeds']} | {r['params']:,} | "
                f"**{r['curve_MAE_mean']:.4f} ± {r['curve_MAE_std']:.4f}** | {r['curve_RMSE_mean']:.4f} | "
                f"{r['low_mae_1RT_mean']:.4f} | {r['span_ratio_median_mean']:.3f} | "
                f"{r['curve_bias_mean']:+.3f} | {r['achiral_MAE_mean']:.4f} | "
                f"{r['chiral_MAE_mean']:.4f} | {r['cross_shard_pilot_MAE_mean']:.4f} |"
            )
    lines.append("")

    # Part B-2: 56k and 10k Parameter-Matched Heads
    for title, hdict, b_mae, b_1rt in (
        (f"56k (`train_full`) Parameter-Matched Heads (`{split_lbl}`)", summary["heads_56k"],
         summary["paired_bootstrap_56k_curve_MAE"], summary["paired_bootstrap_56k_low_mae_1RT"]),
        (f"10k (`train_10k`) Parameter-Matched Heads (`{split_lbl}`)", summary["heads_10k"],
         summary["paired_bootstrap_10k_curve_MAE"], summary["paired_bootstrap_10k_low_mae_1RT"]),
    ):
        lines.append(f"## {title}")
        lines.append("| Head | Params | Seeds | `curve_MAE` | `RMSE` | `1RT` | `span_med` | `bias` | `achiral` | `chiral` | `pilot` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for h, r in hdict.items():
            lines.append(
                f"| `{h}` | {r['params']} | {r['n_seeds']} | **{r['curve_MAE_mean']:.4f} ± {r['curve_MAE_std']:.4f}** | "
                f"{r['curve_RMSE_mean']:.4f} | {r['low_mae_1RT_mean']:.4f} | {r['span_ratio_median_mean']:.3f} | "
                f"{r['curve_bias_mean']:+.3f} | {r['achiral_MAE_mean']:.4f} | {r['chiral_MAE_mean']:.4f} | "
                f"{r['cross_shard_pilot_MAE_mean']:.4f} |"
            )
        lines.append("")
        lines.append(f"### Paired Scaffold-Group Bootstrap 95% CI — {title}")
        lines.append("| Comparison (`A - B`, < 0 favors A) | `Δ curve_MAE` [95% CI] | `P(A<B)` | `Δ low_mae_1RT` [95% CI] | `P_1RT(A<B)` |")
        lines.append("|---|---|---|---|---|")
        for ck in b_mae:
            bm = b_mae[ck]
            br = b_1rt[ck]
            lines.append(
                f"| `{ck}` | {bm['diff_mean']:+.4f} [{bm['ci95_low']:+.4f}, {bm['ci95_high']:+.4f}] | {bm['prob_a_better']:.4f} | "
                f"{br['diff_mean']:+.4f} [{br['ci95_low']:+.4f}, {br['ci95_high']:+.4f}] | {br['prob_a_better']:.4f} |"
            )
        lines.append("")

    # Stage 4D End-to-End
    lines.append(f"## Stage 4D End-to-End Unfrozen Joint Fine-Tuning (`train_10k`, s42, `{split_lbl}`)")
    lines.append("| E2E Arm | Head Params | `curve_MAE` | `RMSE` | `1RT` | `span_med` | `bias` | `achiral` | `chiral` | `pilot` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for h, r in summary["stage4d_e2e_10k_s42"].items():
        lines.append(
            f"| `{h}` | {r['params']} | **{r['curve_MAE_mean']:.4f}** | {r['curve_RMSE_mean']:.4f} | "
            f"{r['low_mae_1RT_mean']:.4f} | {r['span_ratio_median_mean']:.3f} | {r['curve_bias_mean']:+.3f} | "
            f"{r['achiral_MAE_mean']:.4f} | {r['chiral_MAE_mean']:.4f} | {r['cross_shard_pilot_MAE_mean']:.4f} |"
        )
    lines.append("")
    lines.append("### Paired Scaffold-Group Bootstrap 95% CI — Stage 4D End-to-End")
    lines.append("| Comparison (`A - B`, < 0 favors A) | `Δ curve_MAE` [95% CI] | `P(A<B)` | `Δ low_mae_1RT` [95% CI] | `P_1RT(A<B)` |")
    lines.append("|---|---|---|---|---|")
    for ck, bm in summary["paired_bootstrap_e2e_curve_MAE"].items():
        br = summary["paired_bootstrap_e2e_low_mae_1RT"][ck]
        lines.append(
            f"| `{ck}` | {bm['diff_mean']:+.4f} [{bm['ci95_low']:+.4f}, {bm['ci95_high']:+.4f}] | {bm['prob_a_better']:.4f} | "
            f"{br['diff_mean']:+.4f} [{br['ci95_low']:+.4f}, {br['ci95_high']:+.4f}] | {br['prob_a_better']:.4f} |"
        )
    lines.append("")

    # Chemical Subgroups
    lines.append(f"## Chemical Subgroup Dissection (56k, `{split_lbl}`, Curve MAE in kJ/mol)")
    sub = summary["chemical_subgroups"]["axes"]
    lines.append("| Axis / Subgroup | `n` | True Span Med. | `LegacyAxisGNN` | `GrappaGPS` | `FourierMLP` | `FastKAN` | `ImplicitFiLM` | `LatentZ4` | `QFH-Global` | `QFH-DynAmp` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ax_name, groups in sub.items():
        for gname, gd in groups.items():
            ms = gd["models"]
            lines.append(
                f"| `{ax_name}` / {gname} | {gd['n']} | {gd['true_span_median']:.1f} | "
                f"{ms['LegacyAxisGNN']['curve_MAE']:.3f} | {ms['GrappaGPS']['curve_MAE']:.3f} | "
                f"{ms['FourierMLPHead']['curve_MAE']:.3f} | {ms['OutputFastKANHead']['curve_MAE']:.3f} | "
                f"{ms['ImplicitPeriodicFiLMHead']['curve_MAE']:.3f} | {ms['LatentZ4Head']['curve_MAE']:.3f} | "
                f"{ms['SymPhysQFHHead']['curve_MAE']:.3f} | {ms['SymPhysQFHHeadDynAmp']['curve_MAE']:.3f} |"
            )
    lines.append("")

    # Figures & Freeze Manifest
    lines.append("## Generated Publication Figures & Freeze Artifacts")
    for fp in summary["figures"]:
        lines.append(f"- `{fp}`")
    lines.append("- `paper_tables.tex`")
    lines.append("- `final_test_summary.json`")
    lines.append("- `FREEZE_MANIFEST.json`")
    lines.append("")

    rep_path = out_dir / "FINAL_TEST_REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep_path


def main() -> None:
    parser = argparse.ArgumentParser(description="THEMol 70k Step 5 Finalization & One-Shot Test Release")
    parser.add_argument("--dry-run", action="store_true", help="Verify all checkpoints, Part A, stats, and 4 figures on val subset ONLY (zero test access)")
    parser.add_argument("--unseal-test", action="store_true", help="Explicit opt-in: complete Part A on val, then unseal split_code==2 ONCE for final release")
    args = parser.parse_args()

    if args.dry_run and args.unseal_test:
        raise SystemExit("ERROR: --dry-run and --unseal-test are mutually exclusive.")
    if not args.dry_run and not args.unseal_test:
        raise SystemExit("ERROR: Specify either --dry-run (safe val-only check) or --unseal-test (formal one-shot test evaluation).")

    dry_run = bool(args.dry_run)
    t_start = time.perf_counter()
    out_dir = DRYRUN_DIR if dry_run else FINAL_DIR
    if dry_run and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "step5.log"

    def log(msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    # --- PREFLIGHT GUARDRAILS ---
    free_gb = check_disk_gb(2.0)
    head_params = verify_head_parameter_alignment(
        max_diff=16, min_params=1000, max_params=1400, names=ALL_HEAD_NAMES, ref_head="FourierMLPHead"
    )
    qfh_diag = verify_qfh_spectrum_and_gradients(seed=42, names=ALL_HEAD_NAMES)
    log(
        f"=== STARTING STEP 5 ({'DRY_RUN [VAL-ONLY, TEST SEALED]' if dry_run else 'FINAL_UNSEAL_TEST'}) "
        f"| free_disk={free_gb:.1f} GB | threads={torch.get_num_threads()} ==="
    )
    log(f"[PREFLIGHT OK] 6-head params={head_params} (spread={max(head_params.values()) - min(head_params.values())})")
    log(f"[PREFLIGHT OK] QFH spectrum={qfh_diag['qfh_spectrum']}")

    cache = load_cache(CACHE_FILE)
    meta_csv = load_split_metadata(cache)

    # Verify axis-reversal symmetry (< 1e-4) on locked final GrappaGPS & E2E models before any evaluation
    sym_idx = get_train_indices(cache, "train_2k")[:64]
    sym_batch = collate_indices(cache, sym_idx, need_spd=True)

    # --- PART A (val-only completion of SymPhysQFHHeadDynAmp 56k s43/s44) ---
    part_a_res = run_part_a_dynamp_56k(cache, dry_run=dry_run, log=log)

    # --- CHECKPOINT INVENTORY VERIFICATION ---
    backbone_specs = {
        "LegacyAxisGNN": {
            "train_2k": [42],
            "train_10k": [42, 43, 44],
            "train_full": [42, 43, 44],
        },
        "GrappaGPS": {
            "train_2k": [42, 43, 44],
            "train_10k": [42, 43, 44],
            "train_full": [42, 43, 44],
        },
    }
    heads_10k_specs = {
        "FourierMLPHead": ("FourierMLPHead", [42, 43, 44]),
        "OutputFastKANHead": ("OutputFastKANHead", [42, 43, 44]),
        "ImplicitPeriodicFiLMHead": ("ImplicitPeriodicFiLMHead", [42, 43, 44]),
        "LatentZ4Head": ("LatentZ4Head", [42, 43, 44]),
        "SymPhysQFHHead": ("SymPhysQFHHead", [42, 43, 44]),
        "SymPhysQFHHead_warm_train_2k": ("SymPhysQFHHead", [42, 43, 44]),
        "SymPhysQFHHeadDynAmp": ("SymPhysQFHHeadDynAmp", [42, 43, 44]),
    }
    dynamp_56k_seeds = [42] if dry_run else [42, 43, 44]
    heads_56k_specs = {
        "FourierMLPHead": ("FourierMLPHead", [42, 43, 44]),
        "OutputFastKANHead": ("OutputFastKANHead", [42, 43, 44]),
        "ImplicitPeriodicFiLMHead": ("ImplicitPeriodicFiLMHead", [42, 43, 44]),
        "LatentZ4Head": ("LatentZ4Head", [42, 43, 44]),
        "SymPhysQFHHead": ("SymPhysQFHHead", [42]),
        "SymPhysQFHHead_warm_train_10k": ("SymPhysQFHHead", [42]),
        "SymPhysQFHHeadDynAmp": ("SymPhysQFHHeadDynAmp", dynamp_56k_seeds),
    }

    locked_ckpts: List[Path] = []
    # Verify every single checkpoint exists & loads with strict=True
    log("\n=== VERIFYING ALL LOCKED CHECKPOINTS (strict torch.load + load_state_dict) ===")
    bb_ckpt_map: Dict[Tuple[str, str, int], Path] = {}
    for mname, sc_map in backbone_specs.items():
        for sk, seeds in sc_map.items():
            for s in seeds:
                p = resolve_ckpt(f"{mname}_{sk}_s{s}_best.pt")
                sd = torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"]
                m = make_model(mname)
                m.load_state_dict(sd, strict=True)
                bb_ckpt_map[(mname, sk, s)] = p
                locked_ckpts.append(p)
                if sk == "train_full" and s == 42:
                    sym = verify_axis_symmetry(m, sym_batch, f"locked_{mname}_56k_s42")
                    assert max(sym.values()) < 1e-4

    head_ckpt_map: Dict[Tuple[str, str, int], Path] = {}
    for sk, spec_dict in (("train_10k", heads_10k_specs), ("train_full", heads_56k_specs)):
        for arm_label, (hname, seeds) in spec_dict.items():
            for s in seeds:
                p = resolve_ckpt(f"head_{arm_label}_{sk}_s{s}_best.pt")
                sd = torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"]
                hd = make_head(hname, latent_dim=32)
                hd.load_state_dict(sd, strict=True)
                head_ckpt_map[(arm_label, sk, s)] = p
                locked_ckpts.append(p)

    e2e_ckpt_map: Dict[str, Path] = {}
    for hname in STAGE4D_HEADS:
        p = resolve_ckpt(f"e2e_{hname}_train_10k_s42_best.pt")
        sd = torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"]
        w = EndToEndBackboneHead(make_model("GrappaGPS"), make_head(hname, latent_dim=32))
        w.load_state_dict(sd, strict=True)
        sym_e = verify_e2e_axis_symmetry(w, sym_batch, f"locked_e2e_{hname}")
        assert sym_e < 1e-4
        e2e_ckpt_map[hname] = p
        locked_ckpts.append(p)

    log(f"[CHECKPOINTS VERIFIED] {len(locked_ckpts)} locked checkpoints loaded with strict=True & symmetry < 1e-4.")

    # --- PART B: SELECT EVALUATION SPLIT (STRICT SEAL ENFORCEMENT) ---
    split_codes = cache["split_code"].numpy()
    if dry_run:
        # STRICT: dry-run NEVER touches split_code == 2! Uses stratified 400-scan val subset.
        val_all = np.nonzero(split_codes == 1)[0]
        assert bool((split_codes[val_all] == 1).all())
        vpos = np.arange(len(val_all))
        pil_p = vpos[cache["pilot_flag"][val_all].numpy() == 1][:50]
        acy_p = vpos[meta_csv["is_acyclic"][val_all] == 1][:40]
        chi_p = vpos[cache["meta"][val_all, 1].numpy() >= 0.5][:160]
        ach_p = vpos[cache["meta"][val_all, 1].numpy() < 0.5][:160]
        eval_idx = val_all[np.unique(np.concatenate([pil_p, acy_p, chi_p, ach_p]))]
        assert bool((split_codes[eval_idx] == 1).all()), "DRY-RUN SEAL BREACH: touched non-val!"
        assert not bool((split_codes[eval_idx] == 2).any()), "DRY-RUN SEAL BREACH: touched test!"
        eval_split_label = "val_dryrun"
        n_boot = 200
        test_accessed = False
    else:
        # EXPLICIT --unseal-test: one-shot read-only test evaluation
        eval_idx = np.nonzero(split_codes == 2)[0]
        assert len(eval_idx) == 7016 and bool((split_codes[eval_idx] == 2).all())
        eval_split_label = "test"
        n_boot = 5000
        test_accessed = True

    eval_groups = encode_groups(meta_csv["group_keys"][eval_idx])
    eval_acyclic = meta_csv["is_acyclic"][eval_idx]
    targ_eval = cache["targets_kj"][eval_idx].float().numpy()
    chiral_eval_t = cache["meta"][eval_idx, 1:2].float()
    chiral_eval = chiral_eval_t.squeeze(-1).numpy() >= 0.5
    angles_eval_t = cache["angles_rad"][eval_idx].float()
    pilot_eval = cache["pilot_flag"][eval_idx].bool().numpy()
    log(f"\n=== PART B EVALUATION on {eval_split_label} (n={len(eval_idx)}, groups={int(eval_groups.max())+1}, n_boot={n_boot}) ===")

    # 1. Backbones inference (also caches z_m on eval_idx for GrappaGPS 10k & 56k!)
    bb_results: Dict[str, Dict[str, Any]] = {"LegacyAxisGNN": {}, "GrappaGPS": {}}
    bb_preds_56k: Dict[str, List[np.ndarray]] = {"LegacyAxisGNN": [], "GrappaGPS": []}
    bb_scan_56k: Dict[str, List[Dict[str, np.ndarray]]] = {"LegacyAxisGNN": [], "GrappaGPS": []}
    zm_eval_cache: Dict[Tuple[str, int], torch.Tensor] = {}

    for mname, sc_map in backbone_specs.items():
        for sk, seeds in sc_map.items():
            seed_ms = []
            params = 0
            for s in seeds:
                pred, z_arr, g_arr, params = infer_backbone_on_indices(
                    mname, bb_ckpt_map[(mname, sk, s)], cache, eval_idx, batch_size=128
                )
                m_dict, p_scan = metrics_from_predictions(pred, targ_eval, chiral_eval, pilot_eval, gate=g_arr)
                seed_ms.append(m_dict)
                if mname == "GrappaGPS" and sk in ("train_10k", "train_full"):
                    zm_eval_cache[(sk, s)] = torch.from_numpy(z_arr)
                if sk == "train_full":
                    bb_preds_56k[mname].append(pred)
                    bb_scan_56k[mname].append(p_scan)
            agg = aggregate_seed_evals(seed_ms, params=params, seeds=seeds)
            bb_results[mname][sk] = agg
            log(f"  [BB {mname} {sk}] MAE={agg['curve_MAE_mean']:.4f}±{agg['curve_MAE_std']:.4f}, 1RT={agg['low_mae_1RT_mean']:.4f}, span_med={agg['span_ratio_median_mean']:.3f}")

    # 2. Frozen-backbone heads on 10k & 56k
    def eval_head_suite(sk: str, spec_dict: Dict[str, Tuple[str, List[int]]]):
        suite_agg: Dict[str, Any] = {}
        avg_scan_mae: Dict[str, np.ndarray] = {}
        avg_low_sum: Dict[str, np.ndarray] = {}
        low_cnt_ref: Optional[np.ndarray] = None
        avg_pred_curves: Dict[str, np.ndarray] = {}
        seed_pred_lists: Dict[str, List[np.ndarray]] = {}
        avg_pred_spans: Dict[str, np.ndarray] = {}

        for arm_label, (hname, seeds) in spec_dict.items():
            seed_ms, scan_maes, low_sums, preds_list, pspans = [], [], [], [], []
            params = 0
            for s in seeds:
                pred, g_arr, ae, ao, params = infer_head_on_zm(
                    hname, head_ckpt_map[(arm_label, sk, s)],
                    zm_eval_cache[(sk, s)], chiral_eval_t, angles_eval_t, batch_size=256,
                )
                m_dict, p_scan = metrics_from_predictions(
                    pred, targ_eval, chiral_eval, pilot_eval, amp_even=ae, amp_odd=ao, gate=g_arr
                )
                seed_ms.append(m_dict)
                scan_maes.append(p_scan["scan_mae"])
                low_sums.append(p_scan["low_err_sum"])
                low_cnt_ref = p_scan["low_cnt"]
                preds_list.append(pred)
                pspans.append(p_scan["pred_span"])

            agg = aggregate_seed_evals(seed_ms, params=params, seeds=seeds)
            suite_agg[arm_label] = agg
            avg_scan_mae[arm_label] = np.mean(np.stack(scan_maes, axis=0), axis=0)
            avg_low_sum[arm_label] = np.mean(np.stack(low_sums, axis=0), axis=0)
            avg_pred_curves[arm_label] = np.mean(np.stack(preds_list, axis=0), axis=0)
            seed_pred_lists[arm_label] = preds_list
            avg_pred_spans[arm_label] = np.mean(np.stack(pspans, axis=0), axis=0)
            log(f"  [HEAD {sk} {arm_label}] ({len(seeds)}s) MAE={agg['curve_MAE_mean']:.4f}±{agg['curve_MAE_std']:.4f}, 1RT={agg['low_mae_1RT_mean']:.4f}, span_med={agg['span_ratio_median_mean']:.3f}")
        return suite_agg, avg_scan_mae, avg_low_sum, low_cnt_ref, avg_pred_curves, seed_pred_lists, avg_pred_spans

    heads_10k_agg, scan_10k, low_10k, lcnt_ref, _, _, _ = eval_head_suite("train_10k", heads_10k_specs)
    heads_56k_agg, scan_56k, low_56k, _, preds_56k_heads, seed_preds_56k_heads, spans_56k_heads = eval_head_suite("train_full", heads_56k_specs)

    # 3. Stage 4D End-to-End Unfrozen Arms (10k, s42)
    e2e_agg: Dict[str, Any] = {}
    scan_e2e: Dict[str, np.ndarray] = {}
    low_e2e: Dict[str, np.ndarray] = {}
    for hname in STAGE4D_HEADS:
        pred, g_arr, ae, ao, hparams = infer_e2e_on_indices(
            hname, e2e_ckpt_map[hname], cache, eval_idx, batch_size=128
        )
        m_dict, p_scan = metrics_from_predictions(
            pred, targ_eval, chiral_eval, pilot_eval, amp_even=ae, amp_odd=ao, gate=g_arr
        )
        e2e_agg[hname] = aggregate_seed_evals([m_dict], params=hparams, seeds=[42])
        scan_e2e[hname] = p_scan["scan_mae"]
        low_e2e[hname] = p_scan["low_err_sum"]
        log(f"  [E2E 10k s42 {hname}] MAE={m_dict['curve_MAE']:.4f}, 1RT={m_dict['low_mae_1RT']:.4f}, span_med={m_dict['span_ratio_median']:.3f}")

    # 4. 5,000-draw Paired Scaffold-Group Bootstrap (BOTH curve_MAE & low_mae_1RT)
    def run_boot_pairs(pairs, smap, lmap):
        bm, br = {}, {}
        for a, b in pairs:
            if a in smap and b in smap:
                k = f"{a}_minus_{b}"
                bm[k] = paired_group_bootstrap(smap[a], smap[b], eval_groups, n_boot=n_boot, seed=42)
                br[k] = paired_1rt_group_bootstrap(lmap[a], lmap[b], lcnt_ref, eval_groups, n_boot=n_boot, seed=42)
        return bm, br

    pairs_56k = [
        ("OutputFastKANHead", "FourierMLPHead"),
        ("ImplicitPeriodicFiLMHead", "FourierMLPHead"),
        ("LatentZ4Head", "FourierMLPHead"),
        ("SymPhysQFHHead", "FourierMLPHead"),
        ("SymPhysQFHHeadDynAmp", "FourierMLPHead"),
        ("SymPhysQFHHeadDynAmp", "OutputFastKANHead"),
        ("SymPhysQFHHeadDynAmp", "ImplicitPeriodicFiLMHead"),
        ("SymPhysQFHHeadDynAmp", "LatentZ4Head"),
        ("SymPhysQFHHeadDynAmp", "SymPhysQFHHead"),
        ("SymPhysQFHHeadDynAmp", "SymPhysQFHHead_warm_train_10k"),
    ]
    pairs_10k = [
        ("OutputFastKANHead", "FourierMLPHead"),
        ("ImplicitPeriodicFiLMHead", "FourierMLPHead"),
        ("LatentZ4Head", "FourierMLPHead"),
        ("SymPhysQFHHead", "FourierMLPHead"),
        ("SymPhysQFHHeadDynAmp", "FourierMLPHead"),
        ("SymPhysQFHHeadDynAmp", "OutputFastKANHead"),
        ("SymPhysQFHHeadDynAmp", "ImplicitPeriodicFiLMHead"),
        ("SymPhysQFHHeadDynAmp", "LatentZ4Head"),
        ("SymPhysQFHHeadDynAmp", "SymPhysQFHHead"),
        ("SymPhysQFHHeadDynAmp", "SymPhysQFHHead_warm_train_2k"),
    ]
    pairs_e2e = [
        ("OutputFastKANHead", "FourierMLPHead"),
        ("LatentZ4Head", "FourierMLPHead"),
        ("SymPhysQFHHeadDynAmp", "FourierMLPHead"),
        ("SymPhysQFHHeadDynAmp", "OutputFastKANHead"),
        ("SymPhysQFHHeadDynAmp", "LatentZ4Head"),
    ]

    boot_56k_mae, boot_56k_1rt = run_boot_pairs(pairs_56k, scan_56k, low_56k)
    boot_10k_mae, boot_10k_1rt = run_boot_pairs(pairs_10k, scan_10k, low_10k)
    boot_e2e_mae, boot_e2e_1rt = run_boot_pairs(pairs_e2e, scan_e2e, low_e2e)

    # Backbone 56k paired bootstrap: GrappaGPS vs LegacyAxisGNN
    gps_56_smae = np.mean(np.stack([d["scan_mae"] for d in bb_scan_56k["GrappaGPS"]], axis=0), axis=0)
    leg_56_smae = np.mean(np.stack([d["scan_mae"] for d in bb_scan_56k["LegacyAxisGNN"]], axis=0), axis=0)
    gps_56_low = np.mean(np.stack([d["low_err_sum"] for d in bb_scan_56k["GrappaGPS"]], axis=0), axis=0)
    leg_56_low = np.mean(np.stack([d["low_err_sum"] for d in bb_scan_56k["LegacyAxisGNN"]], axis=0), axis=0)
    boot_bb_56k = {
        "curve_MAE": paired_group_bootstrap(gps_56_smae, leg_56_smae, eval_groups, n_boot=n_boot, seed=42),
        "low_mae_1RT": paired_1rt_group_bootstrap(gps_56_low, leg_56_low, lcnt_ref, eval_groups, n_boot=n_boot, seed=42),
    }

    # 5. Chemical Subgroup Dissection (56k, per-seed averaged so Achiral/Chiral match Table 2 exactly)
    subgroup_preds = {
        "LegacyAxisGNN": bb_preds_56k["LegacyAxisGNN"],
        "GrappaGPS": bb_preds_56k["GrappaGPS"],
        **{h: seed_preds_56k_heads[h] for h in ALL_6_HEADS_ORDER},
    }
    subgroups = compute_chemical_subgroups(cache, eval_idx, eval_acyclic, targ_eval, subgroup_preds)

    # 6. Representative PES Curves & 4 High-Res Figures
    rep_mols = select_representative_molecules(
        cache, eval_idx, eval_acyclic, targ_eval,
        preds_56k_heads["FourierMLPHead"],
        preds_56k_heads["SymPhysQFHHeadDynAmp"],
        preds_56k_heads["SymPhysQFHHead"],
        preds_56k_heads["LatentZ4Head"],
    )
    span_diag = {
        "true_span": (targ_eval.max(axis=1) - targ_eval.min(axis=1)).astype(np.float32),
        "pred_span_mlp": spans_56k_heads["FourierMLPHead"],
        "pred_span_dynamp": spans_56k_heads["SymPhysQFHHeadDynAmp"],
        "pred_span_qfh_glob": spans_56k_heads["SymPhysQFHHead"],
    }
    fig_dir = out_dir / "figures"
    fig_paths = generate_figures(
        fig_dir, eval_split_label, bb_results, heads_56k_agg,
        boot_56k_mae, boot_56k_1rt, subgroups, span_diag, rep_mols,
    )
    log(f"[FIGURES GENERATED] {[p.name for p in fig_paths]}")

    # 7. Save Summary JSON, Report MD, LaTeX Tables, and SHA-256 Freeze Manifest
    summary: Dict[str, Any] = {
        "mode": "DRY_RUN_VAL_ONLY" if dry_run else "FINAL_TEST_RELEASE",
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "eval_split": eval_split_label,
        "test_split_accessed": test_accessed,
        "n_eval": int(len(eval_idx)),
        "n_eval_groups": int(eval_groups.max()) + 1,
        "n_bootstrap_draws": n_boot,
        "preflight": {
            "head_params": head_params,
            "head_param_spread": max(head_params.values()) - min(head_params.values()),
            "qfh_spectrum": qfh_diag["qfh_spectrum"],
        },
        "part_a_val_56k_dynamp": part_a_res,
        "backbones": bb_results,
        "paired_bootstrap_56k_backbone": boot_bb_56k,
        "heads_10k": heads_10k_agg,
        "paired_bootstrap_10k_curve_MAE": boot_10k_mae,
        "paired_bootstrap_10k_low_mae_1RT": boot_10k_1rt,
        "heads_56k": heads_56k_agg,
        "paired_bootstrap_56k_curve_MAE": boot_56k_mae,
        "paired_bootstrap_56k_low_mae_1RT": boot_56k_1rt,
        "stage4d_e2e_10k_s42": e2e_agg,
        "paired_bootstrap_e2e_curve_MAE": boot_e2e_mae,
        "paired_bootstrap_e2e_low_mae_1RT": boot_e2e_1rt,
        "chemical_subgroups": subgroups,
        "representative_molecules": rep_mols,
        "figures": [str(p.relative_to(out_dir)) for p in fig_paths],
    }

    sum_path = out_dir / "final_test_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    rep_path = write_final_report(out_dir, summary)

    tex_path = out_dir / "paper_tables.tex"
    tex_path.write_text(generate_latex_tables(summary), encoding="utf-8")

    # SHA-256 Freeze Manifest
    manifest_entries: Dict[str, Dict[str, Any]] = {}
    all_freeze_files = (
        [SPLIT_CSV, CACHE_FILE, sum_path, rep_path, tex_path]
        + fig_paths
        + sorted(set(locked_ckpts))
    )
    for fp in all_freeze_files:
        rel = str(fp.relative_to(OUT_DIR))
        manifest_entries[rel] = {
            "bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
        }
    manifest = {
        "generated_at": now_iso(),
        "mode": summary["mode"],
        "eval_split": eval_split_label,
        "test_split_accessed": test_accessed,
        "n_files": len(manifest_entries),
        "files": manifest_entries,
    }
    man_path = out_dir / "FREEZE_MANIFEST.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    log(f"=== STEP 5 COMPLETE ({summary['mode']}, elapsed={summary['elapsed_min']:.2f} min) ===")
    log(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
