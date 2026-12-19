#!/usr/bin/env python3
"""V2.0 GrappaGPS-3D-Lite + SymPhysQFHHeadDynAmp Full Pipeline:
  - Stage A: Frozen V2.0 backbone + 3D-Lite (3 seeds: 42, 123, 2026; 60 ep, bs=256)
  - Stage B: Short E2E unfrozen joint fine-tuning (12 ep, bs=128; s42 probe -> val gate -> s123/2026)
  - Step 3 : One-shot locked blind test (n=7,016) + Step 6 external benchmark (n=200) + B=2,000 bootstrap
  - Step 4 : Outputs to benchmark_70k/v2_3dlite_qfh/final_test_release/ + paper_materials/06_v2_qfh_results.md

Strict redlines:
- Read-only reuse of V1/V2.0 checkpoints, caches (cache_3dlite_full_val.pt, cache_3dlite_test_7016.pt),
  and Step 6 external caches; ZERO RDKit conformer re-extraction!
- Preflight guardrails: axis-reversal < 1e-4 & quantum FFT k=7..12 < 1e-5 before every training/eval.
- Model selection strictly on val (split_code == 1); --smoke-test NEVER touches test (split_code == 2)
  and NEVER writes into paper_materials/.
- CPU threads fixed to torch.set_num_threads(2).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QFH_SRC_DIR = Path(__file__).resolve().parent
SRC_DIR = QFH_SRC_DIR.parent
BENCH_DIR = SRC_DIR.parent
ROOT_DIR = BENCH_DIR.parent
V2_SRC_DIR = SRC_DIR / "v2_3dlite"
EVAL_SRC_DIR = BENCH_DIR / "03_src_benchmarks_and_eval"
QFH_DIR = BENCH_DIR / "05_results_and_figures" / "v2_3dlite_qfh"
QFH_CKPT_DIR = BENCH_DIR / "04_checkpoints" / "V2_QFH"
V2_CKPT_DIR = BENCH_DIR / "04_checkpoints" / "V2_3DLite"
V2_CACHE_DIR = BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite"
V2_RES_DIR = BENCH_DIR / "05_results_and_figures" / "v2_3dlite"
PAPER_DIR = ROOT_DIR / "manuscript" / "drafts"
PAPER_TAB_DIR = ROOT_DIR / "manuscript" / "tables_and_figures" / "csv_tables"

for p in (SRC_DIR, V2_SRC_DIR, QFH_SRC_DIR, EVAL_SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_v2_final_blind_test import (
    compute_thermo_metrics_exact,
    discover_step6_external_manifest,
    fmt_ci,
    paired_bootstrap_ci,
)
from extract_3dlite_full_cache import atomic_torch_save
from heads import SymPhysQFHHeadDynAmp
from model_3dlite_qfh import GrappaGPS3DLiteQFHDynAmp, verify_qfh_fft_and_axis_symmetry
from models import align_zero_gauge
from run_overnight import now_iso
from run_v2_10k_pilot import collate_3dlite
from run_v2_56k_3seed import (
    V1_56K_SOURCES,
    aggregate_seed_metrics,
    atomic_write_json,
    atomic_write_text,
    collect_val_targets_meta,
    compute_metrics_from_raw,
    predict_raw_on_batches,
)
from train_backbone import (
    CACHE_FILE,
    RT_KJ,
    compute_composite_loss,
    load_cache,
    make_model,
    seed_everything,
)

V2_FULL_CACHE = V2_CACHE_DIR / "cache_3dlite_full_val.pt"
V2_TEST_CACHE = V2_CACHE_DIR / "cache_3dlite_test_7016.pt"
V2_TEST_PRED_PT = V2_RES_DIR / "v2_test_per_mol_predictions.pt"
V2_TEST_SUMMARY = V2_RES_DIR / "v2_final_blind_test_summary.json"
V1_QFH_DYNAMP_CKPTS = [
    (42, BENCH_DIR / "04_checkpoints" / "V1_QFH_and_Heads" / "head_SymPhysQFHHeadDynAmp_train_full_s42_best.pt"),
    (43, BENCH_DIR / "04_checkpoints" / "V1_QFH_and_Heads" / "head_SymPhysQFHHeadDynAmp_train_full_s43_best.pt"),
    (44, BENCH_DIR / "04_checkpoints" / "V1_QFH_and_Heads" / "head_SymPhysQFHHeadDynAmp_train_full_s44_best.pt"),
]

SEEDS_DEFAULT = (42, 123, 2026)


def write_csv_atomic(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def compute_loss_stage_a_cached(
    qfh_out: Dict[str, Optional[torch.Tensor]],
    e_3d_corr: torch.Tensor,
    targets_kj: torch.Tensor,
    angle_order: torch.Tensor,
    has_chiral: torch.Tensor,
    tau: float,
    achiral_gate_l1: float = 0.05,
) -> Tuple[torch.Tensor, float]:
    """Exact identical composite loss to compute_composite_loss() on pre-cached Stage A tensors."""
    pred_raw = qfh_out["pred_raw"] + e_3d_corr
    pred = align_zero_gauge(pred_raw, tau=tau)

    loss_l1 = (pred - targets_kj).abs().mean()
    w_boltz = torch.exp(-targets_kj.clamp(min=0.0) / 10.0)
    w_boltz = w_boltz / w_boltz.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    loss_boltz = (w_boltz * (pred - targets_kj).abs()).sum(dim=-1).mean()

    pred_span = pred.amax(dim=-1) - pred.amin(dim=-1)
    targ_span = targets_kj.amax(dim=-1) - targets_kj.amin(dim=-1)
    loss_span = F.smooth_l1_loss(pred_span, targ_span, beta=5.0)

    pred_ord = torch.gather(pred, 1, angle_order)
    targ_ord = torch.gather(targets_kj, 1, angle_order)
    d_pred = torch.roll(pred_ord, -1, dims=1) - pred_ord
    d_targ = torch.roll(targ_ord, -1, dims=1) - targ_ord
    loss_cdiff = (d_pred - d_targ).abs().mean()

    total = loss_l1 + 0.5 * loss_boltz + 0.15 * loss_span + 0.25 * loss_cdiff
    gate = qfh_out["gate"]
    if gate is not None and achiral_gate_l1 > 0.0:
        achiral_mask = has_chiral.squeeze(-1) < 0.5
        if achiral_mask.any():
            total = total + achiral_gate_l1 * gate[achiral_mask].abs().mean()
    return total, float(total.item())


@torch.no_grad()
def precompute_stage_a_cache(
    model: GrappaGPS3DLiteQFHDynAmp,
    cache: Dict[str, torch.Tensor],
    radar_all: torch.Tensor,
    split_valid_all: torch.Tensor,
    idx_to_pos: Dict[int, int],
    train_idx: np.ndarray,
    val_sorted: np.ndarray,
    out_file: Path,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    """Pre-extract frozen V2.0 (z_m, e_3d_corr, gate_3d) once per seed for fast Stage A training."""
    if out_file.is_file():
        pack = torch.load(out_file, map_location="cpu", weights_only=True)
        if pack["tr_z_m"].shape[0] == len(train_idx) and pack["va_z_m"].shape[0] == len(val_sorted):
            print(f"[STAGE A CACHE REUSE] {out_file.name}", flush=True)
            return pack

    model.eval()
    t0 = time.perf_counter()

    def extract_indices(indices: np.ndarray) -> Dict[str, torch.Tensor]:
        node_ptr = cache["node_ptr"].numpy()
        sizes = node_ptr[indices + 1] - node_ptr[indices]
        order = np.argsort(sizes, kind="stable")
        sorted_i = indices[order]
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))

        zs, e3ds, g3ds = [], [], []
        for s in range(0, len(sorted_i), batch_size):
            b = collate_3dlite(cache, radar_all, split_valid_all, idx_to_pos, sorted_i[s : s + batch_size])
            z_m, e_3d, g_3d = model.extract_3d_corr_and_latent(b)
            zs.append(z_m.detach().cpu())
            e3ds.append(e_3d.detach().cpu())
            g3ds.append(g_3d.detach().cpu())

        idx_t = torch.as_tensor(indices, dtype=torch.long)
        return {
            "z_m": torch.cat(zs, dim=0)[inv].to(torch.float32),
            "e_3d_corr": torch.cat(e3ds, dim=0)[inv].to(torch.float32),
            "gate_3d": torch.cat(g3ds, dim=0)[inv].to(torch.float32),
            "has_chiral": cache["meta"][idx_t, 1:2].to(torch.float32),
            "angles_rad": cache["angles_rad"][idx_t].to(torch.float32),
            "angle_order": cache["angle_order"][idx_t].clone(),
            "targets_kj": cache["targets_kj"][idx_t].to(torch.float32),
            "pilot_flag": cache["pilot_flag"][idx_t].to(torch.bool),
        }

    tr_d = extract_indices(train_idx)
    va_d = extract_indices(val_sorted)
    payload = {f"tr_{k}": v for k, v in tr_d.items()}
    payload.update({f"va_{k}": v for k, v in va_d.items()})
    atomic_torch_save(payload, out_file)
    print(
        f"[STAGE A CACHE SAVED] {out_file.name} (train={len(train_idx)}, val={len(val_sorted)}, "
        f"wall={time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return payload


@torch.no_grad()
def evaluate_stage_a_cached(
    qfh_head: SymPhysQFHHeadDynAmp,
    sa_cache: Dict[str, torch.Tensor],
    val_meta: Dict[str, torch.Tensor],
    bs: int = 256,
) -> Dict[str, Any]:
    qfh_head.eval()
    n_va = sa_cache["va_z_m"].shape[0]
    preds, gates, amps = [], [], []
    t0 = time.perf_counter()
    for s in range(0, n_va, bs):
        e = min(n_va, s + bs)
        out = qfh_head(sa_cache["va_z_m"][s:e], sa_cache["va_has_chiral"][s:e], sa_cache["va_angles_rad"][s:e])
        preds.append(out["pred_raw"] + sa_cache["va_e_3d_corr"][s:e])
        gates.append(out["gate"].squeeze(-1))
        amps.append(out["amp"])
    ms_scan = (time.perf_counter() - t0) * 1000.0 / max(1, n_va)
    pred_raw = torch.cat(preds, dim=0)
    gate_all = torch.cat(gates, dim=0)
    amp_all = torch.cat(amps, dim=0)
    m = compute_metrics_from_raw(pred_raw, val_meta, ms_scan, gate_all)
    m["amp_even_mean"] = round(float(amp_all[:, 0].mean().item()), 3)
    m["amp_even_p95"] = round(float(torch.quantile(amp_all[:, 0], 0.95).item()), 3)
    m["amp_odd_mean"] = round(float(amp_all[:, 1].mean().item()), 3)
    return m


def run_stage_a_seed(
    seed: int,
    cache: Dict[str, torch.Tensor],
    radar_all: torch.Tensor,
    split_valid_all: torch.Tensor,
    idx_to_pos: Dict[int, int],
    train_idx: np.ndarray,
    val_sorted: np.ndarray,
    val_meta: Dict[str, torch.Tensor],
    sym_batch: Dict[str, torch.Tensor],
    epochs: int,
    bs: int,
    eval_every: int,
    smoke: bool,
    overwrite: bool,
) -> Dict[str, Any]:
    prefix = "smoke_" if smoke else ""
    ckpt_path = QFH_CKPT_DIR / f"{prefix}GrappaGPS3DLiteQFH_stageA_s{seed}_best.pt"
    json_path = QFH_DIR / f"{prefix}stageA_s{seed}_summary.json"
    cache_dir = BENCH_DIR / "01_data_and_cache/cache/v2_qfh_stage_a"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sa_cache_path = cache_dir / f"{prefix}stage_a_frozen_s{seed}.pt"

    if ckpt_path.is_file() and json_path.is_file() and sa_cache_path.is_file() and not overwrite:
        print(f"[RESUME SKIP Stage A] seed={seed} already completed: {ckpt_path.name}", flush=True)
        _ = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        return {**json.loads(json_path.read_text(encoding="utf-8")), "checkpoint": str(ckpt_path)}

    v2_ckpt_path = V2_CKPT_DIR / f"GrappaGPS3DLite_train_full_s{seed}_best.pt"
    assert v2_ckpt_path.is_file(), f"Missing locked V2.0 checkpoint: {v2_ckpt_path}"

    seed_everything(seed)
    model = GrappaGPS3DLiteQFHDynAmp(dropout=0.05)
    model.load_v2_checkpoint(v2_ckpt_path)
    n_tr_params = model.freeze_backbone_for_stage_a()
    n_act_params = model.count_active_params()
    preflight = verify_qfh_fft_and_axis_symmetry(model, sym_batch)

    sa_cache = precompute_stage_a_cache(
        model, cache, radar_all, split_valid_all, idx_to_pos, train_idx, val_sorted, sa_cache_path
    )

    opt = torch.optim.AdamW(
        model.qfh_head.param_groups(circuit_lr=3e-3, amp_gate_lr=1e-2),
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    anneal_epochs = max(1, int(round(0.7 * epochs)))
    rng = np.random.default_rng(seed)

    n_tr = sa_cache["tr_z_m"].shape[0]
    best_mae = float("inf")
    best_ep = -1
    best_val: Optional[Dict[str, Any]] = None
    best_qfh_state: Optional[Dict[str, torch.Tensor]] = None
    ep_times: List[float] = []
    t_seed0 = time.perf_counter()

    print(
        f"[STAGE A s{seed}] mode={'SMOKE' if smoke else 'FORMAL_56K'}, n_train={n_tr}, n_val={len(val_sorted)}, "
        f"ep={epochs}, bs={bs}, trainable={n_tr_params:,}, active_total={n_act_params:,}",
        flush=True,
    )

    for epoch in range(epochs):
        tau = max(0.0, 1.0 - epoch / anneal_epochs) if epoch < anneal_epochs else 0.0
        model.qfh_head.train()
        perm = torch.from_numpy(rng.permutation(n_tr).astype(np.int64))
        t0 = time.perf_counter()
        loss_sum = 0.0
        n_b = 0
        for s in range(0, n_tr, bs):
            bidx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            out = model.qfh_head(
                sa_cache["tr_z_m"][bidx],
                sa_cache["tr_has_chiral"][bidx],
                sa_cache["tr_angles_rad"][bidx],
            )
            if not torch.isfinite(out["pred_raw"]).all():
                raise RuntimeError(f"[CIRCUIT BREAKER] Stage A NaN/Inf pred at s{seed} ep={epoch+1}")
            loss, lval = compute_loss_stage_a_cached(
                out,
                sa_cache["tr_e_3d_corr"][bidx],
                sa_cache["tr_targets_kj"][bidx],
                sa_cache["tr_angle_order"][bidx],
                sa_cache["tr_has_chiral"][bidx],
                tau=tau,
                achiral_gate_l1=0.05,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"[CIRCUIT BREAKER] Stage A NaN/Inf loss at s{seed} ep={epoch+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.qfh_head.parameters(), 10.0)
            opt.step()
            loss_sum += lval
            n_b += 1

        sched.step()
        ep_sec = time.perf_counter() - t0
        ep_times.append(ep_sec)

        if ((epoch + 1) % eval_every == 0) or (epoch + 1 == epochs):
            vm = evaluate_stage_a_cached(model.qfh_head, sa_cache, val_meta, bs=bs)
            if (epoch + 1) >= 5 and vm["curve_MAE"] > 15.0:
                raise RuntimeError(
                    f"[CIRCUIT BREAKER] Stage A val_MAE={vm['curve_MAE']:.4f} > 15.0 at s{seed} ep={epoch+1}"
                )
            if vm["curve_MAE"] < best_mae:
                best_mae = vm["curve_MAE"]
                best_ep = epoch + 1
                best_val = dict(vm)
                best_qfh_state = {k: v.detach().cpu().clone() for k, v in model.qfh_head.state_dict().items()}
            print(
                f"  [StageA s{seed}] ep={epoch+1:02d}/{epochs} tau={tau:.2f} tr_loss={loss_sum/max(1,n_b):.3f} "
                f"val_MAE={vm['curve_MAE']:.4f} 1RT={vm['low_mae_1RT']:.4f} "
                f"ach={vm['achiral_MAE']:.4f} chi={vm['chiral_MAE']:.4f} "
                f"span={vm['span_ratio_median']:.3f} ampE={vm['amp_even_mean']:.1f} ({ep_sec:.1f}s/ep)",
                flush=True,
            )

    assert best_qfh_state is not None and best_val is not None
    model.qfh_head.load_state_dict(best_qfh_state, strict=True)
    post_preflight = verify_qfh_fft_and_axis_symmetry(model, sym_batch)

    atomic_torch_save(
        {
            "model_name": "GrappaGPS3DLiteQFHDynAmp",
            "stage": "StageA_frozen",
            "seed": seed,
            "best_epoch": best_ep,
            "epochs": epochs,
            "trainable_params": n_tr_params,
            "active_params": n_act_params,
            "preflight": post_preflight,
            "val_metrics": best_val,
            "feat_mean": model.v2_net.feat_mean.detach().cpu().clone(),
            "feat_std": model.v2_net.feat_std.detach().cpu().clone(),
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )
    summary = {
        "stage": "StageA_frozen",
        "seed": seed,
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t_seed0) / 60.0, 2),
        "epochs": epochs,
        "best_epoch": best_ep,
        "batch_size": bs,
        "trainable_params": n_tr_params,
        "active_params": n_act_params,
        "sec_per_epoch_cpu": round(float(np.mean(ep_times)), 3),
        "preflight": post_preflight,
        "val_best": best_val,
        "checkpoint": str(ckpt_path),
    }
    atomic_write_json(json_path, summary)
    print(
        f"[SAVED Stage A s{seed}] best_ep={best_ep}/{epochs}, val_MAE={best_val['curve_MAE']:.4f}, "
        f"1RT={best_val['low_mae_1RT']:.4f} ({summary['elapsed_min']:.2f} min)",
        flush=True,
    )
    return summary


def run_stage_b_seed(
    seed: int,
    stage_a_ckpt_path: Path,
    cache: Dict[str, torch.Tensor],
    radar_all: torch.Tensor,
    split_valid_all: torch.Tensor,
    idx_to_pos: Dict[int, int],
    train_idx: np.ndarray,
    val_batches: List[Dict[str, torch.Tensor]],
    val_meta: Dict[str, torch.Tensor],
    sym_batch: Dict[str, torch.Tensor],
    epochs: int,
    bs: int,
    eval_every: int,
    smoke: bool,
    overwrite: bool,
) -> Dict[str, Any]:
    prefix = "smoke_" if smoke else ""
    ckpt_path = QFH_CKPT_DIR / f"{prefix}GrappaGPS3DLiteQFH_stageB_s{seed}_best.pt"
    json_path = QFH_DIR / f"{prefix}stageB_s{seed}_summary.json"

    if ckpt_path.is_file() and json_path.is_file() and not overwrite:
        print(f"[RESUME SKIP Stage B] seed={seed} already completed: {ckpt_path.name}", flush=True)
        _ = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        return {**json.loads(json_path.read_text(encoding="utf-8")), "checkpoint": str(ckpt_path)}

    seed_everything(seed)
    sa_ckpt = torch.load(stage_a_ckpt_path, map_location="cpu", weights_only=True)
    model = GrappaGPS3DLiteQFHDynAmp(
        feat_mean=sa_ckpt["feat_mean"],
        feat_std=sa_ckpt["feat_std"],
        dropout=0.05,
    )
    model.load_state_dict(sa_ckpt["model_state_dict"], strict=True)
    n_tr_params = model.unfreeze_for_stage_b()
    preflight = verify_qfh_fft_and_axis_symmetry(model, sym_batch)

    opt = torch.optim.AdamW(
        model.stage_b_param_groups(backbone_lr=3e-4, head_lr=2e-3),
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    anneal_epochs = max(1, int(round(0.7 * epochs)))
    rng = np.random.default_rng(seed + 1000)

    best_mae = float("inf")
    best_ep = -1
    best_val: Optional[Dict[str, Any]] = None
    best_state: Optional[Dict[str, torch.Tensor]] = None
    ep_times: List[float] = []
    t_seed0 = time.perf_counter()

    print(
        f"[STAGE B E2E s{seed}] mode={'SMOKE' if smoke else 'FORMAL_56K'}, n_train={len(train_idx)}, "
        f"ep={epochs}, bs={bs}, trainable={n_tr_params:,} (bb_lr=3e-4, head_lr=2e-3)",
        flush=True,
    )

    for epoch in range(epochs):
        tau = max(0.0, 1.0 - epoch / anneal_epochs) if epoch < anneal_epochs else 0.0
        model.train()
        perm = rng.permutation(train_idx)
        t0 = time.perf_counter()
        loss_sum = 0.0
        n_b = 0
        for s in range(0, len(perm), bs):
            batch = collate_3dlite(cache, radar_all, split_valid_all, idx_to_pos, perm[s : s + bs])
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            if not torch.isfinite(out["pred_raw"]).all():
                raise RuntimeError(f"[CIRCUIT BREAKER] Stage B NaN/Inf pred at s{seed} ep={epoch+1}")
            loss, parts = compute_composite_loss(out, batch, tau=tau, achiral_gate_l1=0.05)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[CIRCUIT BREAKER] Stage B NaN/Inf loss at s{seed} ep={epoch+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 10.0
            )
            opt.step()
            loss_sum += parts["total"]
            n_b += 1

        sched.step()
        ep_sec = time.perf_counter() - t0
        ep_times.append(ep_sec)

        if ((epoch + 1) % eval_every == 0) or (epoch + 1 == epochs):
            raw_p, g_p, ms_p = predict_raw_on_batches(model, val_batches)
            vm = compute_metrics_from_raw(raw_p, val_meta, ms_p, g_p)
            if (epoch + 1) >= 5 and vm["curve_MAE"] > 15.0:
                raise RuntimeError(
                    f"[CIRCUIT BREAKER] Stage B val_MAE={vm['curve_MAE']:.4f} > 15.0 at s{seed} ep={epoch+1}"
                )
            if vm["curve_MAE"] < best_mae:
                best_mae = vm["curve_MAE"]
                best_ep = epoch + 1
                best_val = dict(vm)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [StageB s{seed}] ep={epoch+1:02d}/{epochs} tau={tau:.2f} tr_loss={loss_sum/max(1,n_b):.3f} "
                f"val_MAE={vm['curve_MAE']:.4f} 1RT={vm['low_mae_1RT']:.4f} "
                f"ach={vm['achiral_MAE']:.4f} chi={vm['chiral_MAE']:.4f} "
                f"span={vm['span_ratio_median']:.3f} ({ep_sec:.1f}s/ep)",
                flush=True,
            )

    assert best_state is not None and best_val is not None
    model.load_state_dict(best_state, strict=True)
    post_preflight = verify_qfh_fft_and_axis_symmetry(model, sym_batch)

    atomic_torch_save(
        {
            "model_name": "GrappaGPS3DLiteQFHDynAmp",
            "stage": "StageB_e2e",
            "seed": seed,
            "best_epoch": best_ep,
            "epochs": epochs,
            "trainable_params": n_tr_params,
            "active_params": n_tr_params,
            "preflight": post_preflight,
            "val_metrics": best_val,
            "feat_mean": model.v2_net.feat_mean.detach().cpu().clone(),
            "feat_std": model.v2_net.feat_std.detach().cpu().clone(),
            "model_state_dict": best_state,
        },
        ckpt_path,
    )
    summary = {
        "stage": "StageB_e2e",
        "seed": seed,
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t_seed0) / 60.0, 2),
        "epochs": epochs,
        "best_epoch": best_ep,
        "batch_size": bs,
        "trainable_params": n_tr_params,
        "active_params": n_tr_params,
        "sec_per_epoch_cpu": round(float(np.mean(ep_times)), 3),
        "preflight": post_preflight,
        "val_best": best_val,
        "checkpoint": str(ckpt_path),
    }
    atomic_write_json(json_path, summary)
    print(
        f"[SAVED Stage B s{seed}] best_ep={best_ep}/{epochs}, val_MAE={best_val['curve_MAE']:.4f}, "
        f"1RT={best_val['low_mae_1RT']:.4f} ({summary['elapsed_min']:.2f} min)",
        flush=True,
    )
    return summary


@torch.no_grad()
def eval_v1_qfh_dynamp_on_batches(
    eval_batches: List[Dict[str, torch.Tensor]],
    eval_meta: Dict[str, torch.Tensor],
    angles_deg_sorted: np.ndarray,
) -> Dict[str, Any]:
    """Read-only inference of locked V1 56k SymPhysQFHHeadDynAmp (seeds 42/43/44) on test."""
    targ_np = eval_meta["targets_kj"].numpy()
    raw_list: List[torch.Tensor] = []
    per_seed: Dict[str, Any] = {}
    ms_list: List[float] = []

    for (s_bb, bb_ckpt, _), (s_hd, hd_ckpt) in zip(V1_56K_SOURCES, V1_QFH_DYNAMP_CKPTS):
        assert s_bb == s_hd and bb_ckpt.is_file() and hd_ckpt.is_file()
        bb = make_model("GrappaGPS")
        bb.load_state_dict(torch.load(bb_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
        bb.eval()
        head = SymPhysQFHHeadDynAmp(latent_dim=32, bottleneck=12)
        h_ckpt = torch.load(hd_ckpt, map_location="cpu", weights_only=True)
        h_sd = h_ckpt["head_state_dict"] if "head_state_dict" in h_ckpt else h_ckpt["model_state_dict"]
        head.load_state_dict(h_sd, strict=True)
        head.eval()

        t0 = time.perf_counter()
        preds, gates = [], []
        for batch in eval_batches:
            z_m = bb(batch)["z_m"]
            out = head(z_m, batch["meta"][:, 1:2], batch["angles_rad"])
            preds.append(out["pred_raw"].detach().cpu())
            gates.append(out["gate"].detach().cpu().squeeze(-1))
        ms_p = (time.perf_counter() - t0) * 1000.0 / max(1, targ_np.shape[0])
        raw_p = torch.cat(preds, dim=0)
        g_p = torch.cat(gates, dim=0)
        cm = compute_metrics_from_raw(raw_p, eval_meta, ms_p, g_p)
        th, _ = compute_thermo_metrics_exact(raw_p.numpy(), targ_np, angles_deg_sorted)
        cm.update({k: th[k] for k in (
            "curve_MAE_median", "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
            "barrier_MAE", "barrier_MAE_median", "minima_angle_err_deg", "minima_hit_15deg_pct",
            "boltzmann_JSD_298K", "boltzmann_JSD_298K_median",
        )})
        per_seed[str(s_bb)] = cm
        raw_list.append(raw_p)
        ms_list.append(ms_p)

    ens_raw = torch.stack(raw_list, dim=0).mean(dim=0)
    ens_cm = compute_metrics_from_raw(ens_raw, eval_meta, float(sum(ms_list)))
    ens_th, ens_ps = compute_thermo_metrics_exact(ens_raw.numpy(), targ_np, angles_deg_sorted)
    ens_cm.update({k: ens_th[k] for k in (
        "curve_MAE_median", "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
        "barrier_MAE", "barrier_MAE_median", "minima_angle_err_deg", "minima_hit_15deg_pct",
        "boltzmann_JSD_298K", "boltzmann_JSD_298K_median",
    )})

    ms_agg = aggregate_seed_metrics(list(per_seed.values()))
    for ek in ("curve_MAE_median", "Pearson_r", "Pearson_r_gt_0.9_pct", "barrier_MAE", "minima_angle_err_deg", "boltzmann_JSD_298K"):
        vals = [float(m[ek]) for m in per_seed.values()]
        ms_agg[ek] = round(float(np.mean(vals)), 4)
        ms_agg[f"{ek}_std"] = round(float(np.std(vals)), 4)
    return {"per_seed": per_seed, "mean_std": ms_agg, "ensemble": ens_cm, "ens_ps": ens_ps, "raw_ens": ens_raw}


def render_v2_qfh_reports(
    out_md_internal: Path,
    summary: Dict[str, Any],
    export_paper: bool,
) -> None:
    sa_val = summary["val_ablation"]["stageA_3seed_mean_std"]
    sb_probe = summary["val_ablation"]["stageB_per_seed"]
    sb_val = summary["val_ablation"].get("stageB_3seed_mean_std")
    gate = summary["val_ablation"]["decision_gate"]
    sel_stage = summary["selected_stage"]

    lines = [
        f"# 06. V2.0 Hybrid Quantum-3D-Lite (`GrappaGPS-3D-Lite-QFH-DynAmp`) Results ({summary['mode']})",
        "",
        f"- **Generated**: `{summary['finished_at']}` (total pipeline elapsed `{summary['elapsed_min']:.2f} min`)",
        f"- **Architecture**: V2.0 `GrappaGPS-3D-Lite` 2D backbone + 3D-Lite radar (`E_3d_corr`) with classical 2D linear Fourier base (`head_even/head_odd`, 396 params) replaced by unmodified `SymPhysQFHHeadDynAmp` (`1,143` params; 4-qubit, 2-layer, six-encoding `k_max=5` data-reuploading circuit + molecule-conditioned `amp(z_m) = softplus(amp_proj(z_m)) + 0.5`).",
        f"- **Active Trainable Parameters**: Stage A (frozen backbone) = **`1,143`** | Stage B (E2E unfrozen) = **`244,452`** (`+747` vs V2.0 classical `243,705`).",
        f"- **Preflight Physical Checks**: Axis-reversal max err = `{summary['preflight_summary']['max_axis_err']:.2e}` (`< 1e-4` PASS); Quantum 24-pt FFT leakage `max(k=7..12)` = `{summary['preflight_summary']['max_fft_k7_12']:.2e}` (`< 1e-5` PASS).",
        f"- **Stage Selection on `val` (`n={summary['n_val']:,}`)**: Locked **`{sel_stage}`** (`{gate['reason']}`).",
        "",
        "## 1. Two-Stage Ablation on `val` (`n = 7,016` — Stage A Frozen vs Stage B E2E Unfrozen)",
        "*Source: `benchmark_70k/v2_3dlite_qfh/final_test_release/v2_qfh_final_summary.json` | CSV: `paper_materials/tables/table10_v2_qfh_val_stageA_vs_stageB.csv`*",
        "",
        "| Stage / Seed | Trainable Params | Best Ep | `curve_MAE` | `curve_RMSE` | `low_mae_1RT` | `achiral_MAE` | `chiral_MAE` | `span_med` | `curve_bias` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    # Reference classical V2.0 on val (read-only from v2_56k_3seed_val_summary.json)
    v2_val_ref = summary["val_ablation"].get("v2_classical_val_ref")
    if v2_val_ref:
        vm = v2_val_ref["mean_std"]
        ve = v2_val_ref["ensemble"]
        lines.append(
            f"| V2.0 Classical `val` (3-seed Mean ± Std) | 243,705 | 35–40 | "
            f"{vm['curve_MAE']:.4f} ± {vm['curve_MAE_std']:.4f} | {vm['curve_RMSE']:.4f} | "
            f"{vm['low_mae_1RT']:.4f} | {vm['achiral_MAE']:.4f} | {vm['chiral_MAE']:.4f} | "
            f"{vm['span_ratio_median']:.4f} | {vm['curve_bias']:.4f} |"
        )
        lines.append(
            f"| V2.0 Classical `val` (3-seed Ensemble) | 243,705 | — | "
            f"{ve['curve_MAE']:.4f} | {ve['curve_RMSE']:.4f} | {ve['low_mae_1RT']:.4f} | "
            f"{ve['achiral_MAE']:.4f} | {ve['chiral_MAE']:.4f} | {ve['span_ratio_median']:.4f} | {ve['curve_bias']:.4f} |"
        )

    for s, sr in summary["val_ablation"]["stageA_per_seed"].items():
        vm = sr["val_best"]
        lines.append(
            f"| Stage A Frozen (`s{s}`) | 1,143 | {sr['best_epoch']}/{sr['epochs']} | "
            f"{vm['curve_MAE']:.4f} | {vm['curve_RMSE']:.4f} | {vm['low_mae_1RT']:.4f} | "
            f"{vm['achiral_MAE']:.4f} | {vm['chiral_MAE']:.4f} | {vm['span_ratio_median']:.4f} | {vm['curve_bias']:.4f} |"
        )
    lines.append(
        f"| **Stage A Frozen (3-seed Mean ± Std)** | 1,143 | — | "
        f"**{sa_val['curve_MAE']:.4f} ± {sa_val['curve_MAE_std']:.4f}** | {sa_val['curve_RMSE']:.4f} | "
        f"**{sa_val['low_mae_1RT']:.4f} ± {sa_val['low_mae_1RT_std']:.4f}** | {sa_val['achiral_MAE']:.4f} | "
        f"{sa_val['chiral_MAE']:.4f} | {sa_val['span_ratio_median']:.4f} | {sa_val['curve_bias']:.4f} |"
    )

    for s, sr in sb_probe.items():
        vm = sr["val_best"]
        lines.append(
            f"| Stage B E2E Unfrozen (`s{s}`) | 244,452 | {sr['best_epoch']}/{sr['epochs']} | "
            f"{vm['curve_MAE']:.4f} | {vm['curve_RMSE']:.4f} | {vm['low_mae_1RT']:.4f} | "
            f"{vm['achiral_MAE']:.4f} | {vm['chiral_MAE']:.4f} | {vm['span_ratio_median']:.4f} | {vm['curve_bias']:.4f} |"
        )
    if sb_val is not None:
        lines.append(
            f"| **Stage B E2E Unfrozen (3-seed Mean ± Std)** | 244,452 | — | "
            f"**{sb_val['curve_MAE']:.4f} ± {sb_val['curve_MAE_std']:.4f}** | {sb_val['curve_RMSE']:.4f} | "
            f"**{sb_val['low_mae_1RT']:.4f} ± {sb_val['low_mae_1RT_std']:.4f}** | {sb_val['achiral_MAE']:.4f} | "
            f"{sb_val['chiral_MAE']:.4f} | {sb_val['span_ratio_median']:.4f} | {sb_val['curve_bias']:.4f} |"
        )

    if not summary["smoke_test"]:
        tb = summary["blind_test_7016"]
        q_ms = tb["v2_qfh"]["mean_std"]
        q_ens = tb["v2_qfh"]["ensemble"]
        v2c_ms = tb["v2_classical_ref"]["mean_std"]
        v2c_ens = tb["v2_classical_ref"]["ensemble"]
        v1q_ms = tb["v1_qfh_dynamp"]["mean_std"]
        v1q_ens = tb["v1_qfh_dynamp"]["ensemble"]
        v1_ens = tb["v1_classical_ref"]["ensemble"]

        lines.extend([
            "",
            "## 2. Full Blind-Test Comparison (`test`, `n = 7,016`, Locked Models)",
            "*Source: `benchmark_70k/v2_3dlite_qfh/final_test_release/v2_qfh_final_summary.json` | CSV: `paper_materials/tables/table11_v2_qfh_blind_test_7016.csv`*",
            "",
            "| Metric | V1 `GrappaGPS` (Ens) | V1 `QFH-DynAmp` (Mean / Ens) | V2.0 Classical (Mean / Ens) | **V2.0 `QFH-DynAmp` (Mean ± Std)** | **V2.0 `QFH-DynAmp` (Ens)** | Δ Ens (`V2-QFH - V2-Class`) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for lbl, k in (
            ("`curve_MAE`", "curve_MAE"),
            ("`curve_MAE_median`", "curve_MAE_median"),
            ("`curve_RMSE`", "curve_RMSE"),
            ("`low_mae_1RT`", "low_mae_1RT"),
            ("`achiral_MAE`", "achiral_MAE"),
            ("`chiral_MAE`", "chiral_MAE"),
            ("`cross_shard_pilot_MAE`", "cross_shard_pilot_MAE"),
            ("`span_ratio_median`", "span_ratio_median"),
            ("`curve_bias`", "curve_bias"),
            ("`Pearson_r`", "Pearson_r"),
            ("`Pearson_r_gt_0.9_pct`", "Pearson_r_gt_0.9_pct"),
            ("`barrier_MAE`", "barrier_MAE"),
            ("`minima_angle_err_deg`", "minima_angle_err_deg"),
            ("`boltzmann_JSD_298K`", "boltzmann_JSD_298K"),
        ):
            lines.append(
                f"| {lbl} | {v1_ens[k]:.4f} | {v1q_ms[k]:.4f} / {v1q_ens[k]:.4f} | "
                f"{v2c_ms[k]:.4f} / {v2c_ens[k]:.4f} | "
                f"**{q_ms[k]:.4f} ± {q_ms.get(f'{k}_std', 0.0):.4f}** | **{q_ens[k]:.4f}** | "
                f"{q_ens[k] - v2c_ens[k]:+.4f} |"
            )
        for qk in ("Q1", "Q2", "Q3", "Q4"):
            lines.append(
                f"| `quartile_{qk}` | {v1_ens['quartiles'][qk]:.4f} | "
                f"{v1q_ms['quartiles'][qk]:.4f} / {v1q_ens['quartiles'][qk]:.4f} | "
                f"{v2c_ms['quartiles'][qk]:.4f} / {v2c_ens['quartiles'][qk]:.4f} | "
                f"**{q_ms['quartiles'][qk]:.4f} ± {q_ms['quartiles_std'][qk]:.4f}** | **{q_ens['quartiles'][qk]:.4f}** | "
                f"{q_ens['quartiles'][qk] - v2c_ens['quartiles'][qk]:+.4f} |"
            )

        lines.extend([
            "",
            "### Paired Bootstrap 95% CI on Full Blind Test (`n = 7,016`, `B = 2,000`, `seed = 42`)",
            "| Comparison (`A - B`) | `curve_MAE` | `low_mae_1RT` | `boltzmann_JSD_298K` | `chiral_MAE` | `achiral_MAE` |",
            "|---|---|---|---|---|---|",
        ])
        for cname, bd in tb["paired_bootstrap_7016"].items():
            lines.append(
                f"| `{cname}` | {fmt_ci(bd['curve_MAE'])} | {fmt_ci(bd['low_mae_1RT'])} | "
                f"{fmt_ci(bd['boltzmann_JSD_298K'])} | {fmt_ci(bd['chiral_MAE'])} | {fmt_ci(bd['achiral_MAE'])} |"
            )

        s6 = summary["step6_n200"]
        lines.extend([
            "",
            "## 3. Step 6 External Baseline Dual-Track Comparison (`n = 200` Stratified Blind Test)",
            "*CSV: `paper_materials/tables/table12_v2_qfh_external_n200_and_bootstrap.csv`*",
            "",
            "### Track A (Real 2D SMILES Screening, No DFT 3D Coords) & Track B (Oracle DFT-3D Reference)",
            "| Method | Track / Input | E2E `ms/scan` | Clash% | All `curve_MAE` | Clean `curve_MAE` | `1RT` (Clean) | `Pearson_r` (Clean) | `JSD_298K` (Clean) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in s6["leaderboard_rows"]:
            b = "**" if "V2.0-QFH" in row["method"] else ""
            lines.append(
                f"| {b}`{row['method']}`{b} | {row['track']} | {row['ms_per_scan']:.2f} | {row['clash_pct']:.1f}% | "
                f"{b}{row['all_curve_MAE']:.4f}{b} | {b}{row['clean_curve_MAE']:.4f}{b} | "
                f"{row['clean_low_mae_1RT']:.4f} | {row['clean_Pearson_r']:.4f} | {row['clean_JSD_298K']:.4f} |"
            )

        lines.extend([
            "",
            "### Paired Bootstrap 95% CI on `n = 200` (`V2.0-QFH-DynAmp Ens` vs Track A & Internal Baselines)",
            "| Comparison (`A - B`) | `curve_MAE` | `low_mae_1RT` | `Pearson_r` (`>0` favors A) | `boltzmann_JSD_298K` |",
            "|---|---|---|---|---|",
        ])
        for cname, bd in s6["bootstrap_n200"].items():
            lines.append(
                f"| `{cname}` | {fmt_ci(bd['curve_MAE'])} | {fmt_ci(bd['low_mae_1RT'])} | "
                f"{fmt_ci(bd['Pearson_r'])} | {fmt_ci(bd['boltzmann_JSD_298K'])} |"
            )

        lat = summary["cpu_latency_summary"]
        lines.extend([
            "",
            "## 4. End-to-End CPU Latency (2 Threads, Intel Core i5-5350U)",
            f"- 1-Conformer RDKit ETKDGv3 + Rodrigues Radar Extract (median on `test` `n=7,016`): `{lat['extract_median_ms']:.2f} ms/scan` (`mean={lat['extract_mean_ms']:.2f} ms/scan`)",
            f"- `V2.0-QFH-DynAmp` Neural+Quantum Forward: single seed `{lat['qfh_single_nn_ms']:.2f} ms/scan` | 3-seed Ensemble `{lat['qfh_ens_nn_ms']:.2f} ms/scan`",
            f"- **`V2.0-QFH-DynAmp` End-to-End Total**: single seed `median={lat['qfh_single_e2e_med_ms']:.2f} ms/scan` (`mean={lat['qfh_single_e2e_mean_ms']:.2f} ms/scan`) | **3-seed Ensemble `median={lat['qfh_ens_e2e_med_ms']:.2f} ms/scan`** (vs V2.0 Classical Ensemble `44.98 ms/scan`).",
            "",
        ])

    md_text = "\n".join(lines) + "\n"
    atomic_write_text(out_md_internal, md_text)

    if export_paper and not summary["smoke_test"]:
        PAPER_DIR.mkdir(parents=True, exist_ok=True)
        tab_dir = PAPER_TAB_DIR
        tab_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(PAPER_DIR / "06_v2_qfh_results.md", md_text)

        # CSV 10: Stage A vs Stage B val ablation
        t10_rows = []
        if v2_val_ref:
            for lbl, m in (("V2.0_Classical_val_3seed_mean", v2_val_ref["mean_std"]), ("V2.0_Classical_val_Ensemble", v2_val_ref["ensemble"])):
                t10_rows.append({
                    "stage_arm": lbl, "trainable_params": 243705, "best_epoch": "",
                    "curve_MAE": m["curve_MAE"], "curve_RMSE": m["curve_RMSE"], "low_mae_1RT": m["low_mae_1RT"],
                    "achiral_MAE": m["achiral_MAE"], "chiral_MAE": m["chiral_MAE"],
                    "span_ratio_median": m["span_ratio_median"], "curve_bias": m["curve_bias"],
                })
        for s, sr in summary["val_ablation"]["stageA_per_seed"].items():
            vm = sr["val_best"]
            t10_rows.append({
                "stage_arm": f"StageA_Frozen_s{s}", "trainable_params": 1143, "best_epoch": sr["best_epoch"],
                "curve_MAE": vm["curve_MAE"], "curve_RMSE": vm["curve_RMSE"], "low_mae_1RT": vm["low_mae_1RT"],
                "achiral_MAE": vm["achiral_MAE"], "chiral_MAE": vm["chiral_MAE"],
                "span_ratio_median": vm["span_ratio_median"], "curve_bias": vm["curve_bias"],
            })
        t10_rows.append({
            "stage_arm": "StageA_Frozen_3seed_mean", "trainable_params": 1143, "best_epoch": "",
            "curve_MAE": sa_val["curve_MAE"], "curve_RMSE": sa_val["curve_RMSE"], "low_mae_1RT": sa_val["low_mae_1RT"],
            "achiral_MAE": sa_val["achiral_MAE"], "chiral_MAE": sa_val["chiral_MAE"],
            "span_ratio_median": sa_val["span_ratio_median"], "curve_bias": sa_val["curve_bias"],
        })
        for s, sr in sb_probe.items():
            vm = sr["val_best"]
            t10_rows.append({
                "stage_arm": f"StageB_E2E_s{s}", "trainable_params": 244452, "best_epoch": sr["best_epoch"],
                "curve_MAE": vm["curve_MAE"], "curve_RMSE": vm["curve_RMSE"], "low_mae_1RT": vm["low_mae_1RT"],
                "achiral_MAE": vm["achiral_MAE"], "chiral_MAE": vm["chiral_MAE"],
                "span_ratio_median": vm["span_ratio_median"], "curve_bias": vm["curve_bias"],
            })
        if sb_val is not None:
            t10_rows.append({
                "stage_arm": "StageB_E2E_3seed_mean", "trainable_params": 244452, "best_epoch": "",
                "curve_MAE": sb_val["curve_MAE"], "curve_RMSE": sb_val["curve_RMSE"], "low_mae_1RT": sb_val["low_mae_1RT"],
                "achiral_MAE": sb_val["achiral_MAE"], "chiral_MAE": sb_val["chiral_MAE"],
                "span_ratio_median": sb_val["span_ratio_median"], "curve_bias": sb_val["curve_bias"],
            })
        write_csv_atomic(tab_dir / "table10_v2_qfh_val_stageA_vs_stageB.csv", list(t10_rows[0].keys()), t10_rows)

        # CSV 11: Full blind test 7,016
        tb = summary["blind_test_7016"]
        q_ms, q_ens = tb["v2_qfh"]["mean_std"], tb["v2_qfh"]["ensemble"]
        v2c_ms, v2c_ens = tb["v2_classical_ref"]["mean_std"], tb["v2_classical_ref"]["ensemble"]
        v1q_ms, v1q_ens = tb["v1_qfh_dynamp"]["mean_std"], tb["v1_qfh_dynamp"]["ensemble"]
        v1_ens = tb["v1_classical_ref"]["ensemble"]
        t11_rows = []
        for k in (
            "curve_MAE", "curve_MAE_median", "curve_RMSE", "low_mae_1RT",
            "achiral_MAE", "chiral_MAE", "cross_shard_pilot_MAE",
            "span_ratio_median", "curve_bias", "Pearson_r", "Pearson_r_gt_0.9_pct",
            "barrier_MAE", "minima_angle_err_deg", "boltzmann_JSD_298K",
        ):
            t11_rows.append({
                "metric": k,
                "v1_grappagps_ens": v1_ens[k],
                "v1_qfh_dynamp_mean": v1q_ms[k], "v1_qfh_dynamp_ens": v1q_ens[k],
                "v2_classical_mean": v2c_ms[k], "v2_classical_ens": v2c_ens[k],
                "v2_qfh_dynamp_mean": q_ms[k], "v2_qfh_dynamp_std": q_ms.get(f"{k}_std", 0.0),
                "v2_qfh_dynamp_ens": q_ens[k],
                "delta_ens_v2qfh_minus_v2class": round(q_ens[k] - v2c_ens[k], 4),
            })
        for qk in ("Q1", "Q2", "Q3", "Q4"):
            t11_rows.append({
                "metric": f"quartile_{qk}",
                "v1_grappagps_ens": v1_ens["quartiles"][qk],
                "v1_qfh_dynamp_mean": v1q_ms["quartiles"][qk], "v1_qfh_dynamp_ens": v1q_ens["quartiles"][qk],
                "v2_classical_mean": v2c_ms["quartiles"][qk], "v2_classical_ens": v2c_ens["quartiles"][qk],
                "v2_qfh_dynamp_mean": q_ms["quartiles"][qk], "v2_qfh_dynamp_std": q_ms["quartiles_std"][qk],
                "v2_qfh_dynamp_ens": q_ens["quartiles"][qk],
                "delta_ens_v2qfh_minus_v2class": round(q_ens["quartiles"][qk] - v2c_ens["quartiles"][qk], 4),
            })
        write_csv_atomic(tab_dir / "table11_v2_qfh_blind_test_7016.csv", list(t11_rows[0].keys()), t11_rows)

        # CSV 12: n=200 external leaderboard + all paired bootstrap 95% CIs
        t12_rows = []
        for cname, bd in tb["paired_bootstrap_7016"].items():
            for m_lbl, b in bd.items():
                t12_rows.append({
                    "scope": "FullTest_7016", "comparison": cname, "metric": m_lbl,
                    "n_paired": b["n_paired"], "delta": b["delta"],
                    "ci95_low": b["ci95_low"], "ci95_high": b["ci95_high"],
                    "prob_a_better": b["prob_a_better"], "win_rate_pct": b["win_rate_pct"],
                })
        for cname, bd in summary["step6_n200"]["bootstrap_n200"].items():
            for m_lbl, b in bd.items():
                t12_rows.append({
                    "scope": "Step6_n200", "comparison": cname, "metric": m_lbl,
                    "n_paired": b["n_paired"], "delta": b["delta"],
                    "ci95_low": b["ci95_low"], "ci95_high": b["ci95_high"],
                    "prob_a_better": b["prob_a_better"], "win_rate_pct": b["win_rate_pct"],
                })
        write_csv_atomic(tab_dir / "table12_v2_qfh_external_n200_and_bootstrap.csv", list(t12_rows[0].keys()), t12_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="V2.0 GrappaGPS-3D-Lite + SymPhysQFHHeadDynAmp Full Pipeline")
    parser.add_argument("--seeds", type=str, default="42,123,2026")
    parser.add_argument("--stage-a-epochs", type=int, default=60)
    parser.add_argument("--stage-a-bs", type=int, default=256)
    parser.add_argument("--stage-b-epochs", type=int, default=12)
    parser.add_argument("--stage-b-bs", type=int, default=128)
    parser.add_argument("--smoke-test", action="store_true", help="Fast 1-min val-only verification (NEVER touches test)")
    parser.add_argument("--overwrite", action="store_true", help="Ignore completed Stage A/B checkpoints")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    smoke = bool(args.smoke_test)
    t_start = time.perf_counter()
    torch.set_num_threads(2)

    QFH_DIR.mkdir(parents=True, exist_ok=True)
    QFH_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    final_dir = QFH_DIR
    final_dir.mkdir(parents=True, exist_ok=True)

    # Load existing read-only caches (ZERO RDKit extraction!)
    assert V2_FULL_CACHE.is_file(), f"Missing existing V2.0 train+val cache: {V2_FULL_CACHE}"
    cache = load_cache(CACHE_FILE)
    full_pack = torch.load(V2_FULL_CACHE, map_location="cpu", weights_only=True)
    assert not bool((full_pack["split_code"] == 2).any()), "REDLINE BREACH: test in train+val cache!"

    sel_idx = full_pack["cache_indices"].numpy()
    sel_split = full_pack["split_code"].numpy()
    idx_to_pos = {int(ci): pos for pos, ci in enumerate(sel_idx.tolist())}

    train_idx_all = sel_idx[sel_split == 0]
    val_idx_all = sel_idx[sel_split == 1]
    assert bool((cache["split_code"][train_idx_all] == 0).all())
    assert bool((cache["split_code"][val_idx_all] == 1).all())

    if smoke:
        train_idx = train_idx_all[:64]
        val_idx = val_idx_all[:32]
    else:
        train_idx = train_idx_all
        val_idx = val_idx_all

    radar_all = full_pack["radar_3d"]
    split_valid_all = full_pack["split_valid"]

    node_ptr = cache["node_ptr"].numpy()
    val_sizes = node_ptr[val_idx + 1] - node_ptr[val_idx]
    val_sorted = val_idx[np.argsort(val_sizes, kind="stable")]
    val_bs = 16 if smoke else 128
    val_batches = [
        collate_3dlite(cache, radar_all, split_valid_all, idx_to_pos, val_sorted[s : s + val_bs])
        for s in range(0, len(val_sorted), val_bs)
    ]
    val_meta = collect_val_targets_meta(val_batches)
    sym_batch = collate_3dlite(
        cache, radar_all, split_valid_all, idx_to_pos, train_idx[: min(32, len(train_idx))]
    )

    sa_epochs = 2 if smoke else args.stage_a_epochs
    sa_bs = 32 if smoke else args.stage_a_bs
    sa_eval_every = 1 if smoke else 5
    sb_epochs = 2 if smoke else args.stage_b_epochs
    sb_bs = 16 if smoke else args.stage_b_bs
    sb_eval_every = 1 if smoke else 3

    # =========================================================================
    # STAGE A: Frozen V2.0 backbone + 3D-Lite, train SymPhysQFHHeadDynAmp (3 seeds)
    # =========================================================================
    stage_a_runs: Dict[str, Any] = {}
    for s in seeds:
        stage_a_runs[str(s)] = run_stage_a_seed(
            seed=s,
            cache=cache,
            radar_all=radar_all,
            split_valid_all=split_valid_all,
            idx_to_pos=idx_to_pos,
            train_idx=train_idx,
            val_sorted=val_sorted,
            val_meta=val_meta,
            sym_batch=sym_batch,
            epochs=sa_epochs,
            bs=sa_bs,
            eval_every=sa_eval_every,
            smoke=smoke,
            overwrite=args.overwrite,
        )
    stage_a_val_agg = aggregate_seed_metrics([r["val_best"] for r in stage_a_runs.values()])
    print(
        f"[STAGE A SUMMARY val] 3-seed curve_MAE={stage_a_val_agg['curve_MAE']:.4f} ± {stage_a_val_agg['curve_MAE_std']:.4f}, "
        f"1RT={stage_a_val_agg['low_mae_1RT']:.4f} ± {stage_a_val_agg['low_mae_1RT_std']:.4f}",
        flush=True,
    )

    # =========================================================================
    # STAGE B: Short E2E Unfrozen Joint Fine-Tuning (s42 probe -> val decision gate)
    # =========================================================================
    probe_seed = seeds[0]
    stage_b_runs: Dict[str, Any] = {}
    stage_b_runs[str(probe_seed)] = run_stage_b_seed(
        seed=probe_seed,
        stage_a_ckpt_path=Path(stage_a_runs[str(probe_seed)]["checkpoint"]),
        cache=cache,
        radar_all=radar_all,
        split_valid_all=split_valid_all,
        idx_to_pos=idx_to_pos,
        train_idx=train_idx,
        val_batches=val_batches,
        val_meta=val_meta,
        sym_batch=sym_batch,
        epochs=sb_epochs,
        bs=sb_bs,
        eval_every=sb_eval_every,
        smoke=smoke,
        overwrite=args.overwrite,
    )

    sa_p = stage_a_runs[str(probe_seed)]["val_best"]
    sb_p = stage_b_runs[str(probe_seed)]["val_best"]
    d_mae = round(float(sb_p["curve_MAE"] - sa_p["curve_MAE"]), 4)
    d_1rt = round(float(sb_p["low_mae_1RT"] - sa_p["low_mae_1RT"]), 4)
    gate_passed = bool((d_mae <= -0.02) or (d_1rt <= -0.02 and d_mae <= 0.05))
    gate_reason = (
        f"Stage B s{probe_seed} improved val (d_MAE={d_mae:+.4f}, d_1RT={d_1rt:+.4f}) -> PASS, completing remaining seeds"
        if gate_passed
        else f"Stage B s{probe_seed} did not clear gate (d_MAE={d_mae:+.4f}, d_1RT={d_1rt:+.4f}) -> LOCK Stage A"
    )
    print(f"[STAGE B DECISION GATE] {gate_reason}", flush=True)

    stage_b_val_agg = None
    if gate_passed:
        for s in seeds[1:]:
            stage_b_runs[str(s)] = run_stage_b_seed(
                seed=s,
                stage_a_ckpt_path=Path(stage_a_runs[str(s)]["checkpoint"]),
                cache=cache,
                radar_all=radar_all,
                split_valid_all=split_valid_all,
                idx_to_pos=idx_to_pos,
                train_idx=train_idx,
                val_batches=val_batches,
                val_meta=val_meta,
                sym_batch=sym_batch,
                epochs=sb_epochs,
                bs=sb_bs,
                eval_every=sb_eval_every,
                smoke=smoke,
                overwrite=args.overwrite,
            )
        stage_b_val_agg = aggregate_seed_metrics([r["val_best"] for r in stage_b_runs.values()])
        selected_stage = "StageB_e2e"
        selected_runs = stage_b_runs
    else:
        selected_stage = "StageA_frozen"
        selected_runs = stage_a_runs

    # Read V2.0 classical val reference (read-only)
    v2_val_ref = None
    v2_val_json = V2_RES_DIR / "v2_56k_3seed_val_summary.json"
    if v2_val_json.is_file():
        v2_val_ref = json.loads(v2_val_json.read_text(encoding="utf-8"))["v2_56k_val"]

    max_axis_err = max(
        float(r["preflight"]["axis_rev_pred_err"])
        for r in list(stage_a_runs.values()) + list(stage_b_runs.values())
    )
    max_fft_leak = max(
        float(r["preflight"]["qfh_fft_max_k7_12"])
        for r in list(stage_a_runs.values()) + list(stage_b_runs.values())
    )

    if smoke:
        smoke_sum = {
            "mode": "SMOKE_TEST_VAL_ONLY",
            "smoke_test": True,
            "finished_at": now_iso(),
            "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
            "n_val": int(len(val_idx)),
            "selected_stage": selected_stage,
            "preflight_summary": {"max_axis_err": max_axis_err, "max_fft_k7_12": max_fft_leak},
            "val_ablation": {
                "v2_classical_val_ref": v2_val_ref,
                "stageA_per_seed": stage_a_runs,
                "stageA_3seed_mean_std": stage_a_val_agg,
                "stageB_per_seed": stage_b_runs,
                "stageB_3seed_mean_std": stage_b_val_agg,
                "decision_gate": {
                    "probe_seed": probe_seed,
                    "d_curve_MAE": d_mae,
                    "d_low_mae_1RT": d_1rt,
                    "passed": gate_passed,
                    "reason": gate_reason,
                },
            },
        }
        atomic_write_json(final_dir / "smoke_v2_qfh_summary.json", smoke_sum)
        render_v2_qfh_reports(final_dir / "SMOKE_V2_QFH_REPORT.md", smoke_sum, export_paper=False)
        print(f"[SMOKE DONE] Verified Stage A/B + physical checks in {smoke_sum['elapsed_min']:.2f} min (test untouched!)", flush=True)
        return

    # =========================================================================
    # STEP 3: ONE-SHOT LOCKED BLIND TEST (n=7,016) + STEP 6 EXTERNAL (n=200)
    # =========================================================================
    print(f"[STEP 3 BLIND TEST] Unsealing test (n=7,016) with locked {selected_stage} (3 seeds)", flush=True)
    assert V2_TEST_CACHE.is_file() and V2_TEST_PRED_PT.is_file() and V2_TEST_SUMMARY.is_file()
    test_pack = torch.load(V2_TEST_CACHE, map_location="cpu", weights_only=True)
    test_idx = test_pack["cache_indices"].numpy()
    assert len(test_idx) == 7016 and bool((cache["split_code"][test_idx] == 2).all())

    t_idx_to_pos = {int(ci): pos for pos, ci in enumerate(test_idx.tolist())}
    test_sizes = node_ptr[test_idx + 1] - node_ptr[test_idx]
    sort_perm = np.argsort(test_sizes, kind="stable")
    inv_order = np.empty_like(sort_perm)
    inv_order[sort_perm] = np.arange(len(sort_perm))
    test_sorted = test_idx[sort_perm]

    test_batches = [
        collate_3dlite(cache, test_pack["radar_3d"], test_pack["split_valid"], t_idx_to_pos, test_sorted[s : s + 128])
        for s in range(0, len(test_sorted), 128)
    ]
    test_meta = collect_val_targets_meta(test_batches)
    test_sym_batch = collate_3dlite(
        cache, test_pack["radar_3d"], test_pack["split_valid"], t_idx_to_pos, test_sorted[:64]
    )
    targ_sorted_np = test_meta["targets_kj"].numpy()
    chiral_sorted_np = test_meta["chiral"].numpy()
    achiral_sorted_np = ~chiral_sorted_np
    angles_deg_sorted = np.rad2deg(cache["angles_rad"][test_sorted].float().numpy())
    ids_sorted = cache["ids"][test_sorted].numpy()

    # Evaluate locked 3 seeds of V2.0-QFH-DynAmp on blind test
    q_per_seed: Dict[str, Any] = {}
    q_raw_list: List[torch.Tensor] = []
    q_ms_list: List[float] = []
    q_test_preflight: Dict[str, Any] = {}

    for s in seeds:
        ckp = Path(selected_runs[str(s)]["checkpoint"])
        ck = torch.load(ckp, map_location="cpu", weights_only=True)
        model = GrappaGPS3DLiteQFHDynAmp(feat_mean=ck["feat_mean"], feat_std=ck["feat_std"], dropout=0.05)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()
        q_test_preflight[str(s)] = verify_qfh_fft_and_axis_symmetry(model, test_sym_batch)

        raw_p, g_p, ms_p = predict_raw_on_batches(model, test_batches)
        cm = compute_metrics_from_raw(raw_p, test_meta, ms_p, g_p)
        th, _ = compute_thermo_metrics_exact(raw_p.numpy(), targ_sorted_np, angles_deg_sorted)
        cm.update({k: th[k] for k in (
            "curve_MAE_median", "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
            "barrier_MAE", "barrier_MAE_median", "minima_angle_err_deg", "minima_hit_15deg_pct",
            "boltzmann_JSD_298K", "boltzmann_JSD_298K_median",
        )})
        q_per_seed[str(s)] = cm
        q_raw_list.append(raw_p)
        q_ms_list.append(ms_p)

    q_ens_raw = torch.stack(q_raw_list, dim=0).mean(dim=0)
    q_ens_cm = compute_metrics_from_raw(q_ens_raw, test_meta, float(sum(q_ms_list)))
    q_ens_th, q_ens_ps = compute_thermo_metrics_exact(q_ens_raw.numpy(), targ_sorted_np, angles_deg_sorted)
    q_ens_cm.update({k: q_ens_th[k] for k in (
        "curve_MAE_median", "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
        "barrier_MAE", "barrier_MAE_median", "minima_angle_err_deg", "minima_hit_15deg_pct",
        "boltzmann_JSD_298K", "boltzmann_JSD_298K_median",
    )})

    q_ms_agg = aggregate_seed_metrics(list(q_per_seed.values()))
    for ek in ("curve_MAE_median", "Pearson_r", "Pearson_r_gt_0.9_pct", "barrier_MAE", "minima_angle_err_deg", "minima_hit_15deg_pct", "boltzmann_JSD_298K"):
        vals = [float(m[ek]) for m in q_per_seed.values()]
        q_ms_agg[ek] = round(float(np.mean(vals)), 4)
        q_ms_agg[f"{ek}_std"] = round(float(np.std(vals)), 4)

    # Load frozen V2.0 classical & V1 GrappaGPS per-molecule predictions (read-only) + V1 QFH-DynAmp
    v2_ref_pred = torch.load(V2_TEST_PRED_PT, map_location="cpu", weights_only=True)
    assert np.array_equal(v2_ref_pred["cache_indices"].numpy(), test_idx)
    v2c_ens_sorted = v2_ref_pred["v2_ens_pred_zg"][sort_perm].numpy()
    v1_ens_sorted = v2_ref_pred["v1_ens_pred_zg"][sort_perm].numpy()
    _, v2c_ens_ps = compute_thermo_metrics_exact(v2c_ens_sorted, targ_sorted_np, angles_deg_sorted)
    _, v1_ens_ps = compute_thermo_metrics_exact(v1_ens_sorted, targ_sorted_np, angles_deg_sorted)
    v2_ref_json = json.loads(V2_TEST_SUMMARY.read_text(encoding="utf-8"))

    v1_qfh_res = eval_v1_qfh_dynamp_on_batches(test_batches, test_meta, angles_deg_sorted)

    def boot_suite_7016(ps_a: Dict[str, np.ndarray], ps_b: Dict[str, np.ndarray]) -> Dict[str, Any]:
        return {
            "curve_MAE": paired_bootstrap_ci(ps_a["scan_mae"], ps_b["scan_mae"], n_boot=2000, seed=42),
            "low_mae_1RT": paired_bootstrap_ci(
                ps_a["low_mae_mol"], ps_b["low_mae_mol"], n_boot=2000, seed=42,
                a_num=ps_a["low_err_sum"], b_num=ps_b["low_err_sum"], cnt=ps_b["low_cnt"],
            ),
            "boltzmann_JSD_298K": paired_bootstrap_ci(ps_a["jsd"], ps_b["jsd"], n_boot=2000, seed=42),
            "chiral_MAE": paired_bootstrap_ci(ps_a["scan_mae"][chiral_sorted_np], ps_b["scan_mae"][chiral_sorted_np], n_boot=2000, seed=42),
            "achiral_MAE": paired_bootstrap_ci(ps_a["scan_mae"][achiral_sorted_np], ps_b["scan_mae"][achiral_sorted_np], n_boot=2000, seed=42),
            "Pearson_r": paired_bootstrap_ci(ps_a["pearson_r"], ps_b["pearson_r"], n_boot=2000, seed=42, higher_is_better=True),
        }

    paired_boot_7016 = {
        "V2_QFH_Ens_vs_V2_Classical_Ens": boot_suite_7016(q_ens_ps, v2c_ens_ps),
        "V2_QFH_Ens_vs_V1_QFH_DynAmp_Ens": boot_suite_7016(q_ens_ps, v1_qfh_res["ens_ps"]),
        "V2_QFH_Ens_vs_V1_GrappaGPS_Ens": boot_suite_7016(q_ens_ps, v1_ens_ps),
    }

    # --- Step 6 n=200 Stratified Subset Alignment ---
    step6_info = discover_step6_external_manifest()
    key_to_spos = {
        (int(ci), int(mi)): pos
        for pos, (ci, mi) in enumerate(zip(test_sorted.tolist(), ids_sorted.tolist()))
    }
    sub_pos = np.array([key_to_spos[(r["cache_idx"], r["id"])] for r in step6_info["rows"]], dtype=np.int64)
    sub_targs = targ_sorted_np[sub_pos]
    sub_angs = angles_deg_sorted[sub_pos]
    true_span_200 = sub_targs.max(axis=1) - sub_targs.min(axis=1)

    q_200_seed_ms = [compute_thermo_metrics_exact(r.numpy()[sub_pos], sub_targs, sub_angs)[0] for r in q_raw_list]
    q_200_single = {
        k: round(float(np.mean([m[k] for m in q_200_seed_ms])), 4)
        for k in ("curve_MAE", "curve_MAE_median", "low_mae_1RT", "Pearson_r", "boltzmann_JSD_298K", "barrier_MAE", "minima_angle_err_deg")
    }
    q_200_ens, q_200_ens_ps = compute_thermo_metrics_exact(q_ens_raw.numpy()[sub_pos], sub_targs, sub_angs)
    _, v2c_200_ens_ps = compute_thermo_metrics_exact(v2c_ens_sorted[sub_pos], sub_targs, sub_angs)
    _, v1_200_ens_ps = compute_thermo_metrics_exact(v1_ens_sorted[sub_pos], sub_targs, sub_angs)

    ext_med_ms = float(test_pack["meta"]["median_ms_per_mol"])
    ext_mean_ms = float(test_pack["meta"]["mean_ms_per_mol"])
    q_single_nn = float(q_ms_agg["nn_ms_per_scan_cpu"])
    q_ens_nn = float(q_ens_cm["nn_ms_per_scan_cpu"])
    q_single_e2e_med = round(ext_med_ms + q_single_nn, 2)
    q_single_e2e_mean = round(ext_mean_ms + q_single_nn, 2)
    q_ens_e2e_med = round(ext_med_ms + q_ens_nn, 2)

    lb_rows: List[Dict[str, Any]] = []
    boot_200: Dict[str, Any] = {}
    for key, meta_a in step6_info["track_a"].items():
        with np.load(meta_a["npz_file"]) as z:
            pred_kj = z["pred_kj"].astype(np.float64)
            ok_mask = z[meta_a["ok_field"]].astype(bool)
        all_m, all_ps = compute_thermo_metrics_exact(pred_kj, sub_targs, sub_angs, ok_mask=ok_mask)
        clash = ok_mask & ((all_ps["pred_span"] > 200.0) | (all_ps["pred_span"] > 3.0 * np.maximum(true_span_200, 1e-3)))
        clean_mask = ok_mask & (~clash)
        clean_m, clean_ps = compute_thermo_metrics_exact(pred_kj, sub_targs, sub_angs, ok_mask=clean_mask)
        lb_rows.append({
            "method": meta_a["display_name"], "track": "Track A (2D->3D Drive)",
            "ms_per_scan": meta_a["e2e_ms_per_scan"], "clash_pct": meta_a["clash_rate_pct"],
            "all_curve_MAE": all_m["curve_MAE"], "clean_curve_MAE": clean_m["curve_MAE"],
            "clean_low_mae_1RT": clean_m["low_mae_1RT"], "clean_Pearson_r": clean_m["Pearson_r"],
            "clean_JSD_298K": clean_m["boltzmann_JSD_298K"],
        })
        for tag, msk, ps_e in (("all_valid", ok_mask, all_ps), ("clash_filtered", clean_mask, clean_ps)):
            boot_200[f"V2_QFH_Ens_vs_{key}_{tag}"] = {
                "curve_MAE": paired_bootstrap_ci(q_200_ens_ps["scan_mae"][msk], ps_e["scan_mae"][msk], n_boot=2000, seed=42),
                "low_mae_1RT": paired_bootstrap_ci(
                    q_200_ens_ps["low_mae_mol"][msk], ps_e["low_mae_mol"][msk], n_boot=2000, seed=42,
                    a_num=q_200_ens_ps["low_err_sum"][msk], b_num=ps_e["low_err_sum"][msk], cnt=ps_e["low_cnt"][msk],
                ),
                "Pearson_r": paired_bootstrap_ci(q_200_ens_ps["pearson_r"][msk], ps_e["pearson_r"][msk], n_boot=2000, seed=42, higher_is_better=True),
                "boltzmann_JSD_298K": paired_bootstrap_ci(q_200_ens_ps["jsd"][msk], ps_e["jsd"][msk], n_boot=2000, seed=42),
            }

    for key, meta_b in step6_info["track_b"].items():
        jm = meta_b["json_metrics"]
        lb_rows.append({
            "method": meta_b["display_name"], "track": "Track B (Oracle DFT-3D)",
            "ms_per_scan": meta_b["ms_per_scan_cpu"], "clash_pct": 0.0,
            "all_curve_MAE": jm["curve_MAE"], "clean_curve_MAE": jm["curve_MAE"],
            "clean_low_mae_1RT": jm["low_mae_1RT"], "clean_Pearson_r": jm["Pearson_r"],
            "clean_JSD_298K": jm["boltzmann_JSD_298K"],
        })

    # Add V1, V2 Classical, and V2-QFH-DynAmp to n=200 table
    for r_int in v2_ref_json["step6_leaderboard"]["track_a_internal"]:
        if r_int["key"] in ("V1_GrappaGPS_Ensemble", "V2_GrappaGPS3DLite_Single", "V2_GrappaGPS3DLite_Ensemble"):
            am = r_int["all_metrics"]
            lb_rows.append({
                "method": r_int["display_name"], "track": "Internal 2D Only",
                "ms_per_scan": r_int["e2e_ms_per_scan"], "clash_pct": 0.0,
                "all_curve_MAE": am["curve_MAE"], "clean_curve_MAE": am["curve_MAE"],
                "clean_low_mae_1RT": am["low_mae_1RT"], "clean_Pearson_r": am["Pearson_r"],
                "clean_JSD_298K": am["boltzmann_JSD_298K"],
            })
    lb_rows.append({
        "method": "V2.0-QFH-DynAmp (56k, 3-seed Mean)", "track": "Internal 2D->1-Conf + QFH",
        "ms_per_scan": q_single_e2e_med, "clash_pct": 0.0,
        "all_curve_MAE": q_200_single["curve_MAE"], "clean_curve_MAE": q_200_single["curve_MAE"],
        "clean_low_mae_1RT": q_200_single["low_mae_1RT"], "clean_Pearson_r": q_200_single["Pearson_r"],
        "clean_JSD_298K": q_200_single["boltzmann_JSD_298K"],
    })
    lb_rows.append({
        "method": "V2.0-QFH-DynAmp (56k, 3-seed Ensemble)", "track": "Internal 2D->1-Conf + QFH",
        "ms_per_scan": q_ens_e2e_med, "clash_pct": 0.0,
        "all_curve_MAE": q_200_ens["curve_MAE"], "clean_curve_MAE": q_200_ens["curve_MAE"],
        "clean_low_mae_1RT": q_200_ens["low_mae_1RT"], "clean_Pearson_r": q_200_ens["Pearson_r"],
        "clean_JSD_298K": q_200_ens["boltzmann_JSD_298K"],
    })

    for cname, ps_ref in (("V2_QFH_Ens_vs_V2_Classical_Ens_n200", v2c_200_ens_ps), ("V2_QFH_Ens_vs_V1_GrappaGPS_Ens_n200", v1_200_ens_ps)):
        boot_200[cname] = {
            "curve_MAE": paired_bootstrap_ci(q_200_ens_ps["scan_mae"], ps_ref["scan_mae"], n_boot=2000, seed=42),
            "low_mae_1RT": paired_bootstrap_ci(
                q_200_ens_ps["low_mae_mol"], ps_ref["low_mae_mol"], n_boot=2000, seed=42,
                a_num=q_200_ens_ps["low_err_sum"], b_num=ps_ref["low_err_sum"], cnt=ps_ref["low_cnt"],
            ),
            "Pearson_r": paired_bootstrap_ci(q_200_ens_ps["pearson_r"], ps_ref["pearson_r"], n_boot=2000, seed=42, higher_is_better=True),
            "boltzmann_JSD_298K": paired_bootstrap_ci(q_200_ens_ps["jsd"], ps_ref["jsd"], n_boot=2000, seed=42),
        }

    # Save per-molecule predictions tensor in original test_idx order
    q_seed_zg = torch.stack([align_zero_gauge(r, tau=0.0)[inv_order] for r in q_raw_list], dim=0)
    q_ens_zg = align_zero_gauge(q_ens_raw, tau=0.0)[inv_order]
    targs_orig = test_meta["targets_kj"][inv_order]
    pred_pt_path = final_dir / "v2_qfh_test_per_mol_predictions.pt"
    atomic_torch_save(
        {
            "selected_stage": selected_stage,
            "seeds": seeds,
            "cache_indices": torch.from_numpy(test_idx.astype(np.int64)),
            "ids": cache["ids"][test_idx].clone(),
            "targets_kj": targs_orig.clone(),
            "v2_qfh_seed_preds_zg": q_seed_zg.to(torch.float32),
            "v2_qfh_ens_pred_zg": q_ens_zg.to(torch.float32),
            "v2_qfh_ens_mol_mae": (q_ens_zg - targs_orig).abs().mean(dim=-1).to(torch.float32),
        },
        pred_pt_path,
    )

    final_summary = {
        "mode": f"V2_QFH_DYNAMP_FINAL_{selected_stage}",
        "smoke_test": False,
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "n_val": int(len(val_idx)),
        "n_test": 7016,
        "seeds": seeds,
        "selected_stage": selected_stage,
        "preflight_summary": {
            "max_axis_err": max(max_axis_err, max(v["axis_rev_pred_err"] for v in q_test_preflight.values())),
            "max_fft_k7_12": max(max_fft_leak, max(v["qfh_fft_max_k7_12"] for v in q_test_preflight.values())),
            "test_per_seed": q_test_preflight,
        },
        "val_ablation": {
            "v2_classical_val_ref": v2_val_ref,
            "stageA_per_seed": stage_a_runs,
            "stageA_3seed_mean_std": stage_a_val_agg,
            "stageB_per_seed": stage_b_runs,
            "stageB_3seed_mean_std": stage_b_val_agg,
            "decision_gate": {
                "probe_seed": probe_seed,
                "d_curve_MAE": d_mae,
                "d_low_mae_1RT": d_1rt,
                "passed": gate_passed,
                "reason": gate_reason,
            },
        },
        "blind_test_7016": {
            "v2_qfh": {"per_seed": q_per_seed, "mean_std": q_ms_agg, "ensemble": q_ens_cm},
            "v2_classical_ref": v2_ref_json["v2_full"],
            "v1_classical_ref": v2_ref_json["v1_full"],
            "v1_qfh_dynamp": {
                "per_seed": v1_qfh_res["per_seed"],
                "mean_std": v1_qfh_res["mean_std"],
                "ensemble": v1_qfh_res["ensemble"],
            },
            "paired_bootstrap_7016": paired_boot_7016,
        },
        "step6_n200": {
            "leaderboard_rows": lb_rows,
            "bootstrap_n200": boot_200,
        },
        "cpu_latency_summary": {
            "extract_median_ms": ext_med_ms,
            "extract_mean_ms": ext_mean_ms,
            "qfh_single_nn_ms": round(q_single_nn, 3),
            "qfh_ens_nn_ms": round(q_ens_nn, 3),
            "qfh_single_e2e_med_ms": q_single_e2e_med,
            "qfh_single_e2e_mean_ms": q_single_e2e_mean,
            "qfh_ens_e2e_med_ms": q_ens_e2e_med,
        },
        "predictions_pt": str(pred_pt_path),
    }
    atomic_write_json(final_dir / "v2_qfh_final_summary.json", final_summary)
    render_v2_qfh_reports(final_dir / "V2_QFH_FINAL_BLIND_TEST_REPORT.md", final_summary, export_paper=True)
    print(
        f"[ALL DONE] {selected_stage} | Blind Test V2-QFH Ens MAE={q_ens_cm['curve_MAE']:.4f} "
        f"(1RT={q_ens_cm['low_mae_1RT']:.4f}, JSD={q_ens_cm['boltzmann_JSD_298K']:.4f}) | "
        f"elapsed={final_summary['elapsed_min']:.2f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
