#!/usr/bin/env python3
"""Phase 2 (Exp 1): From-Scratch E2E Few-Shot Generalization (N_train in {50, 100, 250, 500, 1000}).

Nested scaffold-grouped subsets strictly inside train_2k (zero leakage to val/test).
Compares 3 models under identical budget (100 epochs, AdamW lr=2e-3, wd=1e-4, 5 seeds: 42,43,44,123,2026):
  1. GrappaGPS + FourierMLPHead
  2. GrappaGPS + SymPhysQFHHead (Global)
  3. GrappaGPS + SymPhysQFHHeadDynAmp

Model selection strictly on val (split_code == 1); locked best checkpoint evaluated once on test (n=7,016).
Built-in per-run atomic checkpointing and [RESUME SKIP].
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

EVAL_DIR = Path(__file__).resolve().parent
BENCH_DIR = EVAL_DIR.parent
ROOT_DIR = BENCH_DIR.parent
SRC_MODELS_DIR = BENCH_DIR / "02_src_models_and_training"
V2_SRC_DIR = SRC_MODELS_DIR / "v2_3dlite"
SUITE_DIR = BENCH_DIR / "05_results_and_figures" / "rebuttal_suite"
PAPER_TAB = ROOT_DIR / "manuscript" / "tables_and_figures" / "csv_tables"

for p in (SRC_MODELS_DIR, V2_SRC_DIR, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_v2_final_blind_test import compute_thermo_metrics_exact
from extract_3dlite_full_cache import atomic_torch_save
from rebuttal_models import GrappaGPSWithHead, verify_model_axis_and_fft
from run_overnight import now_iso
from run_phase1_audits import load_test_group_keys, scaffold_group_paired_bootstrap, write_csv_atomic
from run_v2_56k_3seed import atomic_write_json, collect_val_targets_meta, compute_metrics_from_raw, predict_raw_on_batches
from train_backbone import CACHE_FILE, collate_indices, compute_composite_loss, load_cache, seed_everything

SPLIT_CSV = BENCH_DIR / "01_data_and_cache" / "splits" / "themol_70k_scaffold_splits_v2.csv"
FEWSHOT_DIR = BENCH_DIR / "04_checkpoints" / "Rebuttal_Controls" / "phase2_fewshot_runs"
NS_TRAIN = (50, 100, 250, 500, 1000)
HEADS = ("FourierMLPHead", "SymPhysQFHHead", "SymPhysQFHHeadDynAmp")
SEEDS = (42, 43, 44, 123, 2026)


def build_nested_fewshot_indices(cache: Dict[str, torch.Tensor]) -> Dict[int, np.ndarray]:
    """Build exact nested scaffold-grouped subsets N=50 < 100 < 250 < 500 < 1000 inside train_2k."""
    split_code = cache["split_code"].numpy()
    subset_code = cache["subset_code"].numpy()
    ids_all = cache["ids"].numpy()

    tr2k_idx = np.nonzero((split_code == 0) & (subset_code == 1))[0]
    assert len(tr2k_idx) == 2000, f"Expected 2,000 train_2k samples, got {len(tr2k_idx)}"
    id_to_cidx = {int(ids_all[i]): int(i) for i in tr2k_idx.tolist()}

    groups: Dict[str, List[int]] = {}
    with SPLIT_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = int(row["id"])
            if rid in id_to_cidx:
                groups.setdefault(row["group_key"], []).append(id_to_cidx[rid])

    # Deterministic shuffle of whole scaffold groups (seed=42)
    rng = np.random.default_rng(42)
    g_keys = sorted(groups.keys())
    rng.shuffle(g_keys)

    nested: Dict[int, np.ndarray] = {}
    selected: List[int] = []
    used_groups = set()

    for target_n in NS_TRAIN:
        # Greedily pack remaining intact scaffold groups to hit exact target_n
        for gk in g_keys:
            if gk in used_groups:
                continue
            members = groups[gk]
            if len(selected) + len(members) <= target_n:
                selected.extend(members)
                used_groups.add(gk)
                if len(selected) == target_n:
                    break
        assert len(selected) == target_n, f"Failed exact whole-group packing for N={target_n}, got {len(selected)}"
        arr = np.array(sorted(selected), dtype=np.int64)
        assert bool((split_code[arr] == 0).all()), "SEAL BREACH: non-train in few-shot subset!"
        nested[target_n] = arr

    # Verify strict nesting
    for a, b in zip(NS_TRAIN[:-1], NS_TRAIN[1:]):
        assert set(nested[a].tolist()).issubset(set(nested[b].tolist())), f"Nesting broken: {a} -> {b}"
    return nested


def build_sorted_batches(cache: Dict[str, torch.Tensor], indices: np.ndarray, bs: int = 128) -> Tuple[List[Dict[str, torch.Tensor]], np.ndarray, np.ndarray]:
    node_ptr = cache["node_ptr"].numpy()
    sizes = node_ptr[indices + 1] - node_ptr[indices]
    order = np.argsort(sizes, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    s_idx = indices[order]
    batches = [collate_indices(cache, s_idx[s : s + bs], need_spd=True) for s in range(0, len(s_idx), bs)]
    return batches, s_idx, inv


def train_and_eval_one(
    n_train: int,
    head_name: str,
    seed: int,
    tr_idx: np.ndarray,
    cache: Dict[str, torch.Tensor],
    val_batches: List[Dict[str, torch.Tensor]],
    val_meta: Dict[str, torch.Tensor],
    test_batches: List[Dict[str, torch.Tensor]],
    test_meta: Dict[str, torch.Tensor],
    test_angles_deg: np.ndarray,
    test_inv: np.ndarray,
    sym_batch: Dict[str, torch.Tensor],
    epochs: int = 100,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    FEWSHOT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"N{n_train}_{head_name}_s{seed}"
    json_path = FEWSHOT_DIR / f"{tag}_summary.json"
    pred_path = FEWSHOT_DIR / f"{tag}_test_ps.npz"

    if json_path.is_file() and pred_path.is_file():
        print(f"[RESUME SKIP Few-Shot] {tag}", flush=True)
        res = json.loads(json_path.read_text(encoding="utf-8"))
        with np.load(pred_path) as z:
            ps = {k: z[k] for k in z.files}
        return res, ps

    seed_everything(seed)
    model = GrappaGPSWithHead(head_name=head_name, dropout=0.05)
    qfh_mod = model.head if head_name.startswith("SymPhysQFH") else None
    preflight = verify_model_axis_and_fft(model, sym_batch, is_3dlite=False, qfh_module=qfh_mod)

    bs = min(64, n_train)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    anneal_epochs = max(1, int(round(0.7 * epochs)))
    rng = np.random.default_rng(seed)

    # Evaluate val at epochs 50, 75, 90, 100 (post-warmup / tau=0 zone) for fast, zero-leakage selection
    eval_epochs = {50, 75, 90, epochs}
    best_val_mae = float("inf")
    best_ep = -1
    best_state = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        tau = max(0.0, 1.0 - ep / anneal_epochs) if ep < anneal_epochs else 0.0
        model.train()
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), bs):
            b = collate_indices(cache, perm[s : s + bs], need_spd=True)
            opt.zero_grad(set_to_none=True)
            out = model(b)
            loss, _ = compute_composite_loss(out, b, tau=tau, achiral_gate_l1=0.05)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[CIRCUIT BREAKER] Few-shot NaN loss in {tag} ep={ep+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 10.0)
            opt.step()
        sched.step()

        if (ep + 1) in eval_epochs:
            raw_v, g_v, ms_v = predict_raw_on_batches(model, val_batches)
            vm = compute_metrics_from_raw(raw_v, val_meta, ms_v, g_v)
            if vm["curve_MAE"] < best_val_mae:
                best_val_mae = vm["curve_MAE"]
                best_ep = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)

    # One-shot evaluation of val-locked best checkpoint on blind test (n=7,016)
    raw_t, g_t, ms_t = predict_raw_on_batches(model, test_batches)
    tm = compute_metrics_from_raw(raw_t, test_meta, ms_t, g_t)
    th, ps_sorted = compute_thermo_metrics_exact(raw_t.numpy(), test_meta["targets_kj"].numpy(), test_angles_deg)
    tm["barrier_MAE"] = th["barrier_MAE"]
    tm["boltzmann_JSD_298K"] = th["boltzmann_JSD_298K"]
    tm["Pearson_r"] = th["Pearson_r"]

    # Unsort per-scan arrays back to canonical test order
    ps_orig = {
        "scan_mae": ps_sorted["scan_mae"][test_inv],
        "low_mae_mol": ps_sorted["low_mae_mol"][test_inv],
        "low_err_sum": ps_sorted["low_err_sum"][test_inv],
        "low_cnt": ps_sorted["low_cnt"][test_inv],
        "barrier_err": ps_sorted["barrier_err"][test_inv],
    }
    np.savez_compressed(pred_path, **ps_orig)

    res = {
        "n_train": n_train,
        "head_name": head_name,
        "seed": seed,
        "best_val_epoch": best_ep,
        "best_val_MAE": round(best_val_mae, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "preflight": preflight,
        "test_metrics": tm,
    }
    atomic_write_json(json_path, res)
    print(
        f"  [FewShot {tag}] best_ep={best_ep} val_MAE={best_val_mae:.3f} | "
        f"TEST MAE={tm['curve_MAE']:.4f} 1RT={tm['low_mae_1RT']:.4f} "
        f"barrier={tm['barrier_MAE']:.3f} chi={tm['chiral_MAE']:.4f} ({res['elapsed_sec']:.0f}s)",
        flush=True,
    )
    return res, ps_orig


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    cache = load_cache(CACHE_FILE)
    split_code = cache["split_code"].numpy()
    nested = build_nested_fewshot_indices(cache)

    val_idx = np.nonzero(split_code == 1)[0]
    test_idx = np.nonzero(split_code == 2)[0]
    ids_test = cache["ids"][test_idx].numpy()
    chiral_test = (cache["meta"][test_idx, 1].numpy() >= 0.5)
    gcodes_test, _ = load_test_group_keys(ids_test)

    val_batches, _, _ = build_sorted_batches(cache, val_idx, bs=128)
    val_meta = collect_val_targets_meta(val_batches)
    test_batches, test_sorted, test_inv = build_sorted_batches(cache, test_idx, bs=128)
    test_meta = collect_val_targets_meta(test_batches)
    test_angles_deg = np.rad2deg(cache["angles_rad"][test_sorted].float().numpy())
    sym_batch = collate_indices(cache, nested[50][:32], need_spd=True)

    summary_by_n: Dict[str, Any] = {}
    t15_rows: List[Dict[str, Any]] = []

    for n_tr in NS_TRAIN:
        print(f"\n[PHASE 2 FEW-SHOT] N_train = {n_tr}", flush=True)
        n_dict: Dict[str, Any] = {"models": {}, "bootstrap": {}}
        ps_by_head: Dict[str, Dict[str, np.ndarray]] = {}

        for hname in HEADS:
            seed_ms = []
            seed_ps_list = []
            for s in SEEDS:
                res, ps = train_and_eval_one(
                    n_tr, hname, s, nested[n_tr], cache,
                    val_batches, val_meta, test_batches, test_meta,
                    test_angles_deg, test_inv, sym_batch, epochs=100,
                )
                seed_ms.append(res["test_metrics"])
                seed_ps_list.append(ps)

            agg = {}
            for mk in ("curve_MAE", "low_mae_1RT", "barrier_MAE", "chiral_MAE", "achiral_MAE", "boltzmann_JSD_298K"):
                vals = [float(x[mk]) for x in seed_ms]
                agg[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{mk}_std"] = round(float(np.std(vals)), 4)
            n_dict["models"][hname] = agg
            ps_by_head[hname] = {
                "scan_mae": np.mean([p["scan_mae"] for p in seed_ps_list], axis=0),
                "low_mae_mol": np.mean([p["low_mae_mol"] for p in seed_ps_list], axis=0),
                "low_err_sum": np.mean([p["low_err_sum"] for p in seed_ps_list], axis=0),
                "low_cnt": seed_ps_list[0]["low_cnt"],
                "barrier_err": np.mean([p["barrier_err"] for p in seed_ps_list], axis=0),
            }
            t15_rows.append({"N_train": n_tr, "model": f"GrappaGPS+{hname}", "n_seeds": len(SEEDS), **agg})

        for pair_lbl, ha, hb in (
            ("QFH_DynAmp_vs_FourierMLP", "SymPhysQFHHeadDynAmp", "FourierMLPHead"),
            ("QFH_DynAmp_vs_QFH_Global", "SymPhysQFHHeadDynAmp", "SymPhysQFHHead"),
            ("QFH_Global_vs_FourierMLP", "SymPhysQFHHead", "FourierMLPHead"),
        ):
            pa, pb = ps_by_head[ha], ps_by_head[hb]
            n_dict["bootstrap"][pair_lbl] = {
                "curve_MAE": scaffold_group_paired_bootstrap(pa["scan_mae"], pb["scan_mae"], gcodes_test, 5000, 42),
                "MAE_1RT": scaffold_group_paired_bootstrap(
                    pa["low_mae_mol"], pb["low_mae_mol"], gcodes_test, 5000, 42,
                    a_num=pa["low_err_sum"], b_num=pb["low_err_sum"], cnt=pb["low_cnt"],
                ),
                "barrier_MAE": scaffold_group_paired_bootstrap(pa["barrier_err"], pb["barrier_err"], gcodes_test, 5000, 42),
                "chiral_MAE": scaffold_group_paired_bootstrap(pa["scan_mae"][chiral_test], pb["scan_mae"][chiral_test], gcodes_test[chiral_test], 5000, 42),
            }
        summary_by_n[str(n_tr)] = n_dict

        # Write incremental summary & CSV after each N completes!
        write_csv_atomic(PAPER_TAB / "table15_fewshot_scaling_50_to_1000.csv", list(t15_rows[0].keys()), t15_rows)
        atomic_write_json(
            SUITE_DIR / "phase2_summary.json",
            {
                "finished_at": now_iso(),
                "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
                "seeds": list(SEEDS),
                "epochs": 100,
                "by_n_train": summary_by_n,
            },
        )
    print(f"[PHASE 2 DONE] Saved phase2_summary.json + table15 CSV in {(time.perf_counter()-t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
