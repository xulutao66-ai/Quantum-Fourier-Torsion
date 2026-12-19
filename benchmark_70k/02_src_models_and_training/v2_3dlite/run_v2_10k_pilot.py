#!/usr/bin/env python3
"""V2 3D-Lite 10k Pilot Trainer & Comparator against V1 GrappaGPS (val n=7,016 ONLY).

Strict redlines:
- NEVER touches test split (split_code == 2)! Strictly train_10k + val (split_code == 1).
- NEVER modifies Step 3 / Step 4 / Step 5 files or caches.
- Checkpoints, summaries and reports use the release paths defined below.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

V2_SRC_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_SRC_DIR.parent
BENCH_DIR = SRC_DIR.parent
V2_CACHE_DIR = BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite"
V2_CKPT_DIR = BENCH_DIR / "04_checkpoints" / "V2_3DLite"
V2_RES_DIR = BENCH_DIR / "05_results_and_figures" / "v2_3dlite"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(V2_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(V2_SRC_DIR))

from extract_3dlite_cache import N_FEAT_3D
from model_3dlite import GrappaGPS3DLite, reverse_batch_3dlite
from models import align_zero_gauge
from run_overnight import now_iso
from train_backbone import (
    CACHE_FILE,
    RT_KJ,
    collate_indices,
    compute_composite_loss,
    get_train_indices,
    load_cache,
    seed_everything,
)

STEP3_V1_10K_JSON = BENCH_DIR / "05_results_and_figures" / "step2_to_step4" / "step3_runs" / "backbone_GrappaGPS_train_10k_s42.json"
STEP3_V1_10K_CKPT = BENCH_DIR / "04_checkpoints" / "V1_2D" / "GrappaGPS_train_10k_s42_best.pt"


def collate_3dlite(
    cache: Dict[str, torch.Tensor],
    radar_all: torch.Tensor,
    split_valid_all: torch.Tensor,
    idx_to_pos: Dict[int, int],
    indices: np.ndarray,
) -> Dict[str, torch.Tensor]:
    batch = collate_indices(cache, indices, need_spd=True)
    pos_t = torch.tensor([idx_to_pos[int(i)] for i in indices.tolist()], dtype=torch.long)
    batch["radar_3d"] = radar_all[pos_t].to(torch.float32)
    batch["split_valid"] = split_valid_all[pos_t].to(torch.float32)
    return batch


@torch.no_grad()
def verify_3dlite_axis_symmetry(model: GrappaGPS3DLite, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
    model.eval()
    out_fwd = model(batch)
    out_rev = model(reverse_batch_3dlite(batch))
    err_pred = float((out_fwd["pred_raw"] - out_rev["pred_raw"]).abs().max().item())
    err_coeff = float((out_fwd["coeffs"] - out_rev["coeffs"]).abs().max().item())
    err_z = float((out_fwd["z_m"] - out_rev["z_m"]).abs().max().item())
    max_err = max(err_pred, err_coeff, err_z)
    print(
        f"[SYMMETRY TEST GrappaGPS3DLite] max_pred_err={err_pred:.2e}, "
        f"max_coeff_err={err_coeff:.2e}, max_z_err={err_z:.2e}",
        flush=True,
    )
    assert max_err < 1e-4, f"GrappaGPS3DLite axis-reversal symmetry failed: {max_err:.2e} >= 1e-4"
    return {"max_pred_err": err_pred, "max_coeff_err": err_coeff, "max_z_err": err_z}


@torch.no_grad()
def evaluate_3dlite_detailed(
    model: nn.Module,
    val_batches: List[Dict[str, torch.Tensor]],
) -> Dict[str, Any]:
    model.eval()
    t0 = time.perf_counter()
    preds_all, targs_all, chiral_all, pilot_all, gates_all = [], [], [], [], []
    for batch in val_batches:
        out = model(batch)
        assert torch.isfinite(out["pred_raw"]).all(), "Non-finite predictions in val eval!"
        preds_all.append(align_zero_gauge(out["pred_raw"], tau=0.0))
        targs_all.append(batch["targets_kj"])
        chiral_all.append(batch["meta"][:, 1] >= 0.5)
        pilot_all.append(batch["pilot_flag"])
        if out.get("gate") is not None:
            gates_all.append(out["gate"].squeeze(-1))
    eval_sec = time.perf_counter() - t0

    pred = torch.cat(preds_all, dim=0)
    targ = torch.cat(targs_all, dim=0)
    chiral = torch.cat(chiral_all, dim=0)
    achiral = ~chiral
    pilot = torch.cat(pilot_all, dim=0)

    diff = pred - targ
    abs_err = diff.abs()
    low_mask = targ <= RT_KJ

    pred_span = pred.amax(dim=-1) - pred.amin(dim=-1)
    targ_span = targ.amax(dim=-1) - targ.amin(dim=-1)
    vspan = targ_span > 1e-3
    ratios = pred_span[vspan] / targ_span[vspan]

    # Barrier quartiles Q1-Q4 on val
    ts_np = targ_span.numpy()
    q25, q50, q75 = [float(x) for x in np.quantile(ts_np, [0.25, 0.50, 0.75])]
    ae_np = abs_err.numpy()
    q_masks = {
        "Q1": ts_np < q25,
        "Q2": (ts_np >= q25) & (ts_np < q50),
        "Q3": (ts_np >= q50) & (ts_np < q75),
        "Q4": ts_np >= q75,
    }
    quartiles = {qk: round(float(ae_np[qm].mean()), 4) for qk, qm in q_masks.items() if qm.any()}

    metrics: Dict[str, Any] = {
        "curve_MAE": round(float(abs_err.mean().item()), 4),
        "curve_RMSE": round(float(torch.sqrt(diff.square().mean()).item()), 4),
        "low_mae_1RT": round(float(abs_err[low_mask].mean().item()), 4),
        "span_ratio_mean": round(float(ratios.mean().item()), 4),
        "span_ratio_median": round(float(ratios.median().item()), 4),
        "curve_bias": round(float(diff.mean().item()), 4),
        "achiral_MAE": round(float(abs_err[achiral].mean().item()), 4) if achiral.any() else 0.0,
        "chiral_MAE": round(float(abs_err[chiral].mean().item()), 4) if chiral.any() else 0.0,
        "cross_shard_pilot_MAE": round(float(abs_err[pilot].mean().item()), 4) if pilot.any() else 0.0,
        "quartiles": quartiles,
        "quartile_edges_kj": [round(q25, 2), round(q50, 2), round(q75, 2)],
        "nn_ms_per_scan_cpu": round(eval_sec * 1000.0 / pred.shape[0], 3),
        "n_val": int(pred.shape[0]),
    }
    if gates_all:
        g = torch.cat(gates_all, dim=0)
        if achiral.any():
            metrics["gate_achiral_mean"] = round(float(g[achiral].mean().item()), 4)
        if chiral.any():
            metrics["gate_chiral_mean"] = round(float(g[chiral].mean().item()), 4)
    return metrics


def eval_v1_baseline_quartiles(
    cache: Dict[str, torch.Tensor],
    val_batches: List[Dict[str, torch.Tensor]],
) -> Dict[str, Any]:
    """Read-only evaluation of V1 GrappaGPS_train_10k_s42 on the exact same val_batches for Q1-Q4 baseline."""
    from train_backbone import make_model

    v1_m = make_model("GrappaGPS")
    ckpt = torch.load(STEP3_V1_10K_CKPT, map_location="cpu", weights_only=True)
    v1_m.load_state_dict(ckpt["model_state_dict"], strict=True)
    return evaluate_3dlite_detailed(v1_m, val_batches)


def write_v2_report(
    out_md: Path,
    summary: Dict[str, Any],
) -> None:
    v1 = summary["v1_baseline_val"]
    v2 = summary["v2_3dlite_val_best"]
    ex = summary["radar_cache_meta"]
    e2e_ms = round(ex["mean_ms_per_mol"] + v2["nn_ms_per_scan_cpu"], 2)

    lines = [
        f"# V2 Pilot Report: `GrappaGPS-3D-Lite` vs V1 `GrappaGPS` ({summary['mode']})",
        "",
        f"- **Generated**: `{summary['finished_at']}` (elapsed `{summary['elapsed_min']:.2f} min`)",
        f"- **Split Scope**: `train_10k` (`n={summary['n_train']}`) -> `val` (`n={summary['n_val']}`); `test` split strictly sealed (`split_code == 2` untouched)",
        f"- **3D-Lite Radar Extraction**: `embed_ok={ex['embed_ok_pct']}%`, `split_valid={ex['split_valid_pct']}%`, `mean={ex['mean_ms_per_mol']:.2f} ms/mol` (`median={ex['median_ms_per_mol']:.2f} ms/mol`), feature axis-reversal err=`{ex['feature_axis_rev_max_err']:.2e}`",
        f"- **Model Symmetry Check**: `GrappaGPS3DLite` end-to-end axis-reversal max err = `{summary['axis_reversal_symmetry']['max_pred_err']:.2e}` (< 1e-4 PASS)",
        f"- **Parameters**: V1 `GrappaGPS = {summary['v1_params']:,}` vs V2 `GrappaGPS3DLite = {summary['v2_params']:,}` (`+{summary['v2_params'] - summary['v1_params']:,}`)",
        "",
        "## Core Comparison on `val` (kJ/mol)",
        "| Metric | V1 `GrappaGPS` (10k s42) | V2 `GrappaGPS-3D-Lite` (10k s42) | Delta (`V2 - V1`) |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (
        ("`curve_MAE`", "curve_MAE"),
        ("`curve_RMSE`", "curve_RMSE"),
        ("`low_mae_1RT`", "low_mae_1RT"),
        ("`achiral_MAE`", "achiral_MAE"),
        ("`chiral_MAE`", "chiral_MAE"),
        ("`cross_shard_pilot_MAE`", "cross_shard_pilot_MAE"),
        ("`span_ratio_median`", "span_ratio_median"),
        ("`curve_bias`", "curve_bias"),
    ):
        a, b = v1[key], v2[key]
        lines.append(f"| {label} | {a:.4f} | **{b:.4f}** | {b - a:+.4f} |")

    lines.extend([
        "",
        "## Barrier-Height Quartile Breakdown (`val`, Curve MAE in kJ/mol)",
        "| Quartile | V1 `GrappaGPS` | V2 `GrappaGPS-3D-Lite` | Delta (`V2 - V1`) |",
        "|---|---:|---:|---:|",
    ])
    for qk in ("Q1", "Q2", "Q3", "Q4"):
        if qk in v1["quartiles"] and qk in v2["quartiles"]:
            a, b = v1["quartiles"][qk], v2["quartiles"][qk]
            lines.append(f"| `{qk}` | {a:.4f} | **{b:.4f}** | {b - a:+.4f} |")

    lines.extend([
        "",
        "## End-to-End CPU Latency (2 Threads)",
        f"- V1 `GrappaGPS` (2D only): `{v1['nn_ms_per_scan_cpu']:.2f} ms/scan`",
        f"- V2 `GrappaGPS-3D-Lite`: `{e2e_ms:.2f} ms/scan` (`{ex['mean_ms_per_mol']:.2f} ms` 1-conformer ETKDG+radar + `{v2['nn_ms_per_scan_cpu']:.2f} ms` neural forward)",
        f"- Training speed: `{summary['sec_per_epoch_cpu']:.2f} s/epoch` (best epoch `{summary['best_epoch']}/{summary['epochs']}`)",
        "",
    ])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate V2 GrappaGPS-3D-Lite on train_10k -> val")
    parser.add_argument("--smoke-test", action="store_true", help="32 mols, 2 epochs fast verification (<1 min)")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-every", type=int, default=5)
    args = parser.parse_args()

    V2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.smoke_test)
    t_start = time.perf_counter()
    torch.set_num_threads(2)

    radar_file = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke" / "smoke_cache_3dlite_32.pt") if smoke else (V2_CACHE_DIR / "cache_3dlite_10k_val.pt")
    if not radar_file.is_file():
        cmd = [sys.executable, "-B", str(V2_SRC_DIR / "extract_3dlite_cache.py"), "--subset", "train_10k", "--out-file", str(radar_file)]
        if smoke:
            cmd.append("--smoke-test")
        print(f"[V2] Running extractor: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    cache = load_cache(CACHE_FILE)
    radar_pack = torch.load(radar_file, map_location="cpu", weights_only=True)
    assert not bool((radar_pack["split_code"] == 2).any()), "REDLINE BREACH: test split in 3D-Lite cache!"

    sel_idx = radar_pack["cache_indices"].numpy()
    sel_split = radar_pack["split_code"].numpy()
    idx_to_pos = {int(c_idx): pos for pos, c_idx in enumerate(sel_idx.tolist())}

    train_idx = sel_idx[sel_split == 0]
    val_idx = sel_idx[sel_split == 1]
    assert bool((cache["split_code"][train_idx] == 0).all())
    assert bool((cache["split_code"][val_idx] == 1).all())

    radar_all = radar_pack["radar_3d"]
    split_valid_all = radar_pack["split_valid"]
    feat_mean = radar_pack["feat_mean"]
    feat_std = radar_pack["feat_std"]

    # Build size-sorted val batches (exact evaluation, faster Transformer padding)
    node_ptr = cache["node_ptr"].numpy()
    val_sizes = node_ptr[val_idx + 1] - node_ptr[val_idx]
    val_sorted = val_idx[np.argsort(val_sizes, kind="stable")]
    val_bs = 16 if smoke else 128
    val_batches = [
        collate_3dlite(cache, radar_all, split_valid_all, idx_to_pos, val_sorted[s : s + val_bs])
        for s in range(0, len(val_sorted), val_bs)
    ]

    seed_everything(args.seed)
    model = GrappaGPS3DLite(
        radar_dim=N_FEAT_3D,
        radar_hidden=48,
        fourier_ch=16,
        num_harmonics=6,
        dropout=0.05,
        feat_mean=feat_mean,
        feat_std=feat_std,
    )
    v2_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Strict end-to-end 2D + 3D-Lite axis-reversal symmetry test before training
    sym_batch = collate_3dlite(cache, radar_all, split_valid_all, idx_to_pos, train_idx[: min(64, len(train_idx))])
    sym_report = verify_3dlite_axis_symmetry(model, sym_batch)

    epochs = 2 if smoke else args.epochs
    eval_every = 1 if smoke else args.eval_every
    bs = 8 if smoke else args.batch_size
    anneal_epochs = max(1, int(round(0.7 * epochs)))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_mae = float("inf")
    best_epoch = -1
    best_metrics = None
    best_state = None
    ep_times: List[float] = []
    rng = np.random.default_rng(args.seed)

    print(
        f"[V2 TRAIN] mode={'SMOKE' if smoke else '10K_PILOT'}, n_train={len(train_idx)}, "
        f"n_val={len(val_idx)}, ep={epochs}, bs={bs}, params={v2_params:,}",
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
            assert torch.isfinite(out["pred_raw"]).all(), f"NaN/Inf pred at ep {epoch+1}"
            loss, parts = compute_composite_loss(out, batch, tau=tau, achiral_gate_l1=0.05)
            assert torch.isfinite(loss), f"NaN/Inf loss at ep {epoch+1}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            loss_sum += parts["total"]
            n_b += 1

        sched.step()
        ep_sec = time.perf_counter() - t0
        ep_times.append(ep_sec)

        if ((epoch + 1) % eval_every == 0) or (epoch + 1 == epochs):
            vm = evaluate_3dlite_detailed(model, val_batches)
            if vm["curve_MAE"] < best_mae:
                best_mae = vm["curve_MAE"]
                best_epoch = epoch + 1
                best_metrics = dict(vm)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [GrappaGPS3DLite] ep={epoch+1:02d}/{epochs} tau={tau:.2f} tr_loss={loss_sum/max(1,n_b):.3f} "
                f"val_MAE={vm['curve_MAE']:.4f} 1RT={vm['low_mae_1RT']:.4f} "
                f"ach={vm['achiral_MAE']:.4f} chi={vm['chiral_MAE']:.4f} "
                f"Q4={vm['quartiles'].get('Q4', 0):.3f} ({ep_sec:.2f}s/ep)",
                flush=True,
            )

    # Evaluate V1 GrappaGPS_train_10k_s42 read-only on exact same val_batches (for Q1-Q4 + identical comparison)
    v1_eval = eval_v1_baseline_quartiles(cache, val_batches)
    v1_params = 232086
    if not smoke and STEP3_V1_10K_JSON.is_file():
        v1_s3 = json.loads(STEP3_V1_10K_JSON.read_text(encoding="utf-8"))
        v1_params = int(v1_s3["params"])
        assert abs(v1_eval["curve_MAE"] - v1_s3["val_best"]["curve_MAE"]) < 1e-3, "V1 baseline val mismatch!"

    ckpt_name = "smoke_GrappaGPS3DLite_s42.pt" if smoke else f"GrappaGPS3DLite_train_10k_s{args.seed}_best.pt"
    ckpt_path = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke" / ckpt_name) if smoke else (V2_CKPT_DIR / ckpt_name)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": "GrappaGPS3DLite",
            "seed": args.seed,
            "best_epoch": best_epoch,
            "params": v2_params,
            "axis_symmetry": sym_report,
            "val_metrics": best_metrics,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "model_state_dict": best_state,
        },
        ckpt_path,
    )

    summary = {
        "mode": "SMOKE_TEST_32" if smoke else "V2_10K_PILOT_FORMAL",
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "sec_per_epoch_cpu": round(float(np.mean(ep_times)), 3),
        "v1_params": v1_params,
        "v2_params": v2_params,
        "axis_reversal_symmetry": sym_report,
        "radar_cache_meta": radar_pack["meta"],
        "v1_baseline_val": v1_eval,
        "v2_3dlite_val_best": best_metrics,
        "checkpoint": str(ckpt_path),
    }
    out_json = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke" / "smoke_v2_pilot_summary.json") if smoke else (V2_RES_DIR / "v2_10k_pilot_summary.json")
    out_md = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke" / "SMOKE_V2_10K_PILOT_REPORT.md") if smoke else (BENCH_DIR.parent / "manuscript" / "reports" / "milestone_reports" / "V2_10K_PILOT_REPORT.md")
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_v2_report(out_md, summary)
    print(f"[DONE] Report saved to {out_md} (elapsed={summary['elapsed_min']:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
