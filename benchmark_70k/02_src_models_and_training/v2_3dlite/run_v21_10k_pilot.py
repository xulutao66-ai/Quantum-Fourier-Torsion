#!/usr/bin/env python3
"""V2.1 3D-Lite 10k Pilot Trainer & 3-Way Comparator (V1 vs V2.0 vs V2.1 on val n=7,016 ONLY).

Strict redlines:
- NEVER touches test split (split_code == 2)! Strictly train_10k + val (split_code == 1).
- NEVER modifies V1 (final_release/, external_benchmarks/, checkpoints/, step4_runs/, cache/)
  or V2.0 existing files (cache_3dlite_10k_val.pt, GrappaGPS3DLite_train_10k_s42_best.pt,
  V2_10K_PILOT_REPORT.md, v2_10k_pilot_summary.json, model_3dlite.py).
- All V2.1 artifacts strictly carry _v21 suffixes under benchmark_70k/v2_3dlite/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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

from extract_3dlite_v21_cache import N_GLOBAL_V21, N_RADAR_V21
from model_3dlite_v21 import GrappaGPS3DLiteV21, reverse_batch_3dlite_v21
from run_overnight import now_iso
from run_v2_10k_pilot import eval_v1_baseline_quartiles, evaluate_3dlite_detailed
from train_backbone import (
    CACHE_FILE,
    collate_indices,
    compute_composite_loss,
    load_cache,
    seed_everything,
)

STEP3_V1_10K_JSON = BENCH_DIR / "05_results_and_figures" / "step2_to_step4" / "step3_runs" / "backbone_GrappaGPS_train_10k_s42.json"
V20_FORMAL_JSON = V2_RES_DIR / "v2_10k_pilot_summary.json"
V20_SMOKE_JSON = BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke" / "smoke_v2_pilot_summary.json"


def collate_3dlite_v21(
    cache: Dict[str, torch.Tensor],
    radar_all: torch.Tensor,
    global_all: torch.Tensor,
    split_valid_all: torch.Tensor,
    idx_to_pos: Dict[int, int],
    indices: np.ndarray,
) -> Dict[str, torch.Tensor]:
    batch = collate_indices(cache, indices, need_spd=True)
    pos_t = torch.tensor([idx_to_pos[int(i)] for i in indices.tolist()], dtype=torch.long)
    batch["radar_3d"] = radar_all[pos_t].to(torch.float32)
    batch["global_3d"] = global_all[pos_t].to(torch.float32)
    batch["split_valid"] = split_valid_all[pos_t].to(torch.float32)
    return batch


@torch.no_grad()
def verify_v21_axis_symmetry(
    model: GrappaGPS3DLiteV21, batch: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    model.eval()
    out_fwd = model(batch)
    out_rev = model(reverse_batch_3dlite_v21(batch))
    err_pred = float((out_fwd["pred_raw"] - out_rev["pred_raw"]).abs().max().item())
    err_coeff = float((out_fwd["coeffs"] - out_rev["coeffs"]).abs().max().item())
    err_z = float((out_fwd["z_m"] - out_rev["z_m"]).abs().max().item())
    max_err = max(err_pred, err_coeff, err_z)
    print(
        f"[SYMMETRY TEST GrappaGPS3DLiteV21] max_pred_err={err_pred:.2e}, "
        f"max_coeff_err={err_coeff:.2e}, max_z_err={err_z:.2e}",
        flush=True,
    )
    assert max_err < 1e-4, f"GrappaGPS3DLiteV21 axis-reversal symmetry failed: {max_err:.2e} >= 1e-4"
    return {"max_pred_err": err_pred, "max_coeff_err": err_coeff, "max_z_err": err_z}


def load_v20_reference(smoke: bool) -> Optional[Dict[str, Any]]:
    """Read-only load of V2.0 summary on the exact matching val set."""
    src = V20_SMOKE_JSON if smoke else V20_FORMAL_JSON
    if not src.is_file():
        return None
    return json.loads(src.read_text(encoding="utf-8"))


def write_v21_report(out_md: Path, summary: Dict[str, Any]) -> None:
    v1 = summary["v1_baseline_val"]
    v20 = summary.get("v20_baseline_val")
    v21 = summary["v21_3dlite_val_best"]
    ex = summary["radar_cache_meta"]
    phys = ex["physical_checks"]

    v21_e2e_mean_ms = round(ex["mean_ms_per_mol"] + v21["nn_ms_per_scan_cpu"], 2)
    v21_e2e_med_ms = round(ex["median_ms_per_mol"] + v21["nn_ms_per_scan_cpu"], 2)

    lines = [
        f"# V2.1 Pilot Report: V1 `GrappaGPS` vs V2.0 vs V2.1 `GrappaGPS-3D-Lite-V2.1` ({summary['mode']})",
        "",
        f"- **Generated**: `{summary['finished_at']}` (elapsed `{summary['elapsed_min']:.2f} min`)",
        f"- **Split Scope**: `train_10k` (`n={summary['n_train']}`) -> `val` (`n={summary['n_val']}`); `test` split strictly sealed (`split_code == 2` untouched)",
        (
            f"- **V2.1 Multi-Conformer Extraction**: `embed_ok={ex['embed_ok_pct']}%`, "
            f"`split_valid={ex['split_valid_pct']}%`, `avg_confs={ex['avg_num_confs']:.2f}` "
            f"(`>=2: {ex['confs_ge_2_pct']}%`, `==3: {ex['confs_eq_3_pct']}%`), "
            f"serial per-mol latency `mean={ex['mean_ms_per_mol']:.2f} ms` / `median={ex['median_ms_per_mol']:.2f} ms` "
            f"(wall `{ex['wall_ms_per_mol']:.2f} ms/mol` with `workers={ex['workers']}`)"
        ),
        (
            f"- **Dual Physical Symmetry Checks** (`n={phys['n_checked']}`): "
            f"radar axis-rev=`{phys['radar_axis_rev_max_err']:.2e}`, "
            f"global axis-rev=`{phys['global_axis_rev_max_err']:.2e}`, "
            f"mirror pseudoscalar `|orig+mir|`=`{phys['mirror_pseudoscalar_max_err']:.2e}`, "
            f"mirror even `|orig-mir|`=`{phys['mirror_even_scalar_max_err']:.2e}` (all < 1e-4 PASS)"
        ),
        (
            f"- **End-to-End Model Symmetry**: `GrappaGPS3DLiteV21` axis-reversal max err = "
            f"`{summary['axis_reversal_symmetry']['max_pred_err']:.2e}` (< 1e-4 PASS)"
        ),
        (
            f"- **Parameters**: V1 `{summary['v1_params']:,}` | "
            f"V2.0 `{summary.get('v20_params', 'N/A')}` | "
            f"V2.1 `{summary['v21_params']:,}`"
        ),
        "",
        "## Core 3-Way Comparison on `val` (kJ/mol)",
    ]

    if v20 is not None:
        lines.extend([
            "| Metric | V1 `GrappaGPS` | V2.0 `3D-Lite` (1 conf) | V2.1 `3D-Lite` (3 conf + chiral) | Delta (`V2.1 - V1`) | Delta (`V2.1 - V2.0`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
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
            a, b, c = v1[key], v20[key], v21[key]
            lines.append(f"| {label} | {a:.4f} | {b:.4f} | **{c:.4f}** | {c - a:+.4f} | {c - b:+.4f} |")

        lines.extend([
            "",
            "## Barrier-Height Quartile Breakdown (`val`, Curve MAE in kJ/mol)",
            "| Quartile | V1 `GrappaGPS` | V2.0 `3D-Lite` | V2.1 `3D-Lite` | Delta (`V2.1 - V1`) | Delta (`V2.1 - V2.0`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for qk in ("Q1", "Q2", "Q3", "Q4"):
            if qk in v1["quartiles"] and qk in v20["quartiles"] and qk in v21["quartiles"]:
                a, b, c = v1["quartiles"][qk], v20["quartiles"][qk], v21["quartiles"][qk]
                lines.append(f"| `{qk}` | {a:.4f} | {b:.4f} | **{c:.4f}** | {c - a:+.4f} | {c - b:+.4f} |")
    else:
        lines.extend([
            "| Metric | V1 `GrappaGPS` | V2.1 `3D-Lite` | Delta (`V2.1 - V1`) |",
            "|---|---:|---:|---:|",
        ])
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
            a, c = v1[key], v21[key]
            lines.append(f"| {label} | {a:.4f} | **{c:.4f}** | {c - a:+.4f} |")

    v20_lat_str = ""
    if summary.get("v20_radar_meta") and v20 is not None:
        m20 = summary["v20_radar_meta"]
        v20_mean = round(m20["mean_ms_per_mol"] + v20["nn_ms_per_scan_cpu"], 2)
        v20_med = round(m20["median_ms_per_mol"] + v20["nn_ms_per_scan_cpu"], 2)
        v20_lat_str = (
            f"- V2.0 `GrappaGPS-3D-Lite` (1 conf): `mean={v20_mean:.2f} ms/scan`, "
            f"`median={v20_med:.2f} ms/scan` (`{m20['mean_ms_per_mol']:.2f}` / `{m20['median_ms_per_mol']:.2f} ms` extract + `{v20['nn_ms_per_scan_cpu']:.2f} ms` NN)\n"
        )

    lines.extend([
        "",
        "## End-to-End CPU Latency (Single-Molecule Deployment Equivalent)",
        f"- V1 `GrappaGPS` (2D only): `{v1['nn_ms_per_scan_cpu']:.2f} ms/scan`",
        *( [v20_lat_str.rstrip("\n")] if v20_lat_str else [] ),
        (
            f"- V2.1 `GrappaGPS-3D-Lite-V2.1` (up to 3 confs): `mean={v21_e2e_mean_ms:.2f} ms/scan`, "
            f"`median={v21_e2e_med_ms:.2f} ms/scan` (`{ex['mean_ms_per_mol']:.2f}` / `{ex['median_ms_per_mol']:.2f} ms` extract + `{v21['nn_ms_per_scan_cpu']:.2f} ms` NN)"
        ),
        f"- Training speed: `{summary['sec_per_epoch_cpu']:.2f} s/epoch` (best epoch `{summary['best_epoch']}/{summary['epochs']}`)",
        "",
    ])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train & evaluate V2.1 GrappaGPS3DLiteV21 on train_10k -> val (3-way vs V1 & V2.0)"
    )
    parser.add_argument("--smoke-test", action="store_true", help="32 mols, 2 epochs fast verification (<1 min)")
    parser.add_argument("--workers", type=int, default=2, help="Worker processes for V2.1 feature extraction")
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

    radar_file = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke" / "smoke_cache_3dlite_v21_32.pt") if smoke else (V2_CACHE_DIR / "cache_3dlite_v21_10k_val.pt")
    if not radar_file.is_file():
        cmd = [
            sys.executable,
            "-B",
            str(V2_SRC_DIR / "extract_3dlite_v21_cache.py"),
            "--subset",
            "train_10k",
            "--workers",
            str(args.workers),
            "--out-file",
            str(radar_file),
        ]
        if smoke:
            cmd.append("--smoke-test")
        print(f"[V2.1] Running extractor: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    cache = load_cache(CACHE_FILE)
    radar_pack = torch.load(radar_file, map_location="cpu", weights_only=True)
    assert not bool((radar_pack["split_code"] == 2).any()), "REDLINE BREACH: test split in V2.1 cache!"

    sel_idx = radar_pack["cache_indices"].numpy()
    sel_split = radar_pack["split_code"].numpy()
    idx_to_pos = {int(c_idx): pos for pos, c_idx in enumerate(sel_idx.tolist())}

    train_idx = sel_idx[sel_split == 0]
    val_idx = sel_idx[sel_split == 1]
    assert bool((cache["split_code"][train_idx] == 0).all())
    assert bool((cache["split_code"][val_idx] == 1).all())

    radar_all = radar_pack["radar_3d"]
    global_all = radar_pack["global_3d"]
    split_valid_all = radar_pack["split_valid"]
    feat_mean = radar_pack["feat_mean"]
    feat_std = radar_pack["feat_std"]
    global_mean = radar_pack["global_mean"]
    global_std = radar_pack["global_std"]
    assert bool((global_mean[:4] == 0.0).all()), "Chiral pseudoscalar mean must be 0.0!"

    # Size-sorted val batches (exact evaluation, faster Transformer padding)
    node_ptr = cache["node_ptr"].numpy()
    val_sizes = node_ptr[val_idx + 1] - node_ptr[val_idx]
    val_sorted = val_idx[np.argsort(val_sizes, kind="stable")]
    val_bs = 16 if smoke else 128
    val_batches = [
        collate_3dlite_v21(cache, radar_all, global_all, split_valid_all, idx_to_pos, val_sorted[s : s + val_bs])
        for s in range(0, len(val_sorted), val_bs)
    ]

    seed_everything(args.seed)
    model = GrappaGPS3DLiteV21(
        radar_dim=N_RADAR_V21,
        global_dim=N_GLOBAL_V21,
        radar_hidden=48,
        fourier_ch=16,
        num_harmonics=6,
        dropout=0.05,
        feat_mean=feat_mean,
        feat_std=feat_std,
        global_mean=global_mean,
        global_std=global_std,
    )
    v21_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Strict end-to-end 2D + V2.1 3D-Lite axis-reversal symmetry test before training
    sym_batch = collate_3dlite_v21(
        cache, radar_all, global_all, split_valid_all, idx_to_pos, train_idx[: min(64, len(train_idx))]
    )
    sym_report = verify_v21_axis_symmetry(model, sym_batch)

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
        f"[V2.1 TRAIN] mode={'SMOKE' if smoke else '10K_PILOT'}, n_train={len(train_idx)}, "
        f"n_val={len(val_idx)}, ep={epochs}, bs={bs}, params={v21_params:,}",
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
            batch = collate_3dlite_v21(
                cache, radar_all, global_all, split_valid_all, idx_to_pos, perm[s : s + bs]
            )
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
                f"  [GrappaGPS3DLiteV21] ep={epoch+1:02d}/{epochs} tau={tau:.2f} tr_loss={loss_sum/max(1,n_b):.3f} "
                f"val_MAE={vm['curve_MAE']:.4f} 1RT={vm['low_mae_1RT']:.4f} "
                f"ach={vm['achiral_MAE']:.4f} chi={vm['chiral_MAE']:.4f} "
                f"Q4={vm['quartiles'].get('Q4', 0):.3f} ({ep_sec:.2f}s/ep)",
                flush=True,
            )

    # Read-only V1 & V2.0 baselines on the exact same val split
    v1_eval = eval_v1_baseline_quartiles(cache, val_batches)
    v1_params = 232086
    if not smoke and STEP3_V1_10K_JSON.is_file():
        v1_s3 = json.loads(STEP3_V1_10K_JSON.read_text(encoding="utf-8"))
        v1_params = int(v1_s3["params"])
        assert abs(v1_eval["curve_MAE"] - v1_s3["val_best"]["curve_MAE"]) < 1e-3, "V1 baseline val mismatch!"

    v20_ref = load_v20_reference(smoke)

    ckpt_name = (
        "smoke_GrappaGPS3DLiteV21_s42.pt"
        if smoke
        else f"GrappaGPS3DLiteV21_train_10k_s{args.seed}_best.pt"
    )
    ckpt_path = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke" / ckpt_name) if smoke else (V2_CKPT_DIR / ckpt_name)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": "GrappaGPS3DLiteV21",
            "version": "v2.1",
            "seed": args.seed,
            "best_epoch": best_epoch,
            "params": v21_params,
            "axis_symmetry": sym_report,
            "val_metrics": best_metrics,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "global_mean": global_mean,
            "global_std": global_std,
            "model_state_dict": best_state,
        },
        ckpt_path,
    )

    summary = {
        "mode": "SMOKE_TEST_32_V21" if smoke else "V21_10K_PILOT_FORMAL",
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "sec_per_epoch_cpu": round(float(np.mean(ep_times)), 3),
        "v1_params": v1_params,
        "v20_params": int(v20_ref["v2_params"]) if v20_ref else None,
        "v21_params": v21_params,
        "axis_reversal_symmetry": sym_report,
        "radar_cache_meta": radar_pack["meta"],
        "v1_baseline_val": v1_eval,
        "v20_baseline_val": v20_ref["v2_3dlite_val_best"] if v20_ref else None,
        "v20_radar_meta": v20_ref["radar_cache_meta"] if v20_ref else None,
        "v21_3dlite_val_best": best_metrics,
        "checkpoint": str(ckpt_path),
    }
    out_json = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke" / "smoke_v21_pilot_summary.json") if smoke else (V2_RES_DIR / "v21_10k_pilot_summary.json")
    out_md = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke" / "SMOKE_V21_10K_PILOT_REPORT.md") if smoke else (BENCH_DIR.parent / "manuscript" / "reports" / "milestone_reports" / "V21_10K_PILOT_REPORT.md")
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_v21_report(out_md, summary)
    print(f"[DONE] V2.1 report saved to {out_md} (elapsed={summary['elapsed_min']:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
