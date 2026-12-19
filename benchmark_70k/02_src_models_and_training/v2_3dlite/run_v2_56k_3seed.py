#!/usr/bin/env python3
"""V2.0 GrappaGPS-3D-Lite 56k 3-Seed Overnight Trainer, Resume & Ensemble Evaluator (val ONLY).

Strict redlines:
- NEVER accesses test split (split_code == 2)! Strictly train_full (56,120) + val (7,016).
- NEVER modifies V1 files (final_release/, external_benchmarks/, checkpoints/, step4_runs/, cache/)
  or existing V2.0/V2.1 10k artifacts.
- Supports atomic per-seed checkpoint/summary saving, automatic [RESUME SKIP],
  and NaN/Inf / val_MAE collapse circuit breakers.
"""

from __future__ import annotations

import argparse
import json
import os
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
V2_SMOKE_DIR = BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "v2_3dlite_smoke"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(V2_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(V2_SRC_DIR))

from extract_3dlite_cache import N_FEAT_3D
from extract_3dlite_full_cache import atomic_torch_save
from model_3dlite import GrappaGPS3DLite
from models import align_zero_gauge
from run_overnight import now_iso
from run_v2_10k_pilot import collate_3dlite, verify_3dlite_axis_symmetry
from train_backbone import (
    CACHE_FILE,
    RT_KJ,
    compute_composite_loss,
    load_cache,
    make_model,
    seed_everything,
)

V1_56K_SOURCES: List[Tuple[int, Path, Path]] = [
    (
        42,
        BENCH_DIR / "04_checkpoints" / "V1_2D" / "GrappaGPS_train_full_s42_best.pt",
        BENCH_DIR / "05_results_and_figures" / "step2_to_step4" / "step3_runs" / "backbone_GrappaGPS_train_full_s42.json",
    ),
    (
        43,
        BENCH_DIR / "04_checkpoints" / "V1_2D" / "GrappaGPS_train_full_s43_best.pt",
        BENCH_DIR / "05_results_and_figures" / "step2_to_step4" / "step4_runs" / "backbone_GrappaGPS_train_full_s43.json",
    ),
    (
        44,
        BENCH_DIR / "04_checkpoints" / "V1_2D" / "GrappaGPS_train_full_s44_best.pt",
        BENCH_DIR / "05_results_and_figures" / "step2_to_step4" / "step4_runs" / "backbone_GrappaGPS_train_full_s44.json",
    ),
]

SCALAR_KEYS = (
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


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def collect_val_targets_meta(val_batches: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "targets_kj": torch.cat([b["targets_kj"] for b in val_batches], dim=0),
        "chiral": torch.cat([b["meta"][:, 1] >= 0.5 for b in val_batches], dim=0),
        "pilot": torch.cat([b["pilot_flag"] for b in val_batches], dim=0),
    }


def compute_metrics_from_raw(
    pred_raw: torch.Tensor,
    val_meta: Dict[str, torch.Tensor],
    nn_ms_per_scan_cpu: float,
    gates: torch.Tensor | None = None,
) -> Dict[str, Any]:
    if not torch.isfinite(pred_raw).all():
        raise RuntimeError("[CIRCUIT BREAKER] Non-finite (NaN/Inf) predictions detected during evaluation!")

    pred = align_zero_gauge(pred_raw, tau=0.0)
    targ = val_meta["targets_kj"]
    chiral = val_meta["chiral"]
    achiral = ~chiral
    pilot = val_meta["pilot"]

    diff = pred - targ
    abs_err = diff.abs()
    low_mask = targ <= RT_KJ

    pred_span = pred.amax(dim=-1) - pred.amin(dim=-1)
    targ_span = targ.amax(dim=-1) - targ.amin(dim=-1)
    vspan = targ_span > 1e-3
    ratios = pred_span[vspan] / targ_span[vspan]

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
        "nn_ms_per_scan_cpu": round(float(nn_ms_per_scan_cpu), 3),
        "n_val": int(pred.shape[0]),
    }
    if gates is not None:
        if achiral.any():
            metrics["gate_achiral_mean"] = round(float(gates[achiral].mean().item()), 4)
        if chiral.any():
            metrics["gate_chiral_mean"] = round(float(gates[chiral].mean().item()), 4)
    return metrics


@torch.no_grad()
def predict_raw_on_batches(
    model: nn.Module, val_batches: List[Dict[str, torch.Tensor]]
) -> Tuple[torch.Tensor, torch.Tensor | None, float]:
    model.eval()
    t0 = time.perf_counter()
    preds_all: List[torch.Tensor] = []
    gates_all: List[torch.Tensor] = []
    for batch in val_batches:
        out = model(batch)
        if not torch.isfinite(out["pred_raw"]).all():
            raise RuntimeError("[CIRCUIT BREAKER] Non-finite (NaN/Inf) predictions in forward pass!")
        preds_all.append(out["pred_raw"].detach().cpu())
        if out.get("gate") is not None:
            gates_all.append(out["gate"].detach().cpu().squeeze(-1))
    eval_sec = time.perf_counter() - t0
    pred_raw = torch.cat(preds_all, dim=0)
    gates = torch.cat(gates_all, dim=0) if gates_all else None
    ms_per_scan = eval_sec * 1000.0 / max(1, pred_raw.shape[0])
    return pred_raw, gates, ms_per_scan


def aggregate_seed_metrics(seed_metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in SCALAR_KEYS:
        vals = [float(m[k]) for m in seed_metrics_list]
        out[k] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    q_mean: Dict[str, float] = {}
    q_std: Dict[str, float] = {}
    for qk in ("Q1", "Q2", "Q3", "Q4"):
        qvals = [float(m["quartiles"][qk]) for m in seed_metrics_list if qk in m.get("quartiles", {})]
        if qvals:
            q_mean[qk] = round(float(np.mean(qvals)), 4)
            q_std[qk] = round(float(np.std(qvals)), 4)
    out["quartiles"] = q_mean
    out["quartiles_std"] = q_std
    out["nn_ms_per_scan_cpu"] = round(
        float(np.mean([float(m["nn_ms_per_scan_cpu"]) for m in seed_metrics_list])), 3
    )
    out["n_seeds"] = len(seed_metrics_list)
    return out


def eval_v1_56k_3seed_readonly(
    val_batches: List[Dict[str, torch.Tensor]],
    val_meta: Dict[str, torch.Tensor],
    smoke: bool,
) -> Dict[str, Any]:
    """Read-only evaluation of locked V1 GrappaGPS 56k 3 seeds (42/43/44) + 3-seed Ensemble."""
    per_seed: Dict[str, Any] = {}
    raw_preds: List[torch.Tensor] = []
    ms_list: List[float] = []
    v1_params = 232086

    for s, ckpt_path, json_path in V1_56K_SOURCES:
        assert ckpt_path.is_file(), f"Missing locked V1 56k checkpoint: {ckpt_path}"
        v1_m = make_model("GrappaGPS")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        v1_m.load_state_dict(ckpt["model_state_dict"], strict=True)
        raw_p, g_p, ms_p = predict_raw_on_batches(v1_m, val_batches)
        m_s = compute_metrics_from_raw(raw_p, val_meta, ms_p, g_p)

        if not smoke and json_path.is_file():
            ref_j = json.loads(json_path.read_text(encoding="utf-8"))
            v1_params = int(ref_j["params"])
            ref_mae = float(ref_j["val_best"]["curve_MAE"])
            assert abs(m_s["curve_MAE"] - ref_mae) < 1e-3, (
                f"V1 56k s{s} val_MAE mismatch: eval={m_s['curve_MAE']} vs json={ref_mae}"
            )

        per_seed[str(s)] = m_s
        raw_preds.append(raw_p)
        ms_list.append(ms_p)

    ens_raw = torch.stack(raw_preds, dim=0).mean(dim=0)
    ens_metrics = compute_metrics_from_raw(ens_raw, val_meta, float(sum(ms_list)))
    return {
        "params": v1_params,
        "seeds": [s for s, _, _ in V1_56K_SOURCES],
        "per_seed": per_seed,
        "mean_std": aggregate_seed_metrics(list(per_seed.values())),
        "ensemble": ens_metrics,
    }


def train_single_seed(
    seed: int,
    cache: Dict[str, torch.Tensor],
    radar_all: torch.Tensor,
    split_valid_all: torch.Tensor,
    idx_to_pos: Dict[int, int],
    train_idx: np.ndarray,
    val_batches: List[Dict[str, torch.Tensor]],
    val_meta: Dict[str, torch.Tensor],
    feat_mean: torch.Tensor,
    feat_std: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    eval_every: int,
    ckpt_path: Path,
    seed_json_path: Path,
    smoke: bool,
) -> Dict[str, Any]:
    seed_everything(seed)
    model = GrappaGPS3DLite(
        radar_dim=N_FEAT_3D,
        radar_hidden=48,
        fourier_ch=16,
        num_harmonics=6,
        dropout=0.05,
        feat_mean=feat_mean,
        feat_std=feat_std,
    )
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Strict end-to-end 2D + 3D-Lite axis-reversal symmetry check before training
    sym_batch = collate_3dlite(
        cache, radar_all, split_valid_all, idx_to_pos, train_idx[: min(64, len(train_idx))]
    )
    sym_report = verify_3dlite_axis_symmetry(model, sym_batch)

    anneal_epochs = max(1, int(round(0.7 * epochs)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_mae = float("inf")
    best_epoch = -1
    best_metrics: Dict[str, Any] | None = None
    best_state: Dict[str, torch.Tensor] | None = None
    ep_times: List[float] = []
    rng = np.random.default_rng(seed)
    t_seed0 = time.perf_counter()

    print(
        f"[V2 56K SEED {seed}] mode={'SMOKE' if smoke else 'FORMAL_56K'}, "
        f"n_train={len(train_idx)}, n_val={int(val_meta['targets_kj'].shape[0])}, "
        f"ep={epochs}, bs={batch_size}, lr={lr}, params={params:,}",
        flush=True,
    )

    for epoch in range(epochs):
        tau = max(0.0, 1.0 - epoch / anneal_epochs) if epoch < anneal_epochs else 0.0
        model.train()
        perm = rng.permutation(train_idx)
        t0 = time.perf_counter()
        loss_sum = 0.0
        n_b = 0
        for s in range(0, len(perm), batch_size):
            batch = collate_3dlite(cache, radar_all, split_valid_all, idx_to_pos, perm[s : s + batch_size])
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            if not torch.isfinite(out["pred_raw"]).all():
                raise RuntimeError(f"[CIRCUIT BREAKER] NaN/Inf pred_raw at seed={seed}, ep={epoch+1}!")
            loss, parts = compute_composite_loss(out, batch, tau=tau, achiral_gate_l1=0.05)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[CIRCUIT BREAKER] NaN/Inf loss at seed={seed}, ep={epoch+1}!")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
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
                    f"[CIRCUIT BREAKER] val_MAE collapsed to {vm['curve_MAE']:.4f} > 15.0 "
                    f"at seed={seed}, ep={epoch+1}!"
                )
            if vm["curve_MAE"] < best_mae:
                best_mae = vm["curve_MAE"]
                best_epoch = epoch + 1
                best_metrics = dict(vm)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [V2 s{seed}] ep={epoch+1:02d}/{epochs} tau={tau:.2f} tr_loss={loss_sum/max(1,n_b):.3f} "
                f"val_MAE={vm['curve_MAE']:.4f} 1RT={vm['low_mae_1RT']:.4f} "
                f"ach={vm['achiral_MAE']:.4f} chi={vm['chiral_MAE']:.4f} "
                f"Q4={vm['quartiles'].get('Q4', 0):.3f} ({ep_sec:.2f}s/ep)",
                flush=True,
            )

    assert best_state is not None and best_metrics is not None
    seed_elapsed_min = round((time.perf_counter() - t_seed0) / 60.0, 2)

    atomic_torch_save(
        {
            "model_name": "GrappaGPS3DLite",
            "version": "v2.0_full",
            "seed": seed,
            "best_epoch": best_epoch,
            "epochs": epochs,
            "params": params,
            "axis_symmetry": sym_report,
            "val_metrics": best_metrics,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "model_state_dict": best_state,
        },
        ckpt_path,
    )

    seed_summary = {
        "model_name": "GrappaGPS3DLite",
        "version": "v2.0_full",
        "smoke_test": bool(smoke),
        "seed": seed,
        "finished_at": now_iso(),
        "elapsed_min": seed_elapsed_min,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "lr": lr,
        "params": params,
        "sec_per_epoch_cpu": round(float(np.mean(ep_times)), 3),
        "axis_reversal_symmetry": sym_report,
        "val_best": best_metrics,
        "checkpoint": str(ckpt_path),
    }
    atomic_write_json(seed_json_path, seed_summary)
    print(
        f"[SAVED SEED {seed}] best_ep={best_epoch}/{epochs}, val_MAE={best_metrics['curve_MAE']:.4f}, "
        f"ckpt={ckpt_path.name} ({seed_elapsed_min:.2f} min)",
        flush=True,
    )
    return seed_summary


def write_56k_report(out_md: Path, summary: Dict[str, Any]) -> None:
    v1_ms = summary["v1_56k_val"]["mean_std"]
    v1_ens = summary["v1_56k_val"]["ensemble"]
    v2_ms = summary["v2_56k_val"]["mean_std"]
    v2_ens = summary["v2_56k_val"]["ensemble"]
    ex = summary["radar_cache_meta"]

    v2_e2e_mean_ms = round(ex["mean_ms_per_mol"] + v2_ms["nn_ms_per_scan_cpu"], 2)
    v2_e2e_med_ms = round(ex["median_ms_per_mol"] + v2_ms["nn_ms_per_scan_cpu"], 2)
    v2_ens_e2e_med_ms = round(ex["median_ms_per_mol"] + v2_ens["nn_ms_per_scan_cpu"], 2)

    lines = [
        f"# V2.0 56k 3-Seed Validation Report: `GrappaGPS-3D-Lite` vs V1 `GrappaGPS` ({summary['mode']})",
        "",
        f"- **Generated**: `{summary['finished_at']}` (run elapsed `{summary['elapsed_min']:.2f} min`)",
        f"- **Split Scope**: `train_full` (`n={summary['n_train']:,}`) -> `val` (`n={summary['n_val']:,}`); `test` split strictly sealed (`split_code == 2` untouched)",
        f"- **V2.0 Seeds**: `{summary['seeds']}` (resumed: `{summary['resumed_seeds']}`, trained this run: `{summary['trained_seeds']}`)",
        (
            f"- **Incremental 3D-Lite Cache**: total=`{ex['n_total']:,}` (`reused={ex['n_reused']:,}`, "
            f"`new={ex['n_newly_extracted']:,}`), `embed_ok={ex['embed_ok_pct']}%`, `split_valid={ex['split_valid_pct']}%`, "
            f"serial per-mol `mean={ex['mean_ms_per_mol']:.2f} ms` / `median={ex['median_ms_per_mol']:.2f} ms`, "
            f"reuse check max diff=`{ex['reuse_consistency_check']['max_abs_diff']:.2e}`, "
            f"new axis-rev max err=`{ex['new_axis_reversal_check']['max_axis_rev_err']:.2e}`"
        ),
        (
            f"- **Parameters**: V1 `GrappaGPS = {summary['v1_56k_val']['params']:,}` vs "
            f"V2.0 `GrappaGPS3DLite = {summary['v2_params']:,}` "
            f"(`+{summary['v2_params'] - summary['v1_56k_val']['params']:,}`)"
        ),
        "",
        "## Core Comparison on `val` (kJ/mol)",
        "| Metric | V1 56k (3-seed Mean ± Std) | V1 56k Ensemble | V2.0 56k (3-seed Mean ± Std) | V2.0 56k Ensemble | Delta Mean (`V2 - V1`) | Delta Ens (`V2 - V1`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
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
        a, a_s = v1_ms[key], v1_ms[f"{key}_std"]
        ae = v1_ens[key]
        b, b_s = v2_ms[key], v2_ms[f"{key}_std"]
        be = v2_ens[key]
        lines.append(
            f"| {label} | {a:.4f} ± {a_s:.4f} | {ae:.4f} | **{b:.4f} ± {b_s:.4f}** | **{be:.4f}** | {b - a:+.4f} | {be - ae:+.4f} |"
        )

    lines.extend([
        "",
        "## Barrier-Height Quartile Breakdown (`val`, Curve MAE in kJ/mol)",
        "| Quartile | V1 56k Mean ± Std | V1 56k Ensemble | V2.0 56k Mean ± Std | V2.0 56k Ensemble | Delta Mean (`V2 - V1`) | Delta Ens (`V2 - V1`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for qk in ("Q1", "Q2", "Q3", "Q4"):
        if qk in v1_ms["quartiles"] and qk in v2_ms["quartiles"]:
            a, a_s = v1_ms["quartiles"][qk], v1_ms["quartiles_std"][qk]
            ae = v1_ens["quartiles"][qk]
            b, b_s = v2_ms["quartiles"][qk], v2_ms["quartiles_std"][qk]
            be = v2_ens["quartiles"][qk]
            lines.append(
                f"| `{qk}` | {a:.4f} ± {a_s:.4f} | {ae:.4f} | **{b:.4f} ± {b_s:.4f}** | **{be:.4f}** | {b - a:+.4f} | {be - ae:+.4f} |"
            )

    lines.extend([
        "",
        "## Per-Seed V2.0 Breakdown (`val`)",
        "| Seed | Best Epoch | `curve_MAE` | `curve_RMSE` | `low_mae_1RT` | `achiral_MAE` | `chiral_MAE` | `Q4` | Axis-Rev Err | s/ep |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s in summary["seeds"]:
        sr = summary["per_seed_runs"][str(s)]
        vm = summary["v2_56k_val"]["per_seed"][str(s)]
        lines.append(
            f"| `{s}` | {sr['best_epoch']}/{sr['epochs']} | {vm['curve_MAE']:.4f} | {vm['curve_RMSE']:.4f} | "
            f"{vm['low_mae_1RT']:.4f} | {vm['achiral_MAE']:.4f} | {vm['chiral_MAE']:.4f} | "
            f"{vm['quartiles'].get('Q4', 0.0):.4f} | `{sr['axis_reversal_symmetry']['max_pred_err']:.2e}` | "
            f"{sr['sec_per_epoch_cpu']:.2f} |"
        )

    lines.extend([
        "",
        "## End-to-End CPU Latency (Single-Molecule Equivalent, 2 Threads)",
        f"- V1 `GrappaGPS` (single seed): `{v1_ms['nn_ms_per_scan_cpu']:.2f} ms/scan` (3-seed ensemble: `{v1_ens['nn_ms_per_scan_cpu']:.2f} ms/scan`)",
        f"- V2.0 `GrappaGPS-3D-Lite` (single seed): `median={v2_e2e_med_ms:.2f} ms/scan`, `mean={v2_e2e_mean_ms:.2f} ms/scan` (`{ex['median_ms_per_mol']:.2f}` / `{ex['mean_ms_per_mol']:.2f} ms` 1-conf extract + `{v2_ms['nn_ms_per_scan_cpu']:.2f} ms` NN)",
        f"- V2.0 `GrappaGPS-3D-Lite` (3-seed ensemble, shared 1-conf extract): `median={v2_ens_e2e_med_ms:.2f} ms/scan` (`{ex['median_ms_per_mol']:.2f} ms` extract + `{v2_ens['nn_ms_per_scan_cpu']:.2f} ms` 3×NN)",
        "",
    ])
    atomic_write_text(out_md, "\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V2.0 GrappaGPS3DLite 56k 3-seed overnight trainer, resume & ensemble evaluator"
    )
    parser.add_argument("--seeds", type=str, default="42,123,2026", help="Comma-separated random seeds")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2, help="Workers for incremental cache extraction")
    parser.add_argument("--smoke-test", action="store_true", help="32 mols, 3 seeds x 2 epochs fast verification")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing checkpoints and retrain seeds")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    assert len(seeds) >= 1, "At least one seed required!"
    V2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.smoke_test)
    t_start = time.perf_counter()
    torch.set_num_threads(2)

    radar_file = (V2_SMOKE_DIR / "smoke_cache_3dlite_full_32.pt") if smoke else (V2_CACHE_DIR / "cache_3dlite_full_val.pt")
    if not radar_file.is_file():
        cmd = [
            sys.executable,
            "-B",
            str(V2_SRC_DIR / "extract_3dlite_full_cache.py"),
            "--workers",
            str(args.workers),
            "--out-file",
            str(radar_file),
        ]
        if smoke:
            cmd.append("--smoke-test")
        print(f"[V2 56K] Cache missing -> running incremental extractor: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    else:
        print(f"[V2 56K] Using existing cache: {radar_file.name}", flush=True)

    cache = load_cache(CACHE_FILE)
    radar_pack = torch.load(radar_file, map_location="cpu", weights_only=True)
    assert not bool((radar_pack["split_code"] == 2).any()), "REDLINE BREACH: test split in V2 56k cache!"

    sel_idx = radar_pack["cache_indices"].numpy()
    sel_split = radar_pack["split_code"].numpy()
    idx_to_pos = {int(c_idx): pos for pos, c_idx in enumerate(sel_idx.tolist())}

    train_idx = sel_idx[sel_split == 0]
    val_idx = sel_idx[sel_split == 1]
    assert bool((cache["split_code"][train_idx] == 0).all()), "SEAL BREACH: non-train in train_idx!"
    assert bool((cache["split_code"][val_idx] == 1).all()), "SEAL BREACH: non-val in val_idx!"

    radar_all = radar_pack["radar_3d"]
    split_valid_all = radar_pack["split_valid"]
    feat_mean = radar_pack["feat_mean"]
    feat_std = radar_pack["feat_std"]

    # Build size-sorted val batches (exact evaluation, faster Transformer padding)
    node_ptr = cache["node_ptr"].numpy()
    val_sizes = node_ptr[val_idx + 1] - node_ptr[val_idx]
    val_sorted = val_idx[np.argsort(val_sizes, kind="stable")]
    val_bs = 8 if smoke else 128
    val_batches = [
        collate_3dlite(cache, radar_all, split_valid_all, idx_to_pos, val_sorted[s : s + val_bs])
        for s in range(0, len(val_sorted), val_bs)
    ]
    val_meta = collect_val_targets_meta(val_batches)

    epochs = 2 if smoke else args.epochs
    eval_every = 1 if smoke else args.eval_every
    bs = 8 if smoke else args.batch_size

    per_seed_runs: Dict[str, Any] = {}
    resumed_seeds: List[int] = []
    trained_seeds: List[int] = []

    for seed in seeds:
        ckpt_name = (
            f"smoke_GrappaGPS3DLite_full_s{seed}_best.pt"
            if smoke
            else f"GrappaGPS3DLite_train_full_s{seed}_best.pt"
        )
        json_name = (
            f"smoke_v2_56k_s{seed}_summary.json"
            if smoke
            else f"v2_56k_s{seed}_summary.json"
        )
        ckpt_path = (V2_SMOKE_DIR / ckpt_name) if smoke else (V2_CKPT_DIR / ckpt_name)
        seed_json_path = (V2_SMOKE_DIR / json_name) if smoke else (V2_RES_DIR / json_name)

        if ckpt_path.is_file() and seed_json_path.is_file() and not args.overwrite:
            print(f"[RESUME SKIP] seed={seed} already completed: {ckpt_name} & {json_name}", flush=True)
            # Verify checkpoint integrity on load
            _ = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            per_seed_runs[str(seed)] = json.loads(seed_json_path.read_text(encoding="utf-8"))
            resumed_seeds.append(seed)
            continue

        s_sum = train_single_seed(
            seed=seed,
            cache=cache,
            radar_all=radar_all,
            split_valid_all=split_valid_all,
            idx_to_pos=idx_to_pos,
            train_idx=train_idx,
            val_batches=val_batches,
            val_meta=val_meta,
            feat_mean=feat_mean,
            feat_std=feat_std,
            epochs=epochs,
            batch_size=bs,
            lr=args.lr,
            eval_every=eval_every,
            ckpt_path=ckpt_path,
            seed_json_path=seed_json_path,
            smoke=smoke,
        )
        per_seed_runs[str(seed)] = s_sum
        trained_seeds.append(seed)

    # Final unified evaluation of all seeds + 3-seed Ensemble on exact val_batches
    v2_per_seed_val: Dict[str, Any] = {}
    v2_raw_preds: List[torch.Tensor] = []
    v2_ms_list: List[float] = []
    v2_params = 0

    for seed in seeds:
        ckpt_name = (
            f"smoke_GrappaGPS3DLite_full_s{seed}_best.pt"
            if smoke
            else f"GrappaGPS3DLite_train_full_s{seed}_best.pt"
        )
        ckpt_path = (V2_SMOKE_DIR / ckpt_name) if smoke else (V2_CKPT_DIR / ckpt_name)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = GrappaGPS3DLite(
            radar_dim=N_FEAT_3D,
            radar_hidden=48,
            fourier_ch=16,
            num_harmonics=6,
            dropout=0.05,
            feat_mean=ckpt["feat_mean"],
            feat_std=ckpt["feat_std"],
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        v2_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        raw_p, g_p, ms_p = predict_raw_on_batches(model, val_batches)
        m_s = compute_metrics_from_raw(raw_p, val_meta, ms_p, g_p)
        v2_per_seed_val[str(seed)] = m_s
        v2_raw_preds.append(raw_p)
        v2_ms_list.append(ms_p)

    v2_mean_std = aggregate_seed_metrics(list(v2_per_seed_val.values()))
    v2_ens_raw = torch.stack(v2_raw_preds, dim=0).mean(dim=0)
    v2_ens_metrics = compute_metrics_from_raw(v2_ens_raw, val_meta, float(sum(v2_ms_list)))

    print(
        f"[V2 56K VAL SUMMARY] 3-seed mean={v2_mean_std['curve_MAE']:.4f} ± {v2_mean_std['curve_MAE_std']:.4f}, "
        f"Ensemble MAE={v2_ens_metrics['curve_MAE']:.4f}, 1RT={v2_ens_metrics['low_mae_1RT']:.4f}, "
        f"ach={v2_ens_metrics['achiral_MAE']:.4f}, chi={v2_ens_metrics['chiral_MAE']:.4f}",
        flush=True,
    )

    # Read-only V1 56k 3-seed baseline evaluation on exact same val_batches
    v1_56k_val = eval_v1_56k_3seed_readonly(val_batches, val_meta, smoke=smoke)

    summary = {
        "mode": "SMOKE_TEST_32_56K_3SEED" if smoke else "V2_56K_3SEED_FORMAL",
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "seeds": seeds,
        "resumed_seeds": resumed_seeds,
        "trained_seeds": trained_seeds,
        "epochs": epochs,
        "batch_size": bs,
        "lr": args.lr,
        "v2_params": v2_params,
        "radar_cache_meta": radar_pack["meta"],
        "per_seed_runs": per_seed_runs,
        "v1_56k_val": v1_56k_val,
        "v2_56k_val": {
            "per_seed": v2_per_seed_val,
            "mean_std": v2_mean_std,
            "ensemble": v2_ens_metrics,
        },
    }

    out_json = (V2_SMOKE_DIR / "smoke_v2_56k_3seed_val_summary.json") if smoke else (V2_RES_DIR / "v2_56k_3seed_val_summary.json")
    out_md = (V2_SMOKE_DIR / "SMOKE_V2_56K_3SEED_VAL_REPORT.md") if smoke else (BENCH_DIR.parent / "manuscript" / "reports" / "milestone_reports" / "V2_56K_3SEED_VAL_REPORT.md")
    atomic_write_json(out_json, summary)
    write_56k_report(out_md, summary)
    print(f"[DONE] Report saved to {out_md} (elapsed={summary['elapsed_min']:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
