#!/usr/bin/env python3
"""Train and evaluate LegacyAxisGNN and GrappaGPS backbones on THEMol 70k CSR cache."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import (
    GrappaGPS,
    LegacyAxisGNN,
    align_zero_gauge,
    reverse_batch_axis,
)

SRC_DIR = Path(__file__).resolve().parent
OUT_DIR = SRC_DIR.parent
CACHE_FILE = OUT_DIR / "01_data_and_cache" / "cache" / "core_2d" / "themol_70k_features.pt"
CKPT_DIR = OUT_DIR / "04_checkpoints" / "V1_2D"
RT_KJ = 8.314462618e-3 * 298.15  # 2.478957 kJ/mol at 298.15 K


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_cache(path: Path) -> Dict[str, torch.Tensor]:
    cache = torch.load(path, map_location="cpu", weights_only=True)
    # Precompute per-molecule circular angle sort order for exact circular_diff
    cache["angle_order"] = torch.argsort(cache["angles_rad"], dim=-1)
    # Sanity check targets minimum alignment
    min_abs = float(cache["targets_kj"].amin(dim=-1).abs().max().item())
    if min_abs > 1e-2:
        print(f"[WARN] targets_kj min deviation from 0: {min_abs:.4f} kJ/mol", flush=True)
    return cache


def collate_indices(
    cache: Dict[str, torch.Tensor],
    indices: np.ndarray,
    need_spd: bool = True,
) -> Dict[str, torch.Tensor]:
    node_ptr = cache["node_ptr"]
    edge_ptr = cache["edge_ptr"]
    spd_ptr = cache["spd_ptr"]
    x_all = cache["x"]
    ei_all = cache["edge_index"]
    ea_all = cache["edge_attr"]
    side_all = cache["side_id"]
    hop_all = cache["hop_to_axis"]
    spd_all = cache["spd_flat"]

    idx_t = torch.as_tensor(indices, dtype=torch.long)
    bsz = len(indices)

    xs, eis, eas, sides, hops = [], [], [], [], []
    batch_idxs, local_idxs = [], []
    node_counts = np.empty(bsz, dtype=np.int64)
    node_offsets = np.empty(bsz, dtype=np.int64)

    offset = 0
    for b, g in enumerate(indices.tolist()):
        ns = int(node_ptr[g].item())
        ne = int(node_ptr[g + 1].item())
        es = int(edge_ptr[g].item())
        ee = int(edge_ptr[g + 1].item())
        n = ne - ns
        node_counts[b] = n
        node_offsets[b] = offset

        xs.append(x_all[ns:ne])
        eis.append(ei_all[:, es:ee].to(torch.long) + offset)
        eas.append(ea_all[es:ee])
        sides.append(side_all[ns:ne])
        hops.append(hop_all[ns:ne])
        batch_idxs.append(torch.full((n,), b, dtype=torch.long))
        local_idxs.append(torch.arange(n, dtype=torch.long))
        offset += n

    nmax = int(node_counts.max())
    if need_spd:
        spd_pad = torch.full((bsz, nmax, nmax), 8, dtype=torch.long)
        pad_mask = torch.zeros((bsz, nmax), dtype=torch.bool)
        for b, g in enumerate(indices.tolist()):
            n = int(node_counts[b])
            ss = int(spd_ptr[g].item())
            se = int(spd_ptr[g + 1].item())
            spd_pad[b, :n, :n] = spd_all[ss:se].view(n, n).to(torch.long)
            pad_mask[b, :n] = True
    else:
        spd_pad = torch.empty((0,), dtype=torch.long)
        pad_mask = torch.empty((0,), dtype=torch.bool)

    offsets_t = torch.from_numpy(node_offsets).unsqueeze(1)
    torsion_global = cache["torsion_local"][idx_t].to(torch.long) + offsets_t

    return {
        "x": torch.cat(xs, dim=0).to(torch.float32),
        "edge_index": torch.cat(eis, dim=1),
        "edge_attr": torch.cat(eas, dim=0).to(torch.float32),
        "side_id": torch.cat(sides, dim=0).to(torch.long),
        "hop_to_axis": torch.cat(hops, dim=0).to(torch.long),
        "batch_idx": torch.cat(batch_idxs, dim=0),
        "node_local_idx": torch.cat(local_idxs, dim=0),
        "node_counts": torch.from_numpy(node_counts),
        "spd_padded": spd_pad,
        "pad_mask": pad_mask,
        "torsion_global": torsion_global,
        "torsion_bonds": cache["torsion_bonds"][idx_t].to(torch.float32),
        "angles_rad": cache["angles_rad"][idx_t].to(torch.float32),
        "angle_order": cache["angle_order"][idx_t],
        "targets_kj": cache["targets_kj"][idx_t].to(torch.float32),
        "meta": cache["meta"][idx_t].to(torch.float32),
        "pilot_flag": cache["pilot_flag"][idx_t].to(torch.bool),
    }


def build_val_batches(
    cache: Dict[str, torch.Tensor],
    val_indices: np.ndarray,
    batch_size: int = 128,
) -> List[Dict[str, torch.Tensor]]:
    # Sort val indices by atom count to minimize Transformer padding (exact evaluation, faster CPU)
    node_ptr = cache["node_ptr"].numpy()
    sizes = node_ptr[val_indices + 1] - node_ptr[val_indices]
    order = np.argsort(sizes, kind="stable")
    sorted_idx = val_indices[order]
    batches = []
    for start in range(0, len(sorted_idx), batch_size):
        batches.append(collate_indices(cache, sorted_idx[start:start + batch_size], need_spd=True))
    return batches


def compute_composite_loss(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    tau: float,
    achiral_gate_l1: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    pred = align_zero_gauge(out["pred_raw"], tau=tau)
    target = batch["targets_kj"]

    # 1. L1
    loss_l1 = (pred - target).abs().mean()

    # 2. Boltzmann-weighted L1 (E0 = 10 kJ/mol), normalized per scan
    w_boltz = torch.exp(-target.clamp(min=0.0) / 10.0)
    w_boltz = w_boltz / w_boltz.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    loss_boltz = (w_boltz * (pred - target).abs()).sum(dim=-1).mean()

    # 3. SmoothL1 on span (beta = 5.0)
    pred_span = pred.amax(dim=-1) - pred.amin(dim=-1)
    targ_span = target.amax(dim=-1) - target.amin(dim=-1)
    loss_span = F.smooth_l1_loss(pred_span, targ_span, beta=5.0)

    # 4. Circular finite-difference L1 along sorted measured angles
    order = batch["angle_order"]
    pred_ord = torch.gather(pred, 1, order)
    targ_ord = torch.gather(target, 1, order)
    d_pred = torch.roll(pred_ord, -1, dims=1) - pred_ord
    d_targ = torch.roll(targ_ord, -1, dims=1) - targ_ord
    loss_cdiff = (d_pred - d_targ).abs().mean()

    total = loss_l1 + 0.5 * loss_boltz + 0.15 * loss_span + 0.25 * loss_cdiff

    gate_val = 0.0
    if out["gate"] is not None and achiral_gate_l1 > 0.0:
        achiral_mask = batch["meta"][:, 1] < 0.5
        if achiral_mask.any():
            gate_reg = achiral_gate_l1 * out["gate"][achiral_mask].abs().mean()
            total = total + gate_reg
            gate_val = float(gate_reg.item())

    parts = {
        "total": float(total.item()),
        "l1": float(loss_l1.item()),
        "boltz": float(loss_boltz.item()),
        "span": float(loss_span.item()),
        "cdiff": float(loss_cdiff.item()),
        "gate_reg": gate_val,
    }
    return total, parts


@torch.no_grad()
def evaluate(model: nn.Module, val_batches: List[Dict[str, torch.Tensor]]) -> Dict[str, float]:
    model.eval()
    preds_all, targs_all, chiral_all, pilot_all, gates_all = [], [], [], [], []
    for batch in val_batches:
        out = model(batch)
        pred = align_zero_gauge(out["pred_raw"], tau=0.0)
        preds_all.append(pred)
        targs_all.append(batch["targets_kj"])
        chiral_all.append(batch["meta"][:, 1] >= 0.5)
        pilot_all.append(batch["pilot_flag"])
        if out["gate"] is not None:
            gates_all.append(out["gate"].squeeze(-1))

    pred = torch.cat(preds_all, dim=0)
    targ = torch.cat(targs_all, dim=0)
    chiral = torch.cat(chiral_all, dim=0)
    achiral = ~chiral
    pilot = torch.cat(pilot_all, dim=0)

    diff = pred - targ
    abs_err = diff.abs()

    curve_mae = float(abs_err.mean().item())
    curve_rmse = float(torch.sqrt(diff.square().mean()).item())
    curve_bias = float(diff.mean().item())

    low_mask = targ <= RT_KJ
    low_mae_1rt = float(abs_err[low_mask].mean().item())

    pred_span = pred.amax(dim=-1) - pred.amin(dim=-1)
    targ_span = targ.amax(dim=-1) - targ.amin(dim=-1)
    valid_span = targ_span > 1e-3
    ratios = pred_span[valid_span] / targ_span[valid_span]
    span_ratio_mean = float(ratios.mean().item())
    span_ratio_median = float(ratios.median().item())

    achiral_mae = float(abs_err[achiral].mean().item())
    chiral_mae = float(abs_err[chiral].mean().item())
    pilot_mae = float(abs_err[pilot].mean().item())

    metrics = {
        "curve_MAE": round(curve_mae, 4),
        "curve_RMSE": round(curve_rmse, 4),
        "low_mae_1RT": round(low_mae_1rt, 4),
        "span_ratio_mean": round(span_ratio_mean, 4),
        "span_ratio_median": round(span_ratio_median, 4),
        "curve_bias": round(curve_bias, 4),
        "achiral_MAE": round(achiral_mae, 4),
        "chiral_MAE": round(chiral_mae, 4),
        "cross_shard_pilot_MAE": round(pilot_mae, 4),
        "n_val": int(pred.shape[0]),
        "n_achiral": int(achiral.sum().item()),
        "n_chiral": int(chiral.sum().item()),
        "n_pilot": int(pilot.sum().item()),
    }
    if gates_all:
        gates = torch.cat(gates_all, dim=0)
        metrics["gate_achiral_mean"] = round(float(gates[achiral].mean().item()), 4)
        metrics["gate_chiral_mean"] = round(float(gates[chiral].mean().item()), 4)
    return metrics


@torch.no_grad()
def verify_axis_symmetry(model: nn.Module, batch: Dict[str, torch.Tensor], name: str) -> Dict[str, float]:
    # Verify reverse-edge pairing invariant for D-MPNN
    ei = batch["edge_index"]
    rev_idx = torch.arange(ei.shape[1], dtype=torch.long) ^ 1
    assert bool((ei[0] == ei[1, rev_idx]).all().item()), "Directed edge pairs are not consecutive!"

    model.eval()
    out_fwd = model(batch)
    out_rev = model(reverse_batch_axis(batch))

    err_pred = float((out_fwd["pred_raw"] - out_rev["pred_raw"]).abs().max().item())
    err_coeff = float((out_fwd["coeffs"] - out_rev["coeffs"]).abs().max().item())
    err_z = float((out_fwd["z_m"] - out_rev["z_m"]).abs().max().item())
    max_err = max(err_pred, err_coeff, err_z)
    print(
        f"[SYMMETRY TEST] {name}: max_pred_err={err_pred:.2e}, "
        f"max_coeff_err={err_coeff:.2e}, max_z_err={err_z:.2e}",
        flush=True,
    )
    assert max_err < 1e-5, f"{name} failed axis-reversal symmetry check: {max_err:.2e} >= 1e-5"
    return {
        "max_pred_err": err_pred,
        "max_coeff_err": err_coeff,
        "max_z_err": err_z,
    }


def make_model(name: str) -> nn.Module:
    if name == "LegacyAxisGNN":
        return LegacyAxisGNN(node_dim=32, edge_dim=10, hidden=32, num_layers=2, num_harmonics=6)
    if name == "GrappaGPS":
        return GrappaGPS(
            node_dim=32,
            edge_dim=10,
            hidden=64,
            dmpnn_layers=3,
            gps_layers=2,
            num_heads=4,
            latent_dim=32,
            num_harmonics=6,
            dropout=0.05,
        )
    raise ValueError(f"Unknown model: {name}")


def get_train_indices(cache: Dict[str, torch.Tensor], subset: str) -> np.ndarray:
    split = cache["split_code"].numpy()
    sub = cache["subset_code"].numpy()
    if subset == "train_2k":
        mask = (split == 0) & (sub == 1)
    elif subset == "train_10k":
        mask = (split == 0) & np.isin(sub, [1, 2])
    elif subset == "train_full":
        mask = split == 0
    else:
        raise ValueError(f"Unknown subset: {subset}")
    return np.nonzero(mask)[0]


def train_one_model(
    model_name: str,
    cache: Dict[str, torch.Tensor],
    train_idx: np.ndarray,
    val_batches: List[Dict[str, torch.Tensor]],
    sym_batch: Dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> Dict:
    seed_everything(args.seed)
    model = make_model(model_name)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    sym_report = verify_axis_symmetry(model, sym_batch, model_name)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    need_spd = model_name == "GrappaGPS"
    anneal_epochs = max(1, int(round(0.7 * args.epochs)))

    best_mae = float("inf")
    best_epoch = -1
    best_metrics = None
    best_state = None
    epoch_train_times: List[float] = []
    history: List[Dict] = []

    rng = np.random.default_rng(args.seed)
    t_all = time.perf_counter()

    for epoch in range(args.epochs):
        tau = max(0.0, 1.0 - epoch / anneal_epochs) if epoch < anneal_epochs else 0.0
        model.train()
        perm = rng.permutation(train_idx)

        t_ep0 = time.perf_counter()
        loss_acc = 0.0
        l1_acc = 0.0
        n_batches = 0

        for start in range(0, len(perm), args.batch_size):
            b_idx = perm[start:start + args.batch_size]
            batch = collate_indices(cache, b_idx, need_spd=need_spd)
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            loss, parts = compute_composite_loss(out, batch, tau=tau, achiral_gate_l1=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

            loss_acc += parts["total"]
            l1_acc += parts["l1"]
            n_batches += 1

        sched.step()
        train_sec = time.perf_counter() - t_ep0
        epoch_train_times.append(train_sec)

        val_metrics = evaluate(model, val_batches)
        if val_metrics["curve_MAE"] < best_mae:
            best_mae = val_metrics["curve_MAE"]
            best_epoch = epoch + 1
            best_metrics = dict(val_metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_rec = {
            "epoch": epoch + 1,
            "tau": round(tau, 4),
            "lr": round(opt.param_groups[0]["lr"], 6),
            "train_loss": round(loss_acc / max(1, n_batches), 4),
            "train_l1": round(l1_acc / max(1, n_batches), 4),
            "train_sec": round(train_sec, 3),
            "val_curve_MAE": val_metrics["curve_MAE"],
            "val_low_mae_1RT": val_metrics["low_mae_1RT"],
            "val_span_ratio_median": val_metrics["span_ratio_median"],
        }
        history.append(ep_rec)

        if (epoch + 1) in (1, 5, 10, 15, 20, 21, 25, args.epochs) or best_epoch == epoch + 1:
            gate_info = ""
            if "gate_achiral_mean" in val_metrics:
                gate_info = (
                    f" gate(a/c)={val_metrics['gate_achiral_mean']:.3f}/"
                    f"{val_metrics['gate_chiral_mean']:.3f}"
                )
            print(
                f"[{model_name}] ep={epoch+1:02d}/{args.epochs} tau={tau:.2f} "
                f"tr_loss={ep_rec['train_loss']:.3f} val_MAE={val_metrics['curve_MAE']:.3f} "
                f"1RT={val_metrics['low_mae_1RT']:.3f} span_med={val_metrics['span_ratio_median']:.3f} "
                f"bias={val_metrics['curve_bias']:+.3f}{gate_info} ({train_sec:.2f}s/ep)",
                flush=True,
            )

    total_wall = time.perf_counter() - t_all
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{model_name}_{args.subset}_s{args.seed}_best.pt"
    torch.save(
        {
            "model_name": model_name,
            "subset": args.subset,
            "seed": args.seed,
            "best_epoch": best_epoch,
            "params": num_params,
            "val_metrics": best_metrics,
            "axis_symmetry": sym_report,
            "model_state_dict": best_state,
        },
        ckpt_path,
    )

    return {
        "model_name": model_name,
        "params": num_params,
        "sec_per_epoch_cpu": round(float(np.mean(epoch_train_times)), 3),
        "total_wall_sec": round(total_wall, 2),
        "best_epoch": best_epoch,
        "checkpoint": str(ckpt_path.relative_to(OUT_DIR)),
        "axis_reversal_symmetry": sym_report,
        "val_best": best_metrics,
        "val_final": history[-1],
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="THEMol 70k backbone smoke/training runner")
    parser.add_argument("--subset", default="train_2k", choices=["train_2k", "train_10k", "train_full"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--models", nargs="+", default=["LegacyAxisGNN", "GrappaGPS"])
    parser.add_argument("--out-json", type=Path, default=OUT_DIR / "05_results_and_figures/step2_to_step4/step2_smoke_2k_s42.json")
    args = parser.parse_args()

    print(f"Loading cache from {CACHE_FILE}...", flush=True)
    t0 = time.perf_counter()
    cache = load_cache(CACHE_FILE)
    print(f"Loaded {len(cache['ids'])} records in {time.perf_counter() - t0:.2f}s (CPU threads={torch.get_num_threads()})", flush=True)

    train_idx = get_train_indices(cache, args.subset)
    val_idx = np.nonzero(cache["split_code"].numpy() == 1)[0]
    print(f"Split sizes: {args.subset}={len(train_idx)}, val={len(val_idx)}", flush=True)

    val_batches = build_val_batches(cache, val_idx, batch_size=args.val_batch_size)
    sym_batch = collate_indices(cache, train_idx[:args.batch_size], need_spd=True)

    results = {
        "config": {
            "subset": args.subset,
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "rt_kj_threshold": round(RT_KJ, 6),
            "device": "cpu",
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
        "models": {},
    }

    for name in args.models:
        print(f"\n=== Training {name} on {args.subset} ({args.epochs} epochs, seed={args.seed}) ===", flush=True)
        res = train_one_model(name, cache, train_idx, val_batches, sym_batch, args)
        results["models"][name] = res

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved comparison results to {args.out_json}", flush=True)

    # Print clean summary table
    summary_view = {
        name: {
            "params": r["params"],
            "sec_per_epoch_cpu": r["sec_per_epoch_cpu"],
            "best_epoch": r["best_epoch"],
            "axis_rev_max_pred_err": r["axis_reversal_symmetry"]["max_pred_err"],
            **r["val_best"],
        }
        for name, r in results["models"].items()
    }
    print("\n=== STEP 2 SMOKE COMPARISON SUMMARY (VAL, n=7016) ===", flush=True)
    print(json.dumps(summary_view, indent=2), flush=True)


if __name__ == "__main__":
    main()
