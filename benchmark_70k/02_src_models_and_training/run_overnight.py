#!/usr/bin/env python3
"""Overnight automated experiment orchestrator for THEMol 70k (Step 3).

Strict redlines enforced:
- Read-only usage of benchmark_70k/01_data_and_cache/cache/core_2d/themol_70k_features.pt and split CSV.
- NEVER evaluates or selects on test split (split_code == 2); val (split_code == 1) only.
- 6 automatic circuit breakers with immediate safe halt + MORNING_REPORT.md generation.
- Per-task checkpointing and JSON caching for full resume support.
- --smoke-test mode verifies the full pipeline end-to-end in <1 minute into an
  isolated smoke directory without polluting formal overnight checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from heads import (
    HEAD_NAMES,
    count_trainable_params,
    make_head,
    verify_head_parameter_alignment,
    verify_qfh_spectrum_and_gradients,
)
from models import align_zero_gauge
from train_backbone import (
    CACHE_FILE,
    OUT_DIR,
    RT_KJ,
    build_val_batches,
    collate_indices,
    compute_composite_loss,
    evaluate as evaluate_backbone,
    get_train_indices,
    load_cache,
    make_model,
    seed_everything,
    verify_axis_symmetry,
)

SPLIT_CSV = OUT_DIR / "01_data_and_cache" / "splits" / "themol_70k_scaffold_splits_v2.csv"
STEP2_JSON = OUT_DIR / "05_results_and_figures" / "step2_to_step4" / "step2_smoke_2k_s42.json"
REPORT_MD = OUT_DIR.parent / "manuscript" / "reports" / "milestone_reports" / "MORNING_REPORT.md"
SUMMARY_JSON = OUT_DIR / "05_results_and_figures" / "step2_to_step4" / "overnight_summary.json"


class CircuitBreakerTripped(Exception):
    """Raised whenever one of the 6 safety/scientific circuit breakers trips."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def now_iso() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def check_disk_gb(min_gb: float = 2.0) -> float:
    free_gb = shutil.disk_usage(OUT_DIR).free / (1024.0 ** 3)
    if free_gb < min_gb:
        raise CircuitBreakerTripped(
            "LOW_DISK",
            f"Free disk space {free_gb:.2f} GB < required {min_gb:.2f} GB.",
        )
    return free_gb


def check_time_limit(t_start: float, max_hours: float) -> float:
    elapsed_h = (time.perf_counter() - t_start) / 3600.0
    if elapsed_h >= max_hours:
        raise CircuitBreakerTripped(
            "TIME_LIMIT",
            f"Elapsed time {elapsed_h:.3f}h reached --max-hours {max_hours:.2f}h.",
        )
    return max_hours - elapsed_h


def assert_finite_tensor(t: torch.Tensor, label: str) -> None:
    if not torch.isfinite(t).all():
        raise CircuitBreakerTripped("NAN_INF", f"Non-finite (NaN/Inf) detected in {label}.")


def assert_finite_scalar(val: float, label: str) -> None:
    if not math.isfinite(val):
        raise CircuitBreakerTripped("NAN_INF", f"Non-finite scalar ({val}) detected in {label}.")


def load_val_scaffold_groups(cache: Dict[str, torch.Tensor], val_idx: np.ndarray) -> np.ndarray:
    """Load integer-encoded scaffold group_key for val scans, strictly verifying id alignment."""
    ids_cache = cache["ids"].numpy()
    split_cache = cache["split_code"].numpy()
    assert bool((split_cache[val_idx] == 1).all()), "SEAL BREACH: non-val index found in val_idx!"

    csv_ids = []
    csv_groups = []
    with SPLIT_CSV.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            csv_ids.append(int(r["id"]))
            csv_groups.append(r["group_key"])

    csv_ids_arr = np.asarray(csv_ids, dtype=np.int64)
    assert np.array_equal(ids_cache, csv_ids_arr), "Cache IDs do not match scaffold split CSV!"

    val_group_strs = [csv_groups[i] for i in val_idx.tolist()]
    uniq = {g: idx for idx, g in enumerate(sorted(set(val_group_strs)))}
    return np.asarray([uniq[g] for g in val_group_strs], dtype=np.int64)


def paired_group_bootstrap(
    scan_mae_a: np.ndarray,
    scan_mae_b: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired scaffold-group bootstrap for mean(MAE_A - MAE_B) over val scans."""
    diff = (scan_mae_a - scan_mae_b).astype(np.float64)
    n_groups = int(group_ids.max()) + 1
    grp_sum = np.bincount(group_ids, weights=diff, minlength=n_groups)
    grp_cnt = np.bincount(group_ids, minlength=n_groups).astype(np.float64)

    obs_diff = float(diff.mean())
    rng = np.random.default_rng(seed)
    chunk = min(500, n_boot)
    samples = []
    rem = n_boot
    while rem > 0:
        k = min(chunk, rem)
        draw = rng.integers(0, n_groups, size=(k, n_groups))
        num = grp_sum[draw].sum(axis=1)
        den = grp_cnt[draw].sum(axis=1)
        samples.append(num / den)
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


def compute_head_loss(
    out: Dict[str, torch.Tensor],
    targets_kj: torch.Tensor,
    angle_order: torch.Tensor,
    chiral_flag: torch.Tensor,
    tau: float,
    achiral_gate_l1: float = 0.05,
) -> torch.Tensor:
    pred_raw = out["pred_raw"]
    assert_finite_tensor(pred_raw, "head.pred_raw")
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
    gate = out["gate"]
    if gate is not None and achiral_gate_l1 > 0.0:
        achiral = chiral_flag.squeeze(-1) < 0.5
        if achiral.any():
            total = total + achiral_gate_l1 * gate[achiral].abs().mean()
    assert_finite_tensor(total, "head.loss")
    return total


@torch.no_grad()
def evaluate_head_full(
    head: nn.Module,
    z_val: torch.Tensor,
    chiral_val: torch.Tensor,
    angles_val: torch.Tensor,
    targets_val: torch.Tensor,
    pilot_val: torch.Tensor,
    batch_size: int = 256,
) -> Tuple[Dict[str, float], np.ndarray]:
    head.eval()
    preds, gates = [], []
    n = z_val.shape[0]
    for s in range(0, n, batch_size):
        out = head(z_val[s : s + batch_size], chiral_val[s : s + batch_size], angles_val[s : s + batch_size])
        assert_finite_tensor(out["pred_raw"], "val.head.pred_raw")
        preds.append(align_zero_gauge(out["pred_raw"], tau=0.0))
        if out["gate"] is not None:
            gates.append(out["gate"].squeeze(-1))

    pred = torch.cat(preds, dim=0)
    diff = pred - targets_val
    abs_err = diff.abs()
    scan_mae = abs_err.mean(dim=-1).cpu().numpy().astype(np.float32)

    chiral_mask = chiral_val.squeeze(-1) >= 0.5
    achiral_mask = ~chiral_mask
    low_mask = targets_val <= RT_KJ

    pred_span = pred.amax(dim=-1) - pred.amin(dim=-1)
    targ_span = targets_val.amax(dim=-1) - targets_val.amin(dim=-1)
    valid_span = targ_span > 1e-3
    ratios = pred_span[valid_span] / targ_span[valid_span]

    metrics: Dict[str, float] = {
        "curve_MAE": round(float(abs_err.mean().item()), 4),
        "curve_RMSE": round(float(torch.sqrt(diff.square().mean()).item()), 4),
        "low_mae_1RT": round(float(abs_err[low_mask].mean().item()), 4),
        "span_ratio_mean": round(float(ratios.mean().item()), 4),
        "span_ratio_median": round(float(ratios.median().item()), 4),
        "curve_bias": round(float(diff.mean().item()), 4),
        "achiral_MAE": round(float(abs_err[achiral_mask].mean().item()), 4),
        "chiral_MAE": round(float(abs_err[chiral_mask].mean().item()), 4),
        "cross_shard_pilot_MAE": round(float(abs_err[pilot_val].mean().item()), 4),
    }
    if gates:
        g_all = torch.cat(gates, dim=0)
        metrics["gate_achiral_mean"] = round(float(g_all[achiral_mask].mean().item()), 4)
        metrics["gate_chiral_mean"] = round(float(g_all[chiral_mask].mean().item()), 4)
    assert_finite_scalar(metrics["curve_MAE"], "head.val.curve_MAE")
    return metrics, scan_mae


@torch.no_grad()
def extract_zm_dataset(
    backbone: nn.Module,
    cache: Dict[str, torch.Tensor],
    indices: np.ndarray,
    batch_size: int = 128,
) -> torch.Tensor:
    backbone.eval()
    zs = []
    for s in range(0, len(indices), batch_size):
        b = collate_indices(cache, indices[s : s + batch_size], need_spd=True)
        out = backbone(b)
        z = out["z_m"].detach().cpu()
        assert_finite_tensor(z, "extracted_z_m")
        zs.append(z)
    return torch.cat(zs, dim=0)


class OvernightRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.smoke = bool(args.smoke_test)
        self.t_start = time.perf_counter()
        self.started_at = now_iso()
        self.consecutive_errors = 0
        self.breaker: Optional[Dict[str, str]] = None

        if self.smoke:
            self.work_dir = OUT_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "smoke_step3"
            self.ckpt_dir = self.work_dir / "checkpoints"
            self.runs_dir = self.work_dir / "runs"
            self.zm_dir = self.work_dir / "z_cache"
            if self.work_dir.exists():
                shutil.rmtree(self.work_dir)
        else:
            self.work_dir = OUT_DIR / "05_results_and_figures" / "step2_to_step4"
            self.ckpt_dir = OUT_DIR / "04_checkpoints" / "V1_2D"
            self.runs_dir = self.work_dir / "step3_runs"
            self.zm_dir = OUT_DIR / "01_data_and_cache" / "cache" / "z_cache_step3"

        self.head_dir = self.ckpt_dir if self.smoke else OUT_DIR / "04_checkpoints/V1_QFH_and_Heads"
        for d in (self.work_dir, self.head_dir, self.ckpt_dir, self.runs_dir, self.zm_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.log_path = self.work_dir / "overnight.log"

        self.state: Dict[str, Any] = {
            "mode": "SMOKE_TEST" if self.smoke else "OVERNIGHT_FORMAL",
            "started_at": self.started_at,
            "finished_at": None,
            "elapsed_hours": 0.0,
            "max_hours": args.max_hours,
            "test_split_sealed": True,
            "preflight": {},
            "stages": {
                "Stage_A": {"status": "PENDING", "tasks": {}},
                "Stage_B": {"status": "PENDING", "tasks": {}},
                "Stage_C": {"status": "PENDING", "scales": {}},
                "Stage_D": {"status": "PENDING", "backbone": None, "heads": None},
            },
            "breaker_tripped": None,
            "errors": [],
        }

    def log(self, msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _run_guarded(self, task_id: str, fn):
        check_disk_gb(2.0)
        check_time_limit(self.t_start, self.args.max_hours)
        try:
            res = fn()
            self.consecutive_errors = 0
            return res
        except CircuitBreakerTripped:
            raise
        except Exception as exc:
            self.consecutive_errors += 1
            tb = traceback.format_exc()
            self.log(f"[ERROR #{self.consecutive_errors}] Task {task_id} failed: {exc}\n{tb}")
            self.state["errors"].append({"task": task_id, "error": str(exc), "time": now_iso()})
            if self.consecutive_errors >= 2:
                raise CircuitBreakerTripped(
                    "CONSECUTIVE_EXCEPTIONS",
                    f"2 consecutive unhandled task exceptions (latest: {task_id}: {exc}).",
                )
            return None

    def _import_step2_if_available(self, model_name: str, subset: str, seed: int) -> Optional[Dict]:
        if self.smoke or subset != "train_2k" or seed != 42:
            return None
        ckpt = self.ckpt_dir / f"{model_name}_{subset}_s{seed}_best.pt"
        if not (ckpt.is_file() and STEP2_JSON.is_file()):
            return None
        data = json.loads(STEP2_JSON.read_text(encoding="utf-8"))
        if model_name not in data.get("models", {}):
            return None
        rec = data["models"][model_name]
        # Verify axis symmetry of imported checkpoint <= 1e-4
        sym_err = float(rec.get("axis_reversal_symmetry", {}).get("max_pred_err", 0.0))
        if sym_err > 1e-4:
            raise CircuitBreakerTripped(
                "PARAM_OR_SYMMETRY",
                f"Imported {model_name} s42 axis symmetry error {sym_err:.2e} > 1e-4",
            )
        self.log(
            f"[RESUME-STEP2] Reusing {model_name} {subset} s{seed}: "
            f"val_MAE={rec['val_best']['curve_MAE']:.4f}, ckpt={ckpt.name}"
        )
        return {
            "model_name": model_name,
            "subset": subset,
            "seed": seed,
            "params": rec["params"],
            "sec_per_epoch_cpu": rec["sec_per_epoch_cpu"],
            "best_epoch": rec["best_epoch"],
            "axis_rev_max_err": sym_err,
            "checkpoint": str(ckpt),
            "val_best": rec["val_best"],
            "reused_from": "step2_smoke_2k_s42.json",
        }

    def run_backbone_task(
        self,
        cache: Dict[str, torch.Tensor],
        val_batches: List[Dict[str, torch.Tensor]],
        sym_batch: Dict[str, torch.Tensor],
        model_name: str,
        subset: str,
        seed: int,
        epochs: int,
        eval_every: int,
        batch_size: int,
    ) -> Dict[str, Any]:
        task_key = f"{model_name}_{subset}_s{seed}"
        res_json = self.runs_dir / f"backbone_{task_key}.json"
        ckpt_path = self.ckpt_dir / f"{task_key}_best.pt"

        # Reuse Step 2 s42 result if available
        imported = self._import_step2_if_available(model_name, subset, seed)
        if imported is not None:
            res_json.write_text(json.dumps(imported, indent=2) + "\n", encoding="utf-8")
            return imported

        # Resume from completed overnight JSON + checkpoint
        if res_json.is_file() and ckpt_path.is_file():
            loaded = json.loads(res_json.read_text(encoding="utf-8"))
            self.log(f"[RESUME] Skipping completed {task_key} (val_MAE={loaded['val_best']['curve_MAE']:.4f})")
            return loaded

        train_idx = get_train_indices(cache, subset)
        assert bool((cache["split_code"][train_idx] == 0).all()), "SEAL BREACH: non-train index!"
        if self.smoke:
            epochs = 2
            eval_every = 1
            max_batches = 2
            use_val_batches = self.smoke_val_batches
        else:
            max_batches = None
            use_val_batches = val_batches

        seed_everything(seed)
        model = make_model(model_name)
        num_params = count_trainable_params(model)

        try:
            sym_rep = verify_axis_symmetry(model, sym_batch, task_key)
        except AssertionError as e:
            raise CircuitBreakerTripped("PARAM_OR_SYMMETRY", str(e))
        sym_max = max(sym_rep.values())
        if sym_max > 1e-4:
            raise CircuitBreakerTripped(
                "PARAM_OR_SYMMETRY",
                f"{task_key} axis-reversal error {sym_max:.2e} > 1e-4",
            )

        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        need_spd = model_name == "GrappaGPS"
        anneal_epochs = max(1, int(round(0.7 * epochs)))

        best_mae = float("inf")
        best_epoch = -1
        best_metrics = None
        best_state = None
        ep_times: List[float] = []
        rng = np.random.default_rng(seed)

        self.log(
            f"[START] {task_key}: n_train={len(train_idx)}, epochs={epochs}, "
            f"bs={batch_size}, eval_every={eval_every}, params={num_params}"
        )

        for epoch in range(epochs):
            check_time_limit(self.t_start, self.args.max_hours)
            check_disk_gb(2.0)

            tau = max(0.0, 1.0 - epoch / anneal_epochs) if epoch < anneal_epochs else 0.0
            model.train()
            perm = rng.permutation(train_idx)

            t0 = time.perf_counter()
            loss_sum = 0.0
            n_b = 0
            for start in range(0, len(perm), batch_size):
                if max_batches is not None and n_b >= max_batches:
                    break
                batch = collate_indices(cache, perm[start : start + batch_size], need_spd=need_spd)
                opt.zero_grad(set_to_none=True)
                out = model(batch)
                assert_finite_tensor(out["pred_raw"], f"{task_key}.ep{epoch+1}.pred_raw")
                loss, parts = compute_composite_loss(out, batch, tau=tau, achiral_gate_l1=0.05)
                assert_finite_tensor(loss, f"{task_key}.ep{epoch+1}.loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                loss_sum += parts["total"]
                n_b += 1

            sched.step()
            ep_sec = time.perf_counter() - t0
            ep_times.append(ep_sec)

            do_eval = ((epoch + 1) % eval_every == 0) or (epoch + 1 == epochs)
            if do_eval:
                val_m = evaluate_backbone(model, use_val_batches)
                assert_finite_scalar(val_m["curve_MAE"], f"{task_key}.ep{epoch+1}.val_MAE")
                assert_finite_scalar(val_m["curve_RMSE"], f"{task_key}.ep{epoch+1}.val_RMSE")

                # Breaker 4a: Val collapse after epoch >= 5
                if (epoch + 1) >= 5 and val_m["curve_MAE"] > 15.0:
                    raise CircuitBreakerTripped(
                        "VAL_COLLAPSE",
                        f"{task_key} epoch {epoch+1}: val curve_MAE={val_m['curve_MAE']:.4f} > 15.0 kJ/mol",
                    )

                if val_m["curve_MAE"] < best_mae:
                    best_mae = val_m["curve_MAE"]
                    best_epoch = epoch + 1
                    best_metrics = dict(val_m)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                self.log(
                    f"  [{task_key}] ep={epoch+1:02d}/{epochs} tau={tau:.2f} "
                    f"tr_loss={loss_sum/max(1,n_b):.3f} val_MAE={val_m['curve_MAE']:.4f} "
                    f"1RT={val_m['low_mae_1RT']:.4f} span_med={val_m['span_ratio_median']:.3f} "
                    f"bias={val_m['curve_bias']:+.3f} ({ep_sec:.2f}s/ep)"
                )

        check_disk_gb(2.0)
        torch.save(
            {
                "model_name": model_name,
                "subset": subset,
                "seed": seed,
                "best_epoch": best_epoch,
                "params": num_params,
                "val_metrics": best_metrics,
                "axis_symmetry": sym_rep,
                "model_state_dict": best_state,
            },
            ckpt_path,
        )
        rec = {
            "model_name": model_name,
            "subset": subset,
            "seed": seed,
            "params": num_params,
            "sec_per_epoch_cpu": round(float(np.mean(ep_times)), 3),
            "best_epoch": best_epoch,
            "axis_rev_max_err": float(sym_max),
            "checkpoint": str(ckpt_path),
            "val_best": best_metrics,
        }
        res_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        return rec

    def check_10k_vs_2k_regression(
        self, model_name: str, mae_10k: float, ref_2k_maes: Sequence[float]
    ) -> None:
        if self.smoke or not ref_2k_maes:
            return
        ref_mean = float(np.mean(ref_2k_maes))
        if mae_10k - ref_mean > 1.0:
            raise CircuitBreakerTripped(
                "SCALING_REGRESSION",
                f"{model_name} 10k val_MAE={mae_10k:.4f} regressed > 1.0 kJ/mol vs 2k mean={ref_mean:.4f}",
            )

    def get_or_extract_zm(
        self,
        cache: Dict[str, torch.Tensor],
        subset: str,
        seed: int,
        val_idx: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        zm_file = self.zm_dir / f"GrappaGPS_{subset}_s{seed}_zm.pt"
        if zm_file.is_file():
            return torch.load(zm_file, map_location="cpu", weights_only=True)

        ckpt_path = self.ckpt_dir / f"GrappaGPS_{subset}_s{seed}_best.pt"
        assert ckpt_path.is_file(), f"Missing GrappaGPS checkpoint: {ckpt_path}"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = make_model("GrappaGPS")
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        train_idx = get_train_indices(cache, subset)
        assert bool((cache["split_code"][train_idx] == 0).all()), "SEAL BREACH: non-train!"
        assert bool((cache["split_code"][val_idx] == 1).all()), "SEAL BREACH: non-val!"

        if self.smoke:
            train_idx = train_idx[:256]
            use_val_idx = self.smoke_val_idx
        else:
            use_val_idx = val_idx

        t0 = time.perf_counter()
        z_train = extract_zm_dataset(model, cache, train_idx, batch_size=128)
        z_val = extract_zm_dataset(model, cache, use_val_idx, batch_size=128)
        payload = {
            "train_idx": torch.from_numpy(train_idx),
            "val_idx": torch.from_numpy(use_val_idx),
            "z_train": z_train,
            "z_val": z_val,
        }
        check_disk_gb(2.0)
        torch.save(payload, zm_file)
        self.log(
            f"[ZM-CACHE] Extracted GrappaGPS_{subset}_s{seed}: "
            f"z_train={tuple(z_train.shape)}, z_val={tuple(z_val.shape)} in {time.perf_counter()-t0:.1f}s"
        )
        return payload

    def run_single_head(
        self,
        cache: Dict[str, torch.Tensor],
        zm_data: Dict[str, torch.Tensor],
        subset: str,
        seed: int,
        head_name: str,
        arm_label: str,
        epochs: int = 60,
        batch_size: int = 128,
        warm_init_ckpt: Optional[Path] = None,
    ) -> Dict[str, Any]:
        task_key = f"{arm_label}_{subset}_s{seed}"
        res_json = self.runs_dir / f"head_{task_key}.json"
        ckpt_path = self.head_dir / f"head_{task_key}_best.pt"
        mae_npy = self.runs_dir / f"head_{task_key}_val_scan_mae.npy"

        if res_json.is_file() and ckpt_path.is_file() and mae_npy.is_file():
            loaded = json.loads(res_json.read_text(encoding="utf-8"))
            self.log(f"[RESUME] Skipping head {task_key} (val_MAE={loaded['val_best']['curve_MAE']:.4f})")
            return loaded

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

        if self.smoke:
            epochs = 2
            max_batches = 2
        else:
            max_batches = None

        seed_everything(seed)
        head = make_head(head_name, latent_dim=32)
        if warm_init_ckpt is not None and warm_init_ckpt.is_file():
            warm_sd = torch.load(warm_init_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
            head.load_state_dict(warm_sd)

        num_params = count_trainable_params(head)
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        anneal_epochs = max(1, int(round(0.7 * epochs)))

        best_mae = float("inf")
        best_epoch = -1
        best_metrics = None
        best_scan_mae = None
        best_state = None
        rng = np.random.default_rng(seed + 1000)

        t_start_head = time.perf_counter()
        n_tr = z_tr.shape[0]
        eval_every = 1 if self.smoke else 5

        for epoch in range(epochs):
            check_time_limit(self.t_start, self.args.max_hours)
            tau = max(0.0, 1.0 - epoch / anneal_epochs) if epoch < anneal_epochs else 0.0
            head.train()
            perm = torch.from_numpy(rng.permutation(n_tr))
            n_b = 0
            for s in range(0, n_tr, batch_size):
                if max_batches is not None and n_b >= max_batches:
                    break
                bi = perm[s : s + batch_size]
                opt.zero_grad(set_to_none=True)
                out = head(z_tr[bi], ch_tr[bi], ang_tr[bi])
                loss = compute_head_loss(out, tgt_tr[bi], ord_tr[bi], ch_tr[bi], tau=tau, achiral_gate_l1=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0)
                opt.step()
                n_b += 1
            sched.step()

            if ((epoch + 1) % eval_every == 0) or (epoch + 1 == epochs):
                val_m, scan_mae = evaluate_head_full(head, z_va, ch_va, ang_va, tgt_va, pil_va)
                if (epoch + 1) >= 5 and val_m["curve_MAE"] > 15.0:
                    raise CircuitBreakerTripped(
                        "VAL_COLLAPSE",
                        f"Head {task_key} epoch {epoch+1}: val curve_MAE={val_m['curve_MAE']:.4f} > 15.0",
                    )
                if val_m["curve_MAE"] < best_mae:
                    best_mae = val_m["curve_MAE"]
                    best_epoch = epoch + 1
                    best_metrics = dict(val_m)
                    best_scan_mae = scan_mae.copy()
                    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        wall_sec = time.perf_counter() - t_start_head
        check_disk_gb(2.0)
        torch.save(
            {
                "head_name": head_name,
                "arm_label": arm_label,
                "subset": subset,
                "seed": seed,
                "params": num_params,
                "best_epoch": best_epoch,
                "warm_init": str(warm_init_ckpt) if warm_init_ckpt is not None else None,
                "val_metrics": best_metrics,
                "model_state_dict": best_state,
            },
            ckpt_path,
        )
        np.save(mae_npy, best_scan_mae)
        rec = {
            "head_name": head_name,
            "arm_label": arm_label,
            "subset": subset,
            "seed": seed,
            "params": num_params,
            "best_epoch": best_epoch,
            "train_wall_sec": round(wall_sec, 2),
            "warm_init": warm_init_ckpt is not None,
            "val_best": best_metrics,
            "scan_mae_npy": str(mae_npy),
            "checkpoint": str(ckpt_path),
        }
        res_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        self.log(
            f"  [HEAD {task_key}] params={num_params} best_ep={best_epoch:02d} "
            f"val_MAE={best_metrics['curve_MAE']:.4f} 1RT={best_metrics['low_mae_1RT']:.4f} "
            f"span_med={best_metrics['span_ratio_median']:.3f} ({wall_sec:.1f}s)"
        )
        return rec

    def run_head_showdown_for_scale(
        self,
        cache: Dict[str, torch.Tensor],
        val_idx: np.ndarray,
        val_groups: np.ndarray,
        subset: str,
        seeds: Sequence[int],
        batch_size: int = 128,
        include_qfh_warm_from: Optional[str] = None,
    ) -> Dict[str, Any]:
        arms: List[Tuple[str, str, Optional[str]]] = [(h, h, None) for h in HEAD_NAMES]
        if include_qfh_warm_from is not None:
            arms.append(("SymPhysQFHHead", f"SymPhysQFHHead_warm_{include_qfh_warm_from}", include_qfh_warm_from))

        per_arm: Dict[str, List[Dict[str, Any]]] = {arm_label: [] for _, arm_label, _ in arms}
        per_arm_scan_maes: Dict[str, List[np.ndarray]] = {arm_label: [] for _, arm_label, _ in arms}

        for seed in seeds:
            zm_data = self._run_guarded(
                f"zm_{subset}_s{seed}",
                lambda s=seed: self.get_or_extract_zm(cache, subset, s, val_idx),
            )
            if zm_data is None:
                continue
            for head_name, arm_label, warm_src in arms:
                warm_ckpt = None
                if warm_src is not None:
                    cand = self.head_dir / f"head_SymPhysQFHHead_{warm_src}_s{seed}_best.pt"
                    if cand.is_file():
                        warm_ckpt = cand
                rec = self._run_guarded(
                    f"head_{arm_label}_{subset}_s{seed}",
                    lambda hn=head_name, al=arm_label, s=seed, zd=zm_data, wc=warm_ckpt: self.run_single_head(
                        cache,
                        zd,
                        subset=subset,
                        seed=s,
                        head_name=hn,
                        arm_label=al,
                        epochs=60,
                        batch_size=batch_size,
                        warm_init_ckpt=wc,
                    ),
                )
                if rec is not None:
                    per_arm[arm_label].append(rec)
                    per_arm_scan_maes[arm_label].append(np.load(rec["scan_mae_npy"]))

        # Aggregate mean ± std across seeds
        summary_arms = {}
        avg_scan_mae = {}
        for _, arm_label, _ in arms:
            recs = per_arm[arm_label]
            if not recs:
                continue
            maes = [r["val_best"]["curve_MAE"] for r in recs]
            rmses = [r["val_best"]["curve_RMSE"] for r in recs]
            rt1s = [r["val_best"]["low_mae_1RT"] for r in recs]
            smeds = [r["val_best"]["span_ratio_median"] for r in recs]
            biases = [r["val_best"]["curve_bias"] for r in recs]
            ach = [r["val_best"]["achiral_MAE"] for r in recs]
            chi = [r["val_best"]["chiral_MAE"] for r in recs]
            pil = [r["val_best"]["cross_shard_pilot_MAE"] for r in recs]
            secs = [r["train_wall_sec"] for r in recs]
            summary_arms[arm_label] = {
                "params": recs[0]["params"],
                "n_seeds": len(recs),
                "curve_MAE_mean": round(float(np.mean(maes)), 4),
                "curve_MAE_std": round(float(np.std(maes)), 4),
                "curve_RMSE_mean": round(float(np.mean(rmses)), 4),
                "low_mae_1RT_mean": round(float(np.mean(rt1s)), 4),
                "span_ratio_median_mean": round(float(np.mean(smeds)), 4),
                "curve_bias_mean": round(float(np.mean(biases)), 4),
                "achiral_MAE_mean": round(float(np.mean(ach)), 4),
                "chiral_MAE_mean": round(float(np.mean(chi)), 4),
                "cross_shard_pilot_MAE_mean": round(float(np.mean(pil)), 4),
                "wall_sec_mean": round(float(np.mean(secs)), 2),
                "per_seed": recs,
            }
            avg_scan_mae[arm_label] = np.mean(np.stack(per_arm_scan_maes[arm_label], axis=0), axis=0)

        # Paired scaffold-group bootstrap (5,000 draws in formal mode; 200 in smoke mode)
        n_boot = 200 if self.smoke else 5000
        use_groups = self.smoke_val_groups if self.smoke else val_groups

        pairs = [
            ("OutputFastKANHead", "FourierMLPHead"),
            ("ImplicitPeriodicFiLMHead", "FourierMLPHead"),
            ("SymPhysQFHHead", "FourierMLPHead"),
            ("LatentZ4Head", "FourierMLPHead"),
            ("SymPhysQFHHead", "ImplicitPeriodicFiLMHead"),
            ("SymPhysQFHHead", "OutputFastKANHead"),
            ("SymPhysQFHHead", "LatentZ4Head"),
        ]
        if include_qfh_warm_from is not None:
            wname = f"SymPhysQFHHead_warm_{include_qfh_warm_from}"
            pairs.extend([
                (wname, "SymPhysQFHHead"),
                (wname, "FourierMLPHead"),
                (wname, "ImplicitPeriodicFiLMHead"),
            ])

        boot_results = {}
        for a, b in pairs:
            if a in avg_scan_mae and b in avg_scan_mae:
                boot_results[f"{a}_minus_{b}"] = paired_group_bootstrap(
                    avg_scan_mae[a], avg_scan_mae[b], use_groups, n_boot=n_boot, seed=42
                )

        return {"arms": summary_arms, "paired_bootstrap": boot_results}

    def run_all(self) -> None:
        try:
            # --- PREFLIGHT ---
            free_gb = check_disk_gb(2.0)
            self.log(
                f"=== STARTING {self.state['mode']} (max_hours={self.args.max_hours}, "
                f"free_disk={free_gb:.1f} GB, cpu_threads={torch.get_num_threads()}) ==="
            )
            try:
                head_params = verify_head_parameter_alignment(max_diff=16, min_params=1000, max_params=1400)
                qfh_diag = verify_qfh_spectrum_and_gradients(seed=42)
            except AssertionError as e:
                raise CircuitBreakerTripped("PARAM_OR_SYMMETRY", str(e))

            self.state["preflight"] = {
                "free_disk_gb": round(free_gb, 2),
                "head_params": head_params,
                "head_param_spread": max(head_params.values()) - min(head_params.values()),
                "qfh_spectrum_and_grads": qfh_diag,
                "cpu_threads": torch.get_num_threads(),
                "torch_version": torch.__version__,
            }
            self.log(f"[PREFLIGHT OK] head_params={head_params} (spread={self.state['preflight']['head_param_spread']})")
            self.log(f"[PREFLIGHT OK] qfh_diag={qfh_diag}")

            cache = load_cache(CACHE_FILE)
            val_idx = np.nonzero(cache["split_code"].numpy() == 1)[0]
            assert len(val_idx) == 7016 and bool((cache["split_code"][val_idx] == 1).all())
            val_groups = load_val_scaffold_groups(cache, val_idx)
            val_batches = build_val_batches(cache, val_idx, batch_size=128)
            if self.smoke:
                # Stratified smoke val subset (strictly within split_code==1) covering pilot/chiral/achiral
                val_pos = np.arange(len(val_idx))
                pil_pos = val_pos[cache["pilot_flag"][val_idx].numpy() == 1][:40]
                chi_pos = val_pos[cache["meta"][val_idx, 1].numpy() >= 0.5][:110]
                ach_pos = val_pos[cache["meta"][val_idx, 1].numpy() < 0.5][:110]
                smoke_pos = np.unique(np.concatenate([pil_pos, chi_pos, ach_pos]))
                self.smoke_val_idx = val_idx[smoke_pos]
                _, self.smoke_val_groups = np.unique(val_groups[smoke_pos], return_inverse=True)
                self.smoke_val_batches = [collate_indices(cache, self.smoke_val_idx, need_spd=True)]
            sym_idx = get_train_indices(cache, "train_2k")[:64]
            sym_batch = collate_indices(cache, sym_idx, need_spd=True)

            # --- STAGE A ---
            self.log("\n=== STAGE A: GrappaGPS train_2k (s42/43/44) + LegacyAxisGNN train_10k (s42/43/44) ===")
            self.state["stages"]["Stage_A"]["status"] = "RUNNING"
            stage_a_tasks = self.state["stages"]["Stage_A"]["tasks"]

            # Ensure LegacyAxisGNN s42 2k reference is recorded if available
            leg_2k_s42 = self._import_step2_if_available("LegacyAxisGNN", "train_2k", 42)
            leg_2k_maes = [leg_2k_s42["val_best"]["curve_MAE"]] if leg_2k_s42 else []

            # GrappaGPS train_2k: s42 (reuse from Step 2 in formal mode), s43, s44
            gps_2k_maes: List[float] = []
            for seed in (42, 43, 44):
                rec = self._run_guarded(
                    f"GrappaGPS_train_2k_s{seed}",
                    lambda s=seed: self.run_backbone_task(
                        cache, val_batches, sym_batch, "GrappaGPS", "train_2k", s,
                        epochs=30, eval_every=5, batch_size=64,
                    ),
                )
                if rec is not None:
                    stage_a_tasks[f"GrappaGPS_train_2k_s{seed}"] = rec
                    gps_2k_maes.append(rec["val_best"]["curve_MAE"])

            # LegacyAxisGNN train_10k: s42, s43, s44
            for seed in (42, 43, 44):
                rec = self._run_guarded(
                    f"LegacyAxisGNN_train_10k_s{seed}",
                    lambda s=seed: self.run_backbone_task(
                        cache, val_batches, sym_batch, "LegacyAxisGNN", "train_10k", s,
                        epochs=35, eval_every=5, batch_size=64,
                    ),
                )
                if rec is not None:
                    stage_a_tasks[f"LegacyAxisGNN_train_10k_s{seed}"] = rec
                    self.check_10k_vs_2k_regression("LegacyAxisGNN", rec["val_best"]["curve_MAE"], leg_2k_maes)

            self.state["stages"]["Stage_A"]["status"] = "DONE"
            self.save_outputs()

            # --- STAGE B ---
            self.log("\n=== STAGE B: GrappaGPS train_10k (s42/43/44, 35 ep) ===")
            self.state["stages"]["Stage_B"]["status"] = "RUNNING"
            stage_b_tasks = self.state["stages"]["Stage_B"]["tasks"]
            for seed in (42, 43, 44):
                rec = self._run_guarded(
                    f"GrappaGPS_train_10k_s{seed}",
                    lambda s=seed: self.run_backbone_task(
                        cache, val_batches, sym_batch, "GrappaGPS", "train_10k", s,
                        epochs=35, eval_every=5, batch_size=64,
                    ),
                )
                if rec is not None:
                    stage_b_tasks[f"GrappaGPS_train_10k_s{seed}"] = rec
                    self.check_10k_vs_2k_regression("GrappaGPS", rec["val_best"]["curve_MAE"], gps_2k_maes)

            self.state["stages"]["Stage_B"]["status"] = "DONE"
            self.save_outputs()

            # --- STAGE C ---
            self.log("\n=== STAGE C: 5 Parameter-Matched Heads Showdown on train_2k & train_10k (s42/43/44) ===")
            self.state["stages"]["Stage_C"]["status"] = "RUNNING"
            self.state["stages"]["Stage_C"]["scales"]["train_2k"] = self.run_head_showdown_for_scale(
                cache, val_idx, val_groups, subset="train_2k", seeds=(42, 43, 44),
                batch_size=128, include_qfh_warm_from=None,
            )
            self.save_outputs()
            self.state["stages"]["Stage_C"]["scales"]["train_10k"] = self.run_head_showdown_for_scale(
                cache, val_idx, val_groups, subset="train_10k", seeds=(42, 43, 44),
                batch_size=128, include_qfh_warm_from="train_2k",
            )
            self.state["stages"]["Stage_C"]["status"] = "DONE"
            self.save_outputs()

            # --- STAGE D ---
            rem_h = check_time_limit(self.t_start, self.args.max_hours)
            if self.smoke or rem_h > 2.3:
                self.log(f"\n=== STAGE D: GrappaGPS train_full (56,120, s42, 25 ep) + 5 Heads (rem={rem_h:.2f}h) ===")
                self.state["stages"]["Stage_D"]["status"] = "RUNNING"
                rec_full = self._run_guarded(
                    "GrappaGPS_train_full_s42",
                    lambda: self.run_backbone_task(
                        cache, val_batches, sym_batch, "GrappaGPS", "train_full", 42,
                        epochs=25, eval_every=5, batch_size=128,
                    ),
                )
                self.state["stages"]["Stage_D"]["backbone"] = rec_full
                self.save_outputs()

                if rec_full is not None:
                    self.state["stages"]["Stage_D"]["heads"] = self.run_head_showdown_for_scale(
                        cache, val_idx, val_groups, subset="train_full", seeds=(42,),
                        batch_size=256, include_qfh_warm_from="train_10k",
                    )
                self.state["stages"]["Stage_D"]["status"] = "DONE"
            else:
                self.log(f"\n[SKIP STAGE D] Remaining time {rem_h:.2f}h <= 2.30h threshold.")
                self.state["stages"]["Stage_D"]["status"] = f"SKIPPED_TIME_BUDGET (rem={rem_h:.2f}h)"

        except CircuitBreakerTripped as cb:
            self.breaker = {"code": cb.code, "message": cb.message, "time": now_iso()}
            self.state["breaker_tripped"] = self.breaker
            self.log(f"[CIRCUIT BREAKER TRIPPED] {cb.code}: {cb.message}")
            for st in self.state["stages"].values():
                if st["status"] == "RUNNING":
                    st["status"] = f"HALTED_{cb.code}"
        finally:
            self.state["finished_at"] = now_iso()
            self.state["elapsed_hours"] = round((time.perf_counter() - self.t_start) / 3600.0, 4)
            self.save_outputs()
            self.write_morning_report()
            self.log(
                f"=== FINISHED ({self.state['mode']}, elapsed={self.state['elapsed_hours']*60:.2f} min, "
                f"breaker={self.breaker['code'] if self.breaker else 'NONE'}) ==="
            )

    def save_outputs(self) -> None:
        SUMMARY_JSON.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")

    def write_morning_report(self) -> None:
        lines: List[str] = []
        mode = self.state["mode"]
        lines.append(f"# THEMol 70k Step 3 Morning Report ({mode})")
        lines.append("")
        lines.append(f"- **Started**: `{self.state['started_at']}`")
        lines.append(f"- **Finished**: `{self.state['finished_at']}`")
        lines.append(f"- **Elapsed**: `{self.state['elapsed_hours']*60:.2f} min` (`{self.state['elapsed_hours']:.3f} h` / limit `{self.state['max_hours']} h`)")
        lines.append(f"- **Test Split Sealed**: `{self.state['test_split_sealed']}` (all evaluations strictly on `val`, n=7,016)")
        lines.append(f"- **Circuit Breaker**: `{self.breaker['code'] + ' — ' + self.breaker['message'] if self.breaker else 'NONE (All guardrails green)'}`")
        lines.append("")

        if self.breaker:
            lines.append("> [!WARNING]")
            lines.append(f"> **Circuit Breaker Tripped (`{self.breaker['code']}`)**: {self.breaker['message']}")
            lines.append("")

        # Stage status overview
        lines.append("## Stage Status")
        lines.append("| Stage | Status |")
        lines.append("|---|---|")
        for sname, sdata in self.state["stages"].items():
            lines.append(f"| {sname} | `{sdata['status']}` |")
        lines.append("")

        # Preflight
        pf = self.state.get("preflight", {})
        if pf:
            lines.append("## Preflight & Head Parameter Alignment")
            lines.append(f"- Free disk at start: `{pf.get('free_disk_gb')} GB` | PyTorch `{pf.get('torch_version')}` | CPU threads `{pf.get('cpu_threads')}`")
            hp = pf.get("head_params", {})
            lines.append(f"- Head trainable parameters (spread = `{pf.get('head_param_spread')}` ≤ 16): " +
                         ", ".join(f"`{k}={v}`" for k, v in hp.items()))
            qdiag = pf.get("qfh_spectrum_and_grads", {})
            if qdiag:
                lines.append(
                    f"- `SymPhysQFHHead` FFT spectrum check: `max(k=1..6)={qdiag.get('qfh_fft_max_k1_6')}`, "
                    f"`max(k=7..12)={qdiag.get('qfh_fft_max_k7_12')}` (historical aggregate preflight, see independent K5 spectrum audit)"
                )
            lines.append("")

        # Backbones table (Stage A + Stage B + Stage D)
        bb_rows: List[Dict[str, Any]] = []
        for st_name in ("Stage_A", "Stage_B"):
            bb_rows.extend(self.state["stages"][st_name]["tasks"].values())
        if self.state["stages"]["Stage_D"]["backbone"] is not None:
            bb_rows.append(self.state["stages"]["Stage_D"]["backbone"])

        if bb_rows:
            lines.append("## Backbone Results (`val`, kJ/mol)")
            lines.append("| Model | Subset | Seed | Params | s/ep | Best Ep | Axis Err | `curve_MAE` | `curve_RMSE` | `low_mae_1RT` | `span_med` | `bias` | `achiral` | `chiral` | `pilot` |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in bb_rows:
                v = r["val_best"]
                lines.append(
                    f"| {r['model_name']} | `{r['subset']}` | {r['seed']} | {r['params']:,} | "
                    f"{r['sec_per_epoch_cpu']:.2f} | {r['best_epoch']} | {r['axis_rev_max_err']:.1e} | "
                    f"**{v['curve_MAE']:.4f}** | {v['curve_RMSE']:.4f} | {v['low_mae_1RT']:.4f} | "
                    f"{v['span_ratio_median']:.3f} | {v['curve_bias']:+.3f} | "
                    f"{v['achiral_MAE']:.4f} | {v['chiral_MAE']:.4f} | {v['cross_shard_pilot_MAE']:.4f} |"
                )
            lines.append("")

        # Head showdown tables (Stage C + Stage D)
        head_sections = []
        for sc_name, sc_data in self.state["stages"]["Stage_C"]["scales"].items():
            head_sections.append((f"Stage C — `{sc_name}` (3 seeds)", sc_data))
        if self.state["stages"]["Stage_D"]["heads"] is not None:
            head_sections.append(("Stage D — `train_full` (seed 42)", self.state["stages"]["Stage_D"]["heads"]))

        for title, sc_data in head_sections:
            arms = sc_data.get("arms", {})
            if not arms:
                continue
            lines.append(f"## Parameter-Matched Head Showdown: {title}")
            lines.append("| Head Arm | Params | Seeds | Wall(s) | `curve_MAE` (mean±std) | `RMSE` | `1RT` | `span_med` | `bias` | `achiral` | `chiral` | `pilot` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm_label, a in arms.items():
                lines.append(
                    f"| `{arm_label}` | {a['params']} | {a['n_seeds']} | {a['wall_sec_mean']:.1f} | "
                    f"**{a['curve_MAE_mean']:.4f} ± {a['curve_MAE_std']:.4f}** | {a['curve_RMSE_mean']:.4f} | "
                    f"{a['low_mae_1RT_mean']:.4f} | {a['span_ratio_median_mean']:.3f} | "
                    f"{a['curve_bias_mean']:+.3f} | {a['achiral_MAE_mean']:.4f} | "
                    f"{a['chiral_MAE_mean']:.4f} | {a['cross_shard_pilot_MAE_mean']:.4f} |"
                )
            lines.append("")

            boots = sc_data.get("paired_bootstrap", {})
            if boots:
                lines.append(f"### Paired Scaffold-Group Bootstrap 95% CI ({title})")
                lines.append("| Comparison (`A - B`, negative favors A) | `diff_mean` (kJ/mol) | 95% CI | `P(A < B)` | Groups | Draws |")
                lines.append("|---|---:|---|---:|---:|---:|")
                for cname, b in boots.items():
                    lines.append(
                        f"| `{cname}` | {b['diff_mean']:+.4f} | [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] | "
                        f"{b['prob_a_better']:.4f} | {b['n_groups']} | {b['n_boot']} |"
                    )
                lines.append("")

        if self.state["errors"]:
            lines.append("## Unhandled Errors Encountered")
            for err in self.state["errors"]:
                lines.append(f"- `{err['time']}` `{err['task']}`: {err['error']}")
            lines.append("")

        REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
        REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="THEMol 70k Step 3 overnight experiment runner")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-batch / 2-epoch end-to-end smoke verification (<1 min)")
    parser.add_argument("--max-hours", type=float, default=6.5, help="Maximum wall-clock runtime budget in hours")
    args = parser.parse_args()

    runner = OvernightRunner(args)
    runner.run_all()


if __name__ == "__main__":
    main()
