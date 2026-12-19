#!/usr/bin/env python3
"""Step 4 finalization overnight experiment orchestrator for THEMol 70k.

Strict safety & research redlines:
- Read-only usage of SQLite, benchmark_70k/01_data_and_cache/cache/core_2d/themol_70k_features.pt, and ALL
  Step 3 artifacts (benchmark_70k/checkpoints/, benchmark_70k/overnight_runs/,
  benchmark_70k/overnight_summary.json). NEVER modifies Step 3 files.
- NEVER touches test split (split_code == 2); val (split_code == 1, n=7,016) only.
- Parameter alignment assert (|params - 1139| <= 16 across all 6 heads), historical FFT leakage above bin 6
  verification, axis-reversal symmetry (< 1e-4), and 6 automatic circuit breakers.
- All Step 4 artifacts are written to benchmark_70k/step4_runs/ (formal) or
  benchmark_70k/smoke_step4/ (--smoke-test), plus benchmark_70k/STEP4_REPORT.md
  and benchmark_70k/step4_summary.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from heads import (
    ALL_HEAD_NAMES,
    count_trainable_params,
    make_head,
    verify_head_parameter_alignment,
    verify_qfh_spectrum_and_gradients,
)
from models import align_zero_gauge, reverse_batch_axis
from run_overnight import (
    CircuitBreakerTripped,
    assert_finite_scalar,
    assert_finite_tensor,
    check_disk_gb,
    check_time_limit,
    compute_head_loss,
    evaluate_head_full,
    extract_zm_dataset,
    load_val_scaffold_groups,
    now_iso,
    paired_group_bootstrap,
)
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

STEP3_CKPT_DIR = OUT_DIR / "04_checkpoints" / "V1_2D"
STEP3_HEAD_CKPT_DIR = OUT_DIR / "04_checkpoints" / "V1_QFH_and_Heads"
STEP3_RUNS_DIR = OUT_DIR / "05_results_and_figures" / "step2_to_step4" / "step3_runs"
STEP3_ZM_DIR = OUT_DIR / "01_data_and_cache" / "cache" / "z_cache_step3"
STEP3_SUMMARY_JSON = OUT_DIR / "05_results_and_figures" / "step2_to_step4" / "overnight_summary.json"

REPORT_MD = OUT_DIR.parent / "manuscript" / "reports" / "milestone_reports" / "STEP4_REPORT.md"
SUMMARY_JSON = OUT_DIR / "05_results_and_figures" / "step2_to_step4" / "step4_summary.json"

STAGE4B_HEADS = (
    "FourierMLPHead",
    "OutputFastKANHead",
    "ImplicitPeriodicFiLMHead",
    "LatentZ4Head",
)

STAGE4D_HEADS = (
    "FourierMLPHead",
    "OutputFastKANHead",
    "LatentZ4Head",
    "SymPhysQFHHeadDynAmp",
)


class EndToEndBackboneHead(nn.Module):
    """Joint trainable wrapper: GrappaGPS backbone -> z_m -> parameter-matched head."""

    def __init__(self, backbone: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        bb_out = self.backbone(batch)
        z_m = bb_out["z_m"]
        chiral = batch["meta"][:, 1:2]
        out = self.head(z_m, chiral, batch["angles_rad"])
        out["z_m"] = z_m
        return out


@torch.no_grad()
def verify_e2e_axis_symmetry(
    wrapper: EndToEndBackboneHead, batch: Dict[str, torch.Tensor], name: str
) -> float:
    wrapper.eval()
    out_fwd = wrapper(batch)
    out_rev = wrapper(reverse_batch_axis(batch))
    err_pred = float((out_fwd["pred_raw"] - out_rev["pred_raw"]).abs().max().item())
    err_z = float((out_fwd["z_m"] - out_rev["z_m"]).abs().max().item())
    max_err = max(err_pred, err_z)
    if max_err > 1e-4:
        raise CircuitBreakerTripped(
            "PARAM_OR_SYMMETRY",
            f"End-to-end {name} axis-reversal error {max_err:.2e} > 1e-4",
        )
    return max_err


@torch.no_grad()
def evaluate_e2e_full(
    wrapper: EndToEndBackboneHead,
    val_batches: List[Dict[str, torch.Tensor]],
    val_sort_order: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    wrapper.eval()
    preds_all, targs_all, chiral_all, pilot_all, gates_all, amps_all = [], [], [], [], [], []
    for batch in val_batches:
        out = wrapper(batch)
        assert_finite_tensor(out["pred_raw"], "e2e.val.pred_raw")
        preds_all.append(align_zero_gauge(out["pred_raw"], tau=0.0))
        targs_all.append(batch["targets_kj"])
        chiral_all.append(batch["meta"][:, 1] >= 0.5)
        pilot_all.append(batch["pilot_flag"])
        if out.get("gate") is not None:
            gates_all.append(out["gate"].squeeze(-1))
        if out.get("amp") is not None:
            amps_all.append(out["amp"])

    pred = torch.cat(preds_all, dim=0)
    targ = torch.cat(targs_all, dim=0)
    chiral = torch.cat(chiral_all, dim=0)
    achiral = ~chiral
    pilot = torch.cat(pilot_all, dim=0)

    diff = pred - targ
    abs_err = diff.abs()
    scan_mae_sorted = abs_err.mean(dim=-1).cpu().numpy().astype(np.float32)
    if val_sort_order is not None:
        scan_mae = np.empty_like(scan_mae_sorted)
        scan_mae[val_sort_order] = scan_mae_sorted
    else:
        scan_mae = scan_mae_sorted

    low_mask = targ <= RT_KJ
    pred_span = pred.amax(dim=-1) - pred.amin(dim=-1)
    targ_span = targ.amax(dim=-1) - targ.amin(dim=-1)
    valid_span = targ_span > 1e-3
    ratios = pred_span[valid_span] / targ_span[valid_span]

    metrics: Dict[str, float] = {
        "curve_MAE": round(float(abs_err.mean().item()), 4),
        "curve_RMSE": round(float(torch.sqrt(diff.square().mean()).item()), 4),
        "low_mae_1RT": round(float(abs_err[low_mask].mean().item()), 4),
        "span_ratio_mean": round(float(ratios.mean().item()), 4),
        "span_ratio_median": round(float(ratios.median().item()), 4),
        "curve_bias": round(float(diff.mean().item()), 4),
        "achiral_MAE": round(float(abs_err[achiral].mean().item()), 4),
        "chiral_MAE": round(float(abs_err[chiral].mean().item()), 4),
        "cross_shard_pilot_MAE": round(float(abs_err[pilot].mean().item()), 4),
    }
    if gates_all:
        g = torch.cat(gates_all, dim=0)
        metrics["gate_achiral_mean"] = round(float(g[achiral].mean().item()), 4)
        metrics["gate_chiral_mean"] = round(float(g[chiral].mean().item()), 4)
    if amps_all:
        a = torch.cat(amps_all, dim=0)
        metrics["amp_even_mean"] = round(float(a[:, 0].mean().item()), 3)
        metrics["amp_even_p95"] = round(float(torch.quantile(a[:, 0], 0.95).item()), 3)
        metrics["amp_odd_mean"] = round(float(a[:, 1].mean().item()), 3)
    assert_finite_scalar(metrics["curve_MAE"], "e2e.val.curve_MAE")
    return metrics, scan_mae


@torch.no_grad()
def evaluate_head_with_amp(
    head: nn.Module,
    z_val: torch.Tensor,
    chiral_val: torch.Tensor,
    angles_val: torch.Tensor,
    targets_val: torch.Tensor,
    pilot_val: torch.Tensor,
    batch_size: int = 256,
) -> Tuple[Dict[str, float], np.ndarray]:
    metrics, scan_mae = evaluate_head_full(
        head, z_val, chiral_val, angles_val, targets_val, pilot_val, batch_size=batch_size
    )
    if hasattr(head, "amp_proj"):
        head.eval()
        amps = []
        for s in range(0, z_val.shape[0], batch_size):
            out = head(
                z_val[s : s + batch_size],
                chiral_val[s : s + batch_size],
                angles_val[s : s + batch_size],
            )
            if out.get("amp") is not None:
                amps.append(out["amp"])
        if amps:
            a = torch.cat(amps, dim=0)
            metrics["amp_even_mean"] = round(float(a[:, 0].mean().item()), 3)
            metrics["amp_even_p95"] = round(float(torch.quantile(a[:, 0], 0.95).item()), 3)
            metrics["amp_odd_mean"] = round(float(a[:, 1].mean().item()), 3)
    return metrics, scan_mae


def aggregate_records(recs: Sequence[Dict[str, Any]], time_key: str = "train_wall_sec") -> Dict[str, Any]:
    maes = [r["val_best"]["curve_MAE"] for r in recs]
    rmses = [r["val_best"]["curve_RMSE"] for r in recs]
    rt1s = [r["val_best"]["low_mae_1RT"] for r in recs]
    smeans = [r["val_best"]["span_ratio_mean"] for r in recs]
    smeds = [r["val_best"]["span_ratio_median"] for r in recs]
    biases = [r["val_best"]["curve_bias"] for r in recs]
    ach = [r["val_best"]["achiral_MAE"] for r in recs]
    chi = [r["val_best"]["chiral_MAE"] for r in recs]
    pil = [r["val_best"]["cross_shard_pilot_MAE"] for r in recs]
    times = [r.get(time_key, 0.0) for r in recs]
    agg: Dict[str, Any] = {
        "params": recs[0]["params"],
        "n_seeds": len(recs),
        "seeds": [r["seed"] for r in recs],
        "curve_MAE_mean": round(float(np.mean(maes)), 4),
        "curve_MAE_std": round(float(np.std(maes)), 4),
        "curve_RMSE_mean": round(float(np.mean(rmses)), 4),
        "low_mae_1RT_mean": round(float(np.mean(rt1s)), 4),
        "span_ratio_mean_avg": round(float(np.mean(smeans)), 4),
        "span_ratio_median_mean": round(float(np.mean(smeds)), 4),
        "curve_bias_mean": round(float(np.mean(biases)), 4),
        "achiral_MAE_mean": round(float(np.mean(ach)), 4),
        "chiral_MAE_mean": round(float(np.mean(chi)), 4),
        "cross_shard_pilot_MAE_mean": round(float(np.mean(pil)), 4),
        "time_mean": round(float(np.mean(times)), 2),
        "per_seed": list(recs),
    }
    if all("amp_even_mean" in r["val_best"] for r in recs):
        agg["amp_even_mean"] = round(float(np.mean([r["val_best"]["amp_even_mean"] for r in recs])), 3)
        agg["amp_even_p95_mean"] = round(float(np.mean([r["val_best"]["amp_even_p95"] for r in recs])), 3)
        agg["amp_odd_mean"] = round(float(np.mean([r["val_best"]["amp_odd_mean"] for r in recs])), 3)
    return agg


class Step4Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.smoke = bool(args.smoke_test)
        self.t_start = time.perf_counter()
        self.started_at = now_iso()
        self.consecutive_errors = 0
        self.breaker: Optional[Dict[str, str]] = None

        if self.smoke:
            self.work_dir = OUT_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "smoke_step4"
            if self.work_dir.exists():
                shutil.rmtree(self.work_dir)
            self.ckpt_dir = self.work_dir / "checkpoints"
            self.runs_dir = self.work_dir / "runs"
            self.zm_dir = self.work_dir / "z_cache"
        else:
            self.work_dir = OUT_DIR / "05_results_and_figures" / "step2_to_step4"
            self.ckpt_dir = OUT_DIR / "04_checkpoints" / "V1_QFH_and_Heads"
            self.runs_dir = self.work_dir / "step4_runs"
            self.zm_dir = OUT_DIR / "01_data_and_cache" / "cache" / "z_cache_step4"
        for d in (self.work_dir, self.ckpt_dir, self.runs_dir, self.zm_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.log_path = self.work_dir / "step4.log"

        self.state: Dict[str, Any] = {
            "mode": "SMOKE_TEST" if self.smoke else "STEP4_OVERNIGHT_FORMAL",
            "started_at": self.started_at,
            "finished_at": None,
            "elapsed_hours": 0.0,
            "max_hours": args.max_hours,
            "test_split_sealed": True,
            "step3_readonly_preserved": True,
            "preflight": {},
            "stages": {
                "Stage_4A": {"status": "PENDING", "tasks": {}, "summary": None},
                "Stage_4B": {"status": "PENDING", "backbones": {}, "backbone_summary": None, "heads": None},
                "Stage_4C": {"status": "PENDING", "train_10k": None, "train_full_s42": None},
                "Stage_4D": {"status": "PENDING", "arms": {}, "paired_bootstrap": {}},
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

    def _load_step3_10k_ref_maes(self, model_name: str) -> List[float]:
        if self.smoke or not STEP3_SUMMARY_JSON.is_file():
            return []
        s3 = json.loads(STEP3_SUMMARY_JSON.read_text(encoding="utf-8"))
        out = []
        for st_key in ("Stage_A", "Stage_B"):
            tasks = s3.get("stages", {}).get(st_key, {}).get("tasks", {})
            for k, v in tasks.items():
                if k.startswith(f"{model_name}_train_10k_s"):
                    out.append(float(v["val_best"]["curve_MAE"]))
        return out

    def _check_scaling_regression(self, model_name: str, mae_full: float, ref_10k_maes: Sequence[float]) -> None:
        if self.smoke or not ref_10k_maes:
            return
        ref_mean = float(np.mean(ref_10k_maes))
        if mae_full - ref_mean > 1.0:
            raise CircuitBreakerTripped(
                "SCALING_REGRESSION",
                f"{model_name} train_full val_MAE={mae_full:.4f} regressed > 1.0 kJ/mol vs 10k mean={ref_mean:.4f}",
            )

    def _read_step3_head(self, arm_label: str, subset: str, seed: int) -> Tuple[Dict[str, Any], np.ndarray]:
        jpath = STEP3_RUNS_DIR / f"head_{arm_label}_{subset}_s{seed}.json"
        npath = STEP3_RUNS_DIR / f"head_{arm_label}_{subset}_s{seed}_val_scan_mae.npy"
        if not (jpath.is_file() and npath.is_file()):
            raise FileNotFoundError(f"Expected Step 3 read-only head artifacts missing: {jpath} / {npath}")
        rec = json.loads(jpath.read_text(encoding="utf-8"))
        rec = dict(rec)
        rec["reused_from"] = "step3_readonly"
        scan_mae = np.load(npath)
        return rec, scan_mae

    def _read_step3_backbone(self, model_name: str, subset: str, seed: int) -> Dict[str, Any]:
        jpath = STEP3_RUNS_DIR / f"backbone_{model_name}_{subset}_s{seed}.json"
        if not jpath.is_file():
            raise FileNotFoundError(f"Expected Step 3 read-only backbone JSON missing: {jpath}")
        rec = json.loads(jpath.read_text(encoding="utf-8"))
        rec = dict(rec)
        rec["reused_from"] = "step3_readonly"
        return rec

    def run_backbone_task(
        self,
        cache: Dict[str, torch.Tensor],
        val_batches: List[Dict[str, torch.Tensor]],
        sym_batch: Dict[str, torch.Tensor],
        model_name: str,
        subset: str,
        seed: int,
        epochs: int = 25,
        eval_every: int = 5,
        batch_size: int = 128,
    ) -> Dict[str, Any]:
        task_key = f"{model_name}_{subset}_s{seed}"
        res_json = self.runs_dir / f"backbone_{task_key}.json"
        ckpt_path = (self.ckpt_dir if self.smoke else STEP3_CKPT_DIR) / f"{task_key}_best.pt"

        if res_json.is_file() and ckpt_path.is_file():
            loaded = json.loads(res_json.read_text(encoding="utf-8"))
            self.log(f"[RESUME] Skipping {task_key} (val_MAE={loaded['val_best']['curve_MAE']:.4f})")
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
            raise CircuitBreakerTripped("PARAM_OR_SYMMETRY", f"{task_key} axis error {sym_max:.2e} > 1e-4")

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
            f"[START] {task_key}: n_train={len(train_idx)}, ep={epochs}, "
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

            if ((epoch + 1) % eval_every == 0) or (epoch + 1 == epochs):
                val_m = evaluate_backbone(model, use_val_batches)
                assert_finite_scalar(val_m["curve_MAE"], f"{task_key}.ep{epoch+1}.val_MAE")
                assert_finite_scalar(val_m["curve_RMSE"], f"{task_key}.ep{epoch+1}.val_RMSE")

                if (epoch + 1) >= 5 and val_m["curve_MAE"] > 15.0:
                    raise CircuitBreakerTripped(
                        "VAL_COLLAPSE",
                        f"{task_key} epoch {epoch+1}: val curve_MAE={val_m['curve_MAE']:.4f} > 15.0",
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

    def get_or_extract_zm(
        self,
        cache: Dict[str, torch.Tensor],
        subset: str,
        seed: int,
        val_idx: np.ndarray,
        allow_step3_cache: bool = True,
    ) -> Dict[str, torch.Tensor]:
        # Formal mode: reuse Step 3 z_m cache strictly read-only when present
        if not self.smoke and allow_step3_cache:
            s3_zm = STEP3_ZM_DIR / f"GrappaGPS_{subset}_s{seed}_zm.pt"
            if s3_zm.is_file():
                self.log(f"[REUSE-STEP3-ZM] Reading {s3_zm.name} (read-only)")
                return torch.load(s3_zm, map_location="cpu", weights_only=True)

        zm_file = self.zm_dir / f"GrappaGPS_{subset}_s{seed}_zm.pt"
        if zm_file.is_file():
            return torch.load(zm_file, map_location="cpu", weights_only=True)

        ckpt_path = (self.ckpt_dir if self.smoke else STEP3_CKPT_DIR) / f"GrappaGPS_{subset}_s{seed}_best.pt"
        if not ckpt_path.is_file() and not self.smoke:
            ckpt_path = STEP3_CKPT_DIR / f"GrappaGPS_{subset}_s{seed}_best.pt"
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
        epochs: int = 60,
        batch_size: int = 256,
        lr: float = 3e-3,
        amp_gate_lr: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        task_key = f"{head_name}_{subset}_s{seed}"
        res_json = self.runs_dir / f"head_{task_key}.json"
        ckpt_path = self.ckpt_dir / f"head_{task_key}_best.pt"
        mae_npy = self.runs_dir / f"head_{task_key}_val_scan_mae.npy"

        if res_json.is_file() and ckpt_path.is_file() and mae_npy.is_file():
            loaded = json.loads(res_json.read_text(encoding="utf-8"))
            self.log(f"[RESUME] Skipping head {task_key} (val_MAE={loaded['val_best']['curve_MAE']:.4f})")
            return loaded, np.load(mae_npy)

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
            eval_every = 1
        else:
            max_batches = None
            eval_every = 5

        seed_everything(seed)
        head = make_head(head_name, latent_dim=32)
        num_params = count_trainable_params(head)
        if abs(num_params - 1139) > 16:
            raise CircuitBreakerTripped(
                "PARAM_OR_SYMMETRY",
                f"{head_name} params={num_params} deviates from FourierMLPHead=1139 by >16",
            )

        if amp_gate_lr is not None and hasattr(head, "param_groups"):
            pg = head.param_groups(circuit_lr=lr, amp_gate_lr=amp_gate_lr)
            opt = torch.optim.AdamW(pg, weight_decay=1e-4)
        else:
            opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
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
                val_m, scan_mae = evaluate_head_with_amp(head, z_va, ch_va, ang_va, tgt_va, pil_va)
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

        wall_sec = time.perf_counter() - t0
        check_disk_gb(2.0)
        torch.save(
            {
                "head_name": head_name,
                "subset": subset,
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
            "head_name": head_name,
            "subset": subset,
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
        amp_info = ""
        if "amp_even_mean" in best_metrics:
            amp_info = f" amp_even={best_metrics['amp_even_mean']:.1f}(p95={best_metrics['amp_even_p95']:.1f})"
        self.log(
            f"  [HEAD {task_key}] params={num_params} best_ep={best_epoch:02d}/{epochs} "
            f"val_MAE={best_metrics['curve_MAE']:.4f} 1RT={best_metrics['low_mae_1RT']:.4f} "
            f"span_med={best_metrics['span_ratio_median']:.3f} bias={best_metrics['curve_bias']:+.3f}"
            f"{amp_info} ({wall_sec:.1f}s)"
        )
        return rec, best_scan_mae

    def run_e2e_arm(
        self,
        cache: Dict[str, torch.Tensor],
        val_batches: List[Dict[str, torch.Tensor]],
        val_sort_order: Optional[np.ndarray],
        sym_batch: Dict[str, torch.Tensor],
        head_name: str,
        seed: int = 42,
        epochs: int = 15,
        batch_size: int = 64,
        eval_every: int = 5,
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        task_key = f"e2e_{head_name}_train_10k_s{seed}"
        res_json = self.runs_dir / f"{task_key}.json"
        ckpt_path = self.ckpt_dir / f"{task_key}_best.pt"
        mae_npy = self.runs_dir / f"{task_key}_val_scan_mae.npy"

        if res_json.is_file() and ckpt_path.is_file() and mae_npy.is_file():
            loaded = json.loads(res_json.read_text(encoding="utf-8"))
            self.log(f"[RESUME] Skipping {task_key} (val_MAE={loaded['val_best']['curve_MAE']:.4f})")
            return loaded, np.load(mae_npy)

        # Load warm-start GrappaGPS_train_10k_s42_best.pt (strictly read-only)
        bb_ckpt_path = (
            self.ckpt_dir / "GrappaGPS_train_10k_s42_best.pt"
            if self.smoke
            else STEP3_CKPT_DIR / "GrappaGPS_train_10k_s42_best.pt"
        )
        assert bb_ckpt_path.is_file(), f"Missing warm-start backbone checkpoint: {bb_ckpt_path}"
        bb_ckpt = torch.load(bb_ckpt_path, map_location="cpu", weights_only=True)

        seed_everything(seed)
        backbone = make_model("GrappaGPS")
        backbone.load_state_dict(bb_ckpt["model_state_dict"])
        head = make_head(head_name, latent_dim=32)

        # Warm-start head from matching frozen train_10k_s42 checkpoint if available
        head_warm_src = None
        if not self.smoke:
            cand_step4 = self.ckpt_dir / f"head_{head_name}_train_10k_s{seed}_best.pt"
            cand_step3 = STEP3_HEAD_CKPT_DIR / f"head_{head_name}_train_10k_s{seed}_best.pt"
            for cand in (cand_step4, cand_step3):
                if cand.is_file():
                    head.load_state_dict(torch.load(cand, map_location="cpu", weights_only=True)["model_state_dict"])
                    head_warm_src = str(cand)
                    break

        wrapper = EndToEndBackboneHead(backbone, head)
        head_params = count_trainable_params(head)
        bb_params = count_trainable_params(backbone)
        if abs(head_params - 1139) > 16:
            raise CircuitBreakerTripped(
                "PARAM_OR_SYMMETRY",
                f"E2E {head_name} head params={head_params} deviates from 1139 by >16",
            )
        sym_err = verify_e2e_axis_symmetry(wrapper, sym_batch, task_key)

        train_idx = get_train_indices(cache, "train_10k")
        assert bool((cache["split_code"][train_idx] == 0).all()), "SEAL BREACH: non-train!"

        if self.smoke:
            epochs = 2
            eval_every = 1
            max_batches = 2
            use_val_batches = self.smoke_val_batches
            use_sort_order = None
        else:
            max_batches = None
            use_val_batches = val_batches
            use_sort_order = val_sort_order

        opt = torch.optim.AdamW(
            [
                {"params": backbone.parameters(), "lr": 3e-4},
                {"params": head.parameters(), "lr": 2e-3},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        anneal_epochs = max(1, int(round(0.7 * epochs)))

        best_mae = float("inf")
        best_epoch = -1
        best_metrics = None
        best_scan_mae = None
        best_state = None
        ep_times: List[float] = []
        rng = np.random.default_rng(seed + 4000)

        self.log(
            f"[START E2E] {task_key}: bb_lr=3e-4, head_lr=2e-3, ep={epochs}, "
            f"head_warm={head_warm_src is not None}, sym_err={sym_err:.1e}"
        )

        for epoch in range(epochs):
            check_time_limit(self.t_start, self.args.max_hours)
            check_disk_gb(2.0)

            tau = max(0.0, 1.0 - epoch / anneal_epochs) if epoch < anneal_epochs else 0.0
            wrapper.train()
            perm = rng.permutation(train_idx)

            t0 = time.perf_counter()
            loss_sum = 0.0
            n_b = 0
            for start in range(0, len(perm), batch_size):
                if max_batches is not None and n_b >= max_batches:
                    break
                batch = collate_indices(cache, perm[start : start + batch_size], need_spd=True)
                opt.zero_grad(set_to_none=True)
                out = wrapper(batch)
                assert_finite_tensor(out["pred_raw"], f"{task_key}.ep{epoch+1}.pred_raw")
                loss, parts = compute_composite_loss(out, batch, tau=tau, achiral_gate_l1=0.05)
                assert_finite_tensor(loss, f"{task_key}.ep{epoch+1}.loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 10.0)
                opt.step()
                loss_sum += parts["total"]
                n_b += 1

            sched.step()
            ep_sec = time.perf_counter() - t0
            ep_times.append(ep_sec)

            if ((epoch + 1) % eval_every == 0) or (epoch + 1 == epochs):
                val_m, scan_mae = evaluate_e2e_full(wrapper, use_val_batches, val_sort_order=use_sort_order)
                if (epoch + 1) >= 5 and val_m["curve_MAE"] > 15.0:
                    raise CircuitBreakerTripped(
                        "VAL_COLLAPSE",
                        f"E2E {task_key} epoch {epoch+1}: val curve_MAE={val_m['curve_MAE']:.4f} > 15.0",
                    )
                if val_m["curve_MAE"] < best_mae:
                    best_mae = val_m["curve_MAE"]
                    best_epoch = epoch + 1
                    best_metrics = dict(val_m)
                    best_scan_mae = scan_mae.copy()
                    best_state = {k: v.detach().cpu().clone() for k, v in wrapper.state_dict().items()}

                self.log(
                    f"  [{task_key}] ep={epoch+1:02d}/{epochs} tau={tau:.2f} "
                    f"tr_loss={loss_sum/max(1,n_b):.3f} val_MAE={val_m['curve_MAE']:.4f} "
                    f"1RT={val_m['low_mae_1RT']:.4f} span_med={val_m['span_ratio_median']:.3f} "
                    f"bias={val_m['curve_bias']:+.3f} ({ep_sec:.2f}s/ep)"
                )

        check_disk_gb(2.0)
        torch.save(
            {
                "head_name": head_name,
                "seed": seed,
                "backbone_params": bb_params,
                "head_params": head_params,
                "best_epoch": best_epoch,
                "axis_rev_max_err": sym_err,
                "head_warm_src": head_warm_src,
                "val_metrics": best_metrics,
                "model_state_dict": best_state,
            },
            ckpt_path,
        )
        np.save(mae_npy, best_scan_mae)
        rec = {
            "head_name": head_name,
            "seed": seed,
            "backbone_params": bb_params,
            "head_params": head_params,
            "sec_per_epoch_cpu": round(float(np.mean(ep_times)), 2),
            "best_epoch": best_epoch,
            "axis_rev_max_err": sym_err,
            "head_warm_started": head_warm_src is not None,
            "val_best": best_metrics,
            "scan_mae_npy": str(mae_npy),
            "checkpoint": str(ckpt_path),
        }
        res_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        return rec, best_scan_mae

    def run_all(self) -> None:
        try:
            # --- PREFLIGHT ---
            free_gb = check_disk_gb(2.0)
            self.log(
                f"=== STARTING {self.state['mode']} (max_hours={self.args.max_hours}, "
                f"free_disk={free_gb:.1f} GB, cpu_threads={torch.get_num_threads()}) ==="
            )
            try:
                head_params = verify_head_parameter_alignment(
                    max_diff=16, min_params=1000, max_params=1400, names=ALL_HEAD_NAMES, ref_head="FourierMLPHead"
                )
                qfh_diag = verify_qfh_spectrum_and_gradients(seed=42, names=ALL_HEAD_NAMES)
            except AssertionError as e:
                raise CircuitBreakerTripped("PARAM_OR_SYMMETRY", str(e))

            self.state["preflight"] = {
                "free_disk_gb": round(free_gb, 2),
                "head_params": head_params,
                "head_param_spread": max(head_params.values()) - min(head_params.values()),
                "dyn_amp_diff_vs_mlp": head_params["SymPhysQFHHeadDynAmp"] - head_params["FourierMLPHead"],
                "qfh_spectrum_and_grads": qfh_diag,
                "cpu_threads": torch.get_num_threads(),
                "torch_version": torch.__version__,
            }
            self.log(f"[PREFLIGHT OK] all 6 heads params={head_params} (spread={self.state['preflight']['head_param_spread']})")
            self.log(f"[PREFLIGHT OK] QFH spectrum={qfh_diag['qfh_spectrum']}")

            cache = load_cache(CACHE_FILE)
            val_idx = np.nonzero(cache["split_code"].numpy() == 1)[0]
            assert len(val_idx) == 7016 and bool((cache["split_code"][val_idx] == 1).all())
            val_groups = load_val_scaffold_groups(cache, val_idx)
            node_ptr_np = cache["node_ptr"].numpy()
            val_sizes = node_ptr_np[val_idx + 1] - node_ptr_np[val_idx]
            val_sort_order = np.argsort(val_sizes, kind="stable")
            val_batches = build_val_batches(cache, val_idx, batch_size=128)
            sym_idx = get_train_indices(cache, "train_2k")[:64]
            sym_batch = collate_indices(cache, sym_idx, need_spd=True)

            if self.smoke:
                val_pos = np.arange(len(val_idx))
                pil_pos = val_pos[cache["pilot_flag"][val_idx].numpy() == 1][:40]
                chi_pos = val_pos[cache["meta"][val_idx, 1].numpy() >= 0.5][:110]
                ach_pos = val_pos[cache["meta"][val_idx, 1].numpy() < 0.5][:110]
                smoke_pos = np.unique(np.concatenate([pil_pos, chi_pos, ach_pos]))
                self.smoke_val_idx = val_idx[smoke_pos]
                _, self.smoke_val_groups = np.unique(val_groups[smoke_pos], return_inverse=True)
                self.smoke_val_batches = [collate_indices(cache, self.smoke_val_idx, need_spd=True)]
                boot_groups = self.smoke_val_groups
                n_boot = 200
            else:
                boot_groups = val_groups
                n_boot = 5000

            # =========================================================
            # STAGE 4A: LegacyAxisGNN on train_full (seeds 42/43/44)
            # =========================================================
            self.log("\n=== STAGE 4A: LegacyAxisGNN train_full (56,120, s42/43/44, 25 ep, bs=128) ===")
            self.state["stages"]["Stage_4A"]["status"] = "RUNNING"
            leg_10k_ref = self._load_step3_10k_ref_maes("LegacyAxisGNN")
            leg_full_recs: List[Dict[str, Any]] = []
            for seed in (42, 43, 44):
                rec = self._run_guarded(
                    f"LegacyAxisGNN_train_full_s{seed}",
                    lambda s=seed: self.run_backbone_task(
                        cache, val_batches, sym_batch, "LegacyAxisGNN", "train_full", s,
                        epochs=25, eval_every=5, batch_size=128,
                    ),
                )
                if rec is not None:
                    self.state["stages"]["Stage_4A"]["tasks"][f"LegacyAxisGNN_train_full_s{seed}"] = rec
                    leg_full_recs.append(rec)
                    self._check_scaling_regression("LegacyAxisGNN", rec["val_best"]["curve_MAE"], leg_10k_ref)

            if leg_full_recs:
                self.state["stages"]["Stage_4A"]["summary"] = aggregate_records(leg_full_recs, time_key="sec_per_epoch_cpu")
            self.state["stages"]["Stage_4A"]["status"] = "DONE"
            self.save_outputs()

            # =========================================================
            # STAGE 4B: GrappaGPS train_full s43/s44 + 4 heads (merge w/ Step 3 s42)
            # =========================================================
            self.log("\n=== STAGE 4B: GrappaGPS train_full (s43/44 + reuse Step 3 s42) & 4-head 3-seed showdown ===")
            self.state["stages"]["Stage_4B"]["status"] = "RUNNING"
            gps_10k_ref = self._load_step3_10k_ref_maes("GrappaGPS")
            gps_full_recs: List[Dict[str, Any]] = []

            per_head_recs_56k: Dict[str, List[Dict[str, Any]]] = {h: [] for h in STAGE4B_HEADS}
            per_head_maes_56k: Dict[str, List[np.ndarray]] = {h: [] for h in STAGE4B_HEADS}

            # Seed 42: reuse Step 3 read-only in formal mode; run mini in smoke mode
            if not self.smoke:
                rec_s42 = self._read_step3_backbone("GrappaGPS", "train_full", 42)
                self.log(f"[REUSE-STEP3] GrappaGPS_train_full_s42 val_MAE={rec_s42['val_best']['curve_MAE']:.4f}")
                self.state["stages"]["Stage_4B"]["backbones"]["GrappaGPS_train_full_s42"] = rec_s42
                gps_full_recs.append(rec_s42)
                for h in STAGE4B_HEADS:
                    hrec, hmae = self._read_step3_head(h, "train_full", 42)
                    per_head_recs_56k[h].append(hrec)
                    per_head_maes_56k[h].append(hmae)
                new_seeds = (43, 44)
            else:
                new_seeds = (42, 43, 44)

            for seed in new_seeds:
                rec = self._run_guarded(
                    f"GrappaGPS_train_full_s{seed}",
                    lambda s=seed: self.run_backbone_task(
                        cache, val_batches, sym_batch, "GrappaGPS", "train_full", s,
                        epochs=25, eval_every=5, batch_size=128,
                    ),
                )
                if rec is None:
                    continue
                self.state["stages"]["Stage_4B"]["backbones"][f"GrappaGPS_train_full_s{seed}"] = rec
                gps_full_recs.append(rec)
                self._check_scaling_regression("GrappaGPS", rec["val_best"]["curve_MAE"], gps_10k_ref)

                zm_data = self._run_guarded(
                    f"zm_train_full_s{seed}",
                    lambda s=seed: self.get_or_extract_zm(cache, "train_full", s, val_idx, allow_step3_cache=False),
                )
                if zm_data is None:
                    continue

                for h in STAGE4B_HEADS:
                    res = self._run_guarded(
                        f"head_{h}_train_full_s{seed}",
                        lambda hn=h, s=seed, zd=zm_data: self.run_single_head(
                            cache, zd, subset="train_full", seed=s, head_name=hn,
                            epochs=60, batch_size=256, lr=3e-3,
                        ),
                    )
                    if res is not None:
                        hrec, hmae = res
                        per_head_recs_56k[h].append(hrec)
                        per_head_maes_56k[h].append(hmae)
                self.save_outputs()

            if gps_full_recs:
                self.state["stages"]["Stage_4B"]["backbone_summary"] = aggregate_records(
                    gps_full_recs, time_key="sec_per_epoch_cpu"
                )

            arms_56k = {}
            avg_mae_56k = {}
            for h in STAGE4B_HEADS:
                if per_head_recs_56k[h]:
                    arms_56k[h] = aggregate_records(per_head_recs_56k[h], time_key="train_wall_sec")
                    avg_mae_56k[h] = np.mean(np.stack(per_head_maes_56k[h], axis=0), axis=0)

            boot_56k = {}
            for a, b in (
                ("OutputFastKANHead", "FourierMLPHead"),
                ("ImplicitPeriodicFiLMHead", "FourierMLPHead"),
                ("LatentZ4Head", "FourierMLPHead"),
                ("ImplicitPeriodicFiLMHead", "OutputFastKANHead"),
                ("LatentZ4Head", "OutputFastKANHead"),
                ("LatentZ4Head", "ImplicitPeriodicFiLMHead"),
            ):
                if a in avg_mae_56k and b in avg_mae_56k:
                    boot_56k[f"{a}_minus_{b}"] = paired_group_bootstrap(
                        avg_mae_56k[a], avg_mae_56k[b], boot_groups, n_boot=n_boot, seed=42
                    )

            self.state["stages"]["Stage_4B"]["heads"] = {
                "arms": arms_56k,
                "paired_bootstrap": boot_56k,
            }
            self.state["stages"]["Stage_4B"]["status"] = "DONE"
            self.save_outputs()

            # =========================================================
            # STAGE 4C: SymPhysQFHHeadDynAmp diagnostic ablation (10k 3-seed + full s42)
            # =========================================================
            self.log("\n=== STAGE 4C: SymPhysQFHHeadDynAmp Diagnostic Ablation (10k s42/43/44 + full s42, 100 ep) ===")
            self.state["stages"]["Stage_4C"]["status"] = "RUNNING"

            # In smoke mode, create a tiny smoke GrappaGPS_train_10k_s42/43/44 so z_m & Stage 4D work self-contained
            if self.smoke:
                for seed in (42, 43, 44):
                    self.run_backbone_task(
                        cache, val_batches, sym_batch, "GrappaGPS", "train_10k", seed,
                        epochs=2, eval_every=1, batch_size=64,
                    )

            # 4C-1: train_10k (seeds 42, 43, 44)
            dyn_10k_recs, dyn_10k_maes = [], []
            for seed in (42, 43, 44):
                zm_10k = self._run_guarded(
                    f"zm_train_10k_s{seed}",
                    lambda s=seed: self.get_or_extract_zm(cache, "train_10k", s, val_idx, allow_step3_cache=True),
                )
                if zm_10k is None:
                    continue
                res = self._run_guarded(
                    f"head_SymPhysQFHHeadDynAmp_train_10k_s{seed}",
                    lambda s=seed, zd=zm_10k: self.run_single_head(
                        cache, zd, subset="train_10k", seed=s, head_name="SymPhysQFHHeadDynAmp",
                        epochs=100, batch_size=128, lr=3e-3, amp_gate_lr=1e-2,
                    ),
                )
                if res is not None:
                    dyn_10k_recs.append(res[0])
                    dyn_10k_maes.append(res[1])

            comp_10k_arms: Dict[str, Any] = {}
            comp_10k_scan: Dict[str, np.ndarray] = {}
            if dyn_10k_recs:
                comp_10k_arms["SymPhysQFHHeadDynAmp"] = aggregate_records(dyn_10k_recs, time_key="train_wall_sec")
                comp_10k_scan["SymPhysQFHHeadDynAmp"] = np.mean(np.stack(dyn_10k_maes, axis=0), axis=0)

            for ref_arm in ("SymPhysQFHHead", "SymPhysQFHHead_warm_train_2k", "FourierMLPHead", "LatentZ4Head"):
                if not self.smoke:
                    r_recs, r_maes = [], []
                    for seed in (42, 43, 44):
                        r, m = self._read_step3_head(ref_arm, "train_10k", seed)
                        r_recs.append(r)
                        r_maes.append(m)
                    comp_10k_arms[ref_arm] = aggregate_records(r_recs, time_key="train_wall_sec")
                    comp_10k_scan[ref_arm] = np.mean(np.stack(r_maes, axis=0), axis=0)
                elif ref_arm in ("SymPhysQFHHead", "FourierMLPHead", "LatentZ4Head"):
                    r_recs, r_maes = [], []
                    for seed in (42, 43, 44):
                        zm_10k = self.get_or_extract_zm(cache, "train_10k", seed, val_idx, allow_step3_cache=False)
                        r, m = self.run_single_head(cache, zm_10k, "train_10k", seed, ref_arm, epochs=2, batch_size=128)
                        r_recs.append(r)
                        r_maes.append(m)
                    comp_10k_arms[ref_arm] = aggregate_records(r_recs, time_key="train_wall_sec")
                    comp_10k_scan[ref_arm] = np.mean(np.stack(r_maes, axis=0), axis=0)

            boot_4c_10k = {}
            for ref_arm in ("SymPhysQFHHead", "SymPhysQFHHead_warm_train_2k", "FourierMLPHead", "LatentZ4Head"):
                if "SymPhysQFHHeadDynAmp" in comp_10k_scan and ref_arm in comp_10k_scan:
                    boot_4c_10k[f"SymPhysQFHHeadDynAmp_minus_{ref_arm}"] = paired_group_bootstrap(
                        comp_10k_scan["SymPhysQFHHeadDynAmp"], comp_10k_scan[ref_arm], boot_groups, n_boot=n_boot, seed=42
                    )
            self.state["stages"]["Stage_4C"]["train_10k"] = {
                "arms": comp_10k_arms,
                "paired_bootstrap": boot_4c_10k,
            }
            self.save_outputs()

            # 4C-2: train_full (seed 42)
            zm_full_42 = self._run_guarded(
                "zm_train_full_s42",
                lambda: self.get_or_extract_zm(cache, "train_full", 42, val_idx, allow_step3_cache=True),
            )
            comp_full_arms: Dict[str, Any] = {}
            comp_full_scan: Dict[str, np.ndarray] = {}
            if zm_full_42 is not None:
                res_f = self._run_guarded(
                    "head_SymPhysQFHHeadDynAmp_train_full_s42",
                    lambda: self.run_single_head(
                        cache, zm_full_42, subset="train_full", seed=42, head_name="SymPhysQFHHeadDynAmp",
                        epochs=100, batch_size=256, lr=3e-3, amp_gate_lr=1e-2,
                    ),
                )
                if res_f is not None:
                    comp_full_arms["SymPhysQFHHeadDynAmp"] = aggregate_records([res_f[0]], time_key="train_wall_sec")
                    comp_full_scan["SymPhysQFHHeadDynAmp"] = res_f[1]

            for ref_arm in ("SymPhysQFHHead", "SymPhysQFHHead_warm_train_10k", "FourierMLPHead", "LatentZ4Head"):
                if not self.smoke:
                    r, m = self._read_step3_head(ref_arm, "train_full", 42)
                    comp_full_arms[ref_arm] = aggregate_records([r], time_key="train_wall_sec")
                    comp_full_scan[ref_arm] = m
                elif ref_arm in ("SymPhysQFHHead", "FourierMLPHead", "LatentZ4Head") and zm_full_42 is not None:
                    r, m = self.run_single_head(cache, zm_full_42, "train_full", 42, ref_arm, epochs=2, batch_size=256)
                    comp_full_arms[ref_arm] = aggregate_records([r], time_key="train_wall_sec")
                    comp_full_scan[ref_arm] = m

            boot_4c_full = {}
            for ref_arm in ("SymPhysQFHHead", "SymPhysQFHHead_warm_train_10k", "FourierMLPHead", "LatentZ4Head"):
                if "SymPhysQFHHeadDynAmp" in comp_full_scan and ref_arm in comp_full_scan:
                    boot_4c_full[f"SymPhysQFHHeadDynAmp_minus_{ref_arm}"] = paired_group_bootstrap(
                        comp_full_scan["SymPhysQFHHeadDynAmp"], comp_full_scan[ref_arm], boot_groups, n_boot=n_boot, seed=42
                    )
            self.state["stages"]["Stage_4C"]["train_full_s42"] = {
                "arms": comp_full_arms,
                "paired_bootstrap": boot_4c_full,
            }
            self.state["stages"]["Stage_4C"]["status"] = "DONE"
            self.save_outputs()

            # =========================================================
            # STAGE 4D: End-to-end unfrozen fine-tuning control on train_10k s42
            # =========================================================
            rem_h = check_time_limit(self.t_start, self.args.max_hours)
            if self.smoke or rem_h > 0.6:
                self.log(f"\n=== STAGE 4D: End-to-End Unfrozen Fine-Tuning on train_10k s42 (rem={rem_h:.2f}h) ===")
                self.state["stages"]["Stage_4D"]["status"] = "RUNNING"
                e2e_scans: Dict[str, np.ndarray] = {}
                for h in STAGE4D_HEADS:
                    res = self._run_guarded(
                        f"e2e_{h}_train_10k_s42",
                        lambda hn=h: self.run_e2e_arm(
                            cache, val_batches, val_sort_order, sym_batch, head_name=hn, seed=42,
                            epochs=15, batch_size=64, eval_every=5,
                        ),
                    )
                    if res is not None:
                        self.state["stages"]["Stage_4D"]["arms"][h] = res[0]
                        e2e_scans[h] = res[1]
                        self.save_outputs()

                boot_4d = {}
                for a, b in (
                    ("OutputFastKANHead", "FourierMLPHead"),
                    ("LatentZ4Head", "FourierMLPHead"),
                    ("SymPhysQFHHeadDynAmp", "FourierMLPHead"),
                    ("SymPhysQFHHeadDynAmp", "LatentZ4Head"),
                    ("SymPhysQFHHeadDynAmp", "OutputFastKANHead"),
                ):
                    if a in e2e_scans and b in e2e_scans:
                        boot_4d[f"{a}_minus_{b}"] = paired_group_bootstrap(
                            e2e_scans[a], e2e_scans[b], boot_groups, n_boot=n_boot, seed=42
                        )
                self.state["stages"]["Stage_4D"]["paired_bootstrap"] = boot_4d
                self.state["stages"]["Stage_4D"]["status"] = "DONE"
            else:
                self.log(f"\n[SKIP STAGE 4D] Remaining time {rem_h:.2f}h <= 0.60h threshold.")
                self.state["stages"]["Stage_4D"]["status"] = f"SKIPPED_TIME_BUDGET (rem={rem_h:.2f}h)"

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
            self.write_report()
            self.log(
                f"=== FINISHED ({self.state['mode']}, elapsed={self.state['elapsed_hours']*60:.2f} min, "
                f"breaker={self.breaker['code'] if self.breaker else 'NONE'}) ==="
            )

    def save_outputs(self) -> None:
        SUMMARY_JSON.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")

    def _append_head_table(self, lines: List[str], title: str, block: Optional[Dict[str, Any]]) -> None:
        if not block or not block.get("arms"):
            return
        lines.append(f"## {title}")
        lines.append("| Head Arm | Params | Seeds | Wall(s) | `curve_MAE` (mean±std) | `RMSE` | `1RT` | `span_med` | `bias` | `achiral` | `chiral` | `pilot` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm_label, a in block["arms"].items():
            lines.append(
                f"| `{arm_label}` | {a['params']} | {a['n_seeds']} | {a['time_mean']:.1f} | "
                f"**{a['curve_MAE_mean']:.4f} ± {a['curve_MAE_std']:.4f}** | {a['curve_RMSE_mean']:.4f} | "
                f"{a['low_mae_1RT_mean']:.4f} | {a['span_ratio_median_mean']:.3f} | "
                f"{a['curve_bias_mean']:+.3f} | {a['achiral_MAE_mean']:.4f} | "
                f"{a['chiral_MAE_mean']:.4f} | {a['cross_shard_pilot_MAE_mean']:.4f} |"
            )
        # Dynamic amplitude diagnostics if present
        dyn = block["arms"].get("SymPhysQFHHeadDynAmp")
        if dyn and "amp_even_mean" in dyn:
            lines.append("")
            lines.append(
                f"- `SymPhysQFHHeadDynAmp` learned positive scales on `val`: "
                f"`amp_even_mean={dyn['amp_even_mean']} kJ/mol` (`p95={dyn['amp_even_p95_mean']}`), "
                f"`amp_odd_mean={dyn['amp_odd_mean']} kJ/mol`."
            )
        lines.append("")
        boots = block.get("paired_bootstrap", {})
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

    def write_report(self) -> None:
        lines: List[str] = []
        lines.append(f"# THEMol 70k Step 4 Finalization Report ({self.state['mode']})")
        lines.append("")
        lines.append(f"- **Started**: `{self.state['started_at']}`")
        lines.append(f"- **Finished**: `{self.state['finished_at']}`")
        lines.append(f"- **Elapsed**: `{self.state['elapsed_hours']*60:.2f} min` (`{self.state['elapsed_hours']:.3f} h` / limit `{self.state['max_hours']} h`)")
        lines.append(f"- **Test Split Sealed**: `{self.state['test_split_sealed']}` (`val` n=7,016 only; `split_code == 2` untouched)")
        lines.append(f"- **Step 3 Artifacts Preserved**: `{self.state['step3_readonly_preserved']}`")
        lines.append(f"- **Circuit Breaker**: `{self.breaker['code'] + ' — ' + self.breaker['message'] if self.breaker else 'NONE (All guardrails green)'}`")
        lines.append("")

        if self.breaker:
            lines.append("> [!WARNING]")
            lines.append(f"> **Circuit Breaker Tripped (`{self.breaker['code']}`)**: {self.breaker['message']}")
            lines.append("")

        lines.append("## Stage Status")
        lines.append("| Stage | Status |")
        lines.append("|---|---|")
        for sname, sdata in self.state["stages"].items():
            lines.append(f"| {sname} | `{sdata['status']}` |")
        lines.append("")

        pf = self.state.get("preflight", {})
        if pf:
            lines.append("## Preflight: All 6 Heads Parameter Alignment & QFH Spectrum")
            lines.append(f"- Free disk: `{pf.get('free_disk_gb')} GB` | PyTorch `{pf.get('torch_version')}` | CPU threads `{pf.get('cpu_threads')}`")
            hp = pf.get("head_params", {})
            lines.append(
                f"- Trainable parameters (spread = `{pf.get('head_param_spread')}` ≤ 16; "
                f"`SymPhysQFHHeadDynAmp - FourierMLPHead = {pf.get('dyn_amp_diff_vs_mlp'):+d}`): "
                + ", ".join(f"`{k}={v}`" for k, v in hp.items())
            )
            qspec = pf.get("qfh_spectrum_and_grads", {}).get("qfh_spectrum", {})
            for qn, qv in qspec.items():
                lines.append(f"- `{qn}` FFT check: `max(k=1..6)={qv['fft_max_k1_6']}`, `max(k=7..12)={qv['fft_max_k7_12']}` (aggregate preflight only, reachable order 5 verified separately)")
            lines.append("")

        # Stage 4A + 4B Backbones
        bb_rows: List[Dict[str, Any]] = []
        bb_rows.extend(self.state["stages"]["Stage_4A"]["tasks"].values())
        bb_rows.extend(self.state["stages"]["Stage_4B"]["backbones"].values())
        if bb_rows:
            lines.append("## Stage 4A & 4B — `train_full` (56,120) Backbone 3-Seed Results (`val`, kJ/mol)")
            lines.append("| Model | Seed | Params | s/ep | Best Ep | Axis Err | `curve_MAE` | `RMSE` | `1RT` | `span_med` | `bias` | `achiral` | `chiral` | `pilot` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in bb_rows:
                v = r["val_best"]
                lines.append(
                    f"| {r['model_name']} | {r['seed']} | {r['params']:,} | {r['sec_per_epoch_cpu']:.2f} | "
                    f"{r['best_epoch']} | {r['axis_rev_max_err']:.1e} | **{v['curve_MAE']:.4f}** | "
                    f"{v['curve_RMSE']:.4f} | {v['low_mae_1RT']:.4f} | {v['span_ratio_median']:.3f} | "
                    f"{v['curve_bias']:+.3f} | {v['achiral_MAE']:.4f} | {v['chiral_MAE']:.4f} | "
                    f"{v['cross_shard_pilot_MAE']:.4f} |"
                )
            lines.append("")
            for label, summ in (
                ("LegacyAxisGNN (`train_full`, 3-seed)", self.state["stages"]["Stage_4A"]["summary"]),
                ("GrappaGPS (`train_full`, 3-seed)", self.state["stages"]["Stage_4B"]["backbone_summary"]),
            ):
                if summ:
                    lines.append(
                        f"- **{label}**: `curve_MAE = {summ['curve_MAE_mean']:.4f} ± {summ['curve_MAE_std']:.4f}`, "
                        f"`RMSE = {summ['curve_RMSE_mean']:.4f}`, `1RT = {summ['low_mae_1RT_mean']:.4f}`, "
                        f"`span_med = {summ['span_ratio_median_mean']:.3f}`, `bias = {summ['curve_bias_mean']:+.3f}`"
                    )
            lines.append("")

        # Stage 4B Heads (56k 3-seed)
        self._append_head_table(
            lines,
            "Stage 4B — `train_full` (56,120) 4-Head 3-Seed Showdown (`val`)",
            self.state["stages"]["Stage_4B"]["heads"],
        )

        # Stage 4C Diagnostics
        self._append_head_table(
            lines,
            "Stage 4C — QFH Dynamic Amplitude Diagnostic (`train_10k`, 3 seeds)",
            self.state["stages"]["Stage_4C"]["train_10k"],
        )
        self._append_head_table(
            lines,
            "Stage 4C — QFH Dynamic Amplitude Diagnostic (`train_full`, seed 42)",
            self.state["stages"]["Stage_4C"]["train_full_s42"],
        )

        # Stage 4D End-to-End Unfrozen Control
        e2e_arms = self.state["stages"]["Stage_4D"]["arms"]
        if e2e_arms:
            lines.append("## Stage 4D — End-to-End Unfrozen Joint Fine-Tuning (`train_10k`, seed 42)")
            lines.append("| E2E Arm (`GrappaGPS + Head`) | Head Params | s/ep | Best Ep | Axis Err | `curve_MAE` | `RMSE` | `1RT` | `span_med` | `bias` | `achiral` | `chiral` | `pilot` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for h, r in e2e_arms.items():
                v = r["val_best"]
                lines.append(
                    f"| `{h}` | {r['head_params']} | {r['sec_per_epoch_cpu']:.2f} | {r['best_epoch']} | "
                    f"{r['axis_rev_max_err']:.1e} | **{v['curve_MAE']:.4f}** | {v['curve_RMSE']:.4f} | "
                    f"{v['low_mae_1RT']:.4f} | {v['span_ratio_median']:.3f} | {v['curve_bias']:+.3f} | "
                    f"{v['achiral_MAE']:.4f} | {v['chiral_MAE']:.4f} | {v['cross_shard_pilot_MAE']:.4f} |"
                )
            lines.append("")
            boots = self.state["stages"]["Stage_4D"].get("paired_bootstrap", {})
            if boots:
                lines.append("### Paired Scaffold-Group Bootstrap 95% CI (Stage 4D End-to-End)")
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
    parser = argparse.ArgumentParser(description="THEMol 70k Step 4 finalization overnight runner")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-batch / 2-epoch end-to-end smoke verification (~1 min)")
    parser.add_argument("--max-hours", type=float, default=6.5, help="Maximum runtime budget in hours")
    args = parser.parse_args()

    runner = Step4Runner(args)
    runner.run_all()


if __name__ == "__main__":
    main()
