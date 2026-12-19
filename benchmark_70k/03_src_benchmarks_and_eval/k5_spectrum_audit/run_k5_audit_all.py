#!/usr/bin/env python3
"""Unified, resumable, battery-guarded overnight k_max=5 audit runner.

Executes in strict priority order:
  - Stage 0: Real codebase + trained checkpoint 128-pt rfft verification (spectrum_verification.json)
  - Stage 1 (Highest Priority): 2D Few-Shot from-scratch GrappaGPS + FourierMLPHeadK5(h=18, 1,147 params)
             in exact order N = 100 -> 250 -> 500 -> 50 -> 1000, 5 paired seeds (42, 43, 44, 123, 2026),
             100 epochs, val-locked selection, blind test (n=7,016), per-seed diffs & B=5,000 bootstrap.
  - Stage 2: Frozen 56k V1 k_max=5 classical controls (3 seeds: 42, 43, 44):
             BoundedClassical_Global_k5 (100ep, 3e-3/1e-2),
             BoundedClassical_DynAmp_k5 (100ep, 3e-3/1e-2),
             FourierMLP_k5_100ep        (100ep, 3e-3/1e-2),
             FourierMLP_k5_60ep         (60ep,  uniform 2e-3 cosine).
  - Stage 3 (56k V2 E2E continuation): Not executed and excluded from this runner.

Built-in resilience:
  - Atomic saves (.tmp -> os.replace) for every task JSON, NPZ, CSV, checkpoint, and Markdown report.
  - Automatic skip of any completed task in runs/ (and seamless reuse of valid step1_runs/ outputs).
  - 25-epoch mid-run checkpointing (ckpts/{task_id}_last.pt) for Stage 1 N>=500 and all Stage 2 tasks.
  - 5% low-battery graceful shutdown via macOS `pmset -g batt` before/after every task and every 25 epochs.
  - Default outputs go to benchmark_70k/06_logs_and_scratch/k5_spectrum_audit_work/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_SRC = SCRIPT_DIR.parent
BENCH_DIR = SCRIPT_DIR.parents[1]
SRC_MODELS = BENCH_DIR / "02_src_models_and_training"
V2_SRC = SRC_MODELS / "v2_3dlite"
QFH_SRC = SRC_MODELS / "v2_3dlite_qfh"
CKPT_DIR = BENCH_DIR / "04_checkpoints"
AUDIT_DIR = BENCH_DIR / "06_logs_and_scratch/k5_spectrum_audit_work/results"

for p in (SCRIPT_DIR, SRC_MODELS, V2_SRC, QFH_SRC, EVAL_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import verify_codebase_qfh_spectrum as stage0_mod
from eval_v2_final_blind_test import compute_thermo_metrics_exact
from heads import FourierMLPHead, SymPhysQFHHead, SymPhysQFHHeadDynAmp
from k5_control_heads import (
    BoundedClassicalFourierHeadK5,
    FourierMLPHeadK5,
    GrappaGPSWithFourierMLPK5,
    verify_k5_param_alignment,
)
from rebuttal_models import verify_model_axis_and_fft
from run_overnight import now_iso
from run_phase1_audits import load_test_group_keys, scaffold_group_paired_bootstrap
from run_phase2_fewshot import SEEDS as FEWSHOT_SEEDS, build_nested_fewshot_indices, build_sorted_batches
from run_phase3_fair_controls import V1_Z_CACHES, compute_head_loss
from run_v2_56k_3seed import collect_val_targets_meta, compute_metrics_from_raw, predict_raw_on_batches
from train_backbone import CACHE_FILE, collate_indices, compute_composite_loss, load_cache, seed_everything

WORK_DIR = BENCH_DIR / "06_logs_and_scratch" / "k5_spectrum_audit_work"
RUNS_DIR = WORK_DIR / "runs"
CKPTS_DIR = WORK_DIR / "ckpts"
LEGACY_STEP1_DIR = WORK_DIR / "step1_runs"
ARCHIVED_P2_DIR = CKPT_DIR / "Rebuttal_Controls" / "phase2_fewshot_runs"
P3_RUNS_DIR = CKPT_DIR / "Rebuttal_Controls" / "phase3_runs"
V1_HEADS_DIR = CKPT_DIR / "V1_QFH_and_Heads"

FEWSHOT_ORDER = (100, 250, 500, 50, 1000)
FEWSHOT_DISPLAY_ORDER = (50, 100, 250, 500, 1000)
V1_SEEDS = (42, 43, 44)
LOW_BATTERY_THRESHOLD = 5
BATTERY_GUARD_ENABLED = True

STAGE2_ARMS = [
    {
        "name": "BoundedClassical_Global_k5",
        "ctor": lambda: BoundedClassicalFourierHeadK5(32, mode="global", num_harmonics=5, hidden=18),
        "epochs": 100,
        "bs": 256,
        "lr_mode": "grouped_3e-3_1e-2",
        "eval_every": 10,
    },
    {
        "name": "BoundedClassical_DynAmp_k5",
        "ctor": lambda: BoundedClassicalFourierHeadK5(32, mode="dynamp", num_harmonics=5, hidden=17),
        "epochs": 100,
        "bs": 256,
        "lr_mode": "grouped_3e-3_1e-2",
        "eval_every": 10,
    },
    {
        "name": "FourierMLP_k5_100ep",
        "ctor": lambda: FourierMLPHeadK5(32, num_harmonics=5, hidden=18),
        "epochs": 100,
        "bs": 256,
        "lr_mode": "grouped_3e-3_1e-2",
        "eval_every": 10,
    },
    {
        "name": "FourierMLP_k5_60ep",
        "ctor": lambda: FourierMLPHeadK5(32, num_harmonics=5, hidden=18),
        "epochs": 60,
        "bs": 256,
        "lr_mode": "uniform_2e-3",
        "eval_every": 5,
    },
]


# ---------------------------------------------------------------------------
# Atomic I/O & Battery Guard
# ---------------------------------------------------------------------------

def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def atomic_write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def atomic_save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def read_battery_status() -> Dict[str, Any]:
    """Query macOS battery via `pmset -g batt` when enabled on macOS. Safely no-ops elsewhere."""
    if not BATTERY_GUARD_ENABLED:
        return {"on_battery": False, "percent": None, "raw": "disabled"}
    if sys.platform != "darwin" or shutil.which("pmset") is None:
        return {"on_battery": False, "percent": None, "raw": f"unsupported_platform:{sys.platform}"}
    try:
        res = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5)
        txt = res.stdout.strip()
        on_battery = "Battery Power" in txt
        m = re.search(r"(\d+)%", txt)
        pct = int(m.group(1)) if m else None
        return {"on_battery": on_battery, "percent": pct, "raw": txt.replace("\n", " | ")}
    except Exception as e:
        return {"on_battery": False, "percent": None, "raw": f"pmset_error: {e}"}


class LowBatteryStop(Exception):
    def __init__(self, batt: Dict[str, Any], where: str) -> None:
        super().__init__(f"Low battery ({batt.get('percent')}%) on Battery Power at {where}")
        self.batt = batt
        self.where = where


def check_battery_or_raise(where: str) -> Dict[str, Any]:
    batt = read_battery_status()
    if batt["on_battery"] and batt["percent"] is not None and batt["percent"] <= LOW_BATTERY_THRESHOLD:
        raise LowBatteryStop(batt, where)
    return batt


def is_valid_json_file(path: Path, required_keys: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(d, dict) and all(k in d for k in required_keys):
            return d
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Read-Only Archived Helpers & Statistical Aggregation
# ---------------------------------------------------------------------------

def load_v1_z_test(seed: int) -> torch.Tensor:
    p = P3_RUNS_DIR / f"v1_z_test_s{seed}.pt"
    assert p.is_file(), f"Missing pre-extracted v1_z_test: {p}"
    return torch.load(p, map_location="cpu", weights_only=True)["z_test"].float()


def load_archived_phase2_arm(n_train: int, head_name: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, np.ndarray]]]:
    ms_list: List[Dict[str, Any]] = []
    ps_list: List[Dict[str, np.ndarray]] = []
    for s in FEWSHOT_SEEDS:
        tag = f"N{n_train}_{head_name}_s{s}"
        js_p = ARCHIVED_P2_DIR / f"{tag}_summary.json"
        ps_p = ARCHIVED_P2_DIR / f"{tag}_test_ps.npz"
        assert js_p.is_file() and ps_p.is_file(), f"Missing archived Phase 2 run: {tag}"
        ms_list.append(json.loads(js_p.read_text(encoding="utf-8"))["test_metrics"])
        with np.load(ps_p) as z:
            ps_list.append({k: z[k] for k in z.files})
    return ms_list, ps_list


def avg_ps_across_seeds(ps_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    out = {
        "scan_mae": np.mean([p["scan_mae"] for p in ps_list], axis=0),
        "low_mae_mol": np.mean([p["low_mae_mol"] for p in ps_list], axis=0),
        "low_err_sum": np.mean([p["low_err_sum"] for p in ps_list], axis=0),
        "low_cnt": ps_list[0]["low_cnt"],
        "barrier_err": np.mean([p["barrier_err"] for p in ps_list], axis=0),
    }
    if "jsd" in ps_list[0]:
        out["jsd"] = np.mean([p["jsd"] for p in ps_list], axis=0)
    return out


def summarize_seed_metrics(ms_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(ms_list)}
    for mk in ("curve_MAE", "low_mae_1RT", "barrier_MAE", "chiral_MAE", "achiral_MAE", "boltzmann_JSD_298K"):
        if mk in ms_list[0]:
            vals = [float(x[mk]) for x in ms_list]
            out[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
            out[f"{mk}_std_pop"] = round(float(np.std(vals, ddof=0)), 4)
            out[f"{mk}_std_sample"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
    out["per_seed_curve_MAE"] = [round(float(x["curve_MAE"]), 4) for x in ms_list]
    return out


def compute_paired_seed_stats(ms_a: List[Dict[str, Any]], ms_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mk in ("curve_MAE", "low_mae_1RT", "barrier_MAE", "chiral_MAE"):
        diffs = [float(a[mk]) - float(b[mk]) for a, b in zip(ms_a, ms_b)]
        wins = sum(1 for d in diffs if d < 0.0)
        out[mk] = {
            "per_seed_diffs": [round(d, 4) for d in diffs],
            "mean_diff": round(float(np.mean(diffs)), 4),
            "std_pop": round(float(np.std(diffs, ddof=0)), 4),
            "std_sample": round(float(np.std(diffs, ddof=1)), 4) if len(diffs) > 1 else 0.0,
            "seed_wins_a_better": f"{wins}/{len(diffs)}",
            "n_wins_a_better": wins,
        }
    return out


def load_archived_v1_references(
    test_targs: torch.Tensor,
    test_ang_rad: torch.Tensor,
    test_ang_deg: np.ndarray,
    test_chiral: torch.Tensor,
    test_chiral_b: np.ndarray,
    q4_mask: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    ref_summaries: Dict[str, Any] = {}
    ref_ps: Dict[str, Dict[str, np.ndarray]] = {}

    p3_exp2a = json.loads(
        (BENCH_DIR / "05_results_and_figures" / "rebuttal_suite" / "phase3_exp2a_summary.json").read_text(encoding="utf-8")
    )["exp2a"]["arms"]
    for ref_arm in ("BoundedClassical_Global", "BoundedClassical_DynAmp", "SymPhysQFH_2Scalar_100ep", "SymPhysQFH_1Scalar_100ep"):
        ref_summaries[ref_arm] = p3_exp2a[ref_arm]
        s_list = []
        for s in V1_SEEDS:
            with np.load(P3_RUNS_DIR / f"exp2a_{ref_arm}_s{s}_test_ps.npz") as z:
                s_list.append({k: z[k] for k in z.files})
        ref_ps[ref_arm] = avg_ps_across_seeds(s_list)

    for lbl, ctor, pat in (
        ("FourierMLP_k6_60ep_archived", lambda: FourierMLPHead(32, num_harmonics=6),
         str(V1_HEADS_DIR / "head_FourierMLPHead_train_full_s{seed}_best.pt")),
        ("SymPhysQFHHeadDynAmp_100ep_archived", lambda: SymPhysQFHHeadDynAmp(32, bottleneck=12),
         str(V1_HEADS_DIR / "head_SymPhysQFHHeadDynAmp_train_full_s{seed}_best.pt")),
    ):
        seed_ms, seed_ps = [], []
        for s in V1_SEEDS:
            z_te = load_v1_z_test(s)
            ck = torch.load(Path(pat.format(seed=s)), map_location="cpu", weights_only=True)
            sd = ck["model_state_dict"] if "model_state_dict" in ck else ck["head_state_dict"]
            h = ctor()
            h.load_state_dict(sd, strict=True)
            h.eval()
            with torch.no_grad():
                pt = torch.cat(
                    [h(z_te[i : i + 256], test_chiral[i : i + 256], test_ang_rad[i : i + 256])["pred_raw"]
                     for i in range(0, z_te.shape[0], 256)],
                    dim=0,
                )
            tm, tps = compute_thermo_metrics_exact(pt.numpy(), test_targs.numpy(), test_ang_deg)
            tm["chiral_MAE"] = round(float(tps["scan_mae"][test_chiral_b].mean()), 4)
            tm["achiral_MAE"] = round(float(tps["scan_mae"][~test_chiral_b].mean()), 4)
            tm["Q4_curve_MAE"] = round(float(tps["scan_mae"][q4_mask].mean()), 4)
            seed_ms.append(tm)
            seed_ps.append(tps)
        agg: Dict[str, Any] = {"n_seeds": 3, "params": sum(p.numel() for p in ctor().parameters())}
        for mk in ("curve_MAE", "curve_RMSE", "low_mae_1RT", "barrier_MAE", "Q4_curve_MAE",
                   "span_ratio_median", "curve_bias", "boltzmann_JSD_298K", "chiral_MAE", "achiral_MAE"):
            vals = [float(x[mk]) for x in seed_ms]
            agg[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{mk}_std"] = round(float(np.std(vals)), 4)
        ref_summaries[lbl] = agg
        ref_ps[lbl] = avg_ps_across_seeds(seed_ps)
    return ref_summaries, ref_ps


# ---------------------------------------------------------------------------
# Migration of Valid Legacy Step 1 Runs (Zero Wasted Compute)
# ---------------------------------------------------------------------------

def migrate_valid_legacy_step1_runs() -> int:
    migrated = 0
    if not LEGACY_STEP1_DIR.is_dir():
        return 0
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CKPTS_DIR.mkdir(parents=True, exist_ok=True)
    for spec in STAGE2_ARMS:
        arm = spec["name"]
        # Do not migrate FourierMLP_k5_60ep if legacy used different LR
        if arm == "FourierMLP_k5_60ep":
            continue
        for s in V1_SEEDS:
            tid = f"stage2_{arm}_s{s}"
            dst_js = RUNS_DIR / f"{tid}.json"
            dst_ps = RUNS_DIR / f"{tid}_test_ps.npz"
            dst_ck = CKPTS_DIR / f"{tid}_best.pt"
            if dst_js.is_file() and dst_ps.is_file():
                continue
            src_js = LEGACY_STEP1_DIR / f"v1_{arm}_s{s}_summary.json"
            src_ps = LEGACY_STEP1_DIR / f"v1_{arm}_s{s}_test_ps.npz"
            src_ck = LEGACY_STEP1_DIR / f"v1_{arm}_s{s}_best.pt"
            d = is_valid_json_file(src_js, ("arm", "seed", "test_metrics", "val_best"))
            if d is not None and src_ps.is_file() and src_ck.is_file():
                if d.get("lr_mode") == spec["lr_mode"] and d.get("epochs") == spec["epochs"]:
                    shutil.copy2(src_ps, dst_ps)
                    shutil.copy2(src_ck, dst_ck)
                    atomic_write_json(dst_js, d)
                    migrated += 1
                    print(f"[REUSE LEGACY] Migrated completed {tid} from step1_runs/", flush=True)
    return migrated


# ---------------------------------------------------------------------------
# Real-Time Summary & Markdown Report Refresh
# ---------------------------------------------------------------------------

def refresh_stage1_outputs(
    subset_hashes: Dict[str, str],
    gcodes_test: np.ndarray,
    chiral_test: np.ndarray,
    t0: float,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    by_n: Dict[str, Any] = {}

    for n_tr in FEWSHOT_DISPLAY_ORDER:
        done_ms: List[Dict[str, Any]] = []
        done_ps: List[Dict[str, np.ndarray]] = []
        done_seeds: List[int] = []
        for s in FEWSHOT_SEEDS:
            tid = f"stage1_N{n_tr}_FourierMLP_k5_s{s}"
            d = is_valid_json_file(RUNS_DIR / f"{tid}.json", ("n_train", "seed", "test_metrics"))
            ps_p = RUNS_DIR / f"{tid}_test_ps.npz"
            if d is not None and ps_p.is_file():
                done_seeds.append(s)
                done_ms.append(d["test_metrics"])
                with np.load(ps_p) as z:
                    done_ps.append({k: z[k] for k in z.files})
                rows.append({
                    "N_train": n_tr,
                    "arm": "FourierMLP_k5_h18",
                    "k_max": 5,
                    "head_params": d.get("head_params", 1147),
                    "seed": s,
                    "best_val_epoch": d.get("best_val_epoch", -1),
                    "best_val_MAE": d.get("best_val_MAE", -1.0),
                    "curve_MAE": d["test_metrics"]["curve_MAE"],
                    "low_mae_1RT": d["test_metrics"]["low_mae_1RT"],
                    "barrier_MAE": d["test_metrics"]["barrier_MAE"],
                    "chiral_MAE": d["test_metrics"]["chiral_MAE"],
                    "achiral_MAE": d["test_metrics"]["achiral_MAE"],
                    "boltzmann_JSD_298K": d["test_metrics"]["boltzmann_JSD_298K"],
                    "elapsed_sec": d.get("elapsed_sec", 0.0),
                })

        if not done_ms:
            continue

        f6_ms_all, f6_ps_all = load_archived_phase2_arm(n_tr, "FourierMLPHead")
        qg_ms_all, qg_ps_all = load_archived_phase2_arm(n_tr, "SymPhysQFHHead")
        qd_ms_all, qd_ps_all = load_archived_phase2_arm(n_tr, "SymPhysQFHHeadDynAmp")
        seed_idx = [FEWSHOT_SEEDS.index(s) for s in done_seeds]
        f6_ms = [f6_ms_all[i] for i in seed_idx]
        qg_ms = [qg_ms_all[i] for i in seed_idx]
        qd_ms = [qd_ms_all[i] for i in seed_idx]

        entry: Dict[str, Any] = {
            "completed_seeds": done_seeds,
            "is_complete_5seed": len(done_seeds) == len(FEWSHOT_SEEDS),
            "models": {
                "FourierMLP_k5_h18": summarize_seed_metrics(done_ms),
                "FourierMLP_k6_archived": summarize_seed_metrics(f6_ms_all),
                "QFH_Global_archived": summarize_seed_metrics(qg_ms_all),
                "QFH_DynAmp_archived": summarize_seed_metrics(qd_ms_all),
            },
            "paired_seed_diffs": {
                "QFH_Global_minus_FourierMLP_k5": compute_paired_seed_stats(qg_ms, done_ms),
                "QFH_DynAmp_minus_FourierMLP_k5": compute_paired_seed_stats(qd_ms, done_ms),
                "FourierMLP_k5_minus_FourierMLP_k6": compute_paired_seed_stats(done_ms, f6_ms),
                "QFH_Global_minus_FourierMLP_k6": compute_paired_seed_stats(qg_ms_all, f6_ms_all),
                "QFH_DynAmp_minus_FourierMLP_k6": compute_paired_seed_stats(qd_ms_all, f6_ms_all),
            },
            "bootstrap_B5000": {},
        }

        if len(done_seeds) == len(FEWSHOT_SEEDS):
            avg_k5 = avg_ps_across_seeds(done_ps)
            avg_f6 = avg_ps_across_seeds(f6_ps_all)
            avg_qg = avg_ps_across_seeds(qg_ps_all)
            avg_qd = avg_ps_across_seeds(qd_ps_all)
            for lbl, pa, pb in (
                ("QFH_Global_vs_FourierMLP_k5", avg_qg, avg_k5),
                ("QFH_DynAmp_vs_FourierMLP_k5", avg_qd, avg_k5),
                ("FourierMLP_k5_vs_FourierMLP_k6", avg_k5, avg_f6),
            ):
                entry["bootstrap_B5000"][lbl] = {
                    "curve_MAE": scaffold_group_paired_bootstrap(pa["scan_mae"], pb["scan_mae"], gcodes_test, 5000, 42),
                    "MAE_1RT": scaffold_group_paired_bootstrap(
                        pa["low_mae_mol"], pb["low_mae_mol"], gcodes_test, 5000, 42,
                        a_num=pa["low_err_sum"], b_num=pb["low_err_sum"], cnt=pb["low_cnt"],
                    ),
                    "barrier_MAE": scaffold_group_paired_bootstrap(pa["barrier_err"], pb["barrier_err"], gcodes_test, 5000, 42),
                    "chiral_MAE": scaffold_group_paired_bootstrap(
                        pa["scan_mae"][chiral_test], pb["scan_mae"][chiral_test], gcodes_test[chiral_test], 5000, 42
                    ),
                }
        by_n[str(n_tr)] = entry

    if rows:
        atomic_write_csv(AUDIT_DIR / "fewshot_k5_results.csv", list(rows[0].keys()), rows)
    payload = {
        "updated_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "seeds": list(FEWSHOT_SEEDS),
        "execution_order": list(FEWSHOT_ORDER),
        "epochs": 100,
        "completed_runs": len(rows),
        "total_planned_runs": len(FEWSHOT_ORDER) * len(FEWSHOT_SEEDS),
        "subset_scan_id_sha256": subset_hashes,
        "by_n_train": by_n,
    }
    atomic_write_json(AUDIT_DIR / "fewshot_k5_summary.json", payload)
    return payload


def refresh_stage2_outputs(
    param_audit: Dict[str, Any],
    ref_summaries: Dict[str, Any],
    ref_ps: Dict[str, Dict[str, np.ndarray]],
    gcodes_test: np.ndarray,
    t0: float,
) -> Dict[str, Any]:
    k5_arms: Dict[str, Any] = {}
    arm_avg_ps: Dict[str, Dict[str, np.ndarray]] = {}
    csv_rows: List[Dict[str, Any]] = []
    done_runs = 0

    for spec in STAGE2_ARMS:
        arm_name = spec["name"]
        seed_ms, seed_val_ms, seed_ps, done_seeds = [], [], [], []
        for s in V1_SEEDS:
            tid = f"stage2_{arm_name}_s{s}"
            d = is_valid_json_file(RUNS_DIR / f"{tid}.json", ("arm", "seed", "test_metrics", "val_best"))
            ps_p = RUNS_DIR / f"{tid}_test_ps.npz"
            if d is not None and ps_p.is_file():
                done_runs += 1
                done_seeds.append(s)
                seed_ms.append(d["test_metrics"])
                seed_val_ms.append(d["val_best"])
                with np.load(ps_p) as z:
                    seed_ps.append({k: z[k] for k in z.files})
        if not seed_ms:
            continue
        agg: Dict[str, Any] = {
            "completed_seeds": done_seeds,
            "n_seeds": len(done_seeds),
            "params": sum(p.numel() for p in spec["ctor"]().parameters()),
            "epochs": spec["epochs"],
            "lr_mode": spec["lr_mode"],
        }
        for mk in ("curve_MAE", "curve_RMSE", "low_mae_1RT", "barrier_MAE", "Q4_curve_MAE",
                   "span_ratio_median", "curve_bias", "boltzmann_JSD_298K", "chiral_MAE", "achiral_MAE"):
            vals = [float(x[mk]) for x in seed_ms]
            agg[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{mk}_std"] = round(float(np.std(vals, ddof=0)), 4)
        agg["val_curve_MAE_mean"] = round(float(np.mean([float(x["curve_MAE"]) for x in seed_val_ms])), 4)
        k5_arms[arm_name] = agg
        csv_rows.append({"arm": arm_name, "k_max": 5, **{k: v for k, v in agg.items() if k != "completed_seeds"}})
        if len(done_seeds) == len(V1_SEEDS):
            arm_avg_ps[arm_name] = avg_ps_across_seeds(seed_ps)

    all_ps = {**arm_avg_ps, **ref_ps}
    boot: Dict[str, Any] = {}
    for lbl, a, b in (
        ("BoundedClassical_Global_k5_vs_k6", "BoundedClassical_Global_k5", "BoundedClassical_Global"),
        ("BoundedClassical_DynAmp_k5_vs_k6", "BoundedClassical_DynAmp_k5", "BoundedClassical_DynAmp"),
        ("FourierMLP_k5_60ep_vs_k6_60ep", "FourierMLP_k5_60ep", "FourierMLP_k6_60ep_archived"),
        ("FourierMLP_k5_100ep_vs_k6_60ep", "FourierMLP_k5_100ep", "FourierMLP_k6_60ep_archived"),
        ("SymPhysQFH_DynAmp_vs_BoundedClassical_Global_k5", "SymPhysQFHHeadDynAmp_100ep_archived", "BoundedClassical_Global_k5"),
        ("SymPhysQFH_DynAmp_vs_BoundedClassical_DynAmp_k5", "SymPhysQFHHeadDynAmp_100ep_archived", "BoundedClassical_DynAmp_k5"),
        ("SymPhysQFH_DynAmp_vs_FourierMLP_k5_100ep", "SymPhysQFHHeadDynAmp_100ep_archived", "FourierMLP_k5_100ep"),
        ("SymPhysQFH_2Scalar_100ep_vs_BoundedClassical_Global_k5", "SymPhysQFH_2Scalar_100ep", "BoundedClassical_Global_k5"),
    ):
        if a in all_ps and b in all_ps:
            pa, pb = all_ps[a], all_ps[b]
            boot[lbl] = {
                "curve_MAE": scaffold_group_paired_bootstrap(pa["scan_mae"], pb["scan_mae"], gcodes_test, 5000, 42),
                "MAE_1RT": scaffold_group_paired_bootstrap(
                    pa["low_mae_mol"], pb["low_mae_mol"], gcodes_test, 5000, 42,
                    a_num=pa["low_err_sum"], b_num=pb["low_err_sum"], cnt=pb["low_cnt"],
                ),
                "barrier_MAE": scaffold_group_paired_bootstrap(pa["barrier_err"], pb["barrier_err"], gcodes_test, 5000, 42),
            }

    if csv_rows:
        atomic_write_csv(AUDIT_DIR / "frozen_v1_k5_summary.csv", list(csv_rows[0].keys()), csv_rows)
    payload = {
        "updated_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "completed_runs": done_runs,
        "total_planned_runs": len(STAGE2_ARMS) * len(V1_SEEDS),
        "param_audit": param_audit,
        "k5_arms": k5_arms,
        "archived_references": ref_summaries,
        "paired_bootstrap_B5000": boot,
    }
    atomic_write_json(AUDIT_DIR / "frozen_v1_k5_summary.json", payload)
    return payload


def write_overnight_report(
    status_banner: str,
    stage0_data: Optional[Dict[str, Any]],
    stage1_data: Optional[Dict[str, Any]],
    stage2_data: Optional[Dict[str, Any]],
    t0: float,
    note: str = "",
) -> None:
    batt = read_battery_status()
    elapsed_min = (time.perf_counter() - t0) / 60.0
    s1_done = stage1_data["completed_runs"] if stage1_data else 0
    s1_tot = stage1_data["total_planned_runs"] if stage1_data else 25
    s2_done = stage2_data["completed_runs"] if stage2_data else 0
    s2_tot = stage2_data["total_planned_runs"] if stage2_data else 12

    lines: List[str] = [
        "# 通宵实验审计报告：量子线路精确谐波上限（`k_max = 5`）核验与匹配经典对照",
        "",
        f"- **状态**：`{status_banner}`",
        f"- **更新时间**：`{now_iso()}`（本进程已运行 `{elapsed_min:.2f}` 分钟）",
        f"- **运行环境**：`{sys.executable}`（Python `{sys.version.split()[0]}`, PyTorch `{torch.__version__}`, NumPy `{np.__version__}`, CPU threads=`2`）",
        f"- **电池状态**：`{batt['raw']}`",
    ]
    if note:
        lines.append(f"- **备注**：{note}")
    lines.extend([
        "",
        "## 1. 执行状态总览",
        "",
        "| 阶段 | 任务内容 | 进度 | 状态 |",
        "|---|---|---|---|",
        f"| Stage 0 | 真实代码 + 12 个真实权重 128 点 `rfft` 频谱核验 | {'1/1' if stage0_data else '0/1'} | {'✅ 完成' if stage0_data else '⏳ 待跑'} |",
        f"| Stage 1 | 2D 小样本从零训练 `FourierMLP (k=5, 1,147 params)` (`N=100->250->500->50->1000`, 5 seeds) | `{s1_done}/{s1_tot}` | {'✅ 完成' if s1_done == s1_tot else '🔄 进行中/待续跑'} |",
        f"| Stage 2 | 冻结 56k V1 `k=5` 经典对照（4 臂 × 3 种子） | `{s2_done}/{s2_tot}` | {'✅ 完成' if s2_done == s2_tot else '🔄 进行中/待续跑'} |",
        "| Stage 3 | 56k V2 端到端续训 `ClassicDynAmp (k=5)` | `0/3` | ⏭️ 未执行，不属于本次结果 |",
        "",
    ])

    # Pending tasks checklist if incomplete
    pending: List[str] = []
    for n_tr in FEWSHOT_ORDER:
        for s in FEWSHOT_SEEDS:
            tid = f"stage1_N{n_tr}_FourierMLP_k5_s{s}"
            if is_valid_json_file(RUNS_DIR / f"{tid}.json", ("test_metrics",)) is None:
                pending.append(tid)
    for spec in STAGE2_ARMS:
        for s in V1_SEEDS:
            tid = f"stage2_{spec['name']}_s{s}"
            if is_valid_json_file(RUNS_DIR / f"{tid}.json", ("test_metrics",)) is None:
                pending.append(tid)
    if pending:
        lines.append(f"**待续跑任务（共 {len(pending)} 项）**：`" + "`, `".join(pending[:12]) + ("` ..." if len(pending) > 12 else "`"))
        lines.append("")

    # Section 2: Stage 0 Spectrum Verification
    lines.append("## 2. Stage 0：真实代码与真实权重频谱核验（128 点均匀网格 `rfft / 128`）")
    lines.append("")
    if stage0_data:
        v = stage0_data["verdict"]
        lines.append(
            f"**核心结论**：`confirmed_exact_k_max_equals_5 = {v['confirmed_exact_k_max_equals_5']}`。"
            f"在随机参数与全部 12 个真实已训练权重中，5 阶分量均显著非零（随机测试 `c128` 最小峰值 `k5 = {v['test_a_c128_min_of_max_k5']:.3e}`），"
            f"而 6 阶分量在 `complex64` 下仅为 float32 舍入噪声（最大 `{v['all_tests_c64_max_k6']:.3e}`），"
            f"提升至 `complex128` 后跌落至机器零（随机最大 `{v['test_a_c128_max_k6']:.3e}`，真实权重最大 `{v['test_b_c128_max_k6']:.3e}`）。"
            f"**因此真实代码与权重确为精确 `k_max = 5`（第 6 阶代数恒为零）。**"
        )
        lines.append("")
        lines.append("| 测试对象 | 精度 | `k=1` | `k=2` | `k=3` | `k=4` | `k=5` | `k=6` | `k=7` | `k=8` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for nm, d in stage0_data["test_a_random_params"].items():
            for prec, pk in (("complex64", "raw_complex64"), ("complex128", "raw_complex128")):
                mk = d[pk]["max_abs_by_k"]
                vals = " | ".join(f"{mk[f'k{k}']:.2e}" for k in range(1, 9))
                lines.append(f"| Random: `{nm}` | `{prec}` | {vals} |")
        for nm, d in stage0_data["test_b_trained_checkpoints"].items():
            mk64 = d["raw_complex64"]["max_abs_by_k"]
            mk128 = d["raw_complex128"]["max_abs_by_k"]
            v64 = " | ".join(f"{mk64[f'k{k}']:.2e}" for k in range(1, 9))
            v128 = " | ".join(f"{mk128[f'k{k}']:.2e}" for k in range(1, 9))
            lines.append(f"| Ckpt: `{nm}` | `complex64` | {v64} |")
            lines.append(f"| Ckpt: `{nm}` | `complex128` | {v128} |")
        lines.append("")
        lines.append(f"**原预检函数未报警原因**：{stage0_data['test_c_code_inspection']['root_cause_diagnosis']}")
        lines.append("")
    else:
        lines.append("_Stage 0 尚未完成。_")
        lines.append("")

    # Section 3: Stage 2 Frozen V1 Table
    lines.append("## 3. Stage 2（bounded 阶数指 tanh 前的傅里叶展开）：冻结 56k V1 表征 `k_max = 5` 经典对照（`test n = 7,016`，3 种子均值 ± SD）")
    lines.append("")
    if stage2_data and (stage2_data["k5_arms"] or stage2_data["archived_references"]):
        lines.append("| 模型臂 | `k_max` | 参数量 | 协议 | Curve MAE | Low MAE (`1RT`) | Barrier MAE | Chiral MAE | Span Med | JSD 298K |")
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
        def fmt_v1_row(label: str, kmax: str, d: Dict[str, Any], proto: str) -> str:
            return (
                f"| `{label}` | {kmax} | {d.get('params', '-')} | {proto} | "
                f"{d['curve_MAE_mean']:.4f} ± {d['curve_MAE_std']:.4f} | "
                f"{d['low_mae_1RT_mean']:.4f} ± {d['low_mae_1RT_std']:.4f} | "
                f"{d['barrier_MAE_mean']:.3f} ± {d['barrier_MAE_std']:.3f} | "
                f"{d['chiral_MAE_mean']:.4f} | {d['span_ratio_median_mean']:.4f} | {d['boltzmann_JSD_298K_mean']:.4f} |"
            )
        for nm, d in stage2_data["k5_arms"].items():
            proto = f"{d['epochs']}ep ({d['lr_mode']}, {d['n_seeds']}/3 seeds)"
            lines.append(fmt_v1_row(nm, "5 (new)", d, proto))
        ref_specs = [
            ("BoundedClassical_Global", "6 (arch)", "100ep (3e-3/1e-2)"),
            ("BoundedClassical_DynAmp", "6 (arch)", "100ep (3e-3/1e-2)"),
            ("FourierMLP_k6_60ep_archived", "6 (arch)", "60ep (archived Step 5)"),
            ("SymPhysQFH_2Scalar_100ep", "5 (arch QFH)", "100ep (3e-3/1e-2)"),
            ("SymPhysQFHHeadDynAmp_100ep_archived", "5 (arch QFH)", "100ep (3e-3/1e-2)"),
        ]
        for rnm, rk, rp in ref_specs:
            if rnm in stage2_data["archived_references"]:
                lines.append(fmt_v1_row(rnm, rk, stage2_data["archived_references"][rnm], rp))
        lines.append("")
        if stage2_data.get("paired_bootstrap_B5000"):
            lines.append("### 冻结 V1 骨架分组配对自助法（`B = 5,000`, `G = 5,990`）")
            lines.append("")
            lines.append("| 对比（A − B，负值表示 A 更优） | Curve MAE Δ [95% CI] | `P_boot` | `1RT` Δ [95% CI] | Barrier MAE Δ [95% CI] |")
            lines.append("|---|---|---|---|---|")
            for lbl, b in stage2_data["paired_bootstrap_B5000"].items():
                cm, lm, bm = b["curve_MAE"], b["MAE_1RT"], b["barrier_MAE"]
                lines.append(
                    f"| `{lbl}` | `{cm['delta']:+.4f}` [`{cm['ci95_low']:+.4f}`, `{cm['ci95_high']:+.4f}`] | `{cm['P_boot']:.4f}` | "
                    f"`{lm['delta']:+.4f}` [`{lm['ci95_low']:+.4f}`, `{lm['ci95_high']:+.4f}`] | "
                    f"`{bm['delta']:+.4f}` [`{bm['ci95_low']:+.4f}`, `{bm['ci95_high']:+.4f}`] |"
                )
            lines.append("")
    else:
        lines.append("_Stage 2 尚未产出已完成种子。_")
        lines.append("")

    # Section 4: Stage 1 Few-Shot Core Table
    lines.append("## 4. Stage 1：2D 小样本从零训练核心对比表（`test n = 7,016`，5 种子均值 ± 总体 SD）")
    lines.append("")
    if stage1_data and stage1_data["by_n_train"]:
        lines.append("| `N_train` | 进度 | `FourierMLP (k=6)` | `FourierMLP (k=5)` | `QFH Global (k=5)` | `QFH DynAmp (k=5)` | `Δ(QFH_G − MLP_k5)` (胜次) | `Δ(QFH_D − MLP_k5)` (胜次) | `Δ(MLP_k5 − MLP_k6)` (胜次) |")
        lines.append("|---:|---|---:|---:|---:|---:|---|---|---|")
        for n_tr in FEWSHOT_DISPLAY_ORDER:
            sk = str(n_tr)
            if sk not in stage1_data["by_n_train"]:
                lines.append(f"| `{n_tr}` | 0/5 | - | 待跑 | - | - | - | - | - |")
                continue
            ent = stage1_data["by_n_train"][sk]
            ms = ent["models"]
            pd = ent["paired_seed_diffs"]
            prog = f"{len(ent['completed_seeds'])}/5"
            dg = pd["QFH_Global_minus_FourierMLP_k5"]["curve_MAE"]
            dd = pd["QFH_DynAmp_minus_FourierMLP_k5"]["curve_MAE"]
            dk = pd["FourierMLP_k5_minus_FourierMLP_k6"]["curve_MAE"]
            lines.append(
                f"| `{n_tr}` | `{prog}` | "
                f"{ms['FourierMLP_k6_archived']['curve_MAE_mean']:.4f} ± {ms['FourierMLP_k6_archived']['curve_MAE_std_pop']:.4f} | "
                f"{ms['FourierMLP_k5_h18']['curve_MAE_mean']:.4f} ± {ms['FourierMLP_k5_h18']['curve_MAE_std_pop']:.4f} | "
                f"{ms['QFH_Global_archived']['curve_MAE_mean']:.4f} ± {ms['QFH_Global_archived']['curve_MAE_std_pop']:.4f} | "
                f"{ms['QFH_DynAmp_archived']['curve_MAE_mean']:.4f} ± {ms['QFH_DynAmp_archived']['curve_MAE_std_pop']:.4f} | "
                f"`{dg['mean_diff']:+.4f}` (`{dg['seed_wins_a_better']}`) | "
                f"`{dd['mean_diff']:+.4f}` (`{dd['seed_wins_a_better']}`) | "
                f"`{dk['mean_diff']:+.4f}` (`{dk['seed_wins_a_better']}`) |"
            )
        lines.append("")

        # Detailed 5,000-resample paired bootstrap for completed N
        has_boot = any(ent.get("bootstrap_B5000") for ent in stage1_data["by_n_train"].values())
        if has_boot:
            lines.append("### 小样本骨架分组配对自助法（`B = 5,000`, `G = 5,990`，已完成 5 种子档位）")
            lines.append("")
            lines.append("| `N_train` | 对比（A − B） | Curve MAE Δ [95% CI] | `P_boot` | `1RT` Δ [95% CI] | Chiral MAE Δ [95% CI] |")
            lines.append("|---:|---|---|---|---|---|")
            for n_tr in FEWSHOT_DISPLAY_ORDER:
                ent = stage1_data["by_n_train"].get(str(n_tr), {})
                for lbl, b in ent.get("bootstrap_B5000", {}).items():
                    cm, lm, chm = b["curve_MAE"], b["MAE_1RT"], b["chiral_MAE"]
                    lines.append(
                        f"| `{n_tr}` | `{lbl}` | `{cm['delta']:+.4f}` [`{cm['ci95_low']:+.4f}`, `{cm['ci95_high']:+.4f}`] | "
                        f"`{cm['P_boot']:.4f}` | `{lm['delta']:+.4f}` [`{lm['ci95_low']:+.4f}`, `{lm['ci95_high']:+.4f}`] | "
                        f"`{chm['delta']:+.4f}` [`{chm['ci95_low']:+.4f}`, `{chm['ci95_high']:+.4f}`] |"
                    )
            lines.append("")
    else:
        lines.append("_Stage 1 尚未产出已完成种子。_")
        lines.append("")

    # Section 5: Objective status note (no automated scientific verdict)
    lines.extend([
        "## 5. Summary Status",
        "",
        "All numerical results are written atomically to `spectrum_verification.json`, "
        "`fewshot_k5_results.csv`, `fewshot_k5_summary.json`, `frozen_v1_k5_summary.csv`, "
        "and `frozen_v1_k5_summary.json`. See `README_K5_AUDIT.md` for the objective interpretation.",
        "",
    ])

    atomic_write_text(AUDIT_DIR / "PROGRESS_SUMMARY.md", "\n".join(lines))


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 Task Runners (with 25-epoch Mid-Run Resume & 5% Batt Guard)
# ---------------------------------------------------------------------------

def run_stage1_task(
    n_train: int,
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
) -> bool:
    tid = f"stage1_N{n_train}_FourierMLP_k5_s{seed}"
    js_p = RUNS_DIR / f"{tid}.json"
    ps_p = RUNS_DIR / f"{tid}_test_ps.npz"
    last_ck = CKPTS_DIR / f"{tid}_last.pt"

    if is_valid_json_file(js_p, ("n_train", "seed", "test_metrics")) is not None and ps_p.is_file():
        print(f"[RESUME SKIP Stage 1] {tid}", flush=True)
        return False

    check_battery_or_raise(f"before {tid}")
    seed_everything(seed)
    model = GrappaGPSWithFourierMLPK5(hidden=18, dropout=0.05)
    preflight = verify_model_axis_and_fft(model, sym_batch, is_3dlite=False, qfh_module=None)
    head_params = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    assert abs(head_params - 1139) <= 15, f"Param mismatch: {head_params}"

    bs = min(64, n_train)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    anneal_epochs = max(1, int(round(0.7 * epochs)))
    rng = np.random.default_rng(seed)

    start_ep = 0
    best_val_mae = float("inf")
    best_ep = -1
    best_state = None
    elapsed_prev = 0.0

    if n_train >= 500 and last_ck.is_file():
        try:
            ck = torch.load(last_ck, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            opt.load_state_dict(ck["opt_state_dict"])
            sched.load_state_dict(ck["sched_state_dict"])
            rng.bit_generator.state = ck["rng_state"]
            start_ep = int(ck["epoch"])
            best_val_mae = float(ck["best_val_mae"])
            best_ep = int(ck["best_ep"])
            best_state = ck["best_state"]
            elapsed_prev = float(ck.get("elapsed_sec", 0.0))
            print(f"[RESUME MID-CKPT Stage 1] {tid} from ep={start_ep}/{epochs} (best_val={best_val_mae:.4f})", flush=True)
        except Exception as e:
            print(f"[WARN] Corrupt mid-ckpt {last_ck} ({e}); restarting {tid} from ep 0", flush=True)

    eval_epochs = {50, 75, 90, epochs}
    t0 = time.perf_counter()

    for ep in range(start_ep, epochs):
        tau = max(0.0, 1.0 - ep / anneal_epochs) if ep < anneal_epochs else 0.0
        model.train()
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), bs):
            b = collate_indices(cache, perm[s : s + bs], need_spd=True)
            opt.zero_grad(set_to_none=True)
            out = model(b)
            loss, _ = compute_composite_loss(out, b, tau=tau, achiral_gate_l1=0.05)
            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN loss in {tid} ep={ep+1}")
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

        if (ep + 1) % 25 == 0 and (ep + 1) < epochs:
            if n_train >= 500:
                atomic_torch_save({
                    "epoch": ep + 1,
                    "model_state_dict": model.state_dict(),
                    "opt_state_dict": opt.state_dict(),
                    "sched_state_dict": sched.state_dict(),
                    "rng_state": rng.bit_generator.state,
                    "best_val_mae": best_val_mae,
                    "best_ep": best_ep,
                    "best_state": best_state,
                    "elapsed_sec": elapsed_prev + (time.perf_counter() - t0),
                }, last_ck)
            batt = check_battery_or_raise(f"{tid} ep={ep+1}")
            print(f"  [{tid}] ep={ep+1}/{epochs} ({elapsed_prev + time.perf_counter() - t0:.0f}s, batt={batt['percent']}%)", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    raw_t, g_t, ms_t = predict_raw_on_batches(model, test_batches)
    tm = compute_metrics_from_raw(raw_t, test_meta, ms_t, g_t)
    th, ps_sorted = compute_thermo_metrics_exact(raw_t.numpy(), test_meta["targets_kj"].numpy(), test_angles_deg)
    tm["barrier_MAE"] = th["barrier_MAE"]
    tm["boltzmann_JSD_298K"] = th["boltzmann_JSD_298K"]
    tm["Pearson_r"] = th["Pearson_r"]

    ps_orig = {
        "scan_mae": ps_sorted["scan_mae"][test_inv],
        "low_mae_mol": ps_sorted["low_mae_mol"][test_inv],
        "low_err_sum": ps_sorted["low_err_sum"][test_inv],
        "low_cnt": ps_sorted["low_cnt"][test_inv],
        "barrier_err": ps_sorted["barrier_err"][test_inv],
    }
    atomic_save_npz(ps_p, ps_orig)
    total_sec = round(elapsed_prev + (time.perf_counter() - t0), 1)
    res = {
        "task_id": tid,
        "n_train": n_train,
        "head_name": "FourierMLPHead_k5_h18",
        "hidden": 18,
        "num_harmonics": 5,
        "head_params": head_params,
        "seed": seed,
        "best_val_epoch": best_ep,
        "best_val_MAE": round(best_val_mae, 4),
        "elapsed_sec": total_sec,
        "preflight": preflight,
        "test_metrics": tm,
    }
    atomic_write_json(js_p, res)
    if last_ck.is_file():
        last_ck.unlink()
    print(
        f"  [DONE {tid}] ep={best_ep} val={best_val_mae:.3f} | "
        f"TEST MAE={tm['curve_MAE']:.4f} 1RT={tm['low_mae_1RT']:.4f} "
        f"barrier={tm['barrier_MAE']:.3f} chi={tm['chiral_MAE']:.4f} ({total_sec:.0f}s)",
        flush=True,
    )
    return True


def run_stage2_task(
    spec: Dict[str, Any],
    seed: int,
    cache: Dict[str, torch.Tensor],
    test_targs: torch.Tensor,
    test_ang_rad: torch.Tensor,
    test_ang_deg: np.ndarray,
    test_chiral: torch.Tensor,
    test_chiral_b: np.ndarray,
    q4_mask: np.ndarray,
    test_true_span: np.ndarray,
) -> bool:
    arm_name = spec["name"]
    epochs = spec["epochs"]
    bs = spec["bs"]
    lr_mode = spec["lr_mode"]
    eval_every = spec["eval_every"]

    tid = f"stage2_{arm_name}_s{seed}"
    js_p = RUNS_DIR / f"{tid}.json"
    ps_p = RUNS_DIR / f"{tid}_test_ps.npz"
    best_ck = CKPTS_DIR / f"{tid}_best.pt"
    last_ck = CKPTS_DIR / f"{tid}_last.pt"

    if is_valid_json_file(js_p, ("arm", "seed", "test_metrics", "val_best")) is not None and ps_p.is_file() and best_ck.is_file():
        print(f"[RESUME SKIP Stage 2] {tid}", flush=True)
        return False

    check_battery_or_raise(f"before {tid}")
    zc = torch.load(V1_Z_CACHES[seed], map_location="cpu", weights_only=True)
    tr_idx = zc["train_idx"].long()
    va_idx = zc["val_idx"].long()
    z_tr, z_va = zc["z_train"].float(), zc["z_val"].float()
    z_te = load_v1_z_test(seed)

    tr_targs = cache["targets_kj"][tr_idx].float()
    tr_ang = cache["angles_rad"][tr_idx].float()
    tr_ord = cache["angle_order"][tr_idx]
    tr_chi = cache["meta"][tr_idx, 1:2].float()

    va_targs = cache["targets_kj"][va_idx].float()
    va_ang = cache["angles_rad"][va_idx].float()
    va_ang_deg = np.rad2deg(va_ang.numpy())
    va_chi = cache["meta"][va_idx, 1:2].float()

    seed_everything(seed)
    head = spec["ctor"]()
    if lr_mode == "grouped_3e-3_1e-2":
        opt = torch.optim.AdamW(head.param_groups(3e-3, 1e-2), weight_decay=1e-4)
    elif lr_mode == "uniform_2e-3":
        opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown lr_mode: {lr_mode}")

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    anneal_ep = int(round(0.7 * epochs))
    rng = np.random.default_rng(seed)
    n_tr = z_tr.shape[0]

    start_ep = 0
    best_val_mae = float("inf")
    best_ep = -1
    best_val_m = None
    best_sd = None
    elapsed_prev = 0.0

    if last_ck.is_file():
        try:
            ck = torch.load(last_ck, map_location="cpu", weights_only=False)
            head.load_state_dict(ck["model_state_dict"], strict=True)
            opt.load_state_dict(ck["opt_state_dict"])
            sched.load_state_dict(ck["sched_state_dict"])
            rng.bit_generator.state = ck["rng_state"]
            start_ep = int(ck["epoch"])
            best_val_mae = float(ck["best_val_mae"])
            best_ep = int(ck["best_ep"])
            best_val_m = ck["best_val_m"]
            best_sd = ck["best_sd"]
            elapsed_prev = float(ck.get("elapsed_sec", 0.0))
            print(f"[RESUME MID-CKPT Stage 2] {tid} from ep={start_ep}/{epochs} (best_val={best_val_mae:.4f})", flush=True)
        except Exception as e:
            print(f"[WARN] Corrupt mid-ckpt {last_ck} ({e}); restarting {tid} from ep 0", flush=True)

    t0 = time.perf_counter()
    for ep in range(start_ep, epochs):
        tau = max(0.0, 1.0 - ep / anneal_ep) if ep < anneal_ep else 0.0
        head.train()
        perm = torch.from_numpy(rng.permutation(n_tr).astype(np.int64))
        for s in range(0, n_tr, bs):
            bi = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            out = head(z_tr[bi], tr_chi[bi], tr_ang[bi])
            loss = compute_head_loss(out, tr_targs[bi], tr_ord[bi], tr_chi[bi], tau=tau)
            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN loss in {tid} ep={ep+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0)
            opt.step()
        sched.step()

        if ((ep + 1) % eval_every == 0) or (ep + 1 == epochs):
            head.eval()
            with torch.no_grad():
                pv = torch.cat(
                    [head(z_va[i : i + 256], va_chi[i : i + 256], va_ang[i : i + 256])["pred_raw"]
                     for i in range(0, z_va.shape[0], 256)],
                    dim=0,
                )
            vm, _ = compute_thermo_metrics_exact(pv.numpy(), va_targs.numpy(), va_ang_deg)
            if vm["curve_MAE"] < best_val_mae:
                best_val_mae = vm["curve_MAE"]
                best_ep = ep + 1
                best_val_m = vm
                best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        if (ep + 1) % 25 == 0 and (ep + 1) < epochs:
            atomic_torch_save({
                "epoch": ep + 1,
                "model_state_dict": head.state_dict(),
                "opt_state_dict": opt.state_dict(),
                "sched_state_dict": sched.state_dict(),
                "rng_state": rng.bit_generator.state,
                "best_val_mae": best_val_mae,
                "best_ep": best_ep,
                "best_val_m": best_val_m,
                "best_sd": best_sd,
                "elapsed_sec": elapsed_prev + (time.perf_counter() - t0),
            }, last_ck)
            batt = check_battery_or_raise(f"{tid} ep={ep+1}")
            print(f"  [{tid}] ep={ep+1}/{epochs} ({elapsed_prev + time.perf_counter() - t0:.0f}s, batt={batt['percent']}%)", flush=True)

    assert best_sd is not None and best_val_m is not None
    head.load_state_dict(best_sd, strict=True)
    head.eval()

    with torch.no_grad():
        pt = torch.cat(
            [head(z_te[i : i + 256], test_chiral[i : i + 256], test_ang_rad[i : i + 256])["pred_raw"]
             for i in range(0, z_te.shape[0], 256)],
            dim=0,
        )
    tm, tps = compute_thermo_metrics_exact(pt.numpy(), test_targs.numpy(), test_ang_deg)
    tm["chiral_MAE"] = round(float(tps["scan_mae"][test_chiral_b].mean()), 4)
    tm["achiral_MAE"] = round(float(tps["scan_mae"][~test_chiral_b].mean()), 4)
    tm["Q4_curve_MAE"] = round(float(tps["scan_mae"][q4_mask].mean()), 4)

    scale_audit: Dict[str, Any] = {}
    if hasattr(head, "energy_scale") and head.energy_scale is not None:
        sc = head.energy_scale.detach().cpu().numpy().tolist()
        bound_2s = 2.0 * abs(float(sc[0]))
        scale_audit = {
            "learned_scales": [round(float(x), 4) for x in sc],
            "physical_upper_bound_2s_kj": round(bound_2s, 3),
            "pct_test_exceeding_2s_all": round(100.0 * float((test_true_span > bound_2s).mean()), 2),
        }

    atomic_torch_save({"head_state_dict": best_sd, "best_epoch": best_ep, "test_metrics": tm}, best_ck)
    ps_save = {
        "scan_mae": tps["scan_mae"],
        "low_mae_mol": tps["low_mae_mol"],
        "low_err_sum": tps["low_err_sum"],
        "low_cnt": tps["low_cnt"],
        "barrier_err": tps["barrier_err"],
        "jsd": tps["jsd"],
    }
    atomic_save_npz(ps_p, ps_save)
    total_sec = round(elapsed_prev + (time.perf_counter() - t0), 1)
    sres = {
        "task_id": tid,
        "arm": arm_name,
        "seed": seed,
        "params": sum(p.numel() for p in head.parameters()),
        "epochs": epochs,
        "lr_mode": lr_mode,
        "best_epoch": best_ep,
        "elapsed_sec": total_sec,
        "val_best": best_val_m,
        "test_metrics": tm,
        "scale_audit": scale_audit,
    }
    atomic_write_json(js_p, sres)
    if last_ck.is_file():
        last_ck.unlink()
    print(
        f"  [DONE {tid}] ep={best_ep}/{epochs} val={best_val_mae:.4f} | "
        f"TEST MAE={tm['curve_MAE']:.4f} 1RT={tm['low_mae_1RT']:.4f} "
        f"barrier={tm['barrier_MAE']:.3f} span_med={tm['span_ratio_median']:.3f} ({total_sec:.0f}s)",
        flush=True,
    )
    return True


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Unified resumable runner for k_max=5 spectrum verification and matched classical controls."
    )
    ap.add_argument("--results-dir", type=Path, default=AUDIT_DIR, help="Output directory for summary JSON/CSV files.")
    ap.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR, help="Directory containing archived 04_checkpoints.")
    ap.add_argument("--cache-file", type=Path, default=CACHE_FILE, help="Path to themol_70k_features.pt.")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="Directory for per-run atomic resume JSON/NPZ files.")
    ap.add_argument("--mid-ckpt-dir", type=Path, default=CKPTS_DIR, help="Directory for temporary checkpoints.")
    ap.add_argument("--disable-battery-guard", action="store_true", help="Disable macOS pmset low-battery pause check.")
    ap.add_argument("--low-battery-pct", type=int, default=5, help="Low-battery pause threshold on macOS Battery Power.")
    ap.add_argument("--write-progress-report", action="store_true", help="Also emit an intermediate markdown progress log.")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    global AUDIT_DIR, CKPT_DIR, ARCHIVED_P2_DIR, P3_RUNS_DIR, V1_HEADS_DIR
    global RUNS_DIR, CKPTS_DIR, BATTERY_GUARD_ENABLED, LOW_BATTERY_THRESHOLD

    args = parse_args(argv)
    AUDIT_DIR = args.results_dir.resolve()
    CKPT_DIR = args.ckpt_dir.resolve()
    ARCHIVED_P2_DIR = CKPT_DIR / "Rebuttal_Controls" / "phase2_fewshot_runs"
    P3_RUNS_DIR = CKPT_DIR / "Rebuttal_Controls" / "phase3_runs"
    V1_HEADS_DIR = CKPT_DIR / "V1_QFH_and_Heads"
    RUNS_DIR = args.runs_dir.resolve()
    CKPTS_DIR = args.mid_ckpt_dir.resolve()
    BATTERY_GUARD_ENABLED = not args.disable_battery_guard
    LOW_BATTERY_THRESHOLD = args.low_battery_pct
    cache_file = args.cache_file.resolve()

    t0 = time.perf_counter()
    torch.set_num_threads(2)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CKPTS_DIR.mkdir(parents=True, exist_ok=True)

    batt0 = read_battery_status()
    print(
        f"[START run_k5_audit_all.py] time={now_iso()} | python={Path(sys.executable).name} ({sys.version.split()[0]}) | "
        f"torch={torch.__version__} | threads={torch.get_num_threads()} | batt={batt0['raw']}",
        flush=True,
    )

    param_audit = verify_k5_param_alignment()
    print("[PARAM AUDIT PASS] " + ", ".join(f"{k}={v['TOTAL']}" for k, v in param_audit.items()), flush=True)
    migrated = migrate_valid_legacy_step1_runs()
    if migrated:
        print(f"[MIGRATION] Reused {migrated} completed Stage 2 run(s) from step1_runs/", flush=True)

    stage0_data: Optional[Dict[str, Any]] = None
    stage1_data: Optional[Dict[str, Any]] = None
    stage2_data: Optional[Dict[str, Any]] = None

    try:
        # ---- Stage 0 ----
        check_battery_or_raise("before Stage 0")
        s0_path = AUDIT_DIR / "spectrum_verification.json"
        stage0_data = is_valid_json_file(s0_path, ("verdict", "test_a_random_params", "test_b_trained_checkpoints"))
        if not stage0_mod.complete_spectrum(stage0_data):
            stage0_data = None
        if stage0_data is not None:
            print(f"[RESUME SKIP Stage 0] Existing valid spectrum_verification.json (k_max=5 confirmed={stage0_data['verdict']['confirmed_exact_k_max_equals_5']})", flush=True)
        else:
            print("\n=== [Stage 0] Running Real Codebase & Checkpoint Spectrum Verification ===", flush=True)
            stage0_mod.main([
                "--ckpt-dir", str(CKPT_DIR),
                "--cache-file", str(cache_file),
                "--output", str(s0_path),
            ])
            candidate = json.loads(s0_path.read_text(encoding="utf-8"))
            if not stage0_mod.complete_spectrum(candidate):
                raise ValueError("Refusing to continue without 12 verified checkpoints")
            stage0_data = candidate

        # Shared dataset & test metadata
        cache = load_cache(cache_file)
        split_code = cache["split_code"].numpy()
        val_idx = np.nonzero(split_code == 1)[0]
        test_idx = np.nonzero(split_code == 2)[0]
        ids_test = cache["ids"][test_idx].numpy()
        chiral_test = (cache["meta"][test_idx, 1].numpy() >= 0.5)
        gcodes_test, _ = load_test_group_keys(ids_test)

        # Stage 1 precomputation
        nested = build_nested_fewshot_indices(cache)
        subset_hashes: Dict[str, str] = {}
        for n_tr in FEWSHOT_DISPLAY_ORDER:
            sids = cache["ids"][nested[n_tr]].numpy().tolist()
            h = hashlib.sha256(",".join(map(str, sids)).encode("utf-8")).hexdigest()
            subset_hashes[str(n_tr)] = h
            print(f"[SUBSET HASH] N={n_tr:4d} (len={len(sids)}): sha256={h[:16]}...", flush=True)

        val_batches, _, _ = build_sorted_batches(cache, val_idx, bs=128)
        val_meta = collect_val_targets_meta(val_batches)
        test_batches, test_sorted, test_inv = build_sorted_batches(cache, test_idx, bs=128)
        test_meta = collect_val_targets_meta(test_batches)
        test_angles_deg_sorted = np.rad2deg(cache["angles_rad"][test_sorted].float().numpy())
        sym_batch = collate_indices(cache, nested[50][:32], need_spd=True)

        # Stage 2 test tensors & archived references
        t_idx_t = torch.as_tensor(test_idx, dtype=torch.long)
        test_targs = cache["targets_kj"][t_idx_t].float()
        test_ang_rad = cache["angles_rad"][t_idx_t].float()
        test_ang_deg = np.rad2deg(test_ang_rad.numpy())
        test_chiral = cache["meta"][t_idx_t, 1:2].float()
        test_true_span = (test_targs.amax(-1) - test_targs.amin(-1)).numpy()
        q75 = float(np.quantile(test_true_span, 0.75))
        q4_mask = test_true_span >= q75
        ref_summaries, ref_ps = load_archived_v1_references(
            test_targs, test_ang_rad, test_ang_deg, test_chiral, chiral_test, q4_mask
        )

        # Initial summary refresh
        stage1_data = refresh_stage1_outputs(subset_hashes, gcodes_test, chiral_test, t0)
        stage2_data = refresh_stage2_outputs(param_audit, ref_summaries, ref_ps, gcodes_test, t0)
        if args.write_progress_report:
            write_overnight_report("RUNNING_STAGE1", stage0_data, stage1_data, stage2_data, t0)

        # ---- Stage 1 (Highest Priority): N = 100 -> 250 -> 500 -> 50 -> 1000 ----
        print("\n=== [Stage 1] 2D Few-Shot FourierMLP (k_max=5): N = 100 -> 250 -> 500 -> 50 -> 1000 ===", flush=True)
        for n_tr in FEWSHOT_ORDER:
            print(f"\n--- [Stage 1] N_train = {n_tr} ---", flush=True)
            for s in FEWSHOT_SEEDS:
                ran = run_stage1_task(
                    n_tr, s, nested[n_tr], cache,
                    val_batches, val_meta, test_batches, test_meta,
                    test_angles_deg_sorted, test_inv, sym_batch, epochs=100,
                )
                if ran:
                    stage1_data = refresh_stage1_outputs(subset_hashes, gcodes_test, chiral_test, t0)
                    if args.write_progress_report:
                        write_overnight_report("RUNNING_STAGE1", stage0_data, stage1_data, stage2_data, t0)
                check_battery_or_raise(f"after stage1 N={n_tr} s={s}")

        # ---- Stage 2: Frozen 56k V1 k_max=5 Classical Controls ----
        print("\n=== [Stage 2] Frozen 56k V1 k_max=5 Classical Controls ===", flush=True)
        if args.write_progress_report:
            write_overnight_report("RUNNING_STAGE2", stage0_data, stage1_data, stage2_data, t0)
        for spec in STAGE2_ARMS:
            print(f"\n--- [Stage 2] Arm = {spec['name']} ({spec['epochs']}ep, {spec['lr_mode']}) ---", flush=True)
            for s in V1_SEEDS:
                ran = run_stage2_task(
                    spec, s, cache, test_targs, test_ang_rad, test_ang_deg,
                    test_chiral, chiral_test, q4_mask, test_true_span,
                )
                if ran:
                    stage2_data = refresh_stage2_outputs(param_audit, ref_summaries, ref_ps, gcodes_test, t0)
                    if args.write_progress_report:
                        write_overnight_report("RUNNING_STAGE2", stage0_data, stage1_data, stage2_data, t0)
                check_battery_or_raise(f"after stage2 {spec['name']} s={s}")

        stage1_data = refresh_stage1_outputs(subset_hashes, gcodes_test, chiral_test, t0)
        stage2_data = refresh_stage2_outputs(param_audit, ref_summaries, ref_ps, gcodes_test, t0)
        if args.write_progress_report:
            write_overnight_report(
                "ALL_COMPLETED",
                stage0_data, stage1_data, stage2_data, t0,
                note="Stage 0 + Stage 1 (25/25) + Stage 2 (12/12) completed.",
            )
        print(f"\n[ALL COMPLETED] Finished Stage 0 + Stage 1 + Stage 2 in {(time.perf_counter()-t0)/60.0:.2f} min", flush=True)

    except LowBatteryStop as lbs:
        msg = f"Low-battery pause triggered: {lbs}. Resume by re-running run_k5_audit_all.py."
        print(f"\n[LOW BATTERY GRACEFUL STOP] {msg}", flush=True)
        if args.write_progress_report:
            write_overnight_report("LOW_BATTERY_PAUSED", stage0_data, stage1_data, stage2_data, t0, note=msg)
        sys.exit(0)


if __name__ == "__main__":
    main()
