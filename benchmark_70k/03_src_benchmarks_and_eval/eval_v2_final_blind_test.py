#!/usr/bin/env python3
"""V2.0 GrappaGPS-3D-Lite Final One-Shot Blind Test Unsealing & Step 6 External Leaderboard.

Strict redlines:
- NEVER modifies V1 artifacts (final_release/, external_benchmarks/, checkpoints/, step4_runs/, cache/)
  or any existing V2 training checkpoints / validation reports.
- ALL new outputs are written exclusively to benchmark_70k/v2_3dlite/final_test_release/.
- In --smoke-test mode, NEVER accesses test split (split_code == 2)! Runs extraction, inference,
  bootstrap, and report rendering strictly on val[:32] (split_code == 1), while auditing Step 6
  external benchmark manifest & JSON/npz metadata read-only.
- Only formal execution (without --smoke-test) unseals test (split_code == 2, n=7,016) once,
  using strictly read-only SQLite (mode=ro&immutable=1, PRAGMA query_only=ON) and strictly frozen
  train_full standardization buffers stored inside each locked checkpoint (zero fitting on test).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

EVAL_DIR = Path(__file__).resolve().parent
BENCH_DIR = EVAL_DIR.parent
ROOT_DIR = BENCH_DIR.parent
SRC_MODELS_DIR = BENCH_DIR / "02_src_models_and_training"
V2_SRC_DIR = SRC_MODELS_DIR / "v2_3dlite"
V2_DIR = BENCH_DIR / "04_checkpoints" / "V2_3DLite"
for _p in (SRC_MODELS_DIR, V2_SRC_DIR, EVAL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extract_3dlite_cache import (
    N_FEAT_3D,
    compute_3dlite_radar_from_conformer,
    extract_single_molecule_3dlite,
)
from extract_3dlite_full_cache import (
    _worker_extract_v20,
    atomic_torch_save,
    fetch_chemistry_blobs,
)
from model_3dlite import GrappaGPS3DLite
from models import align_zero_gauge, reverse_batch_axis
from run_overnight import now_iso
from run_v2_10k_pilot import collate_3dlite, verify_3dlite_axis_symmetry
from run_v2_56k_3seed import (
    V1_56K_SOURCES,
    aggregate_seed_metrics,
    atomic_write_json,
    atomic_write_text,
    collect_val_targets_meta,
    compute_metrics_from_raw,
    predict_raw_on_batches,
)
from train_backbone import CACHE_FILE, RT_KJ, load_cache, make_model

FINAL_DIR = BENCH_DIR / "05_results_and_figures" / "v2_3dlite"
SPLITS_DIR = BENCH_DIR / "01_data_and_cache" / "splits"
EXT_DIR = BENCH_DIR / "05_results_and_figures" / "step6_external_benchmarks"
EXT_CACHE_DIR = EXT_DIR / "cache"
EXT_SUMMARY_JSON = EXT_DIR / "external_benchmark_summary.json"
V2_56K_SEEDS = (42, 123, 2026)

# Exact mapping of Step 6 cached external baselines (read-only)
STEP6_TRACK_A_SPECS = [
    ("MMFF94s_Drive", "MMFF94s (Drive)", "geoms_mmffdrive_n200.npz", "mmff_ok"),
    ("OpenFF_Sage_2.3.0_Drive", "OpenFF Sage 2.3.0 (Drive)", "openff_sage230_mmffdrive_n200.npz", "ok"),
    ("AIMNet2_Drive", "AIMNet2 wB97M-D3 (Drive)", "aimnet2_mmffdrive_n200.npz", "ok"),
]
STEP6_TRACK_B_SPECS = [
    ("MMFF94s_DFT3D", "MMFF94s (DFT-3D SP)", "mmff94s_dft3d_n200.npz", "ok"),
    ("OpenFF_Sage_2.3.0", "OpenFF Sage 2.3.0 (DFT-3D SP)", "openff_sage230_dft3d_n200.npz", "ok"),
    ("GFN2_xTB", "GFN2-xTB (DFT-3D SP)", "gfn2_xtb_dft3d_n200.npz", "ok"),
    ("AIMNet2_wB97M_D3", "AIMNet2 wB97M-D3 (DFT-3D SP)", "aimnet2_dft3d_n200.npz", "ok"),
]


def discover_step6_external_manifest() -> Dict[str, Any]:
    """Read-only discovery & schema validation of Step 6 external benchmark CSV, JSON, and .npz caches."""
    assert EXT_SUMMARY_JSON.is_file(), f"Missing Step 6 summary JSON: {EXT_SUMMARY_JSON}"
    ext_summary = json.loads(EXT_SUMMARY_JSON.read_text(encoding="utf-8"))

    # Auto-locate stratified CSV referenced by Step 6 JSON (fallback to glob)
    p6b_prim = ext_summary["part6b_primary_dft_single_point"]
    p6b_sec = ext_summary["part6b_secondary_mmff_drive"]
    csv_path = SPLITS_DIR / "stratified_test_200_dft3d.csv"
    if not csv_path.is_file():
        cands = sorted(SPLITS_DIR.glob("stratified_test_*.csv"))
        assert cands, f"No stratified_test_*.csv found in {SPLITS_DIR}"
        csv_path = cands[0]

    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "test_pos": int(row["test_pos"]),
                    "cache_idx": int(row["cache_idx"]),
                    "id": int(row["id"]),
                    "group_key": row["group_key"],
                    "has_chiral_tag": int(row["has_chiral_tag"]),
                    "barrier_quartile": row["barrier_quartile"],
                    "stratum": row["stratum"],
                }
            )
    n_sub = len(rows)
    assert n_sub > 0, f"Empty Step 6 stratified CSV: {csv_path}"

    # Verify all Step 6 JSON entries and .npz cache files exist with exact shape [n_sub, 24]
    track_a_meta: Dict[str, Any] = {}
    for key, disp, npz_name, ok_field in STEP6_TRACK_A_SPECS:
        assert key in p6b_sec["models"], f"Missing Track A key {key} in Step 6 JSON!"
        npz_path = EXT_CACHE_DIR / npz_name
        assert npz_path.is_file(), f"Missing Step 6 cache npz: {npz_path}"
        with np.load(npz_path) as z:
            assert z["pred_kj"].shape == (n_sub, 24), f"{npz_name} pred_kj shape mismatch: {z['pred_kj'].shape}"
            assert ok_field in z, f"{npz_name} missing ok field '{ok_field}'"
        m_ref = p6b_sec["models"][key]
        track_a_meta[key] = {
            "display_name": disp,
            "npz_file": str(npz_path),
            "ok_field": ok_field,
            "n_total": n_sub,
            "n_valid": int(m_ref["n_valid"]),
            "clash_rate_pct": float(m_ref["clash_rate_pct"]),
            "e2e_ms_per_scan": float(m_ref["end_to_end_ms_per_scan"]),
            "json_all": m_ref["all_samples"],
            "json_clean": m_ref["clash_filtered"],
        }

    track_b_meta: Dict[str, Any] = {}
    for key, disp, npz_name, ok_field in STEP6_TRACK_B_SPECS:
        assert key in p6b_prim["models"], f"Missing Track B key {key} in Step 6 JSON!"
        npz_path = EXT_CACHE_DIR / npz_name
        assert npz_path.is_file(), f"Missing Step 6 cache npz: {npz_path}"
        with np.load(npz_path) as z:
            assert z["pred_kj"].shape == (n_sub, 24), f"{npz_name} pred_kj shape mismatch: {z['pred_kj'].shape}"
            assert ok_field in z, f"{npz_name} missing ok field '{ok_field}'"
        m_ref = p6b_prim["models"][key]
        track_b_meta[key] = {
            "display_name": disp,
            "npz_file": str(npz_path),
            "ok_field": ok_field,
            "n_total": n_sub,
            "n_valid": int(m_ref["per_seed"]["0"]["n_valid"]),
            "ms_per_scan_cpu": float(m_ref["ms_per_scan_cpu"]),
            "json_metrics": m_ref["per_seed"]["0"],
        }

    step6_v1_full_mae = float(ext_summary["part6a_full_test"]["models"]["GrappaGPS"]["curve_MAE_mean"])
    step6_v1_200_mae = float(p6b_prim["models"]["GrappaGPS"]["curve_MAE_mean"])
    mmff_drive_ms_med = float(p6b_sec["mmff_drive_ms_median"])

    print(
        f"[STEP 6 DISCOVERY PASS] csv={csv_path.name} (n={n_sub}), "
        f"Track-A={list(track_a_meta.keys())}, Track-B={list(track_b_meta.keys())}, "
        f"mmff_drive_med={mmff_drive_ms_med:.1f}ms",
        flush=True,
    )
    return {
        "csv_path": str(csv_path),
        "n_subset": n_sub,
        "rows": rows,
        "mmff_drive_ms_median": mmff_drive_ms_med,
        "step6_v1_full_mae": step6_v1_full_mae,
        "step6_v1_200_mae": step6_v1_200_mae,
        "track_a": track_a_meta,
        "track_b": track_b_meta,
    }


def compute_thermo_metrics_exact(
    pred: np.ndarray,
    targ: np.ndarray,
    angles_deg: np.ndarray,
    ok_mask: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Exact Step-6-compatible PES + downstream thermodynamic metrics (mean & median)."""
    n_total = targ.shape[0]
    if ok_mask is None:
        ok_mask = np.isfinite(pred).all(axis=1)
    else:
        ok_mask = ok_mask & np.isfinite(pred).all(axis=1)

    n_ok = int(ok_mask.sum())
    cov = 100.0 * n_ok / max(1, n_total)
    if n_ok == 0:
        return {"coverage_pct": 0.0, "n_valid": 0, "n_total": n_total}, {}

    p = pred[ok_mask].astype(np.float64)
    t = targ[ok_mask].astype(np.float64)
    ang = angles_deg[ok_mask].astype(np.float64)

    p = p - p.min(axis=1, keepdims=True)
    t = t - t.min(axis=1, keepdims=True)

    diff = p - t
    abs_err = np.abs(diff)
    scan_mae = abs_err.mean(axis=1)

    low_mask = t <= RT_KJ
    low_cnt = low_mask.sum(axis=1).astype(np.float64)
    low_err_sum = (abs_err * low_mask).sum(axis=1)
    low_mae_1rt = float(low_err_sum.sum() / max(1.0, float(low_cnt.sum())))

    pc = p - p.mean(axis=1, keepdims=True)
    tc = t - t.mean(axis=1, keepdims=True)
    denom = np.sqrt((pc ** 2).sum(axis=1) * (tc ** 2).sum(axis=1))
    pearson_r = np.where(denom > 1e-10, (pc * tc).sum(axis=1) / np.maximum(1e-10, denom), 0.0)
    pearson_gt_09 = 100.0 * float((pearson_r > 0.9).mean())

    p_span = p.max(axis=1) - p.min(axis=1)
    t_span = t.max(axis=1) - t.min(axis=1)
    barrier_err = np.abs(p_span - t_span)
    vspan = t_span > 1e-3
    span_ratios = p_span[vspan] / t_span[vspan]

    idx_pmin = np.argmin(p, axis=1)
    idx_tmin = np.argmin(t, axis=1)
    phi_p = ang[np.arange(n_ok), idx_pmin]
    phi_t = ang[np.arange(n_ok), idx_tmin]
    ang_err = np.abs(((phi_p - phi_t + 180.0) % 360.0) - 180.0)
    minima_hit_15 = 100.0 * float((ang_err < 15.0).mean())

    def boltz_prob(e: np.ndarray) -> np.ndarray:
        x = -(e - e.min(axis=1, keepdims=True)) / RT_KJ
        ex = np.exp(np.clip(x, -80.0, 0.0))
        return ex / np.maximum(1e-12, ex.sum(axis=1, keepdims=True))

    pp = boltz_prob(p)
    pt = boltz_prob(t)
    pm = 0.5 * (pp + pt)
    eps = 1e-12
    kl_p = (pp * np.log2(np.maximum(eps, pp) / np.maximum(eps, pm))).sum(axis=1)
    kl_t = (pt * np.log2(np.maximum(eps, pt) / np.maximum(eps, pm))).sum(axis=1)
    jsd = 0.5 * (kl_p + kl_t)

    metrics = {
        "n_valid": n_ok,
        "n_total": n_total,
        "coverage_pct": round(cov, 2),
        "curve_MAE": round(float(abs_err.mean()), 4),
        "curve_MAE_median": round(float(np.median(scan_mae)), 4),
        "curve_RMSE": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "low_mae_1RT": round(low_mae_1rt, 4),
        "Pearson_r": round(float(pearson_r.mean()), 4),
        "Pearson_r_median": round(float(np.median(pearson_r)), 4),
        "Pearson_r_gt_0.9_pct": round(pearson_gt_09, 2),
        "barrier_MAE": round(float(barrier_err.mean()), 4),
        "barrier_MAE_median": round(float(np.median(barrier_err)), 4),
        "minima_angle_err_deg": round(float(ang_err.mean()), 2),
        "minima_hit_15deg_pct": round(minima_hit_15, 2),
        "boltzmann_JSD_298K": round(float(jsd.mean()), 4),
        "boltzmann_JSD_298K_median": round(float(np.median(jsd)), 4),
        "span_ratio_mean": round(float(span_ratios.mean()), 4) if vspan.any() else 1.0,
        "span_ratio_median": round(float(np.median(span_ratios)), 4) if vspan.any() else 1.0,
        "curve_bias": round(float(diff.mean()), 4),
    }

    def scatter(arr: np.ndarray, fill: float = np.nan) -> np.ndarray:
        out = np.full(n_total, fill, dtype=np.float64)
        out[ok_mask] = arr
        return out

    per_scan = {
        "ok": ok_mask,
        "scan_mae": scatter(scan_mae),
        "low_err_sum": scatter(low_err_sum),
        "low_cnt": scatter(low_cnt, fill=0.0),
        "low_mae_mol": scatter(low_err_sum / np.maximum(1.0, low_cnt)),
        "pearson_r": scatter(pearson_r),
        "barrier_err": scatter(barrier_err),
        "ang_err": scatter(ang_err),
        "jsd": scatter(jsd),
        "pred_span": scatter(p_span),
    }
    return metrics, per_scan


def paired_bootstrap_ci(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    higher_is_better: bool = False,
    a_num: Optional[np.ndarray] = None,
    b_num: Optional[np.ndarray] = None,
    cnt: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Paired molecule-level bootstrap 95% CI (B=2,000, seed=42) & win rate (%).

    Computes Delta = A - B:
      - If higher_is_better=False (error/JSD): Delta < 0 favors A, win_rate = P(a_i < b_i).
      - If higher_is_better=True (Pearson_r):  Delta > 0 favors A, win_rate = P(a_i > b_i).
    When (a_num, b_num, cnt) are supplied (for pooled 1RT), bootstrap resamples
    ratio sum(num)/sum(cnt) to match the dataset-level pooled 1RT delta exactly.
    """
    valid = np.isfinite(a_vals) & np.isfinite(b_vals)
    if a_num is not None and b_num is not None and cnt is not None:
        valid = valid & np.isfinite(a_num) & np.isfinite(b_num) & (cnt > 0)
    n = int(valid.sum())
    if n == 0:
        return {
            "n_paired": 0,
            "delta": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "prob_a_better": 0.0,
            "win_rate_pct": 0.0,
            "higher_is_better": higher_is_better,
        }

    av = a_vals[valid].astype(np.float64)
    bv = b_vals[valid].astype(np.float64)
    rng = np.random.default_rng(seed)

    if higher_is_better:
        win_rate = 100.0 * float((av > bv).mean())
    else:
        win_rate = 100.0 * float((av < bv).mean())

    boot_diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    if a_num is not None and b_num is not None and cnt is not None:
        an = a_num[valid].astype(np.float64)
        bn = b_num[valid].astype(np.float64)
        cn = cnt[valid].astype(np.float64)
        obs = float(an.sum() / cn.sum() - bn.sum() / cn.sum())
        dnum = an - bn
        for s in range(0, n_boot, chunk):
            e = min(n_boot, s + chunk)
            idx = rng.integers(0, n, size=(e - s, n))
            boot_diffs[s:e] = dnum[idx].sum(axis=1) / np.maximum(1.0, cn[idx].sum(axis=1))
    else:
        diff = av - bv
        obs = float(diff.mean())
        for s in range(0, n_boot, chunk):
            e = min(n_boot, s + chunk)
            idx = rng.integers(0, n, size=(e - s, n))
            boot_diffs[s:e] = diff[idx].mean(axis=1)

    ci_lo, ci_hi = [float(x) for x in np.percentile(boot_diffs, [2.5, 97.5])]
    prob_better = float((boot_diffs > 0.0).mean()) if higher_is_better else float((boot_diffs < 0.0).mean())
    return {
        "n_paired": n,
        "delta": round(obs, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "prob_a_better": round(prob_better, 4),
        "win_rate_pct": round(win_rate, 2),
        "higher_is_better": higher_is_better,
    }


def extract_or_load_radar_cache(
    cache: Dict[str, torch.Tensor],
    eval_idx: np.ndarray,
    out_file: Path,
    workers: int,
    smoke: bool,
) -> Dict[str, Any]:
    """Extract (or reuse) V2.0 38-dim 3D-Lite radar cache for eval_idx (NO stat fitting on test!)."""
    split_code = cache["split_code"].numpy()
    if smoke:
        assert bool((split_code[eval_idx] == 1).all()), "REDLINE BREACH: smoke mode touched non-val!"
        assert not bool((split_code[eval_idx] == 2).any()), "REDLINE BREACH: smoke mode touched test!"
    else:
        assert bool((split_code[eval_idx] == 2).all()), "Expected split_code == 2 for formal blind test!"

    if out_file.is_file():
        pack = torch.load(out_file, map_location="cpu", weights_only=True)
        if np.array_equal(pack["cache_indices"].numpy(), eval_idx):
            assert "feat_mean" not in pack and "feat_std" not in pack, (
                "REDLINE BREACH: test radar cache must NEVER store fitted feat_mean/feat_std!"
            )
            print(f"[CACHE REUSE] Loaded existing eval radar cache: {out_file.name}", flush=True)
            return pack

    n_total = len(eval_idx)
    ids_sel = cache["ids"][eval_idx].numpy()
    angles_sel = cache["angles_rad"][eval_idx].float().numpy()
    cblobs = fetch_chemistry_blobs([int(x) for x in ids_sel.tolist()])

    # Axis-reversal invariance assertion on first 8 valid molecules
    max_ax_err = 0.0
    n_chk = 0
    for pos in range(min(32, n_total)):
        rid = int(ids_sel[pos])
        chem = json.loads(zlib.decompress(cblobs[rid]))
        f_fwd, e_ok, s_ok, _, dbg = extract_single_molecule_3dlite(
            chem, angles_sel[pos], verify_dihedral=True
        )
        if e_ok == 0 or s_ok == 0 or dbg is None:
            continue
        mol_dbg, coords_dbg, gq_dbg = dbg
        tor_rev = tuple(int(v) for v in reversed(chem["ordered_torsion"]))
        f_rev, s_rev = compute_3dlite_radar_from_conformer(
            mol_dbg, coords_dbg, tor_rev, angles_sel[pos], gq_dbg, verify_dihedral=True
        )
        assert s_rev == 1
        err = float(np.abs(f_fwd - f_rev).max())
        max_ax_err = max(max_ax_err, err)
        assert err < 1e-4, f"Eval feature axis-reversal err {err:.2e} >= 1e-4 on id={rid}"
        n_chk += 1
        if n_chk >= 8:
            break
    assert n_chk == 8, f"Expected 8 valid molecules for feature axis check, got {n_chk}"
    print(f"[FEATURE AXIS-REVERSAL CHECK PASS] n={n_chk}, max_err={max_ax_err:.2e}", flush=True)

    feats = np.zeros((n_total, 24, N_FEAT_3D), dtype=np.float16)
    embed_ok = np.zeros(n_total, dtype=np.uint8)
    split_valid = np.zeros(n_total, dtype=np.uint8)
    ms_arr = np.zeros(n_total, dtype=np.float32)

    tasks = [(pos, cblobs[int(ids_sel[pos])], angles_sel[pos]) for pos in range(n_total)]
    t0 = time.perf_counter()
    done = 0
    print(
        f"[EXTRACT EVAL RADAR] mode={'SMOKE_VAL32' if smoke else 'BLIND_TEST_7016'}, "
        f"n={n_total}, workers={workers}",
        flush=True,
    )
    if workers <= 1:
        for t in tasks:
            pos, f16, e_ok, s_ok, ms = _worker_extract_v20(t)
            feats[pos] = f16
            embed_ok[pos] = e_ok
            split_valid[pos] = s_ok
            ms_arr[pos] = ms
            done += 1
            if done % 1000 == 0 or done == n_total:
                print(
                    f"  [{done:4d}/{n_total}] embed_ok={100.0*embed_ok[:done].mean():.2f}% "
                    f"mean_ms={ms_arr[:done].mean():.2f} wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    else:
        chunk = 4 if smoke else 24
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for pos, f16, e_ok, s_ok, ms in pool.map(_worker_extract_v20, tasks, chunksize=chunk):
                feats[pos] = f16
                embed_ok[pos] = e_ok
                split_valid[pos] = s_ok
                ms_arr[pos] = ms
                done += 1
                if done % 1000 == 0 or done == n_total:
                    print(
                        f"  [{done:4d}/{n_total}] embed_ok={100.0*embed_ok[:done].mean():.2f}% "
                        f"mean_ms={ms_arr[:done].mean():.2f} wall={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    assert np.isfinite(feats.astype(np.float32)).all(), "Non-finite values in eval 3D-Lite cache!"
    wall_sec = time.perf_counter() - t0
    # NOTE: Strictly NO feat_mean / feat_std computed or saved on eval/test split!
    payload = {
        "cache_indices": torch.from_numpy(eval_idx.astype(np.int64)),
        "ids": torch.from_numpy(ids_sel.astype(np.int64)),
        "split_code": torch.from_numpy(split_code[eval_idx].astype(np.uint8)),
        "radar_3d": torch.from_numpy(feats),
        "embed_ok": torch.from_numpy(embed_ok),
        "split_valid": torch.from_numpy(split_valid),
        "extract_ms": torch.from_numpy(ms_arr),
        "meta": {
            "mode": "SMOKE_VAL_32" if smoke else "BLIND_TEST_7016",
            "n_total": n_total,
            "workers": int(workers),
            "embed_ok_pct": round(100.0 * float(embed_ok.mean()), 2),
            "split_valid_pct": round(100.0 * float(split_valid.mean()), 2),
            "mean_ms_per_mol": round(float(ms_arr.mean()), 2),
            "median_ms_per_mol": round(float(np.median(ms_arr)), 2),
            "total_wall_sec": round(wall_sec, 2),
            "feature_axis_rev_max_err": float(f"{max_ax_err:.2e}"),
        },
    }
    atomic_torch_save(payload, out_file)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"[SAVED EVAL CACHE] {out_file.name} ({size_mb:.2f} MB) | meta={json.dumps(payload['meta'])}", flush=True)
    return payload


def run_full_inference_suite(
    eval_batches: List[Dict[str, torch.Tensor]],
    eval_meta: Dict[str, torch.Tensor],
    angles_deg_sorted: np.ndarray,
    sym_batch: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Run read-only inference for locked V1 (42/43/44) & V2.0 (42/123/2026) 56k models."""
    targ_np = eval_meta["targets_kj"].numpy()
    chiral_np = eval_meta["chiral"].numpy()
    achiral_np = ~chiral_np

    # --- V1 56k 3 seeds ---
    v1_per_seed: Dict[str, Any] = {}
    v1_raw_list: List[torch.Tensor] = []
    v1_scan_mae_seeds: List[np.ndarray] = []
    v1_low_err_seeds: List[np.ndarray] = []
    v1_low_cnt_ref: Optional[np.ndarray] = None
    v1_ms_list: List[float] = []
    v1_params = 232086
    v1_axis_err = 0.0

    for idx_s, (s, ckpt_path, _) in enumerate(V1_56K_SOURCES):
        assert ckpt_path.is_file(), f"Missing locked V1 56k checkpoint: {ckpt_path}"
        m = make_model("GrappaGPS")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        v1_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        if idx_s == 0:
            m.eval()
            with torch.no_grad():
                of = m(sym_batch)["pred_raw"]
                orv = m(reverse_batch_axis(sym_batch))["pred_raw"]
                v1_axis_err = float((of - orv).abs().max().item())
            assert v1_axis_err < 1e-4, f"V1 axis symmetry err {v1_axis_err:.2e}"
        raw_p, g_p, ms_p = predict_raw_on_batches(m, eval_batches)
        core_m = compute_metrics_from_raw(raw_p, eval_meta, ms_p, g_p)
        th_m, ps = compute_thermo_metrics_exact(raw_p.numpy(), targ_np, angles_deg_sorted)
        core_m.update({k: th_m[k] for k in (
            "curve_MAE_median", "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
            "barrier_MAE", "barrier_MAE_median", "minima_angle_err_deg", "minima_hit_15deg_pct",
            "boltzmann_JSD_298K", "boltzmann_JSD_298K_median",
        )})
        v1_per_seed[str(s)] = core_m
        v1_raw_list.append(raw_p)
        v1_scan_mae_seeds.append(ps["scan_mae"])
        v1_low_err_seeds.append(ps["low_err_sum"])
        v1_low_cnt_ref = ps["low_cnt"]
        v1_ms_list.append(ms_p)

    v1_ens_raw = torch.stack(v1_raw_list, dim=0).mean(dim=0)
    v1_ens_core = compute_metrics_from_raw(v1_ens_raw, eval_meta, float(sum(v1_ms_list)))
    v1_ens_th, v1_ens_ps = compute_thermo_metrics_exact(v1_ens_raw.numpy(), targ_np, angles_deg_sorted)
    v1_ens_core.update({k: v1_ens_th[k] for k in (
        "curve_MAE_median", "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
        "barrier_MAE", "barrier_MAE_median", "minima_angle_err_deg", "minima_hit_15deg_pct",
        "boltzmann_JSD_298K", "boltzmann_JSD_298K_median",
    )})

    # --- V2.0 56k 3 seeds ---
    v2_per_seed: Dict[str, Any] = {}
    v2_raw_list: List[torch.Tensor] = []
    v2_scan_mae_seeds: List[np.ndarray] = []
    v2_low_err_seeds: List[np.ndarray] = []
    v2_ms_list: List[float] = []
    v2_axis_errs: Dict[str, float] = {}
    v2_params = 0

    for s in V2_56K_SEEDS:
        ckpt_path = V2_DIR / f"GrappaGPS3DLite_train_full_s{s}_best.pt"
        assert ckpt_path.is_file(), f"Missing locked V2.0 56k checkpoint: {ckpt_path}"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        # Strictly load train_full feat_mean & feat_std frozen inside checkpoint!
        m = GrappaGPS3DLite(
            radar_dim=N_FEAT_3D,
            radar_hidden=48,
            fourier_ch=16,
            num_harmonics=6,
            dropout=0.05,
            feat_mean=ckpt["feat_mean"],
            feat_std=ckpt["feat_std"],
        )
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        v2_params = sum(p.numel() for p in m.parameters() if p.requires_grad)

        sym_rep = verify_3dlite_axis_symmetry(m, sym_batch)
        v2_axis_errs[str(s)] = sym_rep["max_pred_err"]

        raw_p, g_p, ms_p = predict_raw_on_batches(m, eval_batches)
        core_m = compute_metrics_from_raw(raw_p, eval_meta, ms_p, g_p)
        th_m, ps = compute_thermo_metrics_exact(raw_p.numpy(), targ_np, angles_deg_sorted)
        core_m.update({k: th_m[k] for k in (
            "curve_MAE_median", "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
            "barrier_MAE", "barrier_MAE_median", "minima_angle_err_deg", "minima_hit_15deg_pct",
            "boltzmann_JSD_298K", "boltzmann_JSD_298K_median",
        )})
        v2_per_seed[str(s)] = core_m
        v2_raw_list.append(raw_p)
        v2_scan_mae_seeds.append(ps["scan_mae"])
        v2_low_err_seeds.append(ps["low_err_sum"])
        v2_ms_list.append(ms_p)

    v2_ens_raw = torch.stack(v2_raw_list, dim=0).mean(dim=0)
    v2_ens_core = compute_metrics_from_raw(v2_ens_raw, eval_meta, float(sum(v2_ms_list)))
    v2_ens_th, v2_ens_ps = compute_thermo_metrics_exact(v2_ens_raw.numpy(), targ_np, angles_deg_sorted)
    v2_ens_core.update({k: v2_ens_th[k] for k in (
        "curve_MAE_median", "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
        "barrier_MAE", "barrier_MAE_median", "minima_angle_err_deg", "minima_hit_15deg_pct",
        "boltzmann_JSD_298K", "boltzmann_JSD_298K_median",
    )})

    # Augment mean_std summaries with thermodynamic means & gate means
    def agg_extra(seed_dict: Dict[str, Any]) -> Dict[str, Any]:
        base = aggregate_seed_metrics(list(seed_dict.values()))
        for ek in (
            "curve_MAE_median", "Pearson_r", "Pearson_r_gt_0.9_pct",
            "barrier_MAE", "minima_angle_err_deg", "minima_hit_15deg_pct",
            "boltzmann_JSD_298K", "gate_achiral_mean", "gate_chiral_mean",
        ):
            vals = [float(m[ek]) for m in seed_dict.values() if ek in m]
            if vals:
                base[ek] = round(float(np.mean(vals)), 4)
                base[f"{ek}_std"] = round(float(np.std(vals)), 4)
        return base

    v1_ms = agg_extra(v1_per_seed)
    v2_ms = agg_extra(v2_per_seed)

    # Paired Bootstrap 95% CI (B=2000, seed=42) on full eval set
    assert v1_low_cnt_ref is not None
    v1_single_mae_avg = np.mean(np.stack(v1_scan_mae_seeds, axis=0), axis=0)
    v2_single_mae_avg = np.mean(np.stack(v2_scan_mae_seeds, axis=0), axis=0)
    v1_single_1rt_sum_avg = np.mean(np.stack(v1_low_err_seeds, axis=0), axis=0)
    v2_single_1rt_sum_avg = np.mean(np.stack(v2_low_err_seeds, axis=0), axis=0)
    v1_single_1rt_mol = v1_single_1rt_sum_avg / np.maximum(1.0, v1_low_cnt_ref)
    v2_single_1rt_mol = v2_single_1rt_sum_avg / np.maximum(1.0, v1_low_cnt_ref)

    def build_pair_suite(a_mae, b_mae, a_1rt_mol, b_1rt_mol, a_1rt_sum, b_1rt_sum) -> Dict[str, Any]:
        return {
            "curve_MAE": paired_bootstrap_ci(a_mae, b_mae, n_boot=2000, seed=42, higher_is_better=False),
            "low_mae_1RT": paired_bootstrap_ci(
                a_1rt_mol, b_1rt_mol, n_boot=2000, seed=42, higher_is_better=False,
                a_num=a_1rt_sum, b_num=b_1rt_sum, cnt=v1_low_cnt_ref,
            ),
            "chiral_MAE": paired_bootstrap_ci(
                a_mae[chiral_np], b_mae[chiral_np], n_boot=2000, seed=42, higher_is_better=False
            ),
            "achiral_MAE": paired_bootstrap_ci(
                a_mae[achiral_np], b_mae[achiral_np], n_boot=2000, seed=42, higher_is_better=False
            ),
        }

    full_bootstrap = {
        "V2_Ensemble_vs_V1_Ensemble": build_pair_suite(
            v2_ens_ps["scan_mae"], v1_ens_ps["scan_mae"],
            v2_ens_ps["low_mae_mol"], v1_ens_ps["low_mae_mol"],
            v2_ens_ps["low_err_sum"], v1_ens_ps["low_err_sum"],
        ),
        "V2_SingleMean_vs_V1_SingleMean": build_pair_suite(
            v2_single_mae_avg, v1_single_mae_avg,
            v2_single_1rt_mol, v1_single_1rt_mol,
            v2_single_1rt_sum_avg, v1_single_1rt_sum_avg,
        ),
    }

    return {
        "v1": {
            "params": v1_params,
            "seeds": [s for s, _, _ in V1_56K_SOURCES],
            "axis_rev_max_err": v1_axis_err,
            "per_seed": v1_per_seed,
            "mean_std": v1_ms,
            "ensemble": v1_ens_core,
            "raw_seeds": v1_raw_list,
            "raw_ens": v1_ens_raw,
            "ens_ps": v1_ens_ps,
        },
        "v2": {
            "params": v2_params,
            "seeds": list(V2_56K_SEEDS),
            "axis_rev_max_err": v2_axis_errs,
            "per_seed": v2_per_seed,
            "mean_std": v2_ms,
            "ensemble": v2_ens_core,
            "raw_seeds": v2_raw_list,
            "raw_ens": v2_ens_raw,
            "ens_ps": v2_ens_ps,
        },
        "full_bootstrap": full_bootstrap,
    }


def evaluate_step6_subset_leaderboard(
    step6_info: Dict[str, Any],
    eval_sorted_cache_idx: np.ndarray,
    eval_sorted_ids: np.ndarray,
    eval_sorted_targs: np.ndarray,
    eval_sorted_angles_deg: np.ndarray,
    suite: Dict[str, Any],
    radar_meta: Dict[str, Any],
    smoke: bool,
) -> Dict[str, Any]:
    """Align V1 & V2.0 onto Step 6's exact stratified n=200 test subset (or val[:32] dry-run in smoke)."""
    v1_single_ms = float(suite["v1"]["mean_std"]["nn_ms_per_scan_cpu"])
    v1_ens_ms = float(suite["v1"]["ensemble"]["nn_ms_per_scan_cpu"])
    v2_ext_med = float(radar_meta["median_ms_per_mol"])
    v2_single_med_ms = round(v2_ext_med + float(suite["v2"]["mean_std"]["nn_ms_per_scan_cpu"]), 2)
    v2_ens_med_ms = round(v2_ext_med + float(suite["v2"]["ensemble"]["nn_ms_per_scan_cpu"]), 2)

    if smoke:
        # Smoke mode: test split is STRICTLY SEALED! Exercise Track A/B & paired bootstrap on val[:32]
        # while reporting the verified Step 6 external reference JSON stats separately.
        n_s = len(eval_sorted_cache_idx)
        sub_t = eval_sorted_targs
        sub_ang = eval_sorted_angles_deg
        v1_ens_sub = suite["v1"]["raw_ens"].numpy()
        v2_ens_sub = suite["v2"]["raw_ens"].numpy()
        v1_s_th, v1_s_ps = compute_thermo_metrics_exact(v1_ens_sub, sub_t, sub_ang)
        v2_s_th, v2_s_ps = compute_thermo_metrics_exact(v2_ens_sub, sub_t, sub_ang)
        smoke_boot = {
            "V2_Ensemble_vs_V1_Ensemble_val32_dryrun": {
                "curve_MAE": paired_bootstrap_ci(v2_s_ps["scan_mae"], v1_s_ps["scan_mae"], n_boot=2000, seed=42),
                "low_mae_1RT": paired_bootstrap_ci(
                    v2_s_ps["low_mae_mol"], v1_s_ps["low_mae_mol"], n_boot=2000, seed=42,
                    a_num=v2_s_ps["low_err_sum"], b_num=v1_s_ps["low_err_sum"], cnt=v1_s_ps["low_cnt"],
                ),
                "Pearson_r": paired_bootstrap_ci(
                    v2_s_ps["pearson_r"], v1_s_ps["pearson_r"], n_boot=2000, seed=42, higher_is_better=True
                ),
                "boltzmann_JSD_298K": paired_bootstrap_ci(v2_s_ps["jsd"], v1_s_ps["jsd"], n_boot=2000, seed=42),
            }
        }
        return {
            "mode": "SMOKE_DRYRUN_VAL32_TEST_SEALED",
            "n_step6_manifest": step6_info["n_subset"],
            "step6_csv": step6_info["csv_path"],
            "n_eval_local": n_s,
            "v1_ens_local": {**v1_s_th, "ms_per_scan": v1_ens_ms},
            "v2_ens_local": {**v2_s_th, "ms_per_scan": v2_ens_med_ms},
            "step6_track_a_ref": {
                k: {
                    "display_name": v["display_name"],
                    "n_valid": v["n_valid"],
                    "clash_rate_pct": v["clash_rate_pct"],
                    "e2e_ms_per_scan": v["e2e_ms_per_scan"],
                    "all_curve_MAE": v["json_all"]["curve_MAE"],
                    "clean_curve_MAE": v["json_clean"]["curve_MAE"],
                }
                for k, v in step6_info["track_a"].items()
            },
            "step6_track_b_ref": {
                k: {
                    "display_name": v["display_name"],
                    "n_valid": v["n_valid"],
                    "ms_per_scan_cpu": v["ms_per_scan_cpu"],
                    "curve_MAE": v["json_metrics"]["curve_MAE"],
                    "low_mae_1RT": v["json_metrics"]["low_mae_1RT"],
                    "Pearson_r": v["json_metrics"]["Pearson_r"],
                }
                for k, v in step6_info["track_b"].items()
            },
            "bootstrap_vs_track_a": smoke_boot,
        }

    # --- Formal Mode: Exact 1-to-1 alignment on Step 6 stratified n=200 blind-test molecules ---
    key_to_sorted_pos = {
        (int(ci), int(mi)): pos
        for pos, (ci, mi) in enumerate(zip(eval_sorted_cache_idx.tolist(), eval_sorted_ids.tolist()))
    }
    sub_pos: List[int] = []
    for row in step6_info["rows"]:
        k = (row["cache_idx"], row["id"])
        assert k in key_to_sorted_pos, f"Step 6 molecule (cache_idx={k[0]}, id={k[1]}) missing from blind test!"
        sub_pos.append(key_to_sorted_pos[k])
    sub_pos_arr = np.array(sub_pos, dtype=np.int64)
    n_sub = len(sub_pos_arr)

    sub_targs = eval_sorted_targs[sub_pos_arr]
    sub_angs = eval_sorted_angles_deg[sub_pos_arr]
    true_span = sub_targs.max(axis=1) - sub_targs.min(axis=1)

    # Evaluate V1 & V2.0 (3-seed single mean AND 3-seed Ensemble) on exact same n=200 molecules
    def eval_internal_on_200(raw_seeds: List[torch.Tensor], raw_ens: torch.Tensor) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]:
        seed_ms_list = []
        for rs in raw_seeds:
            m_s, _ = compute_thermo_metrics_exact(rs.numpy()[sub_pos_arr], sub_targs, sub_angs)
            seed_ms_list.append(m_s)
        mean_m: Dict[str, Any] = {"n_valid": n_sub, "n_total": n_sub, "coverage_pct": 100.0}
        for k in (
            "curve_MAE", "curve_MAE_median", "curve_RMSE", "low_mae_1RT",
            "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
            "barrier_MAE", "barrier_MAE_median", "minima_angle_err_deg", "minima_hit_15deg_pct",
            "boltzmann_JSD_298K", "boltzmann_JSD_298K_median", "span_ratio_median", "curve_bias",
        ):
            vals = [float(x[k]) for x in seed_ms_list]
            mean_m[k] = round(float(np.mean(vals)), 4)
            mean_m[f"{k}_std"] = round(float(np.std(vals)), 4)
        ens_m, ens_ps = compute_thermo_metrics_exact(raw_ens.numpy()[sub_pos_arr], sub_targs, sub_angs)
        return mean_m, ens_m, ens_ps

    v1_200_single, v1_200_ens, v1_200_ens_ps = eval_internal_on_200(
        suite["v1"]["raw_seeds"], suite["v1"]["raw_ens"]
    )
    v2_200_single, v2_200_ens, v2_200_ens_ps = eval_internal_on_200(
        suite["v2"]["raw_seeds"], suite["v2"]["raw_ens"]
    )

    # Consistency check: V1 3-seed mean on 200 should match Step 6 JSON (< 1e-3)
    assert abs(v1_200_single["curve_MAE"] - step6_info["step6_v1_200_mae"]) < 1e-3, (
        f"V1 200-mol alignment mismatch: {v1_200_single['curve_MAE']} vs Step 6 {step6_info['step6_v1_200_mae']}"
    )

    # Load Track A (2D-Drive) .npz caches, verify exact match with Step 6 JSON, and run paired bootstrap
    track_a_rows: List[Dict[str, Any]] = []
    boot_vs_track_a: Dict[str, Any] = {}
    for key, meta_a in step6_info["track_a"].items():
        with np.load(meta_a["npz_file"]) as z:
            pred_kj = z["pred_kj"].astype(np.float64)
            ok_mask = z[meta_a["ok_field"]].astype(bool)
        all_m, all_ps = compute_thermo_metrics_exact(pred_kj, sub_targs, sub_angs, ok_mask=ok_mask)
        assert abs(all_m["curve_MAE"] - meta_a["json_all"]["curve_MAE"]) < 1e-2, (
            f"Track A {key} all MAE mismatch: {all_m['curve_MAE']} vs {meta_a['json_all']['curve_MAE']}"
        )
        # Exact Step 6 clash definition: pred_span > 200 kJ/mol OR pred_span > 3 * true_span
        clash = ok_mask & ((all_ps["pred_span"] > 200.0) | (all_ps["pred_span"] > 3.0 * np.maximum(true_span, 1e-3)))
        clean_mask = ok_mask & (~clash)
        clean_m, clean_ps = compute_thermo_metrics_exact(pred_kj, sub_targs, sub_angs, ok_mask=clean_mask)

        track_a_rows.append(
            {
                "key": key,
                "display_name": meta_a["display_name"],
                "category": "External 2D->3D Drive",
                "e2e_ms_per_scan": meta_a["e2e_ms_per_scan"],
                "clash_rate_pct": meta_a["clash_rate_pct"],
                "all_metrics": all_m,
                "clean_metrics": clean_m,
            }
        )

        # Paired Bootstrap: V2.0 Ensemble vs external Track A baseline (All-Valid & Clash-Filtered)
        for tag, mask_use, ps_ext in (("all_valid", ok_mask, all_ps), ("clash_filtered", clean_mask, clean_ps)):
            boot_vs_track_a[f"V2_Ensemble_vs_{key}_{tag}"] = {
                "curve_MAE": paired_bootstrap_ci(
                    v2_200_ens_ps["scan_mae"][mask_use], ps_ext["scan_mae"][mask_use], n_boot=2000, seed=42
                ),
                "low_mae_1RT": paired_bootstrap_ci(
                    v2_200_ens_ps["low_mae_mol"][mask_use], ps_ext["low_mae_mol"][mask_use], n_boot=2000, seed=42,
                    a_num=v2_200_ens_ps["low_err_sum"][mask_use],
                    b_num=ps_ext["low_err_sum"][mask_use],
                    cnt=ps_ext["low_cnt"][mask_use],
                ),
                "Pearson_r": paired_bootstrap_ci(
                    v2_200_ens_ps["pearson_r"][mask_use], ps_ext["pearson_r"][mask_use],
                    n_boot=2000, seed=42, higher_is_better=True,
                ),
                "boltzmann_JSD_298K": paired_bootstrap_ci(
                    v2_200_ens_ps["jsd"][mask_use], ps_ext["jsd"][mask_use], n_boot=2000, seed=42
                ),
            }

    # Also V2.0 Ensemble vs V1 Ensemble on the 200-molecule subset
    boot_vs_track_a["V2_Ensemble_vs_V1_Ensemble_n200"] = {
        "curve_MAE": paired_bootstrap_ci(v2_200_ens_ps["scan_mae"], v1_200_ens_ps["scan_mae"], n_boot=2000, seed=42),
        "low_mae_1RT": paired_bootstrap_ci(
            v2_200_ens_ps["low_mae_mol"], v1_200_ens_ps["low_mae_mol"], n_boot=2000, seed=42,
            a_num=v2_200_ens_ps["low_err_sum"], b_num=v1_200_ens_ps["low_err_sum"], cnt=v1_200_ens_ps["low_cnt"],
        ),
        "Pearson_r": paired_bootstrap_ci(
            v2_200_ens_ps["pearson_r"], v1_200_ens_ps["pearson_r"], n_boot=2000, seed=42, higher_is_better=True
        ),
        "boltzmann_JSD_298K": paired_bootstrap_ci(v2_200_ens_ps["jsd"], v1_200_ens_ps["jsd"], n_boot=2000, seed=42),
    }

    # Add our 2D-input internal models to Track A leaderboard
    internal_200_entries = [
        {
            "key": "V1_GrappaGPS_Single",
            "display_name": "V1 GrappaGPS (56k, 3-seed Mean)",
            "category": "Internal 2D-to-PES",
            "e2e_ms_per_scan": v1_single_ms,
            "clash_rate_pct": 0.0,
            "all_metrics": v1_200_single,
            "clean_metrics": v1_200_single,
        },
        {
            "key": "V1_GrappaGPS_Ensemble",
            "display_name": "V1 GrappaGPS (56k, 3-seed Ensemble)",
            "category": "Internal 2D-to-PES",
            "e2e_ms_per_scan": v1_ens_ms,
            "clash_rate_pct": 0.0,
            "all_metrics": v1_200_ens,
            "clean_metrics": v1_200_ens,
        },
        {
            "key": "V2_GrappaGPS3DLite_Single",
            "display_name": "V2.0 GrappaGPS-3D-Lite (56k, 3-seed Mean)",
            "category": "Internal 2D->1-Conf 3D-Lite",
            "e2e_ms_per_scan": v2_single_med_ms,
            "clash_rate_pct": 0.0,
            "all_metrics": v2_200_single,
            "clean_metrics": v2_200_single,
        },
        {
            "key": "V2_GrappaGPS3DLite_Ensemble",
            "display_name": "V2.0 GrappaGPS-3D-Lite (56k, 3-seed Ensemble)",
            "category": "Internal 2D->1-Conf 3D-Lite",
            "e2e_ms_per_scan": v2_ens_med_ms,
            "clash_rate_pct": 0.0,
            "all_metrics": v2_200_ens,
            "clean_metrics": v2_200_ens,
        },
    ]

    # Track B (Oracle DFT-3D SP reference + 2D-only V1/V2 comparison)
    track_b_rows: List[Dict[str, Any]] = []
    for key, meta_b in step6_info["track_b"].items():
        with np.load(meta_b["npz_file"]) as z:
            pred_kj = z["pred_kj"].astype(np.float64)
            ok_mask = z[meta_b["ok_field"]].astype(bool)
        m_b, _ = compute_thermo_metrics_exact(pred_kj, sub_targs, sub_angs, ok_mask=ok_mask)
        assert abs(m_b["curve_MAE"] - meta_b["json_metrics"]["curve_MAE"]) < 1e-2, (
            f"Track B {key} MAE mismatch: {m_b['curve_MAE']} vs {meta_b['json_metrics']['curve_MAE']}"
        )
        track_b_rows.append(
            {
                "key": key,
                "display_name": meta_b["display_name"],
                "category": "Oracle DFT-3D Single-Point",
                "ms_per_scan_cpu": meta_b["ms_per_scan_cpu"],
                "metrics": m_b,
            }
        )

    return {
        "mode": "FORMAL_STEP6_ALIGNED_N200",
        "n_step6_manifest": n_sub,
        "step6_csv": step6_info["csv_path"],
        "track_a_external": track_a_rows,
        "track_a_internal": internal_200_entries,
        "track_b_oracle": track_b_rows,
        "bootstrap_vs_track_a": boot_vs_track_a,
    }


def fmt_ci(b: Dict[str, Any]) -> str:
    return (
        f"{b['delta']:+.4f} [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] "
        f"(P={b['prob_a_better']:.3f}, win={b['win_rate_pct']:.1f}%)"
    )


def write_final_report(out_md: Path, summary: Dict[str, Any]) -> None:
    smoke = summary["smoke_test"]
    ex = summary["radar_cache_meta"]
    v1_ms = summary["v1_full"]["mean_std"]
    v1_ens = summary["v1_full"]["ensemble"]
    v2_ms = summary["v2_full"]["mean_std"]
    v2_ens = summary["v2_full"]["ensemble"]

    v2_single_med = round(ex["median_ms_per_mol"] + v2_ms["nn_ms_per_scan_cpu"], 2)
    v2_single_mean = round(ex["mean_ms_per_mol"] + v2_ms["nn_ms_per_scan_cpu"], 2)
    v2_ens_med = round(ex["median_ms_per_mol"] + v2_ens["nn_ms_per_scan_cpu"], 2)

    split_desc = (
        "val[:32] ONLY (SMOKE — test split_code==2 STRICTLY SEALED)"
        if smoke
        else f"Blind test (split_code==2, n={summary['n_eval']:,}) — ONE-SHOT UNSEALED"
    )
    lines = [
        f"# V2.0 `GrappaGPS-3D-Lite` Final Blind-Test & External Leaderboard Report ({summary['mode']})",
        "",
        f"- **Generated**: `{summary['finished_at']}` (elapsed `{summary['elapsed_min']:.2f} min`)",
        f"- **Split Audited**: `{split_desc}`",
        (
            f"- **3D-Lite Extraction (`V2.0`, 1 conf)**: `embed_ok={ex['embed_ok_pct']}%`, `split_valid={ex['split_valid_pct']}%`, "
            f"serial per-mol `median={ex['median_ms_per_mol']:.2f} ms` / `mean={ex['mean_ms_per_mol']:.2f} ms`, "
            f"feature axis-rev max err=`{ex['feature_axis_rev_max_err']:.2e}` (NO test stats fitted; strictly frozen train_full buffers)"
        ),
        (
            f"- **Model Axis-Reversal Symmetry**: V1=`{summary['v1_full']['axis_rev_max_err']:.2e}`, "
            f"V2.0 seeds=`{summary['v2_full']['axis_rev_max_err']}` (all < 1e-4 PASS)"
        ),
        (
            f"- **Parameters**: V1 `GrappaGPS = {summary['v1_full']['params']:,}` vs "
            f"V2.0 `GrappaGPS3DLite = {summary['v2_full']['params']:,}`"
        ),
        "",
        f"## 1. Full-Set Blind Comparison (`n = {summary['n_eval']:,}`, kJ/mol)",
        "| Metric | V1 56k (3-seed Mean ± Std) | V1 56k Ensemble | V2.0 56k (3-seed Mean ± Std) | V2.0 56k Ensemble | Delta Mean (`V2 - V1`) | Delta Ens (`V2 - V1`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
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
        a, a_s = v1_ms[key], v1_ms.get(f"{key}_std", 0.0)
        ae = v1_ens[key]
        b, b_s = v2_ms[key], v2_ms.get(f"{key}_std", 0.0)
        be = v2_ens[key]
        lines.append(
            f"| {label} | {a:.4f} ± {a_s:.4f} | {ae:.4f} | **{b:.4f} ± {b_s:.4f}** | **{be:.4f}** | {b - a:+.4f} | {be - ae:+.4f} |"
        )

    lines.extend([
        "",
        "### Barrier-Height Quartiles (`Q1–Q4`, Curve MAE in kJ/mol) & Soft Chiral Gates",
        "| Sub-group | V1 56k Mean ± Std | V1 56k Ensemble | V2.0 56k Mean ± Std | V2.0 56k Ensemble | Delta Ens (`V2 - V1`) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for qk in ("Q1", "Q2", "Q3", "Q4"):
        if qk in v1_ms["quartiles"] and qk in v2_ms["quartiles"]:
            a, a_s = v1_ms["quartiles"][qk], v1_ms["quartiles_std"][qk]
            ae = v1_ens["quartiles"][qk]
            b, b_s = v2_ms["quartiles"][qk], v2_ms["quartiles_std"][qk]
            be = v2_ens["quartiles"][qk]
            lines.append(f"| `{qk}` | {a:.4f} ± {a_s:.4f} | {ae:.4f} | **{b:.4f} ± {b_s:.4f}** | **{be:.4f}** | {be - ae:+.4f} |")
    if "gate_achiral_mean" in v2_ms:
        lines.append(
            f"| `gate_achiral_mean` | {v1_ms.get('gate_achiral_mean', 0.0):.4f} | — | "
            f"**{v2_ms['gate_achiral_mean']:.4f} ± {v2_ms.get('gate_achiral_mean_std', 0.0):.4f}** | — | — |"
        )
    if "gate_chiral_mean" in v2_ms:
        lines.append(
            f"| `gate_chiral_mean` | {v1_ms.get('gate_chiral_mean', 0.0):.4f} | — | "
            f"**{v2_ms['gate_chiral_mean']:.4f} ± {v2_ms.get('gate_chiral_mean_std', 0.0):.4f}** | — | — |"
        )

    lines.extend([
        "",
        "### Paired Bootstrap 95% CI (`B = 2,000`, `seed = 42`, Full Set)",
        "| Comparison (`A - B`) | `curve_MAE` | `low_mae_1RT` | `chiral_MAE` | `achiral_MAE` |",
        "|---|---|---|---|---|",
    ])
    for cname, bdict in summary["full_bootstrap"].items():
        lines.append(
            f"| `{cname}` | {fmt_ci(bdict['curve_MAE'])} | {fmt_ci(bdict['low_mae_1RT'])} | "
            f"{fmt_ci(bdict['chiral_MAE'])} | {fmt_ci(bdict['achiral_MAE'])} |"
        )

    # Section 2: Step 6 Stratified External Benchmark Leaderboards
    s6 = summary["step6_leaderboard"]
    lines.extend([
        "",
        f"## 2. Step 6 External Baseline Leaderboards (Manifest `n = {s6['n_step6_manifest']}`, `{Path(s6['step6_csv']).name}`)",
    ])

    if smoke:
        lines.extend([
            "> **SMOKE DRY-RUN NOTICE**: `test` split (`split_code == 2`) remained strictly sealed. "
            "Step 6 external JSON/npz schemas (`n=200`) were verified read-only below, while paired bootstrap "
            "was exercised on `val[:32]`.",
            "",
            "### Verified Step 6 External Reference Manifest (`n = 200`, Read-Only Audit)",
            "| Track | Baseline | Valid `n` | Latency (`ms/scan`) | Reference `curve_MAE` |",
            "|---|---|---:|---:|---:|",
        ])
        for k, v in s6["step6_track_a_ref"].items():
            lines.append(
                f"| Track A (2D Drive) | `{v['display_name']}` | {v['n_valid']}/200 | {v['e2e_ms_per_scan']:.1f} | "
                f"All {v['all_curve_MAE']:.3f} / Clean {v['clean_curve_MAE']:.3f} (clash {v['clash_rate_pct']:.1f}%) |"
            )
        for k, v in s6["step6_track_b_ref"].items():
            lines.append(
                f"| Track B (Oracle DFT-3D) | `{v['display_name']}` | {v['n_valid']}/200 | {v['ms_per_scan_cpu']:.2f} | {v['curve_MAE']:.3f} (1RT {v['low_mae_1RT']:.3f}) |"
            )
        lines.extend([
            "",
            "### Smoke Dry-Run Bootstrap (`val[:32]`)",
            "| Comparison | `curve_MAE` | `low_mae_1RT` | `Pearson_r` | `boltzmann_JSD_298K` |",
            "|---|---|---|---|---|",
        ])
        for cname, bd in s6["bootstrap_vs_track_a"].items():
            lines.append(
                f"| `{cname}` | {fmt_ci(bd['curve_MAE'])} | {fmt_ci(bd['low_mae_1RT'])} | "
                f"{fmt_ci(bd['Pearson_r'])} | {fmt_ci(bd['boltzmann_JSD_298K'])} |"
            )
    else:
        lines.extend([
            "",
            "### Track A — Real 2D SMILES Screening Track (No DFT 3D Coords Provided, Exact Same `n = 200`)",
            "| Method | Category | E2E `ms/scan` | Clash% | All `curve_MAE` (Med.) | Clean `curve_MAE` | `1RT` (Clean) | `Pearson_r` (Clean) | `JSD_298K` (Clean) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in s6["track_a_external"] + s6["track_a_internal"]:
            am = row["all_metrics"]
            cm = row["clean_metrics"]
            is_v2 = "V2.0" in row["display_name"]
            bold = "**" if is_v2 else ""
            lines.append(
                f"| {bold}`{row['display_name']}`{bold} | {row['category']} | {row['e2e_ms_per_scan']:.2f} | "
                f"{row['clash_rate_pct']:.1f}% | {bold}{am['curve_MAE']:.4f}{bold} ({am['curve_MAE_median']:.3f}) | "
                f"{bold}{cm['curve_MAE']:.4f}{bold} | {cm['low_mae_1RT']:.4f} | {cm['Pearson_r']:.4f} | {cm['boltzmann_JSD_298K']:.4f} |"
            )

        lines.extend([
            "",
            "### Track B — Oracle DFT-3D Single-Point Reference vs 2D-Only V2.0 (Exact Same `n = 200`)",
            "| Method | Input Geometry | `ms/scan` | `curve_MAE` (Med.) | `1RT` | `Pearson_r` (`>0.9`%) | `barrier_MAE` | `minima_err°` (`<15°`%) | `JSD_298K` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in s6["track_b_oracle"]:
            m = row["metrics"]
            lines.append(
                f"| `{row['display_name']}` | Oracle 24-pt DFT 3D | {row['ms_per_scan_cpu']:.2f} | "
                f"{m['curve_MAE']:.4f} ({m['curve_MAE_median']:.3f}) | {m['low_mae_1RT']:.4f} | "
                f"{m['Pearson_r']:.4f} ({m['Pearson_r_gt_0.9_pct']:.1f}%) | {m['barrier_MAE']:.3f} | "
                f"{m['minima_angle_err_deg']:.1f}° ({m['minima_hit_15deg_pct']:.1f}%) | {m['boltzmann_JSD_298K']:.4f} |"
            )
        for row in s6["track_a_internal"]:
            if row["key"] in ("V1_GrappaGPS_Ensemble", "V2_GrappaGPS3DLite_Single", "V2_GrappaGPS3DLite_Ensemble"):
                m = row["all_metrics"]
                lines.append(
                    f"| **`{row['display_name']}`** | **2D SMILES Only** | **{row['e2e_ms_per_scan']:.2f}** | "
                    f"**{m['curve_MAE']:.4f}** ({m['curve_MAE_median']:.3f}) | **{m['low_mae_1RT']:.4f}** | "
                    f"{m['Pearson_r']:.4f} ({m['Pearson_r_gt_0.9_pct']:.1f}%) | {m['barrier_MAE']:.3f} | "
                    f"{m['minima_angle_err_deg']:.1f}° ({m['minima_hit_15deg_pct']:.1f}%) | {m['boltzmann_JSD_298K']:.4f} |"
                )

        lines.extend([
            "",
            "### Track A Paired Bootstrap 95% CI (`B = 2,000`, `seed = 42`, `n = 200`)",
            "| Comparison (`A - B`) | `curve_MAE` | `low_mae_1RT` | `Pearson_r` (higher better) | `boltzmann_JSD_298K` |",
            "|---|---|---|---|---|",
        ])
        for cname, bd in s6["bootstrap_vs_track_a"].items():
            lines.append(
                f"| `{cname}` | {fmt_ci(bd['curve_MAE'])} | {fmt_ci(bd['low_mae_1RT'])} | "
                f"{fmt_ci(bd['Pearson_r'])} | {fmt_ci(bd['boltzmann_JSD_298K'])} |"
            )

    lines.extend([
        "",
        "## 3. End-to-End CPU Latency Summary (2 Threads)",
        f"- V1 `GrappaGPS` (56k, single seed): `{v1_ms['nn_ms_per_scan_cpu']:.2f} ms/scan` | 3-seed Ensemble: `{v1_ens['nn_ms_per_scan_cpu']:.2f} ms/scan`",
        f"- V2.0 `GrappaGPS-3D-Lite` (56k, single seed): `median={v2_single_med:.2f} ms/scan`, `mean={v2_single_mean:.2f} ms/scan`",
        f"- V2.0 `GrappaGPS-3D-Lite` (56k, 3-seed Ensemble, shared 1-conf extract): `median={v2_ens_med:.2f} ms/scan`",
        "",
    ])
    atomic_write_text(out_md, "\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V2.0 GrappaGPS-3D-Lite final one-shot blind-test & Step 6 external leaderboard evaluator"
    )
    parser.add_argument("--smoke-test", action="store_true", help="Strict val[:32] dry-run (NEVER touches test!)")
    parser.add_argument("--workers", type=int, default=2, help="Workers for 3D-Lite extraction")
    args = parser.parse_args()

    smoke = bool(args.smoke_test)
    t_start = time.perf_counter()
    torch.set_num_threads(2)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Read-only audit & discovery of Step 6 external baselines
    step6_info = discover_step6_external_manifest()

    # Step 2: Select split (val[:32] in smoke mode; split_code == 2 in formal mode ONLY)
    cache = load_cache(CACHE_FILE)
    split_code = cache["split_code"].numpy()
    if smoke:
        val_idx = np.nonzero(split_code == 1)[0]
        eval_idx = val_idx[:32].astype(np.int64)
        assert bool((split_code[eval_idx] == 1).all()), "SEAL BREACH: non-val in smoke eval_idx!"
        assert not bool((split_code[eval_idx] == 2).any()), "REDLINE BREACH: smoke touched test!"
        radar_file = FINAL_DIR / "smoke_cache_3dlite_val_32.pt"
    else:
        eval_idx = np.nonzero(split_code == 2)[0].astype(np.int64)
        assert len(eval_idx) == 7016, f"Expected 7,016 blind test molecules, got {len(eval_idx)}"
        assert bool((split_code[eval_idx] == 2).all()), "Expected split_code == 2!"
        radar_file = BENCH_DIR / "01_data_and_cache/cache/v2_3dlite/cache_3dlite_test_7016.pt"
        radar_file.parent.mkdir(parents=True, exist_ok=True)

    # Step 3: Extract (or reuse) 3D-Lite features without fitting any stats on eval/test
    radar_pack = extract_or_load_radar_cache(cache, eval_idx, radar_file, workers=args.workers, smoke=smoke)
    idx_to_pos = {int(ci): pos for pos, ci in enumerate(radar_pack["cache_indices"].numpy().tolist())}

    # Size-sorted eval batches (exact evaluation, faster Transformer padding)
    node_ptr = cache["node_ptr"].numpy()
    eval_sizes = node_ptr[eval_idx + 1] - node_ptr[eval_idx]
    eval_sorted = eval_idx[np.argsort(eval_sizes, kind="stable")]
    bs = 16 if smoke else 128
    radar_all = radar_pack["radar_3d"]
    split_valid_all = radar_pack["split_valid"]
    eval_batches = [
        collate_3dlite(cache, radar_all, split_valid_all, idx_to_pos, eval_sorted[s : s + bs])
        for s in range(0, len(eval_sorted), bs)
    ]
    eval_meta = collect_val_targets_meta(eval_batches)
    sym_batch = collate_3dlite(
        cache, radar_all, split_valid_all, idx_to_pos, eval_sorted[: min(64, len(eval_sorted))]
    )

    angles_deg_sorted = np.rad2deg(cache["angles_rad"][eval_sorted].float().numpy())
    ids_sorted = cache["ids"][eval_sorted].numpy()

    # Step 4: Full-set V1 & V2.0 inference + paired bootstrap
    suite = run_full_inference_suite(eval_batches, eval_meta, angles_deg_sorted, sym_batch)

    if not smoke:
        v1_eval_mae = float(suite["v1"]["mean_std"]["curve_MAE"])
        assert abs(v1_eval_mae - step6_info["step6_v1_full_mae"]) < 1e-3, (
            f"V1 56k full-test audit mismatch: {v1_eval_mae} vs Step 6 {step6_info['step6_v1_full_mae']}"
        )
        print(
            f"[V1 FULL-TEST CONSISTENCY PASS] V1 3-seed MAE={v1_eval_mae:.4f} == Step 6 {step6_info['step6_v1_full_mae']:.4f}",
            flush=True,
        )

    # Step 5: Step 6 External Leaderboard alignment & paired bootstrap
    step6_lb = evaluate_step6_subset_leaderboard(
        step6_info=step6_info,
        eval_sorted_cache_idx=eval_sorted,
        eval_sorted_ids=ids_sorted,
        eval_sorted_targs=eval_meta["targets_kj"].numpy(),
        eval_sorted_angles_deg=angles_deg_sorted,
        suite=suite,
        radar_meta=radar_pack["meta"],
        smoke=smoke,
    )

    # Step 6: Save per-molecule predictions tensor (unsorted back to original eval_idx order for convenience)
    inv_order = np.empty_like(eval_sorted)
    sort_perm = np.argsort(eval_sizes, kind="stable")
    inv_order[sort_perm] = np.arange(len(eval_sorted))

    v1_seed_zg = torch.stack([align_zero_gauge(r, tau=0.0)[inv_order] for r in suite["v1"]["raw_seeds"]], dim=0)
    v2_seed_zg = torch.stack([align_zero_gauge(r, tau=0.0)[inv_order] for r in suite["v2"]["raw_seeds"]], dim=0)
    v1_ens_zg = align_zero_gauge(suite["v1"]["raw_ens"], tau=0.0)[inv_order]
    v2_ens_zg = align_zero_gauge(suite["v2"]["raw_ens"], tau=0.0)[inv_order]
    targs_orig = eval_meta["targets_kj"][inv_order]

    pred_pt_path = FINAL_DIR / (
        "smoke_v2_test_per_mol_predictions.pt" if smoke else "v2_test_per_mol_predictions.pt"
    )
    atomic_torch_save(
        {
            "mode": "SMOKE_VAL_32" if smoke else "BLIND_TEST_7016",
            "cache_indices": torch.from_numpy(eval_idx.astype(np.int64)),
            "ids": cache["ids"][eval_idx].clone(),
            "split_code": cache["split_code"][eval_idx].clone(),
            "angles_rad": cache["angles_rad"][eval_idx].float().clone(),
            "targets_kj": targs_orig.clone(),
            "has_chiral": eval_meta["chiral"][inv_order].clone(),
            "pilot_flag": eval_meta["pilot"][inv_order].clone(),
            "split_valid": radar_pack["split_valid"].clone(),
            "extract_ms": radar_pack["extract_ms"].clone(),
            "v1_seeds": list(suite["v1"]["seeds"]),
            "v2_seeds": list(suite["v2"]["seeds"]),
            "v1_seed_preds_zg": v1_seed_zg.to(torch.float32),
            "v1_ens_pred_zg": v1_ens_zg.to(torch.float32),
            "v1_ens_mol_mae": (v1_ens_zg - targs_orig).abs().mean(dim=-1).to(torch.float32),
            "v2_seed_preds_zg": v2_seed_zg.to(torch.float32),
            "v2_ens_pred_zg": v2_ens_zg.to(torch.float32),
            "v2_ens_mol_mae": (v2_ens_zg - targs_orig).abs().mean(dim=-1).to(torch.float32),
        },
        pred_pt_path,
    )

    summary = {
        "mode": "SMOKE_VAL32_TEST_SEALED" if smoke else "V2_FINAL_BLIND_TEST_UNSEALED",
        "smoke_test": smoke,
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "n_eval": int(len(eval_idx)),
        "eval_split_code": 1 if smoke else 2,
        "radar_cache_meta": radar_pack["meta"],
        "v1_full": {
            "params": suite["v1"]["params"],
            "seeds": suite["v1"]["seeds"],
            "axis_rev_max_err": suite["v1"]["axis_rev_max_err"],
            "per_seed": suite["v1"]["per_seed"],
            "mean_std": suite["v1"]["mean_std"],
            "ensemble": suite["v1"]["ensemble"],
        },
        "v2_full": {
            "params": suite["v2"]["params"],
            "seeds": suite["v2"]["seeds"],
            "axis_rev_max_err": suite["v2"]["axis_rev_max_err"],
            "per_seed": suite["v2"]["per_seed"],
            "mean_std": suite["v2"]["mean_std"],
            "ensemble": suite["v2"]["ensemble"],
        },
        "full_bootstrap": suite["full_bootstrap"],
        "step6_leaderboard": step6_lb,
        "predictions_pt": str(pred_pt_path),
    }

    out_json = FINAL_DIR / (
        "smoke_v2_final_blind_test_summary.json" if smoke else "v2_final_blind_test_summary.json"
    )
    out_md = FINAL_DIR / (
        "SMOKE_V2_FINAL_BLIND_TEST_REPORT.md" if smoke else "V2_FINAL_BLIND_TEST_REPORT.md"
    )
    atomic_write_json(out_json, summary)
    write_final_report(out_md, summary)
    print(
        f"[DONE] mode={summary['mode']} | V2 Ens MAE={suite['v2']['ensemble']['curve_MAE']:.4f} "
        f"(vs V1 Ens {suite['v1']['ensemble']['curve_MAE']:.4f}) | report={out_md.name} ({summary['elapsed_min']:.2f} min)",
        flush=True,
    )


if __name__ == "__main__":
    main()
