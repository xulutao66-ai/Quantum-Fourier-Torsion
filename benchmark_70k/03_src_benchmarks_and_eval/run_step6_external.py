#!/usr/bin/env python3
"""Step 6 (Upgraded Dual-Protocol): External Benchmarks + Downstream Thermodynamics
+ Speed-vs-Accuracy Pareto Frontier.

Protocols:
  - Part 6A (Full test n=7,016):
      8 locked 56k internal models (read-only inference) -> full downstream
      thermodynamic metrics, 5,000-draw paired scaffold-group bootstrap (with
      correct direction for Pearson_r vs errors), and Step 5 zero-diff check.
      (Optional full 7,016 MMFF94s only when --run-mmff-full is explicitly set.)
  - Part 6B Primary (dft_single_point, stratified 200 shard-1 test molecules):
      Exact 24-point DFT 3D geometries from THEMol_Torsion_Master/.shard/torsion_1.h5
      with strict atomic-number, covalent bond-length [0.8, 2.5] A, dihedral, and
      energy (< 1e-2 kJ/mol) assertions -> MMFF94s, OpenFF Sage 2.3.0, GFN2-xTB,
      AIMNet2 (wB97M-D3) vs 4 core locked 56k internal models.
  - Part 6B Secondary Control (mmff_constrained_drive, exact same 200 molecules):
      2D-to-3D end-to-end control for MMFF94s, OpenFF Sage 2.3.0, AIMNet2 (wB97M-D3)
      measuring total latency (drive + eval), severe steric clash rate, and
      all-sample vs clash-filtered accuracy.

Strict redlines:
  - Read-only access to SQLite, torsion_1.h5, themol_70k_features.pt, and all
    frozen Step 3/4/5 checkpoints and final_release/.
  - External 3D tools (GFN2-xTB, AIMNet2) run in isolated benchmark_70k/.conda_ext.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import struct
import subprocess
import sys
import time
import zlib
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms

RDLogger.DisableLog("rdApp.*")

EVAL_DIR = Path(__file__).resolve().parent
BENCH_DIR = EVAL_DIR.parent
ROOT_DIR = BENCH_DIR.parent
SRC_MODELS_DIR = BENCH_DIR / "02_src_models_and_training"
EXT_DIR = BENCH_DIR / "05_results_and_figures" / "step6_external_benchmarks"
for _p in (SRC_MODELS_DIR, EVAL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_feature_cache import build_rdkit_mol
from run_overnight import now_iso
from run_step5_final_test import (
    HEAD_DISPLAY,
    SPLIT_CSV,
    configure_pub_style,
    encode_groups,
    infer_backbone_on_indices,
    infer_head_on_zm,
    load_split_metadata,
    paired_1rt_group_bootstrap,
    resolve_ckpt,
)
from train_backbone import CACHE_FILE, RT_KJ, load_cache

DB_PATH = ROOT_DIR / "THEMol_Torsion_Master" / "THEMol_Torsion_Master.sqlite"
H5_SHARD1_PATH = ROOT_DIR / "THEMol_Torsion_Master" / ".shard" / "torsion_1.h5"
STEP5_SUMMARY = BENCH_DIR / "05_results_and_figures" / "step5_v1_final_release" / "final_test_summary.json"
CONDA_EXT_PY = BENCH_DIR / ".conda_ext" / "bin" / "python3"
CONDA_EXT_XTB = BENCH_DIR / ".conda_ext" / "bin" / "xtb"
EXT_WORKER = EVAL_DIR / "ext_worker_conda.py"

POINT_STRUCT = struct.Struct("<iddfB")
KCAL_TO_KJ = 4.184

SKIPPED_EXTERNAL_MODELS = {
    "g-xTB (Grimme 2025/2026)": "GitHub Releases CDN (github.com:443) timed out from this network; precompiled macos-x86_64 tarball could not be fetched.",
    "MACE-OFF23(S) / MACE-OFF24(M)": "mace-torch 0.3.17 installed in isolated .conda_ext, but weights hosted on raw.githubusercontent.com timed out (8 KB / 30s). Can be enabled by placing MACE-OFF23_small.model into ~/.cache/mace/.",
    "Espaloma-0.3.2": "Requires DGL wheels which are unavailable for Python 3.11/3.12 on macOS 12 (osx-64).",
    "Grappa (Chem. Sci. 2025)": "Pretrained weights hosted on GitHub Releases (443 timeout); skipped cleanly without modifying existing environments.",
}


def paired_group_bootstrap_dir(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
    higher_is_better: bool = False,
) -> Dict[str, Any]:
    """Direction-aware paired scaffold-group bootstrap for mean(A - B).

    - higher_is_better=False (errors / JSD): prob_a_better = P(boot < 0)
    - higher_is_better=True  (Pearson_r):    prob_a_better = P(boot > 0)
    """
    diff = (vals_a - vals_b).astype(np.float64)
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
        samples.append(grp_sum[draw].sum(axis=1) / grp_cnt[draw].sum(axis=1))
        rem -= k
    boot = np.concatenate(samples, axis=0)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    p_a_better = float((boot > 0.0).mean()) if higher_is_better else float((boot < 0.0).mean())
    return {
        "diff_mean": round(obs_diff, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "prob_a_better": round(p_a_better, 4),
        "higher_is_better": higher_is_better,
        "n_groups": n_groups,
        "n_boot": n_boot,
    }


def compute_thermo_metrics(
    pred: np.ndarray,
    targ: np.ndarray,
    angles_deg: np.ndarray,
    ok_mask: Optional[np.ndarray] = None,
    ms_per_scan: Optional[float] = None,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Compute unified PES + downstream thermodynamic & conformational metrics (mean + median)."""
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
    low_cnt = low_mask.sum(axis=1)
    low_err_sum = (abs_err * low_mask).sum(axis=1)
    low_mae_1rt = float(low_err_sum.sum() / max(1, int(low_cnt.sum())))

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

    metrics: Dict[str, float] = {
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
    if ms_per_scan is not None:
        metrics["ms_per_scan_cpu"] = round(float(ms_per_scan), 3)

    def scatter_full(arr, fill=np.nan):
        out = np.full(n_total, fill, dtype=np.float64)
        out[ok_mask] = arr
        return out

    per_scan = {
        "ok": ok_mask,
        "scan_mae": scatter_full(scan_mae),
        "low_err_sum": scatter_full(low_err_sum),
        "low_cnt": scatter_full(low_cnt, fill=0.0),
        "pearson_r": scatter_full(pearson_r),
        "barrier_err": scatter_full(barrier_err),
        "ang_err": scatter_full(ang_err),
        "jsd": scatter_full(jsd),
        "pred_span": scatter_full(p_span),
    }
    return metrics, per_scan


def aggregate_thermo_seeds(
    seed_ms: List[Dict[str, float]], seeds: Sequence[int], params: Optional[int] = None
) -> Dict[str, Any]:
    keys = (
        "curve_MAE", "curve_MAE_median", "curve_RMSE", "low_mae_1RT",
        "Pearson_r", "Pearson_r_median", "Pearson_r_gt_0.9_pct",
        "barrier_MAE", "barrier_MAE_median",
        "minima_angle_err_deg", "minima_hit_15deg_pct",
        "boltzmann_JSD_298K", "boltzmann_JSD_298K_median",
        "span_ratio_mean", "span_ratio_median", "curve_bias", "coverage_pct",
    )
    out: Dict[str, Any] = {"n_seeds": len(seed_ms), "seeds": list(seeds)}
    if params is not None:
        out["params"] = int(params)
    for k in keys:
        vals = [m[k] for m in seed_ms]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    if all("ms_per_scan_cpu" in m for m in seed_ms):
        out["ms_per_scan_cpu"] = round(float(np.mean([m["ms_per_scan_cpu"] for m in seed_ms])), 3)
    out["per_seed"] = {str(s): m for s, m in zip(seeds, seed_ms)}
    return out


def fetch_sql_chem_and_points_readonly(record_ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    """Read structures.chemistry and dft_targets.points strictly read-only from SQLite."""
    out: Dict[int, Dict[str, Any]] = {}
    id_list = [int(x) for x in record_ids]
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        for s in range(0, len(id_list), 500):
            batch = id_list[s : s + 500]
            ph = ",".join("?" for _ in batch)
            sql = (
                f"SELECT s.id, lower(hex(s.uuid)), s.chemistry, d.points "
                f"FROM structures s JOIN dft_targets d USING(id) WHERE s.id IN ({ph})"
            )
            for rid, uuid_hex, cblob, pblob in db.execute(sql, batch):
                chem = json.loads(zlib.decompress(cblob))
                pts = [
                    (cid, ang, abs_e, rel_e)
                    for cid, ang, abs_e, rel_e, mask in POINT_STRUCT.iter_unpack(zlib.decompress(pblob))
                    if mask & 4
                ]
                assert len(pts) == 24
                out[int(rid)] = {"uuid": uuid_hex, "chem": chem, "pts": pts}
    assert len(out) == len(set(id_list))
    return out


def load_csv_full_meta(cache: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    """Load CSV metadata (id, uuid, shard, group_key, is_acyclic) verified 1:1 with cache."""
    ids_cache = cache["ids"].numpy()
    csv_ids, uuids, shards, group_keys, is_acyclic = [], [], [], [], []
    with SPLIT_CSV.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            csv_ids.append(int(r["id"]))
            uuids.append(r["uuid"])
            shards.append(int(r["shard"]))
            group_keys.append(r["group_key"])
            is_acyclic.append(int(r["is_acyclic"]))
    assert np.array_equal(ids_cache, np.asarray(csv_ids, dtype=np.int64))
    return {
        "ids": ids_cache,
        "uuid": np.asarray(uuids, dtype=object),
        "shard": np.asarray(shards, dtype=np.int32),
        "group_keys": np.asarray(group_keys, dtype=object),
        "is_acyclic": np.asarray(is_acyclic, dtype=np.uint8),
    }


def build_stratified_shard1_subset(
    cache: Dict[str, torch.Tensor],
    meta_csv: Dict[str, np.ndarray],
    test_idx: np.ndarray,
    per_stratum: int,
    out_csv: Path,
    seed: int = 2026,
) -> np.ndarray:
    """Sample stratified 200 (or 8) molecules from shard-1 test pool using full-test Q1-Q4 boundaries."""
    targ_all = cache["targets_kj"][test_idx].float().numpy()
    spans_all = targ_all.max(axis=1) - targ_all.min(axis=1)
    q25, q50, q75 = np.quantile(spans_all, [0.25, 0.50, 0.75])

    chiral_all = (cache["meta"][test_idx, 1].numpy() >= 0.5).astype(np.int32)
    q_bin_all = np.digitize(spans_all, [q25, q50, q75])
    is_shard1 = meta_csv["shard"][test_idx] == 1

    # Verify shard-1 UUIDs are actually present in torsion_1.h5
    with h5py.File(H5_SHARD1_PATH, "r") as hf:
        h5_keys = set(hf.keys())

    in_h5 = np.array([meta_csv["uuid"][test_idx[p]] in h5_keys for p in range(len(test_idx))], dtype=bool)
    pool_mask = is_shard1 & in_h5
    assert int(pool_mask.sum()) == 823, f"Expected 823 shard-1 test molecules in torsion_1.h5, got {int(pool_mask.sum())}"

    rng = np.random.default_rng(seed)
    chosen_local = []
    rows_meta = []
    for ch in (0, 1):
        for qb in (0, 1, 2, 3):
            pool = np.nonzero(pool_mask & (chiral_all == ch) & (q_bin_all == qb))[0]
            assert len(pool) >= per_stratum, f"Shard-1 stratum ({ch},{qb}) has only {len(pool)} < {per_stratum}"
            pick = np.sort(rng.choice(pool, size=per_stratum, replace=False))
            for pos in pick.tolist():
                g_idx = int(test_idx[pos])
                chosen_local.append(pos)
                rows_meta.append({
                    "test_pos": pos,
                    "cache_idx": g_idx,
                    "id": int(cache["ids"][g_idx].item()),
                    "uuid": str(meta_csv["uuid"][g_idx]),
                    "shard": int(meta_csv["shard"][g_idx]),
                    "group_key": str(meta_csv["group_keys"][g_idx]),
                    "is_acyclic": int(meta_csv["is_acyclic"][g_idx]),
                    "has_chiral_tag": ch,
                    "barrier_quartile": f"Q{qb+1}",
                    "true_span_kj": round(float(spans_all[pos]), 4),
                    "stratum": f"{'chiral' if ch else 'achiral'}_Q{qb+1}",
                })

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_meta[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows_meta)
    return np.asarray(chosen_local, dtype=np.int64)


def extract_dft3d_from_h5(
    record_ids: np.ndarray,
    targets_kj: np.ndarray,
    angles_deg: np.ndarray,
    sql_map: Dict[int, Dict[str, Any]],
    out_npz: Path,
    log=print,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Extract exact 24-point DFT 3D coords from torsion_1.h5 with strict physics/topology assertions."""
    n_mol = len(record_ids)
    max_atoms = max(len(sql_map[int(rid)]["chem"]["atomic_numbers"]) for rid in record_ids)

    coords = np.zeros((n_mol, 24, max_atoms, 3), dtype=np.float32)
    numbers = np.zeros((n_mol, max_atoms), dtype=np.int16)
    n_atoms_arr = np.zeros(n_mol, dtype=np.int16)
    charges_arr = np.zeros(n_mol, dtype=np.float32)
    geom_ok = np.zeros(n_mol, dtype=bool)

    max_energy_diff_kj = 0.0
    max_angle_diff_deg = 0.0
    min_bond_len = 999.0
    max_bond_len = 0.0

    with h5py.File(H5_SHARD1_PATH, "r") as hf:
        for i, rid in enumerate(record_ids.tolist()):
            rec = sql_map[int(rid)]
            uuid = rec["uuid"]
            chem = rec["chem"]
            pts = rec["pts"]
            grp = hf[uuid]

            # Assert 1: Atomic numbers 100% identical between HDF5, SQLite chem, and RDKit Mol
            h5_z = grp["atomic_numbers"][:].reshape(-1).astype(int).tolist()
            rd_mol = build_rdkit_mol(chem)
            rd_z = [a.GetAtomicNum() for a in rd_mol.GetAtoms()]
            assert h5_z == chem["atomic_numbers"] == rd_z, f"Atomic number order mismatch on id={rid}!"

            na = len(h5_z)
            n_atoms_arr[i] = na
            numbers[i, :na] = h5_z
            charges_arr[i] = float(chem["charge"])

            bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in rd_mol.GetBonds()]
            ti, tj, tk, tl = [int(v) for v in chem["ordered_torsion"]]

            h5_es = np.empty(24, dtype=np.float64)
            for p_idx, (cid, db_ang, _, _) in enumerate(pts):
                cgrp = grp[f"constraint {cid}"]
                xyz = cgrp["coords"][:].astype(np.float64)
                assert xyz.shape == (na, 3) and np.isfinite(xyz).all()
                h5_es[p_idx] = float(cgrp["energy"][()])
                coords[i, p_idx, :na, :] = xyz.astype(np.float32)

                # Assert 2: Every covalent bond length in physical range [0.8, 2.5] A (anti-permutation guard)
                for u, v in bonds:
                    bl = float(np.linalg.norm(xyz[u] - xyz[v]))
                    min_bond_len = min(min_bond_len, bl)
                    max_bond_len = max(max_bond_len, bl)
                    assert 0.80 <= bl <= 2.50, f"Unphysical bond length {bl:.3f} A on id={rid} pt={p_idx} ({u}-{v})!"

                # Assert 3: Dihedral angle from HDF5 coords matches SQLite measured_angle_deg (< 0.5 deg)
                conf = Chem.Conformer(na)
                for a_i in range(na):
                    conf.SetAtomPosition(a_i, (float(xyz[a_i, 0]), float(xyz[a_i, 1]), float(xyz[a_i, 2])))
                rd_mol.RemoveAllConformers()
                rd_mol.AddConformer(conf, assignId=True)
                dih = float(rdMolTransforms.GetDihedralDeg(rd_mol.GetConformer(), ti, tj, tk, tl))
                ang_d = abs(((dih - float(angles_deg[i, p_idx]) + 180.0) % 360.0) - 180.0)
                max_angle_diff_deg = max(max_angle_diff_deg, ang_d)
                assert ang_d < 0.5, f"Dihedral mismatch {ang_d:.3f} deg on id={rid} pt={p_idx}!"

            # Assert 4: HDF5 relative energies match cache targets_kj (< 1e-2 kJ/mol)
            h5_rel_kj = (h5_es - h5_es.min()) * KCAL_TO_KJ
            t_rel_kj = targets_kj[i].astype(np.float64) - float(targets_kj[i].min())
            e_diff = float(np.abs(h5_rel_kj - t_rel_kj).max())
            max_energy_diff_kj = max(max_energy_diff_kj, e_diff)
            assert e_diff < 1e-2, f"Energy mismatch {e_diff:.4f} kJ/mol on id={rid}!"
            geom_ok[i] = True

    np.savez_compressed(
        out_npz,
        coords=coords, numbers=numbers, n_atoms=n_atoms_arr,
        charges=charges_arr, geom_ok=geom_ok,
    )
    audit = {
        "n_molecules": n_mol,
        "exact_match_rate_pct": round(100.0 * float(geom_ok.mean()), 2),
        "max_energy_diff_kj": round(max_energy_diff_kj, 6),
        "max_dihedral_diff_deg": round(max_angle_diff_deg, 4),
        "covalent_bond_len_range_A": [round(min_bond_len, 3), round(max_bond_len, 3)],
    }
    log(
        f"[DFT-3D VERIFIED] {n_mol}/{n_mol} (100%) exact alignment: "
        f"max_dE={audit['max_energy_diff_kj']:.2e} kJ/mol, max_dPhi={audit['max_dihedral_diff_deg']:.3f}°, "
        f"bonds={audit['covalent_bond_len_range_A']} A"
    )
    return {
        "coords": coords, "numbers": numbers, "n_atoms": n_atoms_arr,
        "charges": charges_arr, "geom_ok": geom_ok,
    }, audit


def eval_mmff94s_single_point(
    record_ids: np.ndarray,
    sql_map: Dict[int, Dict[str, Any]],
    geom_data: Dict[str, np.ndarray],
    out_npz: Path,
    log=print,
) -> Dict[str, np.ndarray]:
    """Evaluate pure MMFF94s single-point energies on fixed 24-point DFT 3D geometries."""
    n_mol = len(record_ids)
    if out_npz.is_file():
        prev = np.load(out_npz)
        if int(prev["done"].sum()) == n_mol:
            log(f"[RESUME MMFF94s-SP] Loaded {out_npz.name} ({int(prev['ok'].sum())}/{n_mol} ok)")
            return {k: prev[k] for k in prev.files}

    pred_kj = np.full((n_mol, 24), np.nan, dtype=np.float32)
    ok = np.zeros(n_mol, dtype=bool)
    done = np.zeros(n_mol, dtype=bool)
    ms_arr = np.full(n_mol, np.nan, dtype=np.float64)

    coords = geom_data["coords"]
    n_atoms_arr = geom_data["n_atoms"]
    geom_ok = geom_data["geom_ok"]

    for i in range(n_mol):
        if not geom_ok[i]:
            done[i] = True
            continue
        rid = int(record_ids[i])
        chem = sql_map[rid]["chem"]
        na = int(n_atoms_arr[i])
        xyz_24 = coords[i, :, :na, :].astype(np.float64)

        t0 = time.perf_counter()
        try:
            mol = build_rdkit_mol(chem)
            if not AllChem.MMFFHasAllMoleculeParams(mol):
                raise RuntimeError("Missing MMFF94s params")
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
            if props is None:
                raise RuntimeError("MMFF94s properties None")

            energies_kcal = np.empty(24, dtype=np.float64)
            for p in range(24):
                conf = Chem.Conformer(na)
                for a_i in range(na):
                    conf.SetAtomPosition(a_i, (float(xyz_24[p, a_i, 0]), float(xyz_24[p, a_i, 1]), float(xyz_24[p, a_i, 2])))
                mol.RemoveAllConformers()
                cid = mol.AddConformer(conf, assignId=True)
                ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
                energies_kcal[p] = float(ff.CalcEnergy())

            if np.isfinite(energies_kcal).all():
                pred_kj[i] = ((energies_kcal - energies_kcal.min()) * KCAL_TO_KJ).astype(np.float32)
                ok[i] = True
        except Exception:
            ok[i] = False
        ms_arr[i] = (time.perf_counter() - t0) * 1000.0
        done[i] = True

    np.savez_compressed(out_npz, pred_kj=pred_kj, ok=ok, done=done, ms_per_scan=ms_arr)
    log(f"[MMFF94s-SP] {n_mol}/{n_mol} ok={int(ok.sum())} median_ms={np.nanmedian(ms_arr):.2f}")
    return dict(pred_kj=pred_kj, ok=ok, done=done, ms_per_scan=ms_arr)


def generate_mmff_constrained_drive(
    record_ids: np.ndarray,
    angles_deg_all: np.ndarray,
    sql_map: Dict[int, Dict[str, Any]],
    out_npz: Path,
    save_coords: bool = True,
    log=print,
) -> Dict[str, np.ndarray]:
    """2D-to-3D secondary control: RDKit constrained MMFF94s dihedral drive."""
    n_mol = len(record_ids)
    max_atoms = max(len(sql_map[int(rid)]["chem"]["atomic_numbers"]) for rid in record_ids)

    if out_npz.is_file():
        prev = np.load(out_npz)
        if int(prev["done"].sum()) == n_mol and (not save_coords or "coords" in prev):
            log(f"[RESUME MMFF-Drive] Loaded {out_npz.name} ({int(prev['mmff_ok'].sum())}/{n_mol} ok)")
            return {k: prev[k] for k in prev.files}
        pred_kj = prev["pred_kj"].copy()
        mmff_ok = prev["mmff_ok"].copy()
        geom_ok = prev["geom_ok"].copy()
        done = prev["done"].copy()
        ms_arr = prev["ms_per_scan"].copy()
        coords = prev["coords"].copy() if (save_coords and "coords" in prev) else None
        numbers = prev["numbers"].copy() if (save_coords and "numbers" in prev) else None
        n_atoms_arr = prev["n_atoms"].copy() if (save_coords and "n_atoms" in prev) else None
        charges_arr = prev["charges"].copy() if (save_coords and "charges" in prev) else None
    else:
        pred_kj = np.full((n_mol, 24), np.nan, dtype=np.float32)
        mmff_ok = np.zeros(n_mol, dtype=bool)
        geom_ok = np.zeros(n_mol, dtype=bool)
        done = np.zeros(n_mol, dtype=bool)
        ms_arr = np.full(n_mol, np.nan, dtype=np.float64)
        coords = np.zeros((n_mol, 24, max_atoms, 3), dtype=np.float32) if save_coords else None
        numbers = np.zeros((n_mol, max_atoms), dtype=np.int16) if save_coords else None
        n_atoms_arr = np.zeros(n_mol, dtype=np.int16) if save_coords else None
        charges_arr = np.zeros(n_mol, dtype=np.float32) if save_coords else None

    save_every = 50 if n_mol > 500 else 10
    for i in range(n_mol):
        if done[i]:
            continue
        rid = int(record_ids[i])
        chem = sql_map[rid]["chem"]
        angs = angles_deg_all[i].astype(np.float64)
        ti, tj, tk, tl = [int(v) for v in chem["ordered_torsion"]]

        t0 = time.perf_counter()
        try:
            mol = build_rdkit_mol(chem)
            na = mol.GetNumAtoms()
            if save_coords:
                n_atoms_arr[i] = na
                numbers[i, :na] = [a.GetAtomicNum() for a in mol.GetAtoms()]
                charges_arr[i] = float(chem["charge"])

            ep = AllChem.ETKDGv3()
            ep.randomSeed = 2026 + i
            ep.useRandomCoords = False
            cid = AllChem.EmbedMolecule(mol, ep)
            if cid < 0:
                ep.useRandomCoords = True
                cid = AllChem.EmbedMolecule(mol, ep)
            if cid < 0 or not AllChem.MMFFHasAllMoleculeParams(mol):
                raise RuntimeError("Embed or MMFF params failed")
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
            if props is None:
                raise RuntimeError("MMFF props None")

            ff0 = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            ff0.Minimize(maxIts=200)

            order = np.argsort(angs)
            energies_kcal = np.empty(24, dtype=np.float64)
            conf_xyz = np.empty((24, na, 3), dtype=np.float32) if save_coords else None

            for idx_pt in order:
                target_ang = float(angs[idx_pt])
                rdMolTransforms.SetDihedralDeg(mol.GetConformer(cid), ti, tj, tk, tl, target_ang)
                ff_con = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
                ff_con.MMFFAddTorsionConstraint(ti, tj, tk, tl, False, target_ang, target_ang, 1.0e4)
                ff_con.Minimize(maxIts=150)

                ff_eval = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
                energies_kcal[idx_pt] = float(ff_eval.CalcEnergy())
                if save_coords:
                    conf_xyz[idx_pt] = np.asarray(mol.GetConformer(cid).GetPositions(), dtype=np.float32)

            if np.isfinite(energies_kcal).all():
                pred_kj[i] = ((energies_kcal - energies_kcal.min()) * KCAL_TO_KJ).astype(np.float32)
                mmff_ok[i] = True
                geom_ok[i] = True
                if save_coords:
                    coords[i, :, :na, :] = conf_xyz
        except Exception:
            mmff_ok[i] = False
            geom_ok[i] = False

        ms_arr[i] = (time.perf_counter() - t0) * 1000.0
        done[i] = True

        if (i + 1) % save_every == 0 or (i + 1) == n_mol:
            payload = dict(pred_kj=pred_kj, mmff_ok=mmff_ok, geom_ok=geom_ok, done=done, ms_per_scan=ms_arr)
            if save_coords:
                payload.update(coords=coords, numbers=numbers, n_atoms=n_atoms_arr, charges=charges_arr)
            np.savez_compressed(out_npz, **payload)
            log(f"[MMFF-Drive] {i+1}/{n_mol} ok={int(mmff_ok.sum())} median_ms={np.nanmedian(ms_arr):.1f}")

    res = dict(pred_kj=pred_kj, mmff_ok=mmff_ok, geom_ok=geom_ok, done=done, ms_per_scan=ms_arr)
    if save_coords:
        res.update(coords=coords, numbers=numbers, n_atoms=n_atoms_arr, charges=charges_arr)
    return res


def run_openff_sage_230(
    record_ids: np.ndarray,
    sql_map: Dict[int, Dict[str, Any]],
    geom_data: Dict[str, np.ndarray],
    out_npz: Path,
    tag: str = "dft3d",
    log=print,
) -> Dict[str, np.ndarray]:
    """Evaluate OpenFF Sage 2.3.0 (openff_unconstrained-2.3.0.offxml + NAGL + OpenMM CPU)."""
    import openmm
    from openmm import unit
    from openff.toolkit import ForceField, Molecule

    n_mol = len(record_ids)
    if out_npz.is_file():
        prev = np.load(out_npz)
        if int(prev["done"].sum()) == n_mol:
            log(f"[RESUME OpenFF-Sage-{tag}] Loaded {out_npz.name} ({int(prev['ok'].sum())}/{n_mol} ok)")
            return {k: prev[k] for k in prev.files}
        pred_kj = prev["pred_kj"].copy()
        ok = prev["ok"].copy()
        done = prev["done"].copy()
        ms_arr = prev["ms_per_scan"].copy()
    else:
        pred_kj = np.full((n_mol, 24), np.nan, dtype=np.float32)
        ok = np.zeros(n_mol, dtype=bool)
        done = np.zeros(n_mol, dtype=bool)
        ms_arr = np.full(n_mol, np.nan, dtype=np.float64)

    ff = ForceField("openff_unconstrained-2.3.0.offxml")
    cpu_plat = openmm.Platform.getPlatformByName("CPU")
    plat_props = {"Threads": "2"}

    coords = geom_data["coords"]
    n_atoms_arr = geom_data["n_atoms"]
    geom_ok = geom_data["geom_ok"]

    for i in range(n_mol):
        if done[i]:
            continue
        if not geom_ok[i]:
            done[i] = True
            continue
        rid = int(record_ids[i])
        chem = sql_map[rid]["chem"]
        na = int(n_atoms_arr[i])
        xyz_24_nm = coords[i, :, :na, :].astype(np.float64) * 0.1

        t0 = time.perf_counter()
        try:
            rd_mol = build_rdkit_mol(chem)
            off_mol = Molecule.from_rdkit(rd_mol, allow_undefined_stereo=True)
            system = ff.create_openmm_system(off_mol.to_topology())
            integrator = openmm.VerletIntegrator(1.0 * unit.femtosecond)
            ctx = openmm.Context(system, integrator, cpu_plat, plat_props)

            energies_kj = np.empty(24, dtype=np.float64)
            for p in range(24):
                ctx.setPositions(xyz_24_nm[p])
                energies_kj[p] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)

            if np.isfinite(energies_kj).all():
                pred_kj[i] = (energies_kj - energies_kj.min()).astype(np.float32)
                ok[i] = True
            del ctx, integrator, system
        except Exception as exc:
            log(f"[OpenFF-Sage-{tag}] mol {i} (id={rid}) failed: {exc}")
            ok[i] = False

        ms_arr[i] = (time.perf_counter() - t0) * 1000.0
        done[i] = True

        if (i + 1) % 10 == 0 or (i + 1) == n_mol:
            np.savez_compressed(out_npz, pred_kj=pred_kj, ok=ok, done=done, ms_per_scan=ms_arr)
            log(f"[OpenFF-Sage-{tag}] {i+1}/{n_mol} ok={int(ok.sum())} median_ms={np.nanmedian(ms_arr):.1f}")

    return dict(pred_kj=pred_kj, ok=ok, done=done, ms_per_scan=ms_arr)


def run_isolated_worker(method: str, geom_npz: Path, out_npz: Path, log=print) -> Dict[str, np.ndarray]:
    """Invoke ext_worker_conda.py inside isolated benchmark_70k/.conda_ext."""
    assert CONDA_EXT_PY.is_file(), f"Missing isolated conda_ext python: {CONDA_EXT_PY}"
    cmd = [
        str(CONDA_EXT_PY), "-B", str(EXT_WORKER),
        "--method", method,
        "--geom-npz", str(geom_npz),
        "--out-npz", str(out_npz),
    ]
    if method == "gfn2_xtb":
        cmd.extend(["--xtb-bin", str(CONDA_EXT_XTB)])
    log(f"[EXT-WORKER] Launching {method} ({geom_npz.name}) in isolated .conda_ext...")
    proc = subprocess.run(cmd, text=True, capture_output=False)
    if proc.returncode != 0:
        raise RuntimeError(f"External worker {method} failed with exit code {proc.returncode}")
    d = np.load(out_npz)
    return {k: d[k] for k in d.files}


def evaluate_mmff_control_with_clash(
    pred_kj: np.ndarray,
    ok_mask: np.ndarray,
    targ_kj: np.ndarray,
    angles_deg: np.ndarray,
    total_ms_per_scan: float,
    display_name: str,
    tier: str,
) -> Dict[str, Any]:
    """Evaluate mmff_constrained_drive secondary control: all-sample + clash-filtered + clash rate."""
    valid = ok_mask & np.isfinite(pred_kj).all(axis=1)
    pred_span = np.where(valid, pred_kj.max(axis=1) - pred_kj.min(axis=1), np.nan)
    true_span = targ_kj.max(axis=1) - targ_kj.min(axis=1)
    clash = valid & ((pred_span > 200.0) | (pred_span > 3.0 * np.maximum(1.0, true_span)))
    non_clash = valid & (~clash)

    n_valid = int(valid.sum())
    n_clash = int(clash.sum())
    clash_rate_pct = round(100.0 * n_clash / max(1, n_valid), 2)

    m_all, _ = compute_thermo_metrics(pred_kj, targ_kj, angles_deg, ok_mask=valid, ms_per_scan=total_ms_per_scan)
    m_clean, _ = compute_thermo_metrics(pred_kj, targ_kj, angles_deg, ok_mask=non_clash, ms_per_scan=total_ms_per_scan)
    return {
        "display_name": display_name,
        "tier": tier,
        "end_to_end_ms_per_scan": round(float(total_ms_per_scan), 2),
        "n_valid": n_valid,
        "n_clash": n_clash,
        "clash_rate_pct": clash_rate_pct,
        "all_samples": m_all,
        "clash_filtered": m_clean,
    }


def plot_pareto_figure(
    fig_path: Path,
    part6b_primary: Dict[str, Dict[str, Any]],
    n_sub: int,
    include_v2_overlay: bool = True,
) -> None:
    """300 DPI PNG + vector PDF Fig 5: Speed vs Accuracy Pareto Frontier (npj Comp. Mat. standard).

    Reads only precomputed summary dictionaries (and optional locked V2.0 / V2.0-QFH n=200
    summaries if present on disk); never triggers external inference.
    """
    configure_pub_style()
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    # Build combined plotting dictionary without mutating caller's dict
    models_plot: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in part6b_primary.items()}
    if include_v2_overlay and n_sub == 200:
        v2_sum_path = BENCH_DIR / "05_results_and_figures" / "v2_3dlite" / "v2_final_blind_test_summary.json"
        v2_qfh_path = BENCH_DIR / "05_results_and_figures" / "v2_3dlite_qfh" / "v2_qfh_final_summary.json"
        if v2_sum_path.is_file() and "GrappaGPS_3DLite" not in models_plot:
            v2_d = json.loads(v2_sum_path.read_text(encoding="utf-8"))
            for row in v2_d.get("step6_leaderboard", {}).get("track_a_internal", []):
                if row.get("key") == "V2_GrappaGPS3DLite_Single":
                    m = row["all_metrics"]
                    models_plot["GrappaGPS_3DLite"] = {
                        "display_name": "GrappaGPS-3D-Lite (V2.0)",
                        "category": "Internal 3D-Lite (1-Conf)",
                        "coverage_pct_mean": float(m.get("coverage_pct", 100.0)),
                        "ms_per_scan_cpu": float(row["e2e_ms_per_scan"]),
                        "curve_MAE_mean": float(m["curve_MAE"]),
                        "low_mae_1RT_mean": float(m["low_mae_1RT"]),
                        "Pearson_r_mean": float(m["Pearson_r"]),
                    }
        if v2_qfh_path.is_file() and "GrappaGPS_3DLite_QFH" not in models_plot:
            qfh_d = json.loads(v2_qfh_path.read_text(encoding="utf-8"))
            for row in qfh_d.get("step6_n200", {}).get("leaderboard_rows", []):
                m_lbl = row.get("method", "")
                if "V2.0-QFH-DynAmp" in m_lbl and "Mean" in m_lbl:
                    models_plot["GrappaGPS_3DLite_QFH"] = {
                        "display_name": "GrappaGPS-3D-Lite-QFH-DynAmp",
                        "category": "Internal 3D-Lite (1-Conf)",
                        "coverage_pct_mean": 100.0,
                        "ms_per_scan_cpu": float(row["ms_per_scan"]),
                        "curve_MAE_mean": float(row["all_curve_MAE"]),
                        "low_mae_1RT_mean": float(row["clean_low_mae_1RT"]),
                        "Pearson_r_mean": float(row["clean_Pearson_r"]),
                    }

    cat_style = {
        "Internal 2D-to-PES (Backbone)": ("o", "#0072B2"),
        "Internal 2D-to-PES (Head)": ("*", "#D55E00"),
        "Internal 3D-Lite (1-Conf)": ("P", "#009E73"),
        "Classical FF (3D, DFT geom)": ("s", "#1B9E77"),
        "3D MLIP (2025, DFT geom)": ("D", "#CC79A7"),
        "Semiempirical QM (DFT geom)": ("^", "#E69F00"),
    }
    # Distinct marker/color for V2.0-QFH star overlay vs V2.0 classical diamond/plus
    per_model_override = {
        "GrappaGPS_3DLite": ("P", "#1F78B4", 96),
        "GrappaGPS_3DLite_QFH": ("*", "#E31A1C", 155),
        "MMFF94s_DFT3D": ("s", "#009E73", 78),
        "OpenFF_Sage_2.3.0": ("s", "#009E73", 78),
    }

    # Explicit non-overlapping data-space text coordinates (x_text, y_text, ha, va)
    pos_mae = {
        "LegacyAxisGNN":        (0.36,   7.80, "left",   "center"),
        "SymPhysQFHHeadDynAmp": (2.70,   6.85, "left",   "center"),
        "FourierMLPHead":       (3.80,   5.75, "left",   "center"),
        "GrappaGPS":            (0.22,   3.95, "left",   "center"),
        "GrappaGPS_3DLite_QFH": (72.0,   6.05, "left",   "center"),
        "GrappaGPS_3DLite":     (3.30,   3.55, "left",   "center"),
        "MMFF94s_DFT3D":        (28.0,  10.77, "left",   "center"),
        "OpenFF_Sage_2.3.0":    (1200.0, 8.85, "center", "center"),
        "AIMNet2_wB97M_D3":     (470.0,  2.95, "left",   "center"),
        "GFN2_xTB":             (7500.0, 4.95, "center", "center"),
    }
    pos_1rt = {
        "LegacyAxisGNN":        (0.36,   3.35, "left",   "center"),
        "SymPhysQFHHeadDynAmp": (2.70,   2.85, "left",   "center"),
        "GrappaGPS":            (3.80,   2.32, "left",   "center"),
        "FourierMLPHead":       (0.22,   1.48, "left",   "center"),
        "GrappaGPS_3DLite_QFH": (72.0,   2.55, "left",   "center"),
        "GrappaGPS_3DLite":     (3.30,   1.42, "left",   "center"),
        "MMFF94s_DFT3D":        (28.0,   4.85, "left",   "center"),
        "OpenFF_Sage_2.3.0":    (1200.0, 4.18, "center", "center"),
        "AIMNet2_wB97M_D3":     (470.0,  1.28, "left",   "center"),
        "GFN2_xTB":             (7500.0, 1.92, "center", "center"),
    }

    arrow_kw = dict(arrowstyle="-", color="#666666", lw=0.8, shrinkA=2, shrinkB=4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.45))
    pts_mae, pts_1rt = [], []
    legend_handles: Dict[str, Any] = {}

    for mname, r in models_plot.items():
        if r.get("coverage_pct_mean", 0.0) < 1.0:
            continue
        ms = float(r["ms_per_scan_cpu"])
        mae = float(r["curve_MAE_mean"])
        rt1 = float(r["low_mae_1RT_mean"])
        pr = float(r["Pearson_r_mean"])
        cat = r["category"]
        marker, col = cat_style.get(cat, ("o", "#444444"))
        sz = 135 if marker == "*" else 80
        if mname in per_model_override:
            marker, col, sz = per_model_override[mname]

        # Slightly separate stacked labels visually without changing true coordinates
        sc1 = ax1.scatter(ms, mae, marker=marker, s=sz, color=col, edgecolor="#111111", lw=0.75, zorder=4)
        ax2.scatter(ms, rt1, marker=marker, s=sz, color=col, edgecolor="#111111", lw=0.75, zorder=4)

        leg_key = "Internal 3D-Lite (V2.0-QFH)" if mname == "GrappaGPS_3DLite_QFH" else (
            "Internal 3D-Lite (V2.0)" if mname == "GrappaGPS_3DLite" else cat
        )
        if leg_key not in legend_handles:
            legend_handles[leg_key] = sc1

        short = r["display_name"]
        if mname == "GrappaGPS_3DLite_QFH":
            short_lbl = "GrappaGPS-3D-Lite-\nQFH-DynAmp"
        else:
            short_lbl = short

        if mname in pos_mae:
            tx, ty, ha, va = pos_mae[mname]
            ax1.annotate(
                f"{short_lbl}\n({mae:.2f}, r={pr:.2f})",
                xy=(ms, mae), xytext=(tx, ty), textcoords="data",
                ha=ha, va=va, fontsize=7.6, zorder=5,
                arrowprops=arrow_kw,
            )
        else:
            ax1.annotate(
                f"{short_lbl}\n({mae:.2f}, r={pr:.2f})",
                xy=(ms, mae), xytext=(8, 4), textcoords="offset points",
                ha="left", va="center", fontsize=7.6, zorder=5,
                arrowprops=arrow_kw,
            )

        if mname in pos_1rt:
            tx, ty, ha, va = pos_1rt[mname]
            ax2.annotate(
                f"{short_lbl}\n({rt1:.2f})",
                xy=(ms, rt1), xytext=(tx, ty), textcoords="data",
                ha=ha, va=va, fontsize=7.6, zorder=5,
                arrowprops=arrow_kw,
            )
        else:
            ax2.annotate(
                f"{short_lbl}\n({rt1:.2f})",
                xy=(ms, rt1), xytext=(8, 4), textcoords="offset points",
                ha="left", va="center", fontsize=7.6, zorder=5,
                arrowprops=arrow_kw,
            )

        pts_mae.append((ms, mae))
        pts_1rt.append((ms, rt1))

    pareto_handle = None
    for ax, pts in ((ax1, pts_mae), (ax2, pts_1rt)):
        pts_sorted = sorted(pts, key=lambda t: t[0])
        front = []
        best_y = float("inf")
        for x, y in pts_sorted:
            if y < best_y:
                front.append((x, y))
                best_y = y
        if len(front) >= 2:
            fx, fy = zip(*front)
            ln, = ax.plot(fx, fy, ls="--", lw=1.45, color="#333333", alpha=0.72, zorder=2, label="Pareto Frontier")
            if pareto_handle is None:
                pareto_handle = ln

    if pareto_handle is not None:
        legend_handles["Pareto Frontier"] = pareto_handle

    ax1.set_ylim(2.4, 11.8)
    ax2.set_ylim(1.02, 5.4)

    for ax, ylabel, title in (
        (ax1, "Full-Curve MAE (kJ/mol, lower is better)", f"(a) CPU Speed vs Curve MAE ($n={n_sub}$, DFT 3D Geom)"),
        (ax2, "Low-Energy 1RT MAE (kJ/mol, lower is better)", f"(b) CPU Speed vs 1RT Well MAE ($n={n_sub}$, DFT 3D Geom)"),
    ):
        ax.set_xscale("log")
        ax.set_xlim(0.18, 32000.0)
        ax.set_axisbelow(True)
        ax.grid(True, which="major", ls="--", lw=0.55, color="#CCCCCC", alpha=0.55, zorder=0)
        ax.set_xlabel("CPU Inference Latency (ms / 24-point scan, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)

    fig.suptitle(
        "Speed–Accuracy Pareto Frontier: Direct 2D-to-PES & 3D-Lite Models vs 3D Physics/MLIP on Exact DFT Geometries",
        fontsize=11.4, fontweight="bold", y=0.98,
    )
    fig.legend(
        list(legend_handles.values()),
        list(legend_handles.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=4,
        frameon=True,
        framealpha=0.92,
        edgecolor="#DDDDDD",
        fontsize=8.1,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.11, top=0.77, wspace=0.22)

    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    pdf_path = fig_path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def generate_external_latex(summary: Dict[str, Any]) -> str:
    p6a = summary["part6a_full_test"]
    p6b_pri = summary["part6b_primary_dft_single_point"]
    p6b_sec = summary["part6b_secondary_mmff_drive"]
    n6a = summary["n_part6a"]
    n6b = summary["n_part6b"]

    lines = [
        "% Auto-generated by benchmark_70k/external_benchmarks/run_step6_external.py",
        "% Requires \\usepackage{booktabs}",
        "",
        "% === Table E1: Downstream Thermodynamic & Conformational Metrics (Full Test) ===",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Downstream thermodynamic and conformational evaluation of locked 56k models on the held-out test set ($n={n6a:,}$). Latency reports 2-thread CPU batched throughput (ms/scan).}}",
        "\\label{tab:downstream_thermo}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Model & Curve MAE & 1RT MAE & Pearson $r$ & $r>0.9$ (\\%) & Barrier MAE & $\\Delta\\phi_{\\min}$ ($^\\circ$) & JSD$_{298}$ & ms/scan \\\\",
        "\\midrule",
    ]
    for mname, r in p6a["models"].items():
        lines.append(
            f"{r['display_name']} & {r['curve_MAE_mean']:.3f} & {r['low_mae_1RT_mean']:.3f} & "
            f"{r['Pearson_r_mean']:.3f} & {r['Pearson_r_gt_0.9_pct_mean']:.1f} & "
            f"{r['barrier_MAE_mean']:.3f} & {r['minima_angle_err_deg_mean']:.1f} & "
            f"{r['boltzmann_JSD_298K_mean']:.4f} & {r['ms_per_scan_cpu']:.2f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    lines.extend([
        "% === Table E2: Primary External Benchmark (dft_single_point on exact DFT 3D geometries) ===",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Primary external benchmark on the stratified shard-1 test cohort ($n={n6b}$, exact 24-point DFT 3D geometries from \\texttt{{torsion\\_1.h5}}, \\texttt{{dft\\_single\\_point}} protocol). Curve MAE and Barrier MAE show mean (median).}}",
        "\\label{tab:external_dft_sp}",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Method & Tier & Cov. (\\%) & Curve MAE (Med.) & 1RT MAE & Pearson $r$ (Med.) & Barrier MAE (Med.) & JSD$_{298}$ & ms/scan \\\\",
        "\\midrule",
    ])
    for mname, r in p6b_pri["models"].items():
        lines.append(
            f"{r['display_name']} & {r['tier']} & {r['coverage_pct_mean']:.1f} & "
            f"{r['curve_MAE_mean']:.2f} ({r['curve_MAE_median_mean']:.2f}) & {r['low_mae_1RT_mean']:.2f} & "
            f"{r['Pearson_r_mean']:.3f} ({r['Pearson_r_median_mean']:.3f}) & "
            f"{r['barrier_MAE_mean']:.2f} ({r['barrier_MAE_median_mean']:.2f}) & "
            f"{r['boltzmann_JSD_298K_mean']:.4f} & {r['ms_per_scan_cpu']:.1f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    lines.extend([
        "% === Table E3: Secondary 2D-to-3D Control (mmff_constrained_drive on identical cohort) ===",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Secondary 2D-to-3D geometry bottleneck control (\\texttt{{mmff\\_constrained\\_drive}}) on the identical $n={n6b}$ cohort. Severe clash denotes predicted span $>200$ kJ/mol or $>3\\times$ DFT span. End-to-end latency includes MMFF94s 24-point conformer driving.}}",
        "\\label{tab:external_mmff_drive}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "3D Method (on MMFF-driven geom) & E2E ms/scan & Clash (\\%) & All Curve MAE & Clean Curve MAE & Clean 1RT & Clean $r$ & Clean JSD$_{298}$ \\\\",
        "\\midrule",
    ])
    for mname, r in p6b_sec["models"].items():
        ma = r["all_samples"]
        mc = r["clash_filtered"]
        lines.append(
            f"{r['display_name']} & {r['end_to_end_ms_per_scan']:.1f} & {r['clash_rate_pct']:.1f} & "
            f"{ma['curve_MAE']:.2f} & {mc['curve_MAE']:.2f} & {mc['low_mae_1RT']:.2f} & "
            f"{mc['Pearson_r']:.3f} & {mc['boltzmann_JSD_298K']:.4f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines) + "\n"


def write_external_report(out_dir: Path, summary: Dict[str, Any]) -> Path:
    lines: List[str] = []
    lines.append(f"# THEMol 70k Step 6 External Benchmarks & Downstream Thermodynamics ({summary['mode']})")
    lines.append("")
    lines.append(f"- **Generated**: `{summary['finished_at']}` (elapsed `{summary['elapsed_min']:.2f} min`)")
    lines.append(f"- **Primary 3D Protocol**: `dft_single_point` (exact 24-point DFT 3D geometries from read-only `torsion_1.h5`, covering 823 shard-1 `test` scans with ≥ 86/stratum)")
    aud = summary["part6b_primary_dft_single_point"]["dft3d_alignment_audit"]
    lines.append(
        f"  - Strict alignment audit: `exact_match={aud['exact_match_rate_pct']}%`, "
        f"`max_dE={aud['max_energy_diff_kj']:.2e} kJ/mol` (< 1e-2), "
        f"`max_dPhi={aud['max_dihedral_diff_deg']:.3f}°` (< 0.5°), "
        f"`covalent_bonds={aud['covalent_bond_len_range_A']} Å` (within [0.8, 2.5] Å)."
    )
    lines.append(f"- **Secondary 3D Control**: `mmff_constrained_drive` on the exact same `{summary['n_part6b']}` molecules (quantifying the 2D→3D geometry bottleneck & steric clash rate without DFT coordinates).")
    lines.append(f"- **Step 5 Consistency Check (`Part 6A`)**: `{summary['step5_consistency']}`")
    lines.append("")

    # Part 6A
    lines.append(f"## Part 6A — Downstream Thermodynamic & Conformational Metrics (`test`, n={summary['n_part6a']:,})")
    lines.append(f"*CPU throughput measured on 2 threads at batch size 128 (backbones) / 256 (heads); frozen-head `ms/scan` includes full `GrappaGPS` backbone encoding time.*")
    lines.append("")
    lines.append("| Model | Seeds | `curve_MAE` (Med.) | `1RT` | `Pearson_r` (`>0.9`%) | `barrier_MAE` (Med.) | `minima_err°` (`<15°`%) | `JSD_298K` (Med.) | `ms/scan` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mname, r in summary["part6a_full_test"]["models"].items():
        lines.append(
            f"| `{r['display_name']}` | {r['n_seeds']} | "
            f"**{r['curve_MAE_mean']:.4f}** ({r['curve_MAE_median_mean']:.3f}) | {r['low_mae_1RT_mean']:.4f} | "
            f"{r['Pearson_r_mean']:.4f} ({r['Pearson_r_gt_0.9_pct_mean']:.1f}%) | "
            f"{r['barrier_MAE_mean']:.3f} ({r['barrier_MAE_median_mean']:.3f}) | "
            f"{r['minima_angle_err_deg_mean']:.1f}° ({r['minima_hit_15deg_pct_mean']:.1f}%) | "
            f"{r['boltzmann_JSD_298K_mean']:.4f} ({r['boltzmann_JSD_298K_median_mean']:.4f}) | {r['ms_per_scan_cpu']:.2f} |"
        )
    lines.append("")

    b6a = summary["part6a_full_test"].get("paired_bootstrap", {})
    if b6a:
        lines.append("### Part 6A Paired Scaffold-Group Bootstrap 95% CI")
        lines.append("*Direction: for error/JSD metrics `< 0` favors A (`P = P(diff < 0)`); for `Pearson_r`, `> 0` favors A (`P = P(diff > 0)`).*")
        lines.append("")
        lines.append("| Comparison (`A - B`) | `Δ curve_MAE` (`P<0`) | `Δ 1RT` (`P<0`) | `Δ barrier_MAE` (`P<0`) | `Δ JSD_298K` (`P<0`) | `Δ Pearson_r` (`P>0`) |")
        lines.append("|---|---|---|---|---|---|")
        for ck, d in b6a.items():
            def fmt(b):
                return f"{b['diff_mean']:+.4f} [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] ({b['prob_a_better']:.3f})"
            lines.append(
                f"| `{ck}` | {fmt(d['curve_MAE'])} | {fmt(d['low_mae_1RT'])} | "
                f"{fmt(d['barrier_MAE'])} | {fmt(d['boltzmann_JSD_298K'])} | {fmt(d['Pearson_r'])} |"
            )
        lines.append("")

    # Part 6B Primary: dft_single_point
    lines.append(f"## Part 6B (Primary) — Exact DFT 3D Single-Point Benchmark (`dft_single_point`, n={summary['n_part6b']})")
    lines.append("*Note: Internal 2D-to-PES models require NO 3D coordinates (latency from batched Part 6A throughput; single-molecule unbatched latency is ~2–3× higher). External 3D models receive exact DFT-optimized 24-point geometries (`torsion_1.h5`); for classical FFs (`MMFF94s`, `OpenFF Sage 2.3.0`), single-point evaluation on DFT geometries avoids MMFF conformer clashes but differs from FF-relaxed geometries (see Secondary Control below).*")
    lines.append("")
    lines.append("| Method | Tier | Cov% | `curve_MAE` (Med.) | `1RT` | `Pearson_r` (Med., `>0.9`%) | `barrier_MAE` (Med.) | `minima_err°` (`<15°`%) | `JSD_298K` | `ms/scan` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mname, r in summary["part6b_primary_dft_single_point"]["models"].items():
        lines.append(
            f"| `{r['display_name']}` | {r['tier']} | {r['coverage_pct_mean']:.1f} | "
            f"**{r['curve_MAE_mean']:.3f}** ({r['curve_MAE_median_mean']:.3f}) | {r['low_mae_1RT_mean']:.3f} | "
            f"{r['Pearson_r_mean']:.3f} ({r['Pearson_r_median_mean']:.3f}, {r['Pearson_r_gt_0.9_pct_mean']:.1f}%) | "
            f"{r['barrier_MAE_mean']:.3f} ({r['barrier_MAE_median_mean']:.3f}) | "
            f"{r['minima_angle_err_deg_mean']:.1f}° ({r['minima_hit_15deg_pct_mean']:.1f}%) | "
            f"{r['boltzmann_JSD_298K_mean']:.4f} | **{r['ms_per_scan_cpu']:.2f}** |"
        )
    lines.append("")

    # Part 6B Secondary: mmff_constrained_drive
    sec = summary["part6b_secondary_mmff_drive"]
    lines.append(f"## Part 6B (Secondary Control) — 2D-to-3D Constrained MMFF Drive (`mmff_constrained_drive`, identical n={summary['n_part6b']})")
    lines.append(f"*Constrained MMFF94s 24-point drive median cost: `{sec['mmff_drive_ms_median']:.1f} ms/scan`. Severe steric clash defined as `pred_span > 200 kJ/mol` OR `pred_span > 3 × true_span`. `GFN2-xTB` skipped on secondary pass to save CPU budget.*")
    lines.append("")
    lines.append("| 3D Method (on MMFF-driven geom) | E2E `ms/scan` | Clash Rate | All `curve_MAE` | Clean `curve_MAE` (Med.) | Clean `1RT` | Clean `Pearson_r` | Clean `JSD_298K` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mname, r in sec["models"].items():
        ma = r["all_samples"]
        mc = r["clash_filtered"]
        lines.append(
            f"| `{r['display_name']}` | {r['end_to_end_ms_per_scan']:.1f} | {r['clash_rate_pct']:.1f}% ({r['n_clash']}/{r['n_valid']}) | "
            f"{ma['curve_MAE']:.3f} | **{mc['curve_MAE']:.3f}** ({mc['curve_MAE_median']:.3f}) | {mc['low_mae_1RT']:.3f} | "
            f"{mc['Pearson_r']:.3f} | {mc['boltzmann_JSD_298K']:.4f} |"
        )
    lines.append("")

    lines.append("## Skipped Optional External Baselines (`osx-64` Environment / Network)")
    for k, reason in SKIPPED_EXTERNAL_MODELS.items():
        lines.append(f"- **{k}**: {reason}")
    lines.append("")

    if "formal_time_estimates_min" in summary:
        lines.append("## Formal Runtime Estimates (2-Thread Intel CPU)")
        for k, v in summary["formal_time_estimates_min"].items():
            lines.append(f"- `{k}`: `{v}`")
        lines.append("")

    rep_path = out_dir / "EXTERNAL_BENCHMARK_REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep_path


def main() -> None:
    parser = argparse.ArgumentParser(description="THEMol 70k Step 6 Dual-Protocol External Benchmarks")
    parser.add_argument("--smoke-test", action="store_true", help="Run 8-molecule stratified smoke test into external_benchmarks/smoke/")
    parser.add_argument("--run-mmff-full", action="store_true", help="Opt-in: also run MMFF94s constrained drive on all 7,016 test molecules in Part 6A")
    args = parser.parse_args()

    smoke = bool(args.smoke_test)
    t_start = time.perf_counter()
    out_dir = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "step6_external_smoke") if smoke else EXT_DIR
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    for d in (out_dir, cache_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "step6.log"

    def log(msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"=== STARTING STEP 6 DUAL-PROTOCOL ({'SMOKE_TEST [8 mols]' if smoke else 'FORMAL_EXTERNAL_BENCHMARK'}) ===")
    torch.set_num_threads(2)

    cache = load_cache(CACHE_FILE)
    meta_csv = load_csv_full_meta(cache)
    test_idx_full = np.nonzero(cache["split_code"].numpy() == 2)[0]
    assert len(test_idx_full) == 7016

    # Build shard-1 stratified cohort (8 mols in smoke, 200 mols in formal)
    strat_csv = (out_dir / "stratified_test_8_dft3d.csv") if smoke else (out_dir / "stratified_test_200_dft3d.csv")
    per_stratum = 1 if smoke else 25
    strat_local_pos = build_stratified_shard1_subset(
        cache, meta_csv, test_idx_full, per_stratum=per_stratum, out_csv=strat_csv, seed=2026
    )
    if not smoke and strat_csv.read_bytes() != (SPLIT_CSV.parent / strat_csv.name).read_bytes():
        raise ValueError("Resampled manifest differs from the locked external cohort")
    strat_idx = test_idx_full[strat_local_pos]
    log(f"[STRATIFIED SHARD-1] Built {strat_csv.name}: n={len(strat_idx)} (8 strata x {per_stratum}, all in torsion_1.h5)")

    # Part 6A: in smoke mode run on 128-mol test slice (containing our 8 strat mols) so batched CPU ms/scan is realistic!
    if smoke:
        # Include strat_idx + 120 more test molecules = 128 molecules for realistic batched throughput timing
        extra = [int(i) for i in test_idx_full[:140] if i not in set(strat_idx.tolist())][:120]
        eval_idx_6a = np.concatenate([strat_idx, np.asarray(extra, dtype=np.int64)])
        sub_pos_in_6a = np.arange(len(strat_idx), dtype=np.int64)
        n_boot = 200
    else:
        eval_idx_6a = test_idx_full
        sub_pos_in_6a = strat_local_pos
        n_boot = 5000

    targ_6a = cache["targets_kj"][eval_idx_6a].float().numpy()
    angles_deg_6a = np.rad2deg(cache["angles_rad"][eval_idx_6a].float().numpy())
    angles_rad_6a_t = cache["angles_rad"][eval_idx_6a].float()
    chiral_6a_t = cache["meta"][eval_idx_6a, 1:2].float()

    # =========================================================================
    # PART 6A: 8 Locked 56k Internal Models (Full test n=7,016; n=128 in smoke)
    # =========================================================================
    log(f"\n=== PART 6A: 8 Locked 56k Models Downstream Thermodynamics (n={len(eval_idx_6a)}) ===")
    p6a_models: Dict[str, Any] = {}
    p6a_per_scan: Dict[str, Dict[str, np.ndarray]] = {}
    p6a_preds_full: Dict[str, List[np.ndarray]] = {}
    zm_6a_cache: Dict[int, torch.Tensor] = {}
    gps_ms_by_seed: Dict[int, float] = {}

    for mname in ("LegacyAxisGNN", "GrappaGPS"):
        seeds = [42, 43, 44]
        seed_ms, ps_list, preds_list = [], [], []
        params = 0
        for s in seeds:
            ckpt_p = resolve_ckpt(f"{mname}_train_full_s{s}_best.pt")
            t0 = time.perf_counter()
            pred, z_arr, _, params = infer_backbone_on_indices(mname, ckpt_p, cache, eval_idx_6a, batch_size=128)
            ms_sc = (time.perf_counter() - t0) * 1000.0 / len(eval_idx_6a)
            m_dict, ps = compute_thermo_metrics(pred, targ_6a, angles_deg_6a, ms_per_scan=ms_sc)
            seed_ms.append(m_dict)
            ps_list.append(ps)
            preds_list.append(pred)
            if mname == "GrappaGPS":
                zm_6a_cache[s] = torch.from_numpy(z_arr)
                gps_ms_by_seed[s] = ms_sc
        agg = aggregate_thermo_seeds(seed_ms, seeds, params=params)
        agg.update(display_name=f"{mname} (56k)", tier="Internal 2D-to-PES", category="Internal 2D-to-PES (Backbone)")
        p6a_models[mname] = agg
        p6a_preds_full[mname] = preds_list
        p6a_per_scan[mname] = {
            k: np.mean(np.stack([d[k] for d in ps_list], axis=0), axis=0)
            for k in ("scan_mae", "low_err_sum", "low_cnt", "pearson_r", "barrier_err", "jsd")
        }
        log(
            f"  [6A {mname}] MAE={agg['curve_MAE_mean']:.4f}, 1RT={agg['low_mae_1RT_mean']:.4f}, "
            f"r={agg['Pearson_r_mean']:.4f}, barrier={agg['barrier_MAE_mean']:.3f}, "
            f"min_err={agg['minima_angle_err_deg_mean']:.1f}°, JSD={agg['boltzmann_JSD_298K_mean']:.4f} ({agg['ms_per_scan_cpu']:.2f} ms/scan)"
        )

    head_specs_56k = [
        ("FourierMLPHead", "FourierMLPHead", [42, 43, 44]),
        ("OutputFastKANHead", "OutputFastKANHead", [42, 43, 44]),
        ("ImplicitPeriodicFiLMHead", "ImplicitPeriodicFiLMHead", [42, 43, 44]),
        ("LatentZ4Head", "LatentZ4Head", [42, 43, 44]),
        ("SymPhysQFHHead", "SymPhysQFHHead", [42]),
        ("SymPhysQFHHeadDynAmp", "SymPhysQFHHeadDynAmp", [42, 43, 44]),
    ]
    for arm_label, hname, seeds in head_specs_56k:
        seed_ms, ps_list, preds_list, hd_ms_list = [], [], [], []
        params = 0
        for s in seeds:
            ckpt_p = resolve_ckpt(f"head_{arm_label}_train_full_s{s}_best.pt")
            t0 = time.perf_counter()
            pred, _, _, _, params = infer_head_on_zm(
                hname, ckpt_p, zm_6a_cache[s], chiral_6a_t, angles_rad_6a_t, batch_size=256
            )
            ms_hd = (time.perf_counter() - t0) * 1000.0 / len(eval_idx_6a)
            hd_ms_list.append(ms_hd)
            ms_total = gps_ms_by_seed[s] + ms_hd
            m_dict, ps = compute_thermo_metrics(pred, targ_6a, angles_deg_6a, ms_per_scan=ms_total)
            seed_ms.append(m_dict)
            ps_list.append(ps)
            preds_list.append(pred)
        agg = aggregate_thermo_seeds(seed_ms, seeds, params=params)
        agg["head_only_ms_per_scan"] = round(float(np.mean(hd_ms_list)), 3)
        agg.update(display_name=f"{HEAD_DISPLAY[arm_label]} (56k)", tier="Internal 2D-to-PES", category="Internal 2D-to-PES (Head)")
        p6a_models[arm_label] = agg
        p6a_preds_full[arm_label] = preds_list
        p6a_per_scan[arm_label] = {
            k: np.mean(np.stack([d[k] for d in ps_list], axis=0), axis=0)
            for k in ("scan_mae", "low_err_sum", "low_cnt", "pearson_r", "barrier_err", "jsd")
        }
        log(
            f"  [6A {arm_label}] MAE={agg['curve_MAE_mean']:.4f}, 1RT={agg['low_mae_1RT_mean']:.4f}, "
            f"r={agg['Pearson_r_mean']:.4f}, barrier={agg['barrier_MAE_mean']:.3f}, "
            f"JSD={agg['boltzmann_JSD_298K_mean']:.4f} (e2e={agg['ms_per_scan_cpu']:.2f} ms/scan)"
        )

    step5_check = "SKIPPED_IN_SMOKE_TEST"
    if not smoke and STEP5_SUMMARY.is_file():
        s5 = json.loads(STEP5_SUMMARY.read_text(encoding="utf-8"))
        max_diff = 0.0
        for mname in ("LegacyAxisGNN", "GrappaGPS"):
            max_diff = max(
                max_diff,
                abs(p6a_models[mname]["curve_MAE_mean"] - s5["backbones"][mname]["train_full"]["curve_MAE_mean"]),
                abs(p6a_models[mname]["low_mae_1RT_mean"] - s5["backbones"][mname]["train_full"]["low_mae_1RT_mean"]),
            )
        for arm_label, _, _ in head_specs_56k:
            max_diff = max(
                max_diff,
                abs(p6a_models[arm_label]["curve_MAE_mean"] - s5["heads_56k"][arm_label]["curve_MAE_mean"]),
                abs(p6a_models[arm_label]["low_mae_1RT_mean"] - s5["heads_56k"][arm_label]["low_mae_1RT_mean"]),
            )
        assert max_diff < 1e-4, f"Step 5 consistency mismatch: {max_diff:.6f} >= 1e-4"
        step5_check = f"PASS (max |MAE/1RT diff vs Step 5| = {max_diff:.6f} kJ/mol < 1e-4)"
        log(f"[STEP 5 CONSISTENCY] {step5_check}")

    # Optional full 7,016 MMFF94s drive ONLY when --run-mmff-full is explicitly passed
    if args.run_mmff_full and not smoke:
        ids_6a = cache["ids"][eval_idx_6a].numpy()
        sql_6a = fetch_sql_chem_and_points_readonly(ids_6a.tolist())
        mmff_6a_npz = cache_dir / f"mmff94s_part6a_n{len(eval_idx_6a)}.npz"
        mmff_6a = generate_mmff_constrained_drive(ids_6a, angles_deg_6a, sql_6a, mmff_6a_npz, save_coords=False, log=log)
        m_m6a, ps_m6a = compute_thermo_metrics(
            mmff_6a["pred_kj"], targ_6a, angles_deg_6a, ok_mask=mmff_6a["mmff_ok"],
            ms_per_scan=float(np.nanmedian(mmff_6a["ms_per_scan"])),
        )
        agg_m6a = aggregate_thermo_seeds([m_m6a], [0])
        agg_m6a.update(display_name="MMFF94s (Drive)", tier="Tier 1 (Classical FF)", category="Classical FF (3D)")
        p6a_models["MMFF94s_Drive"] = agg_m6a
        p6a_per_scan["MMFF94s_Drive"] = ps_m6a

    # Part 6A Paired Scaffold-Group Bootstrap (direction-fixed for Pearson_r!)
    p6a_boot: Dict[str, Any] = {}
    boot_pairs_6a = [
        ("GrappaGPS", "LegacyAxisGNN"),
        ("SymPhysQFHHeadDynAmp", "FourierMLPHead"),
        ("SymPhysQFHHeadDynAmp", "OutputFastKANHead"),
        ("SymPhysQFHHeadDynAmp", "ImplicitPeriodicFiLMHead"),
        ("SymPhysQFHHeadDynAmp", "LatentZ4Head"),
        ("SymPhysQFHHeadDynAmp", "SymPhysQFHHead"),
    ]
    for a, b in boot_pairs_6a:
        pa, pb = p6a_per_scan[a], p6a_per_scan[b]
        valid = np.isfinite(pa["scan_mae"]) & np.isfinite(pb["scan_mae"])
        vg = encode_groups(meta_csv["group_keys"][eval_idx_6a[valid]])
        p6a_boot[f"{a}_minus_{b}"] = {
            "curve_MAE": paired_group_bootstrap_dir(pa["scan_mae"][valid], pb["scan_mae"][valid], vg, n_boot=n_boot, seed=42, higher_is_better=False),
            "low_mae_1RT": paired_1rt_group_bootstrap(pa["low_err_sum"][valid], pb["low_err_sum"][valid], pa["low_cnt"][valid], vg, n_boot=n_boot, seed=42),
            "barrier_MAE": paired_group_bootstrap_dir(pa["barrier_err"][valid], pb["barrier_err"][valid], vg, n_boot=n_boot, seed=42, higher_is_better=False),
            "boltzmann_JSD_298K": paired_group_bootstrap_dir(pa["jsd"][valid], pb["jsd"][valid], vg, n_boot=n_boot, seed=42, higher_is_better=False),
            "Pearson_r": paired_group_bootstrap_dir(pa["pearson_r"][valid], pb["pearson_r"][valid], vg, n_boot=n_boot, seed=42, higher_is_better=True),
        }

    # =========================================================================
    # PART 6B PRIMARY: Exact DFT 3D Single-Point (torsion_1.h5, n=200 / smoke n=8)
    # =========================================================================
    log(f"\n=== PART 6B (PRIMARY): Exact DFT 3D Single-Point Benchmark (n={len(strat_idx)}) ===")
    ids_6b = cache["ids"][strat_idx].numpy()
    targ_6b = cache["targets_kj"][strat_idx].float().numpy()
    angles_deg_6b = np.rad2deg(cache["angles_rad"][strat_idx].float().numpy())
    sql_6b = fetch_sql_chem_and_points_readonly(ids_6b.tolist())

    dft_geom_npz = cache_dir / f"geoms_dft3d_n{len(strat_idx)}.npz"
    dft_geom, dft_audit = extract_dft3d_from_h5(ids_6b, targ_6b, angles_deg_6b, sql_6b, dft_geom_npz, log=log)

    p6b_pri_models: Dict[str, Any] = {}
    # 4 core locked internal 56k models (reuse Part 6A batched throughput ms/scan!)
    for mname, disp, cat in (
        ("LegacyAxisGNN", "LegacyAxisGNN (56k)", "Internal 2D-to-PES (Backbone)"),
        ("GrappaGPS", "GrappaGPS (56k)", "Internal 2D-to-PES (Backbone)"),
        ("FourierMLPHead", "FourierMLP (56k)", "Internal 2D-to-PES (Head)"),
        ("SymPhysQFHHeadDynAmp", "QFH-DynAmp (56k)", "Internal 2D-to-PES (Head)"),
    ):
        seed_ms = []
        ms_ref = p6a_models[mname]["ms_per_scan_cpu"]
        for pred_full in p6a_preds_full[mname]:
            m_sub, _ = compute_thermo_metrics(pred_full[sub_pos_in_6a], targ_6b, angles_deg_6b, ms_per_scan=ms_ref)
            seed_ms.append(m_sub)
        agg = aggregate_thermo_seeds(seed_ms, p6a_models[mname]["seeds"], params=p6a_models[mname].get("params"))
        agg.update(display_name=disp, tier="Internal 2D-to-PES", category=cat)
        p6b_pri_models[mname] = agg

    # External 1: MMFF94s single-point on DFT 3D geometries
    mmff_sp_npz = cache_dir / f"mmff94s_dft3d_n{len(strat_idx)}.npz"
    mmff_sp = eval_mmff94s_single_point(ids_6b, sql_6b, dft_geom, mmff_sp_npz, log=log)
    m_mmff_sp, _ = compute_thermo_metrics(
        mmff_sp["pred_kj"], targ_6b, angles_deg_6b, ok_mask=mmff_sp["ok"],
        ms_per_scan=float(np.nanmedian(mmff_sp["ms_per_scan"])),
    )
    agg_mmff_sp = aggregate_thermo_seeds([m_mmff_sp], [0])
    agg_mmff_sp.update(display_name="MMFF94s (DFT geom)", tier="Tier 1 (Classical FF)", category="Classical FF (3D, DFT geom)")
    p6b_pri_models["MMFF94s_DFT3D"] = agg_mmff_sp

    # External 2: OpenFF Sage 2.3.0 single-point on DFT 3D geometries
    sage_dft_npz = cache_dir / f"openff_sage230_dft3d_n{len(strat_idx)}.npz"
    sage_dft = run_openff_sage_230(ids_6b, sql_6b, dft_geom, sage_dft_npz, tag="dft3d", log=log)
    m_sage_dft, _ = compute_thermo_metrics(
        sage_dft["pred_kj"], targ_6b, angles_deg_6b, ok_mask=sage_dft["ok"],
        ms_per_scan=float(np.nanmedian(sage_dft["ms_per_scan"])),
    )
    agg_sage_dft = aggregate_thermo_seeds([m_sage_dft], [0])
    agg_sage_dft.update(display_name="OpenFF Sage 2.3.0", tier="Tier 1 (Classical FF)", category="Classical FF (3D, DFT geom)")
    p6b_pri_models["OpenFF_Sage_2.3.0"] = agg_sage_dft

    # External 3: GFN2-xTB single-point on DFT 3D geometries
    xtb_dft_npz = cache_dir / f"gfn2_xtb_dft3d_n{len(strat_idx)}.npz"
    xtb_dft = run_isolated_worker("gfn2_xtb", dft_geom_npz, xtb_dft_npz, log=log)
    m_xtb_dft, _ = compute_thermo_metrics(
        xtb_dft["pred_kj"], targ_6b, angles_deg_6b, ok_mask=xtb_dft["ok"],
        ms_per_scan=float(np.nanmedian(xtb_dft["ms_per_scan"])),
    )
    agg_xtb_dft = aggregate_thermo_seeds([m_xtb_dft], [0])
    agg_xtb_dft.update(display_name="GFN2-xTB", tier="Tier 2 (SQM)", category="Semiempirical QM (DFT geom)")
    p6b_pri_models["GFN2_xTB"] = agg_xtb_dft

    # External 4: AIMNet2 (wB97M-D3) single-point on DFT 3D geometries
    aim_dft_npz = cache_dir / f"aimnet2_dft3d_n{len(strat_idx)}.npz"
    aim_dft = run_isolated_worker("aimnet2", dft_geom_npz, aim_dft_npz, log=log)
    m_aim_dft, _ = compute_thermo_metrics(
        aim_dft["pred_kj"], targ_6b, angles_deg_6b, ok_mask=aim_dft["ok"],
        ms_per_scan=float(np.nanmedian(aim_dft["ms_per_scan"])),
    )
    agg_aim_dft = aggregate_thermo_seeds([m_aim_dft], [0])
    agg_aim_dft.update(display_name="AIMNet2 (wB97M-D3)", tier="Tier 3 (3D MLIP)", category="3D MLIP (2025, DFT geom)")
    p6b_pri_models["AIMNet2_wB97M_D3"] = agg_aim_dft

    # =========================================================================
    # PART 6B SECONDARY CONTROL: mmff_constrained_drive on exact same cohort
    # =========================================================================
    log(f"\n=== PART 6B (SECONDARY CONTROL): mmff_constrained_drive (identical n={len(strat_idx)}, 3 fast 3D models) ===")
    mmff_drv_npz = cache_dir / f"geoms_mmffdrive_n{len(strat_idx)}.npz"
    mmff_drv = generate_mmff_constrained_drive(ids_6b, angles_deg_6b, sql_6b, mmff_drv_npz, save_coords=True, log=log)
    drv_ms_med = float(np.nanmedian(mmff_drv["ms_per_scan"]))

    sage_drv_npz = cache_dir / f"openff_sage230_mmffdrive_n{len(strat_idx)}.npz"
    sage_drv = run_openff_sage_230(ids_6b, sql_6b, mmff_drv, sage_drv_npz, tag="mmffdrive", log=log)

    aim_drv_npz = cache_dir / f"aimnet2_mmffdrive_n{len(strat_idx)}.npz"
    aim_drv = run_isolated_worker("aimnet2", mmff_drv_npz, aim_drv_npz, log=log)

    p6b_sec_models = {
        "MMFF94s_Drive": evaluate_mmff_control_with_clash(
            mmff_drv["pred_kj"], mmff_drv["mmff_ok"], targ_6b, angles_deg_6b,
            total_ms_per_scan=drv_ms_med, display_name="MMFF94s (Drive)", tier="Tier 1",
        ),
        "OpenFF_Sage_2.3.0_Drive": evaluate_mmff_control_with_clash(
            sage_drv["pred_kj"], sage_drv["ok"], targ_6b, angles_deg_6b,
            total_ms_per_scan=drv_ms_med + float(np.nanmedian(sage_drv["ms_per_scan"])),
            display_name="OpenFF Sage 2.3.0 (MMFF geom)", tier="Tier 1",
        ),
        "AIMNet2_Drive": evaluate_mmff_control_with_clash(
            aim_drv["pred_kj"], aim_drv["ok"], targ_6b, angles_deg_6b,
            total_ms_per_scan=drv_ms_med + float(np.nanmedian(aim_drv["ms_per_scan"])),
            display_name="AIMNet2 wB97M-D3 (MMFF geom)", tier="Tier 3",
        ),
    }

    # Formal runtime estimates (200 molecules + Part 6A n=7,016)
    t_6a_est = 3.5
    t_mmff_sp = float(np.nanmedian(mmff_sp["ms_per_scan"])) * 200.0 / 60000.0
    t_sage_dft = float(np.nanmedian(sage_dft["ms_per_scan"])) * 200.0 / 60000.0
    t_xtb_dft = float(np.nanmedian(xtb_dft["ms_per_scan"])) * 200.0 / 60000.0
    t_aim_dft = float(np.nanmedian(aim_dft["ms_per_scan"])) * 200.0 / 60000.0
    t_mmff_drv = drv_ms_med * 200.0 / 60000.0
    t_sec_total = t_mmff_drv + t_sage_dft + t_aim_dft
    t_grand = t_6a_est + t_mmff_sp + t_sage_dft + t_xtb_dft + t_aim_dft + t_sec_total

    est_min = {
        "Part6A_internal_8_models_n7016": f"~{t_6a_est:.1f} min",
        "Part6B_Primary_DFT3D_MMFF94s_n200": f"~{t_mmff_sp:.2f} min",
        "Part6B_Primary_DFT3D_OpenFF_Sage_n200": f"~{t_sage_dft:.1f} min",
        "Part6B_Primary_DFT3D_AIMNet2_n200": f"~{t_aim_dft:.1f} min",
        "Part6B_Primary_DFT3D_GFN2_xTB_n200": f"~{t_xtb_dft:.1f} min",
        "Part6B_Secondary_MMFFDrive_3models_n200": f"~{t_sec_total:.1f} min",
        "TOTAL_ESTIMATED_FORMAL_RUNTIME": f"~{t_grand:.1f} min (~{t_grand/60.0:.2f} h)",
    }

    fig5_path = fig_dir / "fig5_pareto_speed_vs_accuracy.png"
    plot_pareto_figure(fig5_path, p6b_pri_models, n_sub=len(strat_idx))
    log(f"[FIGURE] Saved {fig5_path}")

    summary = {
        "mode": "SMOKE_TEST_8MOLS_DUAL" if smoke else "FORMAL_EXTERNAL_BENCHMARK_DUAL",
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "step5_consistency": step5_check,
        "n_part6a": int(len(eval_idx_6a)),
        "n_part6b": int(len(strat_idx)),
        "n_bootstrap_draws": n_boot,
        "part6a_full_test": {
            "models": p6a_models,
            "paired_bootstrap": p6a_boot,
        },
        "part6b_primary_dft_single_point": {
            "stratified_csv": str(strat_csv.relative_to(out_dir)),
            "dft3d_alignment_audit": dft_audit,
            "models": p6b_pri_models,
        },
        "part6b_secondary_mmff_drive": {
            "mmff_drive_ms_median": round(drv_ms_med, 2),
            "models": p6b_sec_models,
        },
        "skipped_external_models": SKIPPED_EXTERNAL_MODELS,
        "formal_time_estimates_min": est_min,
        "figure": str(fig5_path.relative_to(out_dir)),
    }

    (out_dir / "external_benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_external_report(out_dir, summary)
    (out_dir / "external_tables.tex").write_text(generate_external_latex(summary), encoding="utf-8")

    log(f"=== STEP 6 COMPLETE ({summary['mode']}, elapsed={summary['elapsed_min']:.2f} min) ===")
    log("Formal runtime estimates: " + json.dumps(est_min))


if __name__ == "__main__":
    main()
