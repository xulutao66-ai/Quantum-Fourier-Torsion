#!/usr/bin/env python3
"""Phase 1 (Zero-Retrain): Material Pre-Screening (Exp 3) & Full Statistical/Audit Suite (Exp 4).

Strictly read-only on all historical caches, checkpoints, and SQLite.
Writes exclusively to benchmark_70k/reviewer_rebuttal_suite/ and
paper_materials/tables/table13_*.csv, table14_*.csv.
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import time
import zlib
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

EVAL_DIR = Path(__file__).resolve().parent
BENCH_DIR = EVAL_DIR.parent
ROOT_DIR = BENCH_DIR.parent
SRC_MODELS_DIR = BENCH_DIR / "02_src_models_and_training"
V2_SRC_DIR = SRC_MODELS_DIR / "v2_3dlite"
QFH_SRC_DIR = SRC_MODELS_DIR / "v2_3dlite_qfh"
SUITE_DIR = BENCH_DIR / "05_results_and_figures" / "rebuttal_suite"
V2_DIR = BENCH_DIR / "04_checkpoints" / "V2_3DLite"
QFH_DIR = BENCH_DIR / "04_checkpoints" / "V2_QFH"
PAPER_TAB = ROOT_DIR / "manuscript" / "tables_and_figures" / "csv_tables"

for p in (SRC_MODELS_DIR, V2_SRC_DIR, QFH_SRC_DIR, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_feature_cache import build_rdkit_mol
from eval_v2_final_blind_test import (
    compute_thermo_metrics_exact,
    discover_step6_external_manifest,
)
from extract_3dlite_cache import DB_PATH, extract_single_molecule_3dlite
from model_3dlite import GrappaGPS3DLite
from model_3dlite_qfh import GrappaGPS3DLiteQFHDynAmp
from models import align_zero_gauge
from run_overnight import now_iso
from run_v2_10k_pilot import collate_3dlite
from run_v2_56k_3seed import V1_56K_SOURCES, atomic_write_json, atomic_write_text
from train_backbone import CACHE_FILE, RT_KJ, collate_indices, load_cache, make_model

SPLIT_CSV = BENCH_DIR / "01_data_and_cache" / "splits" / "themol_70k_scaffold_splits_v2.csv"
V2_PRED_PT = BENCH_DIR / "05_results_and_figures" / "v2_3dlite" / "v2_test_per_mol_predictions.pt"
V2_QFH_PRED_PT = BENCH_DIR / "05_results_and_figures" / "v2_3dlite_qfh" / "v2_qfh_test_per_mol_predictions.pt"
V2_TEST_CACHE = BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite" / "cache_3dlite_test_7016.pt"


def write_csv_atomic(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def load_test_group_keys(ids_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Load exact Bemis-Murcko/graph group_key and is_acyclic for test ids from split v2 CSV."""
    id_to_meta: Dict[int, Tuple[str, int]] = {}
    with SPLIT_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                id_to_meta[int(row["id"])] = (row["group_key"], int(row["is_acyclic"]))
    gkeys = [id_to_meta[int(rid)][0] for rid in ids_test.tolist()]
    acyclic = np.array([id_to_meta[int(rid)][1] for rid in ids_test.tolist()], dtype=np.int32)
    uniq, gcodes = np.unique(gkeys, return_inverse=True)
    return gcodes.astype(np.int64), acyclic


def scaffold_group_paired_bootstrap(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    group_codes: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
    higher_is_better: bool = False,
    a_num: Optional[np.ndarray] = None,
    b_num: Optional[np.ndarray] = None,
    cnt: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Vectorized scaffold-group paired bootstrap (B=5,000) separating P_boot vs scan win_rate%."""
    valid = np.isfinite(a_vals) & np.isfinite(b_vals)
    if a_num is not None and b_num is not None and cnt is not None:
        valid = valid & np.isfinite(a_num) & np.isfinite(b_num) & (cnt > 0)
    n = int(valid.sum())
    if n == 0:
        return {"n_scans": 0, "n_groups": 0, "delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "P_boot": 0.0, "win_rate_pct": 0.0}

    av = a_vals[valid].astype(np.float64)
    bv = b_vals[valid].astype(np.float64)
    _, gc = np.unique(group_codes[valid], return_inverse=True)
    G = int(gc.max()) + 1

    win_rate = 100.0 * float((av > bv).mean() if higher_is_better else (av < bv).mean())

    if a_num is not None and b_num is not None and cnt is not None:
        d_item = (a_num[valid] - b_num[valid]).astype(np.float64)
        w_item = cnt[valid].astype(np.float64)
    else:
        d_item = av - bv
        w_item = np.ones(n, dtype=np.float64)

    g_num = np.bincount(gc, weights=d_item, minlength=G)
    g_den = np.bincount(gc, weights=w_item, minlength=G)
    obs = float(g_num.sum() / np.maximum(1.0, g_den.sum()))

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx = rng.integers(0, G, size=(e - s, G))
        boot[s:e] = g_num[idx].sum(axis=1) / np.maximum(1.0, g_den[idx].sum(axis=1))

    lo, hi = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
    p_boot = float((boot > 0.0).mean() if higher_is_better else (boot < 0.0).mean())
    return {
        "n_scans": n,
        "n_groups": G,
        "n_boot": n_boot,
        "delta": round(obs, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "P_boot": round(p_boot, 4),
        "win_rate_pct": round(win_rate, 2),
    }


def chiral_interaction_bootstrap(
    a_mae: np.ndarray,
    b_mae: np.ndarray,
    chiral_mask: np.ndarray,
    group_codes: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Scaffold-group bootstrap for chiral-vs-achiral interaction DiD: Delta_chiral - Delta_achiral."""
    _, gc = np.unique(group_codes, return_inverse=True)
    G = int(gc.max()) + 1
    d = (a_mae - b_mae).astype(np.float64)
    c_m = chiral_mask.astype(np.float64)
    a_m = (~chiral_mask).astype(np.float64)

    g_c_num = np.bincount(gc, weights=d * c_m, minlength=G)
    g_c_den = np.bincount(gc, weights=c_m, minlength=G)
    g_a_num = np.bincount(gc, weights=d * a_m, minlength=G)
    g_a_den = np.bincount(gc, weights=a_m, minlength=G)

    d_c_obs = float(g_c_num.sum() / np.maximum(1.0, g_c_den.sum()))
    d_a_obs = float(g_a_num.sum() / np.maximum(1.0, g_a_den.sum()))
    did_obs = d_c_obs - d_a_obs

    rng = np.random.default_rng(seed)
    boot_did = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx = rng.integers(0, G, size=(e - s, G))
        dc = g_c_num[idx].sum(axis=1) / np.maximum(1.0, g_c_den[idx].sum(axis=1))
        da = g_a_num[idx].sum(axis=1) / np.maximum(1.0, g_a_den[idx].sum(axis=1))
        boot_did[s:e] = dc - da

    lo, hi = [float(x) for x in np.percentile(boot_did, [2.5, 97.5])]
    return {
        "n_groups": G,
        "delta_chiral": round(d_c_obs, 4),
        "delta_achiral": round(d_a_obs, 4),
        "did_chiral_minus_achiral": round(did_obs, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "P_boot_chiral_gain_larger": round(float((boot_did < 0.0).mean()), 4),
    }


def classify_material_families(ids_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pre-specified a priori RDKit chemical classification of rotatable central torsions:
      - Subset A (Polyether Electrolyte Linkages): non-ring single central bond (j,k) where
        [CX4]-[OX2]-[CX4] ether linkage includes j or k (aliphatic C-O or O-C-C-O / C-O-C-C torsion).
      - Subset B (Conjugated Organic Semiconductor Linkers): non-ring single central bond (j,k)
        connecting an aromatic carbon [c] to another aromatic atom [a] or sp2/sp alkene/alkyne carbon.
    """
    n = len(ids_test)
    is_polyether = np.zeros(n, dtype=bool)
    is_osc_linker = np.zeros(n, dtype=bool)

    ether_pat = Chem.MolFromSmarts("[CX4]-[OX2]-[CX4]")
    alkene_alkyne_pat = Chem.MolFromSmarts("[#6]=[#6]")
    alkyne_pat = Chem.MolFromSmarts("[#6]#[#6]")

    id_to_pos = {int(rid): pos for pos, rid in enumerate(ids_test.tolist())}
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        for s in range(0, n, 500):
            batch_ids = [int(x) for x in ids_test[s : s + 500].tolist()]
            ph = ",".join("?" for _ in batch_ids)
            for rid, cblob in db.execute(f"SELECT id, chemistry FROM structures WHERE id IN ({ph})", batch_ids):
                pos = id_to_pos[int(rid)]
                chem = json.loads(zlib.decompress(cblob))
                mol = build_rdkit_mol(chem)
                ti, tj, tk, tl = [int(v) for v in chem["ordered_torsion"]]
                cb = mol.GetBondBetweenAtoms(tj, tk)
                if cb is None or cb.IsInRing() or cb.GetBondTypeAsDouble() != 1.0:
                    continue

                aj, ak = mol.GetAtomWithIdx(tj), mol.GetAtomWithIdx(tk)
                # Subset A: Aliphatic ether linkage [CX4]-[OX2]-[CX4] directly participating in central torsion
                matches_eth = mol.GetSubstructMatches(ether_pat)
                if matches_eth:
                    tor_set = {ti, tj, tk, tl}
                    for m_tup in matches_eth:
                        m_set = set(m_tup)
                        # Central bond itself is C-O of ether, OR both j,k are aliphatic C/O with >=2 atoms in [CX4]-[OX2]-[CX4]
                        if (tj in m_set and tk in m_set) or (
                            len(m_set & tor_set) >= 3 and aj.GetAtomicNum() in (6, 8) and ak.GetAtomicNum() in (6, 8)
                            and not aj.GetIsAromatic() and not ak.GetIsAromatic()
                        ):
                            is_polyether[pos] = True
                            break

                # Subset B: Conjugated OSC linker: [c]-[c/a] or [c]-[C=C / C#C] rotatable single bond
                j_arom_c = aj.GetIsAromatic() and aj.GetAtomicNum() == 6
                k_arom_c = ak.GetIsAromatic() and ak.GetAtomicNum() == 6
                j_arom = aj.GetIsAromatic()
                k_arom = ak.GetIsAromatic()

                unsat_atoms = set()
                for m_tup in mol.GetSubstructMatches(alkene_alkyne_pat):
                    if not mol.GetBondBetweenAtoms(m_tup[0], m_tup[1]).GetIsAromatic():
                        unsat_atoms.update(m_tup)
                for m_tup in mol.GetSubstructMatches(alkyne_pat):
                    unsat_atoms.update(m_tup)

                if (j_arom_c and (k_arom or tk in unsat_atoms)) or (k_arom_c and (j_arom or tj in unsat_atoms)):
                    is_osc_linker[pos] = True

    return is_polyether, is_osc_linker


def top3_prescreening_arrays(pred_kj: np.ndarray, targ_kj: np.ndarray, ok_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed 3/24 (12.5%) DFT budget pre-screening: Top-3 <=1RT hit (0/1) & Top-3 regret (kJ/mol)."""
    n = targ_kj.shape[0]
    hit = np.full(n, np.nan, dtype=np.float64)
    regret = np.full(n, np.nan, dtype=np.float64)
    if ok_mask is None:
        ok_mask = np.isfinite(pred_kj).all(axis=1)
    else:
        ok_mask = ok_mask & np.isfinite(pred_kj).all(axis=1)

    t_zg = targ_kj - targ_kj.min(axis=1, keepdims=True)
    for i in np.nonzero(ok_mask)[0].tolist():
        top3 = np.argsort(pred_kj[i])[:3]
        best_true = float(t_zg[i, top3].min())
        hit[i] = 1.0 if best_true <= RT_KJ else 0.0
        regret[i] = best_true
    return hit, regret


def benchmark_true_e2e_wallclock_n200(
    cache: Dict[str, torch.Tensor],
    step6_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Measure true per-scan wall-clock SMILES -> final PES latency on exact same n=200 test scans (2 threads)."""
    torch.set_num_threads(2)
    c_idxs = np.array([r["cache_idx"] for r in step6_rows], dtype=np.int64)
    rids = [int(r["id"]) for r in step6_rows]
    angles_200 = cache["angles_rad"][c_idxs].float().numpy()

    # Load chemistry JSON blobs once (exclude SQLite disk I/O from per-molecule compute timing)
    chems: List[Dict[str, Any]] = []
    id_to_blob: Dict[int, bytes] = {}
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        ph = ",".join("?" for _ in rids)
        for rid, blob in db.execute(f"SELECT id, chemistry FROM structures WHERE id IN ({ph})", rids):
            id_to_blob[int(rid)] = bytes(blob)
    for rid in rids:
        chems.append(json.loads(zlib.decompress(id_to_blob[rid])))

    # Load locked models (3 seeds each for V1, V2 Classical, V2-QFH-DynAmp)
    v1_models = []
    for _, ck_p, _ in V1_56K_SOURCES:
        m = make_model("GrappaGPS")
        m.load_state_dict(torch.load(ck_p, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
        m.eval()
        v1_models.append(m)

    v2_models = []
    for s in (42, 123, 2026):
        ck = torch.load(V2_DIR / f"GrappaGPS3DLite_train_full_s{s}_best.pt", map_location="cpu", weights_only=True)
        m = GrappaGPS3DLite(feat_mean=ck["feat_mean"], feat_std=ck["feat_std"])
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        v2_models.append(m)

    qfh_models = []
    for s in (42, 123, 2026):
        ck = torch.load(QFH_DIR / f"GrappaGPS3DLiteQFH_stageB_s{s}_best.pt", map_location="cpu", weights_only=True)
        m = GrappaGPS3DLiteQFHDynAmp(feat_mean=ck["feat_mean"], feat_std=ck["feat_std"])
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        qfh_models.append(m)

    n = len(c_idxs)
    t_ext = np.zeros(n, dtype=np.float64)
    t_v1_1 = np.zeros(n, dtype=np.float64)
    t_v1_3 = np.zeros(n, dtype=np.float64)
    t_v2_1 = np.zeros(n, dtype=np.float64)
    t_v2_3 = np.zeros(n, dtype=np.float64)
    t_qfh_1 = np.zeros(n, dtype=np.float64)
    t_qfh_3 = np.zeros(n, dtype=np.float64)
    embed_fail = 0
    split_fail = 0

    with torch.no_grad():
        for i in range(n):
            b2d = collate_indices(cache, c_idxs[i : i + 1], need_spd=True)

            # V1 single & 3-seed ensemble
            t0 = time.perf_counter()
            _ = align_zero_gauge(v1_models[0](b2d)["pred_raw"], tau=0.0)
            t1 = time.perf_counter()
            for m in v1_models[1:]:
                _ = m(b2d)["pred_raw"]
            t2 = time.perf_counter()
            t_v1_1[i] = (t1 - t0) * 1000.0
            t_v1_3[i] = (t2 - t0) * 1000.0

            # True 1-conformer SMILES -> ETKDGv3 + MMFF94s + Rodrigues 3D-Lite extraction
            te0 = time.perf_counter()
            f_arr, e_ok, s_ok, _, _ = extract_single_molecule_3dlite(chems[i], angles_200[i], verify_dihedral=False)
            te1 = time.perf_counter()
            ext_ms = (te1 - te0) * 1000.0
            t_ext[i] = ext_ms
            if e_ok == 0:
                embed_fail += 1
            if s_ok == 0:
                split_fail += 1

            b3d = dict(b2d)
            b3d["radar_3d"] = torch.from_numpy(f_arr).unsqueeze(0).to(torch.float32)
            b3d["split_valid"] = torch.tensor([float(s_ok)], dtype=torch.float32)

            # V2 Classical single & 3-seed ensemble (end-to-end = ext + NN)
            tv0 = time.perf_counter()
            _ = align_zero_gauge(v2_models[0](b3d)["pred_raw"], tau=0.0)
            tv1 = time.perf_counter()
            for m in v2_models[1:]:
                _ = m(b3d)["pred_raw"]
            tv2 = time.perf_counter()
            t_v2_1[i] = ext_ms + (tv1 - tv0) * 1000.0
            t_v2_3[i] = ext_ms + (tv2 - tv0) * 1000.0

            # V2-QFH-DynAmp single & 3-seed ensemble (end-to-end = ext + QFH)
            tq0 = time.perf_counter()
            _ = align_zero_gauge(qfh_models[0](b3d)["pred_raw"], tau=0.0)
            tq1 = time.perf_counter()
            for m in qfh_models[1:]:
                _ = m(b3d)["pred_raw"]
            tq2 = time.perf_counter()
            t_qfh_1[i] = ext_ms + (tq1 - tq0) * 1000.0
            t_qfh_3[i] = ext_ms + (tq2 - tq0) * 1000.0

    def stats(arr: np.ndarray) -> Dict[str, float]:
        return {
            "median_ms": round(float(np.median(arr)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }

    return {
        "n_scans": n,
        "cpu_threads": 2,
        "embed_fail_count": embed_fail,
        "split_invalid_count": split_fail,
        "extract_1conf_radar_only": stats(t_ext),
        "V1_GrappaGPS_Single": stats(t_v1_1),
        "V1_GrappaGPS_Ensemble": stats(t_v1_3),
        "V2_Classical_Single": stats(t_v2_1),
        "V2_Classical_Ensemble": stats(t_v2_3),
        "V2_QFH_DynAmp_Single": stats(t_qfh_1),
        "V2_QFH_DynAmp_Ensemble": stats(t_qfh_3),
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TAB.mkdir(parents=True, exist_ok=True)

    print("[PHASE 1] Loading locked test predictions (n=7,016) & scaffold groups...", flush=True)
    cache = load_cache(CACHE_FILE)
    v2p = torch.load(V2_PRED_PT, map_location="cpu", weights_only=True)
    qfp = torch.load(V2_QFH_PRED_PT, map_location="cpu", weights_only=True)
    assert torch.equal(v2p["ids"], qfp["ids"]) and torch.equal(v2p["cache_indices"], qfp["cache_indices"])

    ids_test = v2p["ids"].numpy()
    cidx_test = v2p["cache_indices"].numpy()
    targs = v2p["targets_kj"].numpy()
    ang_deg = np.rad2deg(v2p["angles_rad"].numpy())
    chiral = v2p["has_chiral"].numpy().astype(bool)
    achiral = ~chiral
    svalid = v2p["split_valid"].numpy().astype(int)
    gcodes, is_acyclic = load_test_group_keys(ids_test)
    n_groups_total = int(gcodes.max()) + 1
    assert n_groups_total == 5990, f"Expected 5,990 test scaffold groups, got {n_groups_total}"

    # Per-seed & ensemble predictions (Zero-Gauge aligned)
    v1_seeds = v2p["v1_seed_preds_zg"].numpy()  # [3, 7016, 24]
    v2_seeds = v2p["v2_seed_preds_zg"].numpy()  # [3, 7016, 24]
    qf_seeds = qfp["v2_qfh_seed_preds_zg"].numpy()  # [3, 7016, 24]

    v1_ens = v2p["v1_ens_pred_zg"].numpy()
    v2_ens = v2p["v2_ens_pred_zg"].numpy()
    qf_ens = qfp["v2_qfh_ens_pred_zg"].numpy()

    # =========================================================================
    # EXP 3: Material-Family Fixed-Budget (Top-3 / 24 = 12.5%) Pre-Screening
    # =========================================================================
    print("[EXP 3] Classifying a priori Polyether & Conjugated OSC subsets...", flush=True)
    is_polyether, is_osc = classify_material_families(ids_test)
    n_poly, g_poly = int(is_polyether.sum()), int(len(np.unique(gcodes[is_polyether])))
    n_osc, g_osc = int(is_osc.sum()), int(len(np.unique(gcodes[is_osc])))
    print(f"  Polyether: n={n_poly} ({g_poly} groups) | Conjugated OSC: n={n_osc} ({g_osc} groups)", flush=True)

    models_ens = {
        "V1_GrappaGPS_Ens": v1_ens,
        "V2_Classical_Ens": v2_ens,
        "V2_QFH_DynAmp_Ens": qf_ens,
    }
    top3_data = {m: top3_prescreening_arrays(p, targs) for m, p in models_ens.items()}

    exp3_subsets = [
        ("Full_Test_7016", np.ones(len(ids_test), dtype=bool)),
        ("Polyether_Electrolyte", is_polyether),
        ("Conjugated_OSC_Linkers", is_osc),
    ]
    exp3_results: Dict[str, Any] = {}
    t13_rows: List[Dict[str, Any]] = []

    for sname, smask in exp3_subsets:
        ns = int(smask.sum())
        ng = int(len(np.unique(gcodes[smask]))) if ns > 0 else 0
        s_dict: Dict[str, Any] = {"n_scans": ns, "n_groups": ng, "models": {}, "bootstrap": {}}
        for mname in models_ens:
            h, reg = top3_data[mname]
            hv, rv = h[smask], reg[smask]
            m_stat = {
                "top3_hit_1RT_pct": round(100.0 * float(hv.mean()), 2),
                "top3_regret_mean_kj": round(float(rv.mean()), 4),
                "top3_regret_median_kj": round(float(np.median(rv)), 4),
            }
            s_dict["models"][mname] = m_stat
            t13_rows.append({
                "subset": sname, "n_scans": ns, "n_groups": ng, "method": mname,
                **m_stat, "source": "v2_test_per_mol_predictions.pt + v2_qfh_test_per_mol_predictions.pt",
            })
        for pair_lbl, ma, mb in (
            ("V2_Classical_vs_V1", "V2_Classical_Ens", "V1_GrappaGPS_Ens"),
            ("V2_QFH_vs_V1", "V2_QFH_DynAmp_Ens", "V1_GrappaGPS_Ens"),
            ("V2_QFH_vs_V2_Classical", "V2_QFH_DynAmp_Ens", "V2_Classical_Ens"),
        ):
            ha, ra = top3_data[ma]
            hb, rb = top3_data[mb]
            s_dict["bootstrap"][pair_lbl] = {
                "top3_hit_1RT_diff": scaffold_group_paired_bootstrap(
                    ha[smask] * 100.0, hb[smask] * 100.0, gcodes[smask], n_boot=5000, seed=42, higher_is_better=True
                ),
                "top3_regret_diff_kj": scaffold_group_paired_bootstrap(
                    ra[smask], rb[smask], gcodes[smask], n_boot=5000, seed=42, higher_is_better=False
                ),
            }
        exp3_results[sname] = s_dict

    # Step 6 n=200 Track A intersection for Top-3 Pre-Screening
    step6_info = discover_step6_external_manifest()
    key_to_pos = {(int(ci), int(mi)): p for p, (ci, mi) in enumerate(zip(cidx_test.tolist(), ids_test.tolist()))}
    sub_pos = np.array([key_to_pos[(r["cache_idx"], r["id"])] for r in step6_info["rows"]], dtype=np.int64)
    sub_targs = targs[sub_pos]
    sub_gcodes = gcodes[sub_pos]
    sub_poly = is_polyether[sub_pos]
    sub_osc = is_osc[sub_pos]

    ext_n200_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for k, ma in step6_info["track_a"].items():
        with np.load(ma["npz_file"]) as z:
            ext_n200_preds[k] = (z["pred_kj"].astype(np.float64), z[ma["ok_field"]].astype(bool))

    exp3_n200: Dict[str, Any] = {}
    for sname, m200 in (
        ("Step6_n200_All", np.ones(len(sub_pos), dtype=bool)),
        ("Step6_n200_Polyether", sub_poly),
        ("Step6_n200_Conjugated_OSC", sub_osc),
    ):
        ns = int(m200.sum())
        ng = int(len(np.unique(sub_gcodes[m200]))) if ns > 0 else 0
        sub_out: Dict[str, Any] = {"n_scans": ns, "n_groups": ng, "models": {}, "bootstrap": {}}
        if ns == 0:
            exp3_n200[sname] = sub_out
            continue
        t3_map = {}
        for mname, pfull in models_ens.items():
            h, reg = top3_prescreening_arrays(pfull[sub_pos][m200], sub_targs[m200])
            t3_map[mname] = (h, reg)
            sub_out["models"][mname] = {
                "n_valid": int(np.isfinite(h).sum()),
                "top3_hit_1RT_pct": round(100.0 * float(np.nanmean(h)), 2),
                "top3_regret_mean_kj": round(float(np.nanmean(reg)), 4),
                "top3_regret_median_kj": round(float(np.nanmedian(reg)), 4),
            }
            t13_rows.append({
                "subset": sname, "n_scans": ns, "n_groups": ng, "method": mname,
                "top3_hit_1RT_pct": sub_out["models"][mname]["top3_hit_1RT_pct"],
                "top3_regret_mean_kj": sub_out["models"][mname]["top3_regret_mean_kj"],
                "top3_regret_median_kj": sub_out["models"][mname]["top3_regret_median_kj"],
                "source": "Step6_n200_alignment",
            })
        for ek, (ep, eok) in ext_n200_preds.items():
            h, reg = top3_prescreening_arrays(ep[m200], sub_targs[m200], ok_mask=eok[m200])
            t3_map[ek] = (h, reg)
            sub_out["models"][ek] = {
                "n_valid": int(np.isfinite(h).sum()),
                "top3_hit_1RT_pct": round(100.0 * float(np.nanmean(h)), 2),
                "top3_regret_mean_kj": round(float(np.nanmean(reg)), 4),
                "top3_regret_median_kj": round(float(np.nanmedian(reg)), 4),
            }
            t13_rows.append({
                "subset": sname, "n_scans": ns, "n_groups": ng, "method": ek,
                "top3_hit_1RT_pct": sub_out["models"][ek]["top3_hit_1RT_pct"],
                "top3_regret_mean_kj": sub_out["models"][ek]["top3_regret_mean_kj"],
                "top3_regret_median_kj": sub_out["models"][ek]["top3_regret_median_kj"],
                "source": "Step6_n200_external_cache",
            })
        if sname == "Step6_n200_All":
            for ek in ext_n200_preds:
                for mname in ("V2_Classical_Ens", "V2_QFH_DynAmp_Ens"):
                    ha, ra = t3_map[mname]
                    hb, rb = t3_map[ek]
                    sub_out["bootstrap"][f"{mname}_vs_{ek}"] = {
                        "top3_hit_1RT_diff": scaffold_group_paired_bootstrap(
                            ha * 100.0, hb * 100.0, sub_gcodes[m200], n_boot=5000, seed=42, higher_is_better=True
                        ),
                        "top3_regret_diff_kj": scaffold_group_paired_bootstrap(
                            ra, rb, sub_gcodes[m200], n_boot=5000, seed=42, higher_is_better=False
                        ),
                    }
        exp3_n200[sname] = sub_out

    write_csv_atomic(PAPER_TAB / "table13_material_prescreening_top3.csv", list(t13_rows[0].keys()), t13_rows)

    # =========================================================================
    # EXP 4.1: Full Test (n=7,016) Seed-Mean & Ensemble + Scaffold-Group Bootstrap + DiD
    # =========================================================================
    print("[EXP 4.1] Computing full blind-test metrics & scaffold-group bootstrap (B=5,000, G=5,990)...", flush=True)
    true_span = targs.max(axis=1) - targs.min(axis=1)
    q75 = float(np.quantile(true_span, 0.75))
    q4_mask = true_span >= q75

    def eval_3seed_and_ens(seeds_arr: np.ndarray, ens_arr: np.ndarray) -> Dict[str, Any]:
        seed_ms, seed_ps = [], []
        for k in range(seeds_arr.shape[0]):
            m, ps = compute_thermo_metrics_exact(seeds_arr[k], targs, ang_deg)
            m["chiral_MAE"] = round(float(ps["scan_mae"][chiral].mean()), 4)
            m["achiral_MAE"] = round(float(ps["scan_mae"][achiral].mean()), 4)
            m["Q4_curve_MAE"] = round(float(ps["scan_mae"][q4_mask].mean()), 4)
            seed_ms.append(m)
            seed_ps.append(ps)
        em, eps = compute_thermo_metrics_exact(ens_arr, targs, ang_deg)
        em["chiral_MAE"] = round(float(eps["scan_mae"][chiral].mean()), 4)
        em["achiral_MAE"] = round(float(eps["scan_mae"][achiral].mean()), 4)
        em["Q4_curve_MAE"] = round(float(eps["scan_mae"][q4_mask].mean()), 4)

        mean_std = {}
        for mk in ("curve_MAE", "curve_RMSE", "low_mae_1RT", "barrier_MAE", "minima_angle_err_deg",
                   "boltzmann_JSD_298K", "chiral_MAE", "achiral_MAE", "Q4_curve_MAE", "Pearson_r"):
            vals = [float(x[mk]) for x in seed_ms]
            mean_std[mk] = round(float(np.mean(vals)), 4)
            mean_std[f"{mk}_std"] = round(float(np.std(vals)), 4)

        avg_ps = {
            "scan_mae": np.mean([p["scan_mae"] for p in seed_ps], axis=0),
            "low_mae_mol": np.mean([p["low_mae_mol"] for p in seed_ps], axis=0),
            "low_err_sum": np.mean([p["low_err_sum"] for p in seed_ps], axis=0),
            "low_cnt": seed_ps[0]["low_cnt"],
            "barrier_err": np.mean([p["barrier_err"] for p in seed_ps], axis=0),
            "ang_err": np.mean([p["ang_err"] for p in seed_ps], axis=0),
            "jsd": np.mean([p["jsd"] for p in seed_ps], axis=0),
            "sq_err_scan": np.mean([np.mean((seeds_arr[k] - targs) ** 2, axis=1) for k in range(3)], axis=0),
        }
        eps["sq_err_scan"] = np.mean((ens_arr - targs) ** 2, axis=1)
        return {"mean_std": mean_std, "ensemble": em, "avg_ps": avg_ps, "ens_ps": eps}

    e_v1 = eval_3seed_and_ens(v1_seeds, v1_ens)
    e_v2 = eval_3seed_and_ens(v2_seeds, v2_ens)
    e_qf = eval_3seed_and_ens(qf_seeds, qf_ens)

    def boot_full_pair(ps_a: Dict[str, np.ndarray], ps_b: Dict[str, np.ndarray]) -> Dict[str, Any]:
        return {
            "curve_MAE": scaffold_group_paired_bootstrap(ps_a["scan_mae"], ps_b["scan_mae"], gcodes, 5000, 42),
            "MAE_1RT": scaffold_group_paired_bootstrap(
                ps_a["low_mae_mol"], ps_b["low_mae_mol"], gcodes, 5000, 42,
                a_num=ps_a["low_err_sum"], b_num=ps_b["low_err_sum"], cnt=ps_b["low_cnt"],
            ),
            "barrier_MAE": scaffold_group_paired_bootstrap(ps_a["barrier_err"], ps_b["barrier_err"], gcodes, 5000, 42),
            "minima_angle_err_deg": scaffold_group_paired_bootstrap(ps_a["ang_err"], ps_b["ang_err"], gcodes, 5000, 42),
            "JSD_298K": scaffold_group_paired_bootstrap(ps_a["jsd"], ps_b["jsd"], gcodes, 5000, 42),
            "chiral_MAE": scaffold_group_paired_bootstrap(ps_a["scan_mae"][chiral], ps_b["scan_mae"][chiral], gcodes[chiral], 5000, 42),
            "achiral_MAE": scaffold_group_paired_bootstrap(ps_a["scan_mae"][achiral], ps_b["scan_mae"][achiral], gcodes[achiral], 5000, 42),
            "chiral_minus_achiral_DiD": chiral_interaction_bootstrap(ps_a["scan_mae"], ps_b["scan_mae"], chiral, gcodes, 5000, 42),
        }

    exp4_boot_7016 = {
        "V2_Classical_Ens_vs_V1_Ens": boot_full_pair(e_v2["ens_ps"], e_v1["ens_ps"]),
        "V2_QFH_Ens_vs_V1_Ens": boot_full_pair(e_qf["ens_ps"], e_v1["ens_ps"]),
        "V2_QFH_Ens_vs_V2_Classical_Ens": boot_full_pair(e_qf["ens_ps"], e_v2["ens_ps"]),
        "V2_Classical_SingleMean_vs_V1_SingleMean": boot_full_pair(e_v2["avg_ps"], e_v1["avg_ps"]),
        "V2_QFH_SingleMean_vs_V2_Classical_SingleMean": boot_full_pair(e_qf["avg_ps"], e_v2["avg_ps"]),
    }

    # =========================================================================
    # EXP 4.2: Macrocycle Fallback (split_valid == 0, n=21) & Severe Error Audit
    # =========================================================================
    fallback_mask = svalid == 0
    valid_mask = svalid == 1
    exp4_macrocycle = {}
    for lbl, ps in (("V1_GrappaGPS_Ens", e_v1["ens_ps"]), ("V2_Classical_Ens", e_v2["ens_ps"]), ("V2_QFH_DynAmp_Ens", e_qf["ens_ps"])):
        ae = ps["scan_mae"]
        exp4_macrocycle[lbl] = {
            "n_split_valid_0": int(fallback_mask.sum()),
            "mae_split_valid_0": round(float(ae[fallback_mask].mean()), 4),
            "mae_split_valid_1": round(float(ae[valid_mask].mean()), 4),
            "count_mae_gt_15": int((ae > 15.0).sum()),
            "pct_mae_gt_15": round(100.0 * float((ae > 15.0).mean()), 2),
            "percentiles_50_90_95_99_max": [round(float(x), 3) for x in np.percentile(ae, [50, 90, 95, 99, 100])],
        }

    # =========================================================================
    # EXP 4.3: Track A (n=200) Denominator & Strict Common Clean Intersection Audit
    # =========================================================================
    print("[EXP 4.3] Auditing Track A denominators & strict common clean intersection...", flush=True)
    sub_true_span = sub_targs.max(axis=1) - sub_targs.min(axis=1)
    sub_ang_deg = ang_deg[sub_pos]
    ext_track_a_audit: Dict[str, Any] = {}
    clean_masks: Dict[str, np.ndarray] = {}
    ext_ps_all: Dict[str, Dict[str, np.ndarray]] = {}

    for ek, (ep, eok) in ext_n200_preds.items():
        all_m, all_ps = compute_thermo_metrics_exact(ep, sub_targs, sub_ang_deg, ok_mask=eok)
        anom = eok & ((all_ps["pred_span"] > 200.0) | (all_ps["pred_span"] > 3.0 * np.maximum(sub_true_span, 1e-3)))
        cmask = eok & (~anom)
        clean_m, _ = compute_thermo_metrics_exact(ep, sub_targs, sub_ang_deg, ok_mask=cmask)
        clean_masks[ek] = cmask
        ext_ps_all[ek] = all_ps
        ext_track_a_audit[ek] = {
            "n_attempted": int(len(sub_pos)),
            "n_valid_eval": int(eok.sum()),
            "n_span_anomaly": int(anom.sum()),
            "span_anomaly_rate_pct": round(100.0 * float(anom.sum()) / max(1, int(eok.sum())), 2),
            "n_clean_retained": int(cmask.sum()),
            "all_curve_MAE": all_m["curve_MAE"],
            "clean_curve_MAE": clean_m["curve_MAE"],
            "clean_MAE_1RT": clean_m["low_mae_1RT"],
            "clean_barrier_MAE": clean_m["barrier_MAE"],
            "clean_JSD_298K": clean_m["boltzmann_JSD_298K"],
        }

    common_clean = np.ones(len(sub_pos), dtype=bool)
    for cm in clean_masks.values():
        common_clean = common_clean & cm
    n_common = int(common_clean.sum())
    g_common = int(len(np.unique(sub_gcodes[common_clean])))
    print(f"  Track A Strict Common Clean Intersection: n={n_common}/200 ({g_common} groups)", flush=True)

    common_metrics: Dict[str, Any] = {}
    common_ps: Dict[str, Dict[str, np.ndarray]] = {}
    for ek, (ep, eok) in ext_n200_preds.items():
        cm, cps = compute_thermo_metrics_exact(ep[common_clean], sub_targs[common_clean], sub_ang_deg[common_clean])
        common_metrics[ek] = cm
        common_ps[ek] = cps
    for mname, pfull in models_ens.items():
        cm, cps = compute_thermo_metrics_exact(pfull[sub_pos][common_clean], sub_targs[common_clean], sub_ang_deg[common_clean])
        common_metrics[mname] = cm
        common_ps[mname] = cps

    common_boot: Dict[str, Any] = {}
    for mname in ("V2_Classical_Ens", "V2_QFH_DynAmp_Ens"):
        for ek in ext_n200_preds:
            common_boot[f"{mname}_vs_{ek}_common_clean"] = {
                "curve_MAE": scaffold_group_paired_bootstrap(common_ps[mname]["scan_mae"], common_ps[ek]["scan_mae"], sub_gcodes[common_clean], 5000, 42),
                "MAE_1RT": scaffold_group_paired_bootstrap(
                    common_ps[mname]["low_mae_mol"], common_ps[ek]["low_mae_mol"], sub_gcodes[common_clean], 5000, 42,
                    a_num=common_ps[mname]["low_err_sum"], b_num=common_ps[ek]["low_err_sum"], cnt=common_ps[ek]["low_cnt"],
                ),
                "JSD_298K": scaffold_group_paired_bootstrap(common_ps[mname]["jsd"], common_ps[ek]["jsd"], sub_gcodes[common_clean], 5000, 42),
            }

    # =========================================================================
    # EXP 4.4: True Same-Batch Wall-Clock End-to-End Timing on n=200
    # =========================================================================
    print("[EXP 4.4] Benchmarking true wall-clock SMILES->PES latency on exact n=200 test scans...", flush=True)
    timing_n200 = benchmark_true_e2e_wallclock_n200(cache, step6_info["rows"])

    # Export table14 CSV
    t14_rows: List[Dict[str, Any]] = []
    for lbl, res in (("V1_GrappaGPS", e_v1), ("V2_Classical", e_v2), ("V2_QFH_DynAmp", e_qf)):
        for mode_lbl, d in (("3seed_mean", res["mean_std"]), ("3seed_ensemble", res["ensemble"])):
            t14_rows.append({
                "section": "FullTest_7016", "method": f"{lbl}_{mode_lbl}", "n_eval": 7016,
                "curve_MAE": d["curve_MAE"], "curve_RMSE": d["curve_RMSE"], "MAE_1RT": d["low_mae_1RT"],
                "barrier_MAE": d["barrier_MAE"], "Q4_curve_MAE": d["Q4_curve_MAE"],
                "minima_angle_err_deg": d["minima_angle_err_deg"], "JSD_298K": d["boltzmann_JSD_298K"],
                "chiral_MAE": d["chiral_MAE"], "achiral_MAE": d["achiral_MAE"],
                "span_anomaly_rate_pct": 0.0,
            })
    for mname, cm in common_metrics.items():
        t14_rows.append({
            "section": f"TrackA_CommonClean_n{n_common}", "method": mname, "n_eval": n_common,
            "curve_MAE": cm["curve_MAE"], "curve_RMSE": cm["curve_RMSE"], "MAE_1RT": cm["low_mae_1RT"],
            "barrier_MAE": cm["barrier_MAE"], "Q4_curve_MAE": "",
            "minima_angle_err_deg": cm["minima_angle_err_deg"], "JSD_298K": cm["boltzmann_JSD_298K"],
            "chiral_MAE": "", "achiral_MAE": "",
            "span_anomaly_rate_pct": ext_track_a_audit[mname]["span_anomaly_rate_pct"] if mname in ext_track_a_audit else 0.0,
        })
    write_csv_atomic(PAPER_TAB / "table14_audit_full_metrics_and_trackA_intersection.csv", list(t14_rows[0].keys()), t14_rows)

    phase1_summary = {
        "finished_at": now_iso(),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "exp3_material_prescreening_7016": exp3_results,
        "exp3_material_prescreening_n200": exp3_n200,
        "exp4_full_test_7016": {
            "V1_GrappaGPS": {"mean_std": e_v1["mean_std"], "ensemble": e_v1["ensemble"]},
            "V2_Classical": {"mean_std": e_v2["mean_std"], "ensemble": e_v2["ensemble"]},
            "V2_QFH_DynAmp": {"mean_std": e_qf["mean_std"], "ensemble": e_qf["ensemble"]},
        },
        "exp4_scaffold_group_bootstrap_7016": exp4_boot_7016,
        "exp4_macrocycle_and_severe_error": exp4_macrocycle,
        "exp4_track_a_denominator_audit": ext_track_a_audit,
        "exp4_track_a_common_clean": {
            "n_common": n_common,
            "n_groups": g_common,
            "metrics": common_metrics,
            "bootstrap": common_boot,
        },
        "exp4_true_wallclock_timing_n200": timing_n200,
    }
    atomic_write_json(SUITE_DIR / "phase1_summary.json", phase1_summary)
    print(f"[PHASE 1 DONE] Saved phase1_summary.json + table13/14 CSVs in {phase1_summary['elapsed_min']:.2f} min", flush=True)


if __name__ == "__main__":
    main()
