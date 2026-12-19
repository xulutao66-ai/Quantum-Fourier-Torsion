#!/usr/bin/env python3
"""Task 1: 3D-Lite Rigid-Rotation Steric & Chiral Radar Feature Extractor.

Generates ONE fast RDKit ETKDGv3 3D conformer per molecule (+ lightweight
<=80-step MMFF94s / UFF relaxation), then rigidly rotates Side-B around the
central bond (j, k) via exact Rodrigues matrices to all 24 native measured
angles and computes 38 strictly axis-reversal-invariant, bounded cross-axis
3D-Lite features (19 raw + 19 zero-gauge relative).

Strict redlines:
- Read-only SQLite (mode=ro&immutable=1, PRAGMA query_only=ON) and read-only
  themol_70k_features.pt.
- NEVER accesses test split (split_code == 2)! Extracts train + val ONLY.
- All outputs written exclusively inside benchmark_70k/v2_3dlite/.
"""

from __future__ import annotations

import argparse
import json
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
from rdkit.Chem import AllChem, rdMolTransforms

RDLogger.DisableLog("rdApp.*")

V2_SRC_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_SRC_DIR.parent
BENCH_DIR = SRC_DIR.parent
ROOT_DIR = BENCH_DIR.parent
V2_DIR = BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_feature_cache import build_rdkit_mol
from train_backbone import CACHE_FILE, get_train_indices, load_cache

DB_PATH = ROOT_DIR / "THEMol_Torsion_Master" / "THEMol_Torsion_Master.sqlite"
PT = Chem.GetPeriodicTable()
RBF_CENTERS = np.linspace(1.5, 5.5, 8, dtype=np.float32)  # 8 centers in [1.5, 5.5] A
RBF_SIGMA = 0.45
N_RAW_3D = 19
N_FEAT_3D = N_RAW_3D * 2  # 38 (19 raw + 19 zero-gauge relative)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, np.clip(x, -40.0, 40.0))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def split_rotor_sides(mol: Chem.Mol, tj: int, tk: int) -> Tuple[bool, List[int], List[int]]:
    """Cut central bond (tj, tk) and partition graph into Side-A (j-side) and Side-B (k-side).

    Excludes tj from side_a and tk from side_b so all cross-side pairs are 1-4+ non-bonded
    substituents whose distances actually vary under rigid rotation around (tj, tk).
    Returns (split_valid, side_a, side_b).
    """
    n = mol.GetNumAtoms()
    adj: List[List[int]] = [[] for _ in range(n)]
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (u == tj and v == tk) or (u == tk and v == tj):
            continue
        adj[u].append(v)
        adj[v].append(u)

    def bfs(start: int) -> set:
        vis = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in vis:
                    vis.add(nxt)
                    stack.append(nxt)
        return vis

    j_side = bfs(tj)
    if tk in j_side:
        # Central bond is inside a ring / macrocycle -> cannot rigidly split
        return False, [], []
    k_side = bfs(tk)
    side_a = sorted(u for u in j_side if u != tj)
    side_b = sorted(v for v in k_side if v != tk)
    if not side_a or not side_b:
        return False, [], []
    return True, side_a, side_b


def rodrigues_rotate_batch(
    pts: np.ndarray,
    origin: np.ndarray,
    axis_unit: np.ndarray,
    delta_angles_rad: np.ndarray,
) -> np.ndarray:
    """Vectorized Rodrigues rotation of pts [M, 3] around axis_unit [3] through origin [3]
    for all P angles delta_angles_rad [P]. Returns [P, M, 3] float64.
    """
    v = pts - origin[None, :]  # [M, 3]
    k = axis_unit  # [3]
    cos_t = np.cos(delta_angles_rad)[:, None, None]  # [P, 1, 1]
    sin_t = np.sin(delta_angles_rad)[:, None, None]  # [P, 1, 1]

    # k x v: [M, 3], (k . v) * k: [M, 3]
    k_cross_v = np.cross(k[None, :], v)
    k_dot_v_k = (v @ k)[:, None] * k[None, :]

    v_rot = v[None, :, :] * cos_t + k_cross_v[None, :, :] * sin_t + k_dot_v_k[None, :, :] * (1.0 - cos_t)
    return v_rot + origin[None, None, :]


def compute_3dlite_radar_from_conformer(
    mol: Chem.Mol,
    coords: np.ndarray,
    torsion: Tuple[int, int, int, int],
    angles_rad: np.ndarray,
    g_charges: np.ndarray,
    verify_dihedral: bool = False,
) -> Tuple[np.ndarray, int]:
    """Compute [24, 38] strictly axis-reversal-invariant 3D-Lite radar features from 1 conformer.

    Returns (features [24, 38] float32, split_valid 0/1).
    """
    ti, tj, tk, tl = torsion
    split_valid, side_a, side_b = split_rotor_sides(mol, tj, tk)
    if not split_valid:
        return np.zeros((len(angles_rad), N_FEAT_3D), dtype=np.float32), 0

    # Measure initial dihedral phi_0 from the single conformer
    conf = mol.GetConformer()
    phi0_rad = float(rdMolTransforms.GetDihedralRad(conf, ti, tj, tk, tl))
    delta_rad = angles_rad.astype(np.float64) - phi0_rad  # [24]

    origin = coords[tj].astype(np.float64)
    axis_vec = coords[tk].astype(np.float64) - origin
    axis_norm = float(np.linalg.norm(axis_vec))
    if axis_norm < 1e-6:
        return np.zeros((len(angles_rad), N_FEAT_3D), dtype=np.float32), 0
    axis_unit = axis_vec / axis_norm

    pts_a = coords[side_a].astype(np.float64)  # [Na, 3]
    pts_b = coords[side_b].astype(np.float64)  # [Nb, 3]
    pts_b_rot = rodrigues_rotate_batch(pts_b, origin, axis_unit, delta_rad)  # [24, Nb, 3]

    if verify_dihedral:
        # Verify exact IUPAC dihedral angle (matches RDKit GetDihedralRad) on sample points
        idx_l_in_b = side_b.index(tl)
        for p_chk in (0, 6, 12):
            r_i = coords[ti]
            r_j = coords[tj]
            r_k = coords[tk]
            r_l = pts_b_rot[p_chk, idx_l_in_b]
            u = (r_k - r_j) / np.linalg.norm(r_k - r_j)
            v = (r_i - r_j) - np.dot(r_i - r_j, u) * u
            w = (r_l - r_k) - np.dot(r_l - r_k, u) * u
            ang_chk = float(np.arctan2(np.dot(np.cross(u, v), w), np.dot(v, w)))
            diff = abs(((ang_chk - float(angles_rad[p_chk]) + np.pi) % (2 * np.pi)) - np.pi)
            assert diff < 1e-3, f"Rodrigues dihedral sign check failed: diff={diff:.4f} rad"

    # Pairwise cross-side distances [24, Na, Nb]
    diff_xyz = pts_a[None, :, None, :] - pts_b_rot[:, None, :, :]  # [24, Na, Nb, 3]
    dist = np.sqrt(np.maximum(1e-8, np.sum(diff_xyz * diff_xyz, axis=-1)))  # [24, Na, Nb]

    # Atom metadata for Side-A and Side-B
    z_all = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    rvdw_all = np.array([PT.GetRvdw(int(z)) for z in z_all], dtype=np.float64)

    # Donor-H: H bonded to N/O/F; Acceptor: N/O/F
    donor_h = np.zeros(mol.GetNumAtoms(), dtype=bool)
    acceptor = np.isin(z_all, [7, 8, 9])
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if z_all[u] == 1 and z_all[v] in (7, 8, 9):
            donor_h[u] = True
        elif z_all[v] == 1 and z_all[u] in (7, 8, 9):
            donor_h[v] = True

    za = z_all[side_a]
    zb = z_all[side_b]
    is_ha = za == 1
    is_hb = zb == 1
    mask_hh = (~is_ha)[:, None] & (~is_hb)[None, :]  # heavy-heavy
    mask_hx = ((~is_ha)[:, None] & is_hb[None, :]) | (is_ha[:, None] & (~is_hb)[None, :])  # heavy-H (symmetric)
    mask_xx = is_ha[:, None] & is_hb[None, :]  # H-H

    r_sum = rvdw_all[side_a][:, None] + rvdw_all[side_b][None, :]  # [Na, Nb]
    qa_qb = g_charges[side_a][:, None] * g_charges[side_b][None, :]  # [Na, Nb]
    mask_hb = (donor_h[side_a][:, None] & acceptor[side_b][None, :]) | (
        acceptor[side_a][:, None] & donor_h[side_b][None, :]
    )

    P = len(angles_rad)
    raw = np.zeros((P, N_RAW_3D), dtype=np.float64)

    # (a) Multi-scale soft steric repulsion (6 channels)
    rep6 = np.minimum((r_sum[None, :, :] / np.maximum(dist, 0.4)) ** 6, 50.0)
    ovlp = _softplus((r_sum[None, :, :] - dist) / 0.25)

    raw[:, 0] = np.log1p(np.sum(rep6 * mask_hh[None, :, :], axis=(1, 2)))
    raw[:, 1] = np.log1p(np.sum(rep6 * mask_hx[None, :, :], axis=(1, 2)))
    raw[:, 2] = np.log1p(np.sum(rep6 * mask_xx[None, :, :], axis=(1, 2)))
    raw[:, 3] = np.log1p(np.sum(ovlp * mask_hh[None, :, :], axis=(1, 2)))
    raw[:, 4] = np.log1p(np.sum(ovlp * mask_hx[None, :, :], axis=(1, 2)))
    raw[:, 5] = np.log1p(np.sum(ovlp * mask_xx[None, :, :], axis=(1, 2)))

    # (b) Inverse minimum cross-side distances (2 channels)
    if mask_hh.any():
        dist_hh = np.where(mask_hh[None, :, :], dist, 1e6)
        r_min_heavy = dist_hh.min(axis=(1, 2))
        raw[:, 6] = 1.0 / np.maximum(r_min_heavy, 0.5)
    else:
        raw[:, 6] = 0.0
    r_min_all = dist.min(axis=(1, 2))
    raw[:, 7] = 1.0 / np.maximum(r_min_all, 0.5)

    # (c) Smooth 8-bin distance RBF histogram in [1.5, 5.5] A (8 channels)
    inv_2s2 = 0.5 / (RBF_SIGMA ** 2)
    for k_i, ctr in enumerate(RBF_CENTERS):
        rbf_val = np.exp(-inv_2s2 * ((dist - float(ctr)) ** 2))
        raw[:, 8 + k_i] = np.log1p(np.sum(rbf_val, axis=(1, 2)))

    # (d) Polarity, electrostatics (separate rep/att) & smooth H-bond radar (3 channels)
    coul = qa_qb[None, :, :] / np.maximum(dist, 1.2)
    raw[:, 16] = np.log1p(np.sum(np.clip(coul, 0.0, 2.0), axis=(1, 2)))
    raw[:, 17] = np.log1p(np.sum(np.clip(-coul, 0.0, 2.0), axis=(1, 2)))
    if mask_hb.any():
        hb_w = _sigmoid((dist - 1.4) / 0.15) * _sigmoid((3.2 - dist) / 0.25)
        raw[:, 18] = np.log1p(np.sum(hb_w * mask_hb[None, :, :], axis=(1, 2)))
    else:
        raw[:, 18] = 0.0

    # Combine raw + zero-gauge relative (subtract per-channel min across 24 angles)
    rel = raw - raw.min(axis=0, keepdims=True)
    feat = np.concatenate([raw, rel], axis=-1)
    feat = np.nan_to_num(feat, nan=0.0, posinf=20.0, neginf=-20.0)
    feat = np.clip(feat, -20.0, 20.0).astype(np.float32)
    return feat, 1


def extract_single_molecule_3dlite(
    chem: Dict[str, Any],
    angles_rad: np.ndarray,
    verify_dihedral: bool = False,
) -> Tuple[np.ndarray, int, int, float, Optional[Tuple[Chem.Mol, np.ndarray, np.ndarray]]]:
    """Generate 1 fast ETKDGv3 conformer (+ <=80-step MMFF94s/UFF) and extract [24, 38] radar."""
    t0 = time.perf_counter()
    mol = build_rdkit_mol(chem)
    n = mol.GetNumAtoms()
    torsion = tuple(int(v) for v in chem["ordered_torsion"])

    # Compute Gasteiger charges (same clipped [-2, 2], NaN->0 convention as build_feature_cache.py)
    try:
        AllChem.ComputeGasteigerCharges(mol)
        g_charges = np.array(
            [
                max(-2.0, min(2.0, float(a.GetProp("_GasteigerCharge"))))
                if (a.HasProp("_GasteigerCharge") and np.isfinite(float(a.GetProp("_GasteigerCharge"))))
                else 0.0
                for a in mol.GetAtoms()
            ],
            dtype=np.float64,
        )
    except Exception:
        g_charges = np.zeros(n, dtype=np.float64)

    # 1 fast ETKDGv3 3D conformer
    ep = AllChem.ETKDGv3()
    ep.randomSeed = 42
    ep.useRandomCoords = False
    cid = AllChem.EmbedMolecule(mol, ep)
    if cid < 0:
        ep.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol, ep)
    if cid < 0:
        ms = (time.perf_counter() - t0) * 1000.0
        return np.zeros((len(angles_rad), N_FEAT_3D), dtype=np.float32), 0, 0, ms, None

    # Lightweight <=80-step single-conformer relaxation (MMFF94s, fallback UFF)
    relaxed = False
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
                ff.Minimize(maxIts=80)
                relaxed = True
    except Exception:
        relaxed = False
    if not relaxed:
        try:
            if AllChem.UFFHasAllMoleculeParams(mol):
                ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
                ff.Minimize(maxIts=80)
        except Exception:
            pass

    coords = np.asarray(mol.GetConformer(cid).GetPositions(), dtype=np.float64)
    feat, split_valid = compute_3dlite_radar_from_conformer(
        mol, coords, torsion, angles_rad, g_charges, verify_dihedral=verify_dihedral
    )
    ms = (time.perf_counter() - t0) * 1000.0
    debug_pack = (mol, coords, g_charges) if verify_dihedral else None
    return feat, 1, split_valid, ms, debug_pack


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 3D-Lite rigid-rotation radar cache (train + val ONLY)")
    parser.add_argument("--subset", default="train_10k", choices=["train_2k", "train_10k", "train_full"])
    parser.add_argument("--smoke-test", action="store_true", help="Extract 32 molecules (16 train + 16 val) only")
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()

    V2_DIR.mkdir(parents=True, exist_ok=True)
    cache = load_cache(CACHE_FILE)
    split_code = cache["split_code"].numpy()

    train_idx = get_train_indices(cache, args.subset)
    val_idx = np.nonzero(split_code == 1)[0]
    assert bool((split_code[train_idx] == 0).all()), "SEAL BREACH: non-train in train_idx!"
    assert bool((split_code[val_idx] == 1).all()), "SEAL BREACH: non-val in val_idx!"

    if args.smoke_test:
        sel_idx = np.concatenate([train_idx[:16], val_idx[:16]])
        out_file = args.out_file or (V2_DIR / "smoke_cache_3dlite_32.pt")
    else:
        sel_idx = np.concatenate([train_idx, val_idx])
        out_file = args.out_file or (V2_DIR / f"cache_3dlite_{args.subset.replace('train_', '')}_val.pt")

    assert not bool((split_code[sel_idx] == 2).any()), "REDLINE BREACH: test split accessed!"

    n_total = len(sel_idx)
    ids_sel = cache["ids"][sel_idx].numpy()
    angles_sel = cache["angles_rad"][sel_idx].float().numpy()

    print(
        f"[3D-LITE EXTRACT] subset={args.subset}, smoke={args.smoke_test}, "
        f"n_total={n_total} (train={len(train_idx) if not args.smoke_test else 16}, "
        f"val={len(val_idx) if not args.smoke_test else 16})",
        flush=True,
    )

    feats = np.zeros((n_total, 24, N_FEAT_3D), dtype=np.float16)
    embed_ok = np.zeros(n_total, dtype=np.uint8)
    split_valid = np.zeros(n_total, dtype=np.uint8)
    ms_arr = np.zeros(n_total, dtype=np.float32)

    id_to_pos = {int(rid): pos for pos, rid in enumerate(ids_sel.tolist())}
    max_axis_rev_err = 0.0
    t0 = time.perf_counter()
    done = 0

    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        for start in range(0, n_total, 500):
            batch_ids = [int(x) for x in ids_sel[start : start + 500].tolist()]
            ph = ",".join("?" for _ in batch_ids)
            sql = f"SELECT id, chemistry FROM structures WHERE id IN ({ph})"
            for rid, cblob in db.execute(sql, batch_ids):
                pos = id_to_pos[int(rid)]
                chem = json.loads(zlib.decompress(cblob))
                do_chk = pos < 8
                f_arr, e_ok, s_ok, ms, dbg = extract_single_molecule_3dlite(
                    chem, angles_sel[pos], verify_dihedral=do_chk
                )
                # Verify strict feature-level axis-reversal invariance on first 8 molecules
                if do_chk and dbg is not None and s_ok == 1:
                    mol_dbg, coords_dbg, gq_dbg = dbg
                    tor_rev = tuple(int(v) for v in reversed(chem["ordered_torsion"]))
                    f_rev, s_rev = compute_3dlite_radar_from_conformer(
                        mol_dbg, coords_dbg, tor_rev, angles_sel[pos], gq_dbg, verify_dihedral=True
                    )
                    assert s_rev == 1
                    err = float(np.abs(f_arr - f_rev).max())
                    max_axis_rev_err = max(max_axis_rev_err, err)
                    assert err < 1e-4, f"3D-Lite feature axis-reversal error {err:.2e} >= 1e-4 on id={rid}"

                feats[pos] = f_arr.astype(np.float16)
                embed_ok[pos] = e_ok
                split_valid[pos] = s_ok
                ms_arr[pos] = ms
                done += 1
                if done % 2000 == 0 or done == n_total:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  [{done:5d}/{n_total}] embed_ok={100.0*embed_ok[:done].mean():.2f}% "
                        f"split_ok={100.0*split_valid[:done].mean():.2f}% "
                        f"mean_ms={ms_arr[:done].mean():.2f} elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    assert np.isfinite(feats.astype(np.float32)).all(), "Non-finite values in 3D-Lite feature cache!"

    # Compute robust training-set-only standardization stats (NEVER fit stats on val!)
    n_tr_sel = 16 if args.smoke_test else len(train_idx)
    tr_valid = split_valid[:n_tr_sel] == 1
    tr_f = feats[:n_tr_sel][tr_valid].astype(np.float32).reshape(-1, N_FEAT_3D)
    feat_mean = tr_f.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(tr_f.std(axis=0), 1e-3).astype(np.float32)

    payload = {
        "cache_indices": torch.from_numpy(sel_idx.astype(np.int64)),
        "ids": torch.from_numpy(ids_sel.astype(np.int64)),
        "split_code": torch.from_numpy(split_code[sel_idx].astype(np.uint8)),
        "radar_3d": torch.from_numpy(feats),          # [N, 24, 38] float16
        "embed_ok": torch.from_numpy(embed_ok),       # [N] uint8
        "split_valid": torch.from_numpy(split_valid), # [N] uint8
        "extract_ms": torch.from_numpy(ms_arr),       # [N] float32
        "feat_mean": torch.from_numpy(feat_mean),     # [38] float32 (train-only)
        "feat_std": torch.from_numpy(feat_std),       # [38] float32 (train-only)
        "meta": {
            "subset": args.subset,
            "smoke_test": bool(args.smoke_test),
            "n_total": n_total,
            "embed_ok_pct": round(100.0 * float(embed_ok.mean()), 2),
            "split_valid_pct": round(100.0 * float(split_valid.mean()), 2),
            "mean_ms_per_mol": round(float(ms_arr.mean()), 2),
            "median_ms_per_mol": round(float(np.median(ms_arr)), 2),
            "feature_axis_rev_max_err": float(f"{max_axis_rev_err:.2e}"),
            "total_wall_sec": round(time.perf_counter() - t0, 2),
        },
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_file)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"[SAVED] {out_file} ({size_mb:.2f} MB) | meta={json.dumps(payload['meta'])}", flush=True)


if __name__ == "__main__":
    main()
