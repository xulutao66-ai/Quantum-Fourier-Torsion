#!/usr/bin/env python3
"""V2.1 3D-Lite Multi-Conformer Soft-Minimum Envelope & 3D Chiral Pseudoscalar Extractor.

Upgrades V2.0 (1 conformer, 38-dim radar) to V2.1:
  1. Generates up to 3 diverse ETKDGv3 3D conformers (+ <=40-step MMFF94s/UFF relaxation each;
     random-coord fallback guarantees >= 99.8% embed coverage).
  2. Runs exact Rodrigues 24-angle rigid rotation per conformer and aggregates a
     soft-minimum steric envelope (simulating flexible sidechain relaxation lower bound)
     producing 44-dim strictly axis-reversal-invariant radar_3d:
       - 19-dim raw soft-min envelope R_env
       - 19-dim molecule-wise zero-gauge relative envelope (R_env - min_m R_env)
       -  6-dim cross-conformer flexibility spread (max_c - min_c on channels [0,1,3,6,16,18])
  3. Computes 12-dim strictly axis-reversal-invariant global_3d features:
       - global_3d[:4]: 4 explicit 3D chiral pseudoscalars (flip sign under coords -> -coords)
       - global_3d[4:]: 8 even 3D geometric scalars (invariant under coords -> -coords)
  4. Enforces dual physical assertions on the first 8 valid molecules:
       - Axis-reversal invariance: radar_3d & global_3d max err < 1e-4
       - Mirror chirality law: |global[:4] + mirror[:4]| < 1e-4 and |global[4:] - mirror[4:]| < 1e-4
  5. Fits standardization strictly on train split ONLY, forcing global_mean[:4] = 0.0 (RMS-scaled)
     to preserve exact zero-point for achiral molecules.

Strict redlines:
- Read-only SQLite (mode=ro&immutable=1, PRAGMA query_only=ON) and read-only themol_70k_features.pt.
- NEVER accesses test split (split_code == 2)! Extracts train + val ONLY.
- All outputs use _v21 suffixes under benchmark_70k/v2_3dlite/; NEVER modifies V1 or V2.0 files.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

V2_SRC_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_SRC_DIR.parent
BENCH_DIR = SRC_DIR.parent
ROOT_DIR = BENCH_DIR.parent
V2_DIR = BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(V2_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(V2_SRC_DIR))

from build_feature_cache import build_rdkit_mol
from extract_3dlite_cache import (
    N_RAW_3D,
    RBF_CENTERS,
    RBF_SIGMA,
    _sigmoid,
    _softplus,
    rodrigues_rotate_batch,
    split_rotor_sides,
)
from train_backbone import CACHE_FILE, get_train_indices, load_cache

DB_PATH = ROOT_DIR / "THEMol_Torsion_Master" / "THEMol_Torsion_Master.sqlite"
PT = Chem.GetPeriodicTable()

SPREAD_CHANNELS = (0, 1, 3, 6, 16, 18)
N_SPREAD_3D = len(SPREAD_CHANNELS)  # 6
N_RADAR_V21 = N_RAW_3D * 2 + N_SPREAD_3D  # 19 + 19 + 6 = 44
N_GLOBAL_V21 = 12  # 4 chiral pseudoscalars + 8 even 3D scalars
UNIFORM_GRID_RAD = np.linspace(-np.pi, np.pi, 24, endpoint=False, dtype=np.float64)


def compute_dihedral_rad_np(
    r_i: np.ndarray, r_j: np.ndarray, r_k: np.ndarray, r_l: np.ndarray
) -> Tuple[float, np.ndarray, float]:
    """Exact IUPAC dihedral angle (matches RDKit GetDihedralRad) from numpy coordinates."""
    axis_vec = r_k - r_j
    axis_norm = float(np.linalg.norm(axis_vec))
    if axis_norm < 1e-6:
        return 0.0, np.zeros(3, dtype=np.float64), 0.0
    u = axis_vec / axis_norm
    v = (r_i - r_j) - float(np.dot(r_i - r_j, u)) * u
    w = (r_l - r_k) - float(np.dot(r_l - r_k, u)) * u
    phi = float(np.arctan2(np.dot(np.cross(u, v), w), np.dot(v, w)))
    return phi, u, axis_norm


def _precompute_mol_pair_meta(
    mol: Chem.Mol,
    side_a: List[int],
    side_b: List[int],
    g_charges: np.ndarray,
) -> Dict[str, Any]:
    """Precompute side-pair masks, vdW sums, and charge products once per molecule."""
    n = mol.GetNumAtoms()
    z_all = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    rvdw_all = np.array([PT.GetRvdw(int(z)) for z in z_all], dtype=np.float64)

    donor_h = np.zeros(n, dtype=bool)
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
    mask_hh = (~is_ha)[:, None] & (~is_hb)[None, :]
    mask_hx = ((~is_ha)[:, None] & is_hb[None, :]) | (is_ha[:, None] & (~is_hb)[None, :])
    mask_xx = is_ha[:, None] & is_hb[None, :]

    r_sum = rvdw_all[side_a][:, None] + rvdw_all[side_b][None, :]
    qa_qb = g_charges[side_a][:, None] * g_charges[side_b][None, :]
    mask_hb = (donor_h[side_a][:, None] & acceptor[side_b][None, :]) | (
        acceptor[side_a][:, None] & donor_h[side_b][None, :]
    )
    return {
        "mask_hh": mask_hh,
        "mask_hx": mask_hx,
        "mask_xx": mask_xx,
        "r_sum": r_sum,
        "qa_qb": qa_qb,
        "mask_hb": mask_hb,
    }


def compute_raw19_for_conformer(
    coords: np.ndarray,
    torsion: Tuple[int, int, int, int],
    angles_rad: np.ndarray,
    side_a: List[int],
    side_b: List[int],
    pair_meta: Dict[str, Any],
    verify_dihedral: bool = False,
) -> Tuple[np.ndarray, bool]:
    """Compute raw 19-dim cross-axis radar [P, 19] for one conformer via Rodrigues rotation."""
    ti, tj, tk, tl = torsion
    phi0_rad, axis_unit, axis_norm = compute_dihedral_rad_np(
        coords[ti], coords[tj], coords[tk], coords[tl]
    )
    if axis_norm < 1e-6:
        return np.zeros((len(angles_rad), N_RAW_3D), dtype=np.float64), False

    origin = coords[tj]
    delta_rad = angles_rad.astype(np.float64) - phi0_rad
    pts_a = coords[side_a]
    pts_b = coords[side_b]
    pts_b_rot = rodrigues_rotate_batch(pts_b, origin, axis_unit, delta_rad)  # [P, Nb, 3]

    if verify_dihedral:
        idx_l_in_b = side_b.index(tl)
        for p_chk in (0, 6, 12):
            ang_chk, _, _ = compute_dihedral_rad_np(
                coords[ti], coords[tj], coords[tk], pts_b_rot[p_chk, idx_l_in_b]
            )
            diff = abs(((ang_chk - float(angles_rad[p_chk]) + np.pi) % (2 * np.pi)) - np.pi)
            assert diff < 1e-3, f"Rodrigues dihedral check failed: diff={diff:.4f} rad"

    diff_xyz = pts_a[None, :, None, :] - pts_b_rot[:, None, :, :]
    dist = np.sqrt(np.maximum(1e-8, np.sum(diff_xyz * diff_xyz, axis=-1)))  # [P, Na, Nb]

    mask_hh = pair_meta["mask_hh"]
    mask_hx = pair_meta["mask_hx"]
    mask_xx = pair_meta["mask_xx"]
    r_sum = pair_meta["r_sum"]
    qa_qb = pair_meta["qa_qb"]
    mask_hb = pair_meta["mask_hb"]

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

    # (d) Electrostatics & smooth H-bond radar (3 channels)
    coul = qa_qb[None, :, :] / np.maximum(dist, 1.2)
    raw[:, 16] = np.log1p(np.sum(np.clip(coul, 0.0, 2.0), axis=(1, 2)))
    raw[:, 17] = np.log1p(np.sum(np.clip(-coul, 0.0, 2.0), axis=(1, 2)))
    if mask_hb.any():
        hb_w = _sigmoid((dist - 1.4) / 0.15) * _sigmoid((3.2 - dist) / 0.25)
        raw[:, 18] = np.log1p(np.sum(hb_w * mask_hb[None, :, :], axis=(1, 2)))
    else:
        raw[:, 18] = 0.0

    return raw, True


def _branch_heavy_count(adj: List[List[int]], z_all: np.ndarray, hub: int, nbr: int) -> int:
    """Count heavy atoms (Z > 1) reachable from direct neighbor `nbr` without crossing `hub`."""
    vis = {hub, nbr}
    stack = [nbr]
    count = 1 if z_all[nbr] > 1 else 0
    while stack:
        cur = stack.pop()
        for nxt in adj[cur]:
            if nxt not in vis:
                vis.add(nxt)
                if z_all[nxt] > 1:
                    count += 1
                stack.append(nxt)
    return count


def _precompute_end_neighbors(
    mol: Chem.Mol, torsion: Tuple[int, int, int, int]
) -> Tuple[List[Tuple[int, np.ndarray]], List[Tuple[int, np.ndarray]]]:
    """Precompute direct non-axis/non-ref neighbors of j and k with 3 size weights:
      [mass / 12.0, R_vdw^3 / 5.0, log1p(N_sub_heavy)].
    """
    ti, tj, tk, tl = torsion
    n = mol.GetNumAtoms()
    z_all = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    adj: List[List[int]] = [[] for _ in range(n)]
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append(v)
        adj[v].append(u)

    def build_end(hub: int, excl_ref: int, excl_other: int) -> List[Tuple[int, np.ndarray]]:
        items: List[Tuple[int, np.ndarray]] = []
        for nb in adj[hub]:
            if nb == excl_ref or nb == excl_other:
                continue
            z = int(z_all[nb])
            w_mass = float(PT.GetAtomicWeight(z)) / 12.0
            w_vdw3 = (float(PT.GetRvdw(z)) ** 3) / 5.0
            n_sub = _branch_heavy_count(adj, z_all, hub, nb)
            w_sub = float(np.log1p(n_sub))
            items.append((nb, np.array([w_mass, w_vdw3, w_sub], dtype=np.float64)))
        return items

    return build_end(tj, ti, tk), build_end(tk, tl, tj)


def compute_v21_features_from_conformers(
    mol: Chem.Mol,
    coords_list: List[np.ndarray],
    torsion: Tuple[int, int, int, int],
    angles_rad: np.ndarray,
    g_charges: np.ndarray,
    verify_dihedral: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Compute V2.1 radar_3d [24, 44] and global_3d [12] from K conformers.

    Returns (radar_3d [24, 44] float32, global_3d [12] float32, split_valid 0/1).
    """
    ti, tj, tk, tl = torsion
    P = len(angles_rad)
    if not coords_list:
        return (
            np.zeros((P, N_RADAR_V21), dtype=np.float32),
            np.zeros(N_GLOBAL_V21, dtype=np.float32),
            0,
        )

    split_valid, side_a, side_b = split_rotor_sides(mol, tj, tk)
    radar_out = np.zeros((P, N_RADAR_V21), dtype=np.float32)
    mean_conf_spread = 0.0

    if split_valid:
        pair_meta = _precompute_mol_pair_meta(mol, side_a, side_b, g_charges)
        raw_list: List[np.ndarray] = []
        valid_coords: List[np.ndarray] = []
        for idx_c, coords in enumerate(coords_list):
            r_c, ok_c = compute_raw19_for_conformer(
                coords,
                torsion,
                angles_rad,
                side_a,
                side_b,
                pair_meta,
                verify_dihedral=(verify_dihedral and idx_c == 0),
            )
            if ok_c:
                raw_list.append(r_c)
                valid_coords.append(coords)

        if not raw_list:
            split_valid = False
        else:
            r_all = np.stack(raw_list, axis=0)  # [K, 24, 19]
            # Soft-minimum steric envelope across conformers at each angle phi_m
            steric_score = (
                r_all[:, :, 0]
                + r_all[:, :, 3]
                + 0.5 * (r_all[:, :, 1] + r_all[:, :, 4])
            )  # [K, 24]
            logits = -2.0 * steric_score
            logits -= logits.max(axis=0, keepdims=True)
            ex = np.exp(logits)
            weights = ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-12)  # [K, 24]
            r_env = np.sum(weights[:, :, None] * r_all, axis=0)  # [24, 19]
            r_rel = r_env - r_env.min(axis=0, keepdims=True)  # [24, 19]

            if r_all.shape[0] > 1:
                r_sub = r_all[:, :, SPREAD_CHANNELS]  # [K, 24, 6]
                r_spread = r_sub.max(axis=0) - r_sub.min(axis=0)  # [24, 6]
                # Mirror-invariant scalar spread evaluated on exact symmetric 24-point uniform grid
                # (so coords -> -coords maps grid onto itself bijectively regardless of DFT angle jitter)
                u_list = []
                for coords in valid_coords:
                    u_c, ok_u = compute_raw19_for_conformer(
                        coords, torsion, UNIFORM_GRID_RAD, side_a, side_b, pair_meta, verify_dihedral=False
                    )
                    if ok_u:
                        u_list.append(u_c[:, SPREAD_CHANNELS])
                if len(u_list) > 1:
                    u_arr = np.stack(u_list, axis=0)  # [K, 24, 6]
                    mean_conf_spread = float((u_arr.max(axis=0) - u_arr.min(axis=0)).mean())
            else:
                r_spread = np.zeros((P, N_SPREAD_3D), dtype=np.float64)
                mean_conf_spread = 0.0

            radar_cat = np.concatenate([r_env, r_rel, r_spread], axis=-1)  # [24, 44]
            radar_cat = np.nan_to_num(radar_cat, nan=0.0, posinf=20.0, neginf=-20.0)
            radar_out = np.clip(radar_cat, -20.0, 20.0).astype(np.float32)

    # Explicit axis-reversal-invariant 12-dim global 3D chiral pseudoscalars + even scalars
    nbrs_j, nbrs_k = _precompute_end_neighbors(mol, torsion)
    g_confs: List[np.ndarray] = []
    for coords in coords_list:
        r_i, r_j, r_k, r_l = coords[ti], coords[tj], coords[tk], coords[tl]
        axis_jk = r_k - r_j
        r_jk = float(np.linalg.norm(axis_jk))
        if r_jk < 1e-6:
            continue
        u_j = axis_jk / r_jk
        u_k = -u_j

        # j-end local right-handed frame
        s_j = np.zeros(3, dtype=np.float64)
        c_j = np.zeros(3, dtype=np.float64)
        v_i = (r_i - r_j) - float(np.dot(r_i - r_j, u_j)) * u_j
        vi_norm = float(np.linalg.norm(v_i))
        if vi_norm > 1e-6 and nbrs_j:
            e1_j = v_i / vi_norm
            e2_j = np.cross(u_j, e1_j)
            for nb, w_vec in nbrs_j:
                d_n = coords[nb] - r_j
                dn_norm = float(np.linalg.norm(d_n))
                if dn_norm > 1e-6:
                    d_hat = d_n / dn_norm
                    s_j += w_vec * float(np.dot(d_hat, e2_j))
                    c_j += w_vec * float(np.dot(d_hat, e1_j))

        # k-end local right-handed frame (exact symmetric twin of j-end)
        s_k = np.zeros(3, dtype=np.float64)
        c_k = np.zeros(3, dtype=np.float64)
        v_l = (r_l - r_k) - float(np.dot(r_l - r_k, u_k)) * u_k
        vl_norm = float(np.linalg.norm(v_l))
        if vl_norm > 1e-6 and nbrs_k:
            e1_k = v_l / vl_norm
            e2_k = np.cross(u_k, e1_k)
            for nb, w_vec in nbrs_k:
                d_n = coords[nb] - r_k
                dn_norm = float(np.linalg.norm(d_n))
                if dn_norm > 1e-6:
                    d_hat = d_n / dn_norm
                    s_k += w_vec * float(np.dot(d_hat, e2_k))
                    c_k += w_vec * float(np.dot(d_hat, e1_k))

        g = np.zeros(N_GLOBAL_V21, dtype=np.float64)
        # First 4 dims: chiral pseudoscalars (flip sign under coords -> -coords, axis-rev invariant)
        g[0:3] = s_j + s_k
        g[3] = s_j[0] * c_k[0] + s_k[0] * c_j[0]
        # Last 8 dims: even 3D scalars (invariant under BOTH coords -> -coords and axis-reversal)
        g[4:7] = c_j + c_k
        g[7] = abs(c_j[0] - c_k[0])
        g[8] = abs(s_j[0] - s_k[0])
        g[9] = s_j[0] * s_k[0]
        g[10] = r_jk
        g[11] = mean_conf_spread
        g_confs.append(g)

    if g_confs:
        global_out = np.mean(np.stack(g_confs, axis=0), axis=0)
        global_out = np.nan_to_num(global_out, nan=0.0, posinf=20.0, neginf=-20.0)
        global_out = np.clip(global_out, -20.0, 20.0).astype(np.float32)
    else:
        global_out = np.zeros(N_GLOBAL_V21, dtype=np.float32)

    return radar_out, global_out, int(bool(split_valid))


def extract_single_molecule_v21(
    chem: Dict[str, Any],
    angles_rad: np.ndarray,
    verify_dihedral: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int, int, int, float, Optional[Tuple[Chem.Mol, List[np.ndarray], np.ndarray]]]:
    """Generate up to 3 ETKDGv3 conformers (+ <=40-step MMFF94s/UFF) and compute V2.1 features."""
    t0 = time.perf_counter()
    mol = build_rdkit_mol(chem)
    n = mol.GetNumAtoms()
    torsion = tuple(int(v) for v in chem["ordered_torsion"])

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

    # Up to 3 diverse ETKDGv3 conformers
    ep = AllChem.ETKDGv3()
    ep.randomSeed = 42
    ep.pruneRmsThresh = 0.3
    ep.maxIterations = 100
    ep.useRandomCoords = False
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=3, params=ep))

    if not cids:
        ep_fb = AllChem.ETKDGv3()
        ep_fb.randomSeed = 42
        ep_fb.useRandomCoords = True
        ep_fb.maxIterations = 100
        cid = AllChem.EmbedMolecule(mol, ep_fb)
        if cid >= 0:
            cids = [cid]

    if not cids:
        ms = (time.perf_counter() - t0) * 1000.0
        return (
            np.zeros((len(angles_rad), N_RADAR_V21), dtype=np.float32),
            np.zeros(N_GLOBAL_V21, dtype=np.float32),
            0,
            0,
            0,
            ms,
            None,
        )

    # Lightweight <=40-step relaxation per conformer (MMFF94s, fallback UFF)
    mmff_props = None
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    except Exception:
        mmff_props = None

    has_uff = False
    if mmff_props is None:
        try:
            has_uff = bool(AllChem.UFFHasAllMoleculeParams(mol))
        except Exception:
            has_uff = False

    for cid in cids:
        relaxed = False
        if mmff_props is not None:
            try:
                ff = AllChem.MMFFGetMoleculeForceField(mol, mmff_props, confId=int(cid))
                if ff is not None:
                    ff.Minimize(maxIts=40)
                    relaxed = True
            except Exception:
                relaxed = False
        if not relaxed and has_uff:
            try:
                ff = AllChem.UFFGetMoleculeForceField(mol, confId=int(cid))
                if ff is not None:
                    ff.Minimize(maxIts=40)
            except Exception:
                pass

    coords_list = [
        np.asarray(mol.GetConformer(int(cid)).GetPositions(), dtype=np.float64) for cid in cids
    ]
    radar_arr, global_arr, split_valid = compute_v21_features_from_conformers(
        mol, coords_list, torsion, angles_rad, g_charges, verify_dihedral=verify_dihedral
    )
    ms = (time.perf_counter() - t0) * 1000.0
    dbg = (mol, coords_list, g_charges) if verify_dihedral else None
    return radar_arr, global_arr, 1, split_valid, len(coords_list), ms, dbg


def _worker_extract_v21(
    task: Tuple[int, bytes, np.ndarray]
) -> Tuple[int, np.ndarray, np.ndarray, int, int, int, float]:
    """Top-level picklable worker for ProcessPoolExecutor (macOS spawn safe)."""
    pos, cblob, angles_rad = task
    chem = json.loads(zlib.decompress(cblob))
    radar_arr, global_arr, e_ok, s_ok, n_confs, ms, _ = extract_single_molecule_v21(
        chem, angles_rad, verify_dihedral=False
    )
    return pos, radar_arr.astype(np.float16), global_arr.astype(np.float32), e_ok, s_ok, n_confs, ms


def run_dual_physical_checks(
    first_tasks: List[Tuple[int, int, bytes, np.ndarray]]
) -> Dict[str, float]:
    """Run strict axis-reversal & mirror-chirality assertions on the first 8 valid molecules."""
    max_radar_axis_err = 0.0
    max_global_axis_err = 0.0
    max_mirror_pseudo_err = 0.0
    max_mirror_even_err = 0.0
    n_checked = 0

    for pos, rid, cblob, angles_rad in first_tasks:
        chem = json.loads(zlib.decompress(cblob))
        r_fwd, g_fwd, e_ok, s_ok, n_confs, _, dbg = extract_single_molecule_v21(
            chem, angles_rad, verify_dihedral=True
        )
        if e_ok == 0 or s_ok == 0 or dbg is None:
            continue
        mol_dbg, coords_list, gq_dbg = dbg
        tor_fwd = tuple(int(v) for v in chem["ordered_torsion"])
        tor_rev = tuple(reversed(tor_fwd))

        # (a) Axis-reversal invariance: (i,j,k,l) -> (l,k,j,i)
        r_rev, g_rev, s_rev = compute_v21_features_from_conformers(
            mol_dbg, coords_list, tor_rev, angles_rad, gq_dbg, verify_dihedral=True
        )
        assert s_rev == 1, f"Axis reversal changed split_valid on id={rid}"
        err_r_ax = float(np.abs(r_fwd - r_rev).max())
        err_g_ax = float(np.abs(g_fwd - g_rev).max())
        max_radar_axis_err = max(max_radar_axis_err, err_r_ax)
        max_global_axis_err = max(max_global_axis_err, err_g_ax)
        assert err_r_ax < 1e-4, f"V2.1 radar axis-reversal err {err_r_ax:.2e} >= 1e-4 on id={rid}"
        assert err_g_ax < 1e-4, f"V2.1 global axis-reversal err {err_g_ax:.2e} >= 1e-4 on id={rid}"

        # (b) Mirror chirality law: coords -> -coords
        coords_mirror = [-c for c in coords_list]
        _, g_mir, s_mir = compute_v21_features_from_conformers(
            mol_dbg, coords_mirror, tor_fwd, angles_rad, gq_dbg, verify_dihedral=False
        )
        assert s_mir == 1, f"Mirror reflection changed split_valid on id={rid}"
        err_m_pseudo = float(np.abs(g_fwd[:4] + g_mir[:4]).max())
        err_m_even = float(np.abs(g_fwd[4:] - g_mir[4:]).max())
        max_mirror_pseudo_err = max(max_mirror_pseudo_err, err_m_pseudo)
        max_mirror_even_err = max(max_mirror_even_err, err_m_even)
        assert err_m_pseudo < 1e-4, (
            f"V2.1 mirror pseudoscalar sign-flip failed: |orig+mir|={err_m_pseudo:.2e} >= 1e-4 on id={rid}"
        )
        assert err_m_even < 1e-4, (
            f"V2.1 mirror even-scalar invariance failed: |orig-mir|={err_m_even:.2e} >= 1e-4 on id={rid}"
        )
        n_checked += 1
        if n_checked >= 8:
            break

    assert n_checked >= 8, f"Expected 8 molecules for dual physical checks, got {n_checked}"
    report = {
        "n_checked": n_checked,
        "radar_axis_rev_max_err": float(f"{max_radar_axis_err:.2e}"),
        "global_axis_rev_max_err": float(f"{max_global_axis_err:.2e}"),
        "mirror_pseudoscalar_max_err": float(f"{max_mirror_pseudo_err:.2e}"),
        "mirror_even_scalar_max_err": float(f"{max_mirror_even_err:.2e}"),
    }
    print(f"[V2.1 PHYSICAL CHECKS PASS] {json.dumps(report)}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract V2.1 multi-conformer soft-min envelope + 3D chiral pseudoscalar cache (train + val ONLY)"
    )
    parser.add_argument("--subset", default="train_10k", choices=["train_2k", "train_10k", "train_full"])
    parser.add_argument("--workers", type=int, default=2, help="Number of worker processes")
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
        out_file = args.out_file or (V2_DIR / "smoke_cache_3dlite_v21_32.pt")
    else:
        sel_idx = np.concatenate([train_idx, val_idx])
        out_file = args.out_file or (
            V2_DIR / f"cache_3dlite_v21_{args.subset.replace('train_', '')}_val.pt"
        )

    assert not bool((split_code[sel_idx] == 2).any()), "REDLINE BREACH: test split accessed!"

    n_total = len(sel_idx)
    ids_sel = cache["ids"][sel_idx].numpy()
    angles_sel = cache["angles_rad"][sel_idx].float().numpy()

    print(
        f"[V2.1 EXTRACT] subset={args.subset}, smoke={args.smoke_test}, workers={args.workers}, "
        f"n_total={n_total} (train={16 if args.smoke_test else len(train_idx)}, "
        f"val={16 if args.smoke_test else len(val_idx)})",
        flush=True,
    )

    # Read compressed chemistry JSON blobs from read-only SQLite once in main process
    id_to_pos = {int(rid): pos for pos, rid in enumerate(ids_sel.tolist())}
    cblobs: List[Optional[bytes]] = [None] * n_total
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        for start in range(0, n_total, 500):
            batch_ids = [int(x) for x in ids_sel[start : start + 500].tolist()]
            ph = ",".join("?" for _ in batch_ids)
            sql = f"SELECT id, chemistry FROM structures WHERE id IN ({ph})"
            for rid, cblob in db.execute(sql, batch_ids):
                cblobs[id_to_pos[int(rid)]] = bytes(cblob)

    assert all(b is not None for b in cblobs), "Missing chemistry records from SQLite!"

    # Strict dual physical assertions on first 8 valid molecules
    first_tasks = [
        (pos, int(ids_sel[pos]), cblobs[pos], angles_sel[pos])
        for pos in range(min(24, n_total))
    ]
    phys_report = run_dual_physical_checks(first_tasks)

    radar_arr = np.zeros((n_total, 24, N_RADAR_V21), dtype=np.float16)
    global_arr = np.zeros((n_total, N_GLOBAL_V21), dtype=np.float32)
    embed_ok = np.zeros(n_total, dtype=np.uint8)
    split_valid = np.zeros(n_total, dtype=np.uint8)
    n_confs_arr = np.zeros(n_total, dtype=np.uint8)
    ms_arr = np.zeros(n_total, dtype=np.float32)

    tasks = [(pos, cblobs[pos], angles_sel[pos]) for pos in range(n_total)]
    t0 = time.perf_counter()
    done = 0

    if args.workers <= 1:
        for t in tasks:
            pos, r_f16, g_f32, e_ok, s_ok, n_c, ms = _worker_extract_v21(t)
            radar_arr[pos] = r_f16
            global_arr[pos] = g_f32
            embed_ok[pos] = e_ok
            split_valid[pos] = s_ok
            n_confs_arr[pos] = n_c
            ms_arr[pos] = ms
            done += 1
            if done % 2000 == 0 or done == n_total:
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{done:5d}/{n_total}] embed_ok={100.0*embed_ok[:done].mean():.2f}% "
                    f"avg_confs={n_confs_arr[:done].mean():.2f} "
                    f"mean_ms={ms_arr[:done].mean():.2f} elapsed={elapsed:.1f}s",
                    flush=True,
                )
    else:
        chunk = 4 if args.smoke_test else 16
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for pos, r_f16, g_f32, e_ok, s_ok, n_c, ms in pool.map(
                _worker_extract_v21, tasks, chunksize=chunk
            ):
                radar_arr[pos] = r_f16
                global_arr[pos] = g_f32
                embed_ok[pos] = e_ok
                split_valid[pos] = s_ok
                n_confs_arr[pos] = n_c
                ms_arr[pos] = ms
                done += 1
                if done % 2000 == 0 or done == n_total:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  [{done:5d}/{n_total}] embed_ok={100.0*embed_ok[:done].mean():.2f}% "
                        f"avg_confs={n_confs_arr[:done].mean():.2f} "
                        f"mean_ms={ms_arr[:done].mean():.2f} elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    assert np.isfinite(radar_arr.astype(np.float32)).all(), "Non-finite values in V2.1 radar_3d!"
    assert np.isfinite(global_arr).all(), "Non-finite values in V2.1 global_3d!"

    # Train-only leak-free standardization
    n_tr_sel = 16 if args.smoke_test else len(train_idx)
    tr_svalid = split_valid[:n_tr_sel] == 1
    tr_radar = radar_arr[:n_tr_sel][tr_svalid].astype(np.float32).reshape(-1, N_RADAR_V21)
    feat_mean = tr_radar.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(tr_radar.std(axis=0), 1e-3).astype(np.float32)

    tr_evalid = embed_ok[:n_tr_sel] == 1
    tr_glob = global_arr[:n_tr_sel][tr_evalid].astype(np.float32)
    global_mean = np.zeros(N_GLOBAL_V21, dtype=np.float32)
    global_std = np.ones(N_GLOBAL_V21, dtype=np.float32)
    # First 4 dims (chiral pseudoscalars): strictly fix mean=0.0 and divide by RMS
    global_mean[:4] = 0.0
    global_std[:4] = np.maximum(np.sqrt(np.mean(tr_glob[:, :4] ** 2, axis=0)), 1e-3).astype(np.float32)
    # Last 8 dims (even scalars): train mean & std
    global_mean[4:] = tr_glob[:, 4:].mean(axis=0).astype(np.float32)
    global_std[4:] = np.maximum(tr_glob[:, 4:].std(axis=0), 1e-3).astype(np.float32)

    assert bool((global_mean[:4] == 0.0).all()), "Chiral pseudoscalar mean MUST be strictly 0.0!"

    wall_sec = time.perf_counter() - t0
    payload = {
        "cache_indices": torch.from_numpy(sel_idx.astype(np.int64)),
        "ids": torch.from_numpy(ids_sel.astype(np.int64)),
        "split_code": torch.from_numpy(split_code[sel_idx].astype(np.uint8)),
        "radar_3d": torch.from_numpy(radar_arr),          # [N, 24, 44] float16
        "global_3d": torch.from_numpy(global_arr),        # [N, 12] float32
        "embed_ok": torch.from_numpy(embed_ok),           # [N] uint8
        "split_valid": torch.from_numpy(split_valid),     # [N] uint8
        "n_confs": torch.from_numpy(n_confs_arr),         # [N] uint8
        "extract_ms": torch.from_numpy(ms_arr),           # [N] float32 (per-mol serial latency)
        "feat_mean": torch.from_numpy(feat_mean),         # [44] float32 (train-only)
        "feat_std": torch.from_numpy(feat_std),           # [44] float32 (train-only)
        "global_mean": torch.from_numpy(global_mean),     # [12] float32 (train-only, [:4] == 0)
        "global_std": torch.from_numpy(global_std),       # [12] float32 (train-only, [:4] RMS)
        "meta": {
            "version": "v2.1",
            "subset": args.subset,
            "smoke_test": bool(args.smoke_test),
            "workers": int(args.workers),
            "n_total": n_total,
            "embed_ok_pct": round(100.0 * float(embed_ok.mean()), 2),
            "split_valid_pct": round(100.0 * float(split_valid.mean()), 2),
            "avg_num_confs": round(float(n_confs_arr.mean()), 2),
            "confs_ge_2_pct": round(100.0 * float((n_confs_arr >= 2).mean()), 2),
            "confs_eq_3_pct": round(100.0 * float((n_confs_arr == 3).mean()), 2),
            "mean_ms_per_mol": round(float(ms_arr.mean()), 2),
            "median_ms_per_mol": round(float(np.median(ms_arr)), 2),
            "wall_ms_per_mol": round(wall_sec * 1000.0 / max(1, n_total), 2),
            "total_wall_sec": round(wall_sec, 2),
            "physical_checks": phys_report,
        },
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_file)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"[SAVED] {out_file} ({size_mb:.2f} MB) | meta={json.dumps(payload['meta'])}", flush=True)


if __name__ == "__main__":
    main()
