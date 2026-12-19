#!/usr/bin/env python3
"""Precompute compact CSR graph/SPD/target cache for all 70,152 THEMol scans (READ-ONLY SQLite)."""

import csv
import json
import sqlite3
import struct
import time
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

SRC_DIR = Path(__file__).resolve().parent
OUT = SRC_DIR.parent
ROOT = OUT.parent
SPLIT_CSV = OUT / "01_data_and_cache" / "splits" / "themol_70k_scaffold_splits_v2.csv"
DB = ROOT / "THEMol_Torsion_Master/THEMol_Torsion_Master.sqlite"
CACHE_DIR = OUT / "01_data_and_cache" / "cache" / "core_2d"
CACHE_FILE = CACHE_DIR / "themol_70k_features.pt"

POINT = struct.Struct("<iddfB")
PT = Chem.GetPeriodicTable()
ATOM_Z = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]
ATOM_Z_IDX = {z: i for i, z in enumerate(ATOM_Z)}
HYB_MAP = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
}
BOND_ORDER_MAP = {1.0: 0, 1.5: 1, 2.0: 2, 3.0: 3}
BT_MAP = {
    1.0: Chem.rdchem.BondType.SINGLE,
    1.5: Chem.rdchem.BondType.AROMATIC,
    2.0: Chem.rdchem.BondType.DOUBLE,
    3.0: Chem.rdchem.BondType.TRIPLE,
}


def build_rdkit_mol(chem):
    n = len(chem["atomic_numbers"])
    smi = chem.get("index_mapped_smiles", {}).get("mapped_isomeric_smiles")
    mol = None
    if smi:
        params = Chem.SmilesParserParams()
        params.removeHs = False
        params.sanitize = True
        m = Chem.MolFromSmiles(smi, params)
        if m is not None and m.GetNumAtoms() == n:
            amap_to_idx = {am: idx for idx, am in enumerate(chem["atom_maps"])}
            order = [None] * n
            ok = True
            for rd_idx, atom in enumerate(m.GetAtoms()):
                am = atom.GetAtomMapNum()
                if am in amap_to_idx:
                    order[amap_to_idx[am]] = rd_idx
                else:
                    ok = False
                    break
            if ok and all(v is not None for v in order):
                m2 = Chem.RenumberAtoms(m, order)
                if [a.GetAtomicNum() for a in m2.GetAtoms()] == chem["atomic_numbers"]:
                    mol = m2
    if mol is None:
        rw = Chem.RWMol()
        for z, fc, rad in zip(
            chem["atomic_numbers"],
            chem["formal_charges"],
            chem.get("radicals", [0] * n),
        ):
            a = Chem.Atom(int(z))
            a.SetFormalCharge(int(fc))
            if rad:
                a.SetNumRadicalElectrons(int(rad))
            rw.AddAtom(a)
        for b in chem["bonds"]:
            rw.AddBond(int(b[0]), int(b[1]), BT_MAP.get(float(b[2]), Chem.rdchem.BondType.SINGLE))
        mol = rw.GetMol()
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)
    return mol


def extract_features(chem, points_blob):
    mol = build_rdkit_mol(chem)
    n = mol.GetNumAtoms()
    ti, tj, tk, tl = [int(v) for v in chem["ordered_torsion"]]

    try:
        AllChem.ComputeGasteigerCharges(mol)
        g_charges = []
        for a in mol.GetAtoms():
            v = float(a.GetProp("_GasteigerCharge")) if a.HasProp("_GasteigerCharge") else 0.0
            if not np.isfinite(v):
                v = 0.0
            g_charges.append(max(-2.0, min(2.0, v)))
    except Exception:
        g_charges = [0.0] * n

    dist_mat = Chem.GetDistanceMatrix(mol)
    spd = np.clip(np.rint(dist_mat), 0, 8).astype(np.uint8)
    hop_to_axis = np.minimum(spd[:, tj], spd[:, tk]).clip(0, 6).astype(np.uint8)

    adj = [[] for _ in range(n)]
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (u == tj and v == tk) or (u == tk and v == tj):
            continue
        adj[u].append(v)
        adj[v].append(u)

    def bfs_reach(start):
        vis = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in vis:
                    vis.add(nxt)
                    stack.append(nxt)
        return vis

    j_side = bfs_reach(tj)
    k_side = bfs_reach(tk)

    min_ring = [0] * n
    for ring in mol.GetRingInfo().AtomRings():
        sz = len(ring)
        for idx in ring:
            if min_ring[idx] == 0 or sz < min_ring[idx]:
                min_ring[idx] = sz

    chiral_tags = chem.get("chiral_tags", [0] * n)
    formal_charges = chem.get("formal_charges", [0] * n)

    # 32-dim strictly axis-reversal-invariant node features
    x = np.zeros((n, 32), dtype=np.float32)
    side_id = np.full(n, 2, dtype=np.uint8)
    for u in range(n):
        atom = mol.GetAtomWithIdx(u)
        z = atom.GetAtomicNum()
        x[u, ATOM_Z_IDX.get(z, 10)] = 1.0
        x[u, 11] = atom.GetDegree() / 4.0
        x[u, 12] = float(formal_charges[u]) / 2.0
        x[u, 13 + HYB_MAP.get(atom.GetHybridization(), 3)] = 1.0
        x[u, 17] = 1.0 if atom.GetIsAromatic() else 0.0
        mr = min_ring[u]
        if mr > 0:
            x[u, 18] = 1.0
            rb = min(mr, 7) - 3
            if 0 <= rb <= 4:
                x[u, 19 + rb] = 1.0
        ct = int(chiral_tags[u])
        x[u, 24 if ct == 0 else (25 if ct == 1 else 26)] = 1.0
        x[u, 27] = g_charges[u]
        x[u, 28] = PT.GetRvdw(z) / 2.0
        x[u, 29] = 1.0 if (u == ti or u == tl) else 0.0
        x[u, 30] = 1.0 if (u == tj or u == tk) else 0.0
        x[u, 31] = float(hop_to_axis[u]) / 6.0

        in_j, in_k = (u in j_side), (u in k_side)
        if in_j and not in_k:
            side_id[u] = 0
        elif in_k and not in_j:
            side_id[u] = 1

    # 10-dim directed edge features (pairs emitted consecutively: 2*b and 2*b+1)
    src, dst, e_feat = [], [], []
    bond_lookup = {}
    adj_pairs = {(ti, tj), (tj, ti), (tk, tl), (tl, tk)}
    cen_pairs = {(tj, tk), (tk, tj)}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = b.GetBondTypeAsDouble()
        f = np.zeros(10, dtype=np.float32)
        f[BOND_ORDER_MAP.get(bo, 0)] = 1.0
        f[4] = 1.0 if b.GetIsConjugated() else 0.0
        f[5] = 1.0 if b.IsInRing() else 0.0
        f[6] = 1.0 if b.GetStereo() != Chem.rdchem.BondStereo.STEREONONE else 0.0
        f[7] = 1.0 if (u, v) in cen_pairs else 0.0
        f[8] = 1.0 if (u, v) in adj_pairs else 0.0
        f[9] = 1.0 if (side_id[u] == side_id[v] and side_id[u] < 2) else 0.0
        src.extend([u, v])
        dst.extend([v, u])
        e_feat.extend([f, f])
        bond_lookup[(min(u, v), max(u, v))] = f

    edge_index = np.array([src, dst], dtype=np.int32)
    edge_attr = np.stack(e_feat, axis=0) if e_feat else np.zeros((0, 10), dtype=np.float32)

    zero_bf = np.zeros(10, dtype=np.float32)
    tb = np.stack([
        bond_lookup.get((min(ti, tj), max(ti, tj)), zero_bf),
        bond_lookup.get((min(tj, tk), max(tj, tk)), zero_bf),
        bond_lookup.get((min(tk, tl), max(tk, tl)), zero_bf),
    ], axis=0)

    # Decode 24 points
    pts = [(ang, rel) for _, ang, _, rel, mask in POINT.iter_unpack(zlib.decompress(points_blob)) if mask & 4]
    if len(pts) != 24:
        raise ValueError(f"Expected 24 valid points, got {len(pts)}")
    arr = np.asarray(pts, dtype=np.float64)
    angles_rad = np.deg2rad(arr[:, 0]).astype(np.float32)
    targets_kj = (arr[:, 1] * 4.184).astype(np.float32)
    meta = np.array([float(chem["charge"]) / 2.0, 1.0 if any(t != 0 for t in chiral_tags) else 0.0], dtype=np.float32)

    return (
        x.astype(np.float16),
        edge_index,
        edge_attr.astype(np.float16),
        side_id,
        hop_to_axis,
        spd.reshape(-1),
        np.array([ti, tj, tk, tl], dtype=np.int16),
        tb.astype(np.float16),
        angles_rad,
        targets_kj,
        meta,
    )


def main():
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with SPLIT_CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    n_total = len(rows)
    id_list = [int(r["id"]) for r in rows]
    id_to_pos = {rid: pos for pos, rid in enumerate(id_list)}

    split_map = {"train": 0, "val": 1, "test": 2}
    sub_map = {"": 0, "train_2k": 1, "train_10k": 2, "train_full": 3}
    split_code = np.array([split_map[r["split"]] for r in rows], dtype=np.uint8)
    subset_code = np.array([sub_map[r["train_subset"]] for r in rows], dtype=np.uint8)
    pilot_flag = np.array([int(r["is_cross_shard_pilot"]) for r in rows], dtype=np.uint8)

    results = [None] * n_total
    done = 0
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        for start in range(0, n_total, 800):
            batch_ids = id_list[start:start + 800]
            ph = ",".join("?" for _ in batch_ids)
            sql = f"SELECT s.id, lower(hex(s.uuid)), s.chemistry, d.points FROM structures s JOIN dft_targets d USING(id) WHERE s.id IN ({ph})"
            for rid, uuid, chem_blob, pts_blob in db.execute(sql, batch_ids):
                if uuid != rows[id_to_pos[rid]]["uuid"]:
                    raise ValueError(f"Scan {rid} does not match the locked UUID. Check pilot and ingestion order.")
                chem = json.loads(zlib.decompress(chem_blob))
                results[id_to_pos[rid]] = extract_features(chem, pts_blob)
                done += 1
                if done % 10000 == 0 or done == n_total:
                    print(f"[{done:5d}/{n_total}] elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    assert all(r is not None for r in results), "Missing records from SQLite!"

    node_ptr = [0]
    edge_ptr = [0]
    spd_ptr = [0]
    for r in results:
        node_ptr.append(node_ptr[-1] + r[0].shape[0])
        edge_ptr.append(edge_ptr[-1] + r[1].shape[1])
        spd_ptr.append(spd_ptr[-1] + r[5].shape[0])

    cache = {
        "ids": torch.tensor(id_list, dtype=torch.int64),
        "split_code": torch.from_numpy(split_code),        # 0=train, 1=val, 2=test
        "subset_code": torch.from_numpy(subset_code),      # 1=train_2k, 2=train_10k_add, 3=train_full_add
        "pilot_flag": torch.from_numpy(pilot_flag),
        "x": torch.from_numpy(np.concatenate([r[0] for r in results], axis=0)),
        "edge_index": torch.from_numpy(np.concatenate([r[1] for r in results], axis=1)),
        "edge_attr": torch.from_numpy(np.concatenate([r[2] for r in results], axis=0)),
        "side_id": torch.from_numpy(np.concatenate([r[3] for r in results], axis=0)),
        "hop_to_axis": torch.from_numpy(np.concatenate([r[4] for r in results], axis=0)),
        "spd_flat": torch.from_numpy(np.concatenate([r[5] for r in results], axis=0)),
        "node_ptr": torch.tensor(node_ptr, dtype=torch.int64),
        "edge_ptr": torch.tensor(edge_ptr, dtype=torch.int64),
        "spd_ptr": torch.tensor(spd_ptr, dtype=torch.int64),
        "torsion_local": torch.from_numpy(np.stack([r[6] for r in results], axis=0)),
        "torsion_bonds": torch.from_numpy(np.stack([r[7] for r in results], axis=0)),
        "angles_rad": torch.from_numpy(np.stack([r[8] for r in results], axis=0)),
        "targets_kj": torch.from_numpy(np.stack([r[9] for r in results], axis=0)),
        "meta": torch.from_numpy(np.stack([r[10] for r in results], axis=0)),
    }
    torch.save(cache, CACHE_FILE)
    size_mb = CACHE_FILE.stat().st_size / (1024 * 1024)
    print(f"Saved {CACHE_FILE} ({size_mb:.1f} MB) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
