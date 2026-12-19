#!/usr/bin/env python3
"""V2.0 3D-Lite Incremental Full Cache Extractor (train_full 56,120 + val 7,016 = 63,136).

Strictly reuses the 17,016 already-extracted molecules from V2.0 cache_3dlite_10k_val.pt
(matched strictly on (cache_index, mol_id)) and extracts ONLY the remaining 46,120
train_full molecules in parallel via ProcessPoolExecutor calling V2.0's exact
extract_single_molecule_3dlite().

Dual integrity & physical assertions:
  1. Recomputes 4 reused molecules from scratch and asserts max float16 diff < 1e-2.
  2. Checks axis-reversal invariance (i,j,k,l) -> (l,k,j,i) on 8 newly extracted
     train_full molecules and asserts max err < 1e-4.
  3. Fits train-only standardization (feat_mean, feat_std [38]) strictly on all
     split_code == 0 & split_valid == 1 samples (NEVER includes val).

Strict redlines:
- Read-only SQLite (mode=ro&immutable=1, PRAGMA query_only=ON) and read-only caches.
- NEVER accesses test split (split_code == 2)!
- NEVER overwrites V1 or existing V2.0/V2.1 10k caches.
"""

from __future__ import annotations

import argparse
import json
import os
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

V2_SRC_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_SRC_DIR.parent
BENCH_DIR = SRC_DIR.parent
ROOT_DIR = BENCH_DIR.parent
V2_DIR = BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(V2_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(V2_SRC_DIR))

from extract_3dlite_cache import (
    DB_PATH,
    N_FEAT_3D,
    compute_3dlite_radar_from_conformer,
    extract_single_molecule_3dlite,
)
from train_backbone import CACHE_FILE, load_cache

DEFAULT_REUSE_CACHE = V2_DIR / "cache_3dlite_10k_val.pt"


def _worker_extract_v20(
    task: Tuple[int, bytes, np.ndarray]
) -> Tuple[int, np.ndarray, int, int, float]:
    """Top-level picklable worker (macOS spawn safe) calling exact V2.0 extractor."""
    pos, cblob, angles_rad = task
    chem = json.loads(zlib.decompress(cblob))
    f_arr, e_ok, s_ok, ms, _ = extract_single_molecule_3dlite(
        chem, angles_rad, verify_dihedral=False
    )
    return pos, f_arr.astype(np.float16), int(e_ok), int(s_ok), float(ms)


def fetch_chemistry_blobs(mol_ids: List[int]) -> Dict[int, bytes]:
    """Read compressed chemistry JSON blobs from read-only SQLite."""
    out: Dict[int, bytes] = {}
    if not mol_ids:
        return out
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        for start in range(0, len(mol_ids), 500):
            batch_ids = [int(x) for x in mol_ids[start : start + 500]]
            ph = ",".join("?" for _ in batch_ids)
            sql = f"SELECT id, chemistry FROM structures WHERE id IN ({ph})"
            for rid, cblob in db.execute(sql, batch_ids):
                out[int(rid)] = bytes(cblob)
    assert len(out) == len(set(mol_ids)), f"Missing SQLite chemistry rows: got {len(out)}/{len(set(mol_ids))}"
    return out


def verify_reused_consistency(
    reused_positions: List[int],
    ids_sel: np.ndarray,
    angles_sel: np.ndarray,
    feats: np.ndarray,
    embed_ok: np.ndarray,
    split_valid: np.ndarray,
    n_check: int = 4,
) -> Dict[str, Any]:
    """Recompute 4 reused molecules fresh and assert max diff vs float16 cache < 1e-2."""
    cand_pos = [p for p in reused_positions if embed_ok[p] == 1 and split_valid[p] == 1][:n_check]
    assert len(cand_pos) == n_check, f"Expected {n_check} valid reused mols for consistency check, got {len(cand_pos)}"
    cblobs = fetch_chemistry_blobs([int(ids_sel[p]) for p in cand_pos])

    max_diff = 0.0
    for p in cand_pos:
        rid = int(ids_sel[p])
        chem = json.loads(zlib.decompress(cblobs[rid]))
        f_fresh, e_ok, s_ok, _, _ = extract_single_molecule_3dlite(
            chem, angles_sel[p], verify_dihedral=True
        )
        assert e_ok == 1 and s_ok == 1, f"Recomputed reused mol id={rid} failed embed/split!"
        f_cached = feats[p].astype(np.float32)
        diff = float(np.abs(f_fresh - f_cached).max())
        max_diff = max(max_diff, diff)
        assert diff < 1e-2, f"Reuse consistency mismatch on id={rid}: max_diff={diff:.4e} >= 1e-2"

    rep = {"n_checked": n_check, "max_abs_diff": float(f"{max_diff:.2e}")}
    print(f"[REUSE CONSISTENCY CHECK PASS] {json.dumps(rep)}", flush=True)
    return rep


def verify_new_axis_symmetry(
    new_positions: List[int],
    ids_sel: np.ndarray,
    angles_sel: np.ndarray,
    cblobs: Dict[int, bytes],
    n_check: int = 8,
) -> Dict[str, Any]:
    """Verify axis-reversal invariance (i,j,k,l) -> (l,k,j,i) on 8 newly extracted train_full mols."""
    max_err = 0.0
    checked = 0
    for p in new_positions[: max(n_check * 3, n_check)]:
        rid = int(ids_sel[p])
        chem = json.loads(zlib.decompress(cblobs[rid]))
        f_fwd, e_ok, s_ok, _, dbg = extract_single_molecule_3dlite(
            chem, angles_sel[p], verify_dihedral=True
        )
        if e_ok == 0 or s_ok == 0 or dbg is None:
            continue
        mol_dbg, coords_dbg, gq_dbg = dbg
        tor_rev = tuple(int(v) for v in reversed(chem["ordered_torsion"]))
        f_rev, s_rev = compute_3dlite_radar_from_conformer(
            mol_dbg, coords_dbg, tor_rev, angles_sel[p], gq_dbg, verify_dihedral=True
        )
        assert s_rev == 1, f"Axis reversal changed split_valid on new id={rid}"
        err = float(np.abs(f_fwd - f_rev).max())
        max_err = max(max_err, err)
        assert err < 1e-4, f"New mol axis-reversal err {err:.2e} >= 1e-4 on id={rid}"
        checked += 1
        if checked >= n_check:
            break

    assert checked == n_check, f"Expected {n_check} valid new mols for axis check, got {checked}"
    rep = {"n_checked": checked, "max_axis_rev_err": float(f"{max_err:.2e}")}
    print(f"[NEW MOL AXIS-REVERSAL CHECK PASS] {json.dumps(rep)}", flush=True)
    return rep


def compute_train_only_stats_chunked(
    feats: np.ndarray,
    train_valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact float64 chunked mean & std strictly over split_code==0 & split_valid==1."""
    valid_pos = np.nonzero(train_valid_mask)[0]
    assert len(valid_pos) > 0, "No valid train molecules for standardization!"
    sum_1 = np.zeros(N_FEAT_3D, dtype=np.float64)
    sum_2 = np.zeros(N_FEAT_3D, dtype=np.float64)
    total_rows = 0
    for s in range(0, len(valid_pos), 4096):
        chunk = feats[valid_pos[s : s + 4096]].astype(np.float64).reshape(-1, N_FEAT_3D)
        sum_1 += chunk.sum(axis=0)
        sum_2 += np.square(chunk).sum(axis=0)
        total_rows += chunk.shape[0]
    mean = sum_1 / float(total_rows)
    var = np.maximum(sum_2 / float(total_rows) - np.square(mean), 0.0)
    std = np.maximum(np.sqrt(var), 1e-3)
    return mean.astype(np.float32), std.astype(np.float32)


def atomic_torch_save(payload: Dict[str, Any], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")
    torch.save(payload, tmp_file)
    os.replace(tmp_file, out_file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Incremental V2.0 3D-Lite extractor for train_full + val (reusing 10k+val cache)"
    )
    parser.add_argument("--workers", type=int, default=2, help="Number of worker processes")
    parser.add_argument("--reuse-cache", type=Path, default=DEFAULT_REUSE_CACHE)
    parser.add_argument("--smoke-test", action="store_true", help="32 mols (16 reused tr + 8 new tr + 8 reused val)")
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()

    V2_DIR.mkdir(parents=True, exist_ok=True)
    assert args.reuse_cache.is_file(), f"Reuse cache not found: {args.reuse_cache}"

    cache = load_cache(CACHE_FILE)
    split_code = cache["split_code"].numpy()
    all_ids = cache["ids"].numpy()

    train_idx = np.nonzero(split_code == 0)[0]
    val_idx = np.nonzero(split_code == 1)[0]
    assert bool((split_code[train_idx] == 0).all()), "SEAL BREACH: non-train in train_idx!"
    assert bool((split_code[val_idx] == 1).all()), "SEAL BREACH: non-val in val_idx!"

    # Load existing V2.0 10k+val cache strictly read-only
    reuse_pack = torch.load(args.reuse_cache, map_location="cpu", weights_only=True)
    assert not bool((reuse_pack["split_code"] == 2).any()), "REDLINE BREACH: test split in reuse cache!"
    r_cidx = reuse_pack["cache_indices"].numpy()
    r_ids = reuse_pack["ids"].numpy()
    r_radar = reuse_pack["radar_3d"].numpy()          # [N_r, 24, 38] float16
    r_embed = reuse_pack["embed_ok"].numpy()          # [N_r] uint8
    r_svalid = reuse_pack["split_valid"].numpy()      # [N_r] uint8
    r_ms = reuse_pack["extract_ms"].numpy()           # [N_r] float32

    reuse_map: Dict[Tuple[int, int], int] = {
        (int(ci), int(mi)): pos for pos, (ci, mi) in enumerate(zip(r_cidx.tolist(), r_ids.tolist()))
    }

    if args.smoke_test:
        reused_tr = [int(i) for i in train_idx.tolist() if (int(i), int(all_ids[i])) in reuse_map][:16]
        new_tr = [int(i) for i in train_idx.tolist() if (int(i), int(all_ids[i])) not in reuse_map][:8]
        reused_va = [int(i) for i in val_idx.tolist() if (int(i), int(all_ids[i])) in reuse_map][:8]
        assert len(reused_tr) == 16 and len(new_tr) == 8 and len(reused_va) == 8
        sel_idx = np.array(reused_tr + new_tr + reused_va, dtype=np.int64)
        out_file = args.out_file or (V2_DIR / "smoke_cache_3dlite_full_32.pt")
    else:
        sel_idx = np.concatenate([train_idx, val_idx]).astype(np.int64)
        out_file = args.out_file or (V2_DIR / "cache_3dlite_full_val.pt")

    assert not bool((split_code[sel_idx] == 2).any()), "REDLINE BREACH: test split accessed!"

    n_total = len(sel_idx)
    ids_sel = all_ids[sel_idx]
    split_sel = split_code[sel_idx]
    angles_sel = cache["angles_rad"][sel_idx].float().numpy()

    feats = np.zeros((n_total, 24, N_FEAT_3D), dtype=np.float16)
    embed_ok = np.zeros(n_total, dtype=np.uint8)
    split_valid = np.zeros(n_total, dtype=np.uint8)
    ms_arr = np.zeros(n_total, dtype=np.float32)

    reused_positions: List[int] = []
    new_positions: List[int] = []

    for pos in range(n_total):
        key = (int(sel_idx[pos]), int(ids_sel[pos]))
        rpos = reuse_map.get(key)
        if rpos is not None:
            feats[pos] = r_radar[rpos]
            embed_ok[pos] = r_embed[rpos]
            split_valid[pos] = r_svalid[rpos]
            ms_arr[pos] = r_ms[rpos]
            reused_positions.append(pos)
        else:
            new_positions.append(pos)

    n_reused = len(reused_positions)
    n_new = len(new_positions)
    print(
        f"[V2.0 FULL INCREMENTAL EXTRACT] smoke={args.smoke_test}, workers={args.workers}, "
        f"n_total={n_total} (train={int((split_sel == 0).sum())}, val={int((split_sel == 1).sum())}) | "
        f"reused={n_reused}, to_extract={n_new}",
        flush=True,
    )

    # Check 1: Verify exact consistency on 4 reused molecules (< 1e-2)
    reuse_chk = verify_reused_consistency(
        reused_positions, ids_sel, angles_sel, feats, embed_ok, split_valid, n_check=4
    )

    # Fetch SQLite chemistry blobs ONLY for newly extracted molecules
    t0 = time.perf_counter()
    new_ids = [int(ids_sel[p]) for p in new_positions]
    cblobs_new = fetch_chemistry_blobs(new_ids)

    # Check 2: Verify axis-reversal invariance on 8 newly extracted train_full molecules (< 1e-4)
    new_axis_chk = verify_new_axis_symmetry(
        new_positions, ids_sel, angles_sel, cblobs_new, n_check=8
    )

    # Extract remaining new molecules in parallel
    tasks = [(p, cblobs_new[int(ids_sel[p])], angles_sel[p]) for p in new_positions]
    t_ext = time.perf_counter()
    done = 0

    if args.workers <= 1:
        for t in tasks:
            pos, f16, e_ok, s_ok, ms = _worker_extract_v20(t)
            feats[pos] = f16
            embed_ok[pos] = e_ok
            split_valid[pos] = s_ok
            ms_arr[pos] = ms
            done += 1
            if done % 2000 == 0 or done == n_new:
                el = time.perf_counter() - t_ext
                print(
                    f"  [new {done:5d}/{n_new}] embed_ok={100.0*embed_ok[new_positions[:done]].mean():.2f}% "
                    f"mean_ms={ms_arr[new_positions[:done]].mean():.2f} wall={el:.1f}s",
                    flush=True,
                )
    else:
        chunk = 2 if args.smoke_test else 32
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for pos, f16, e_ok, s_ok, ms in pool.map(_worker_extract_v20, tasks, chunksize=chunk):
                feats[pos] = f16
                embed_ok[pos] = e_ok
                split_valid[pos] = s_ok
                ms_arr[pos] = ms
                done += 1
                if done % 2000 == 0 or done == n_new:
                    el = time.perf_counter() - t_ext
                    print(
                        f"  [new {done:5d}/{n_new}] embed_ok={100.0*embed_ok[new_positions[:done]].mean():.2f}% "
                        f"mean_ms={ms_arr[new_positions[:done]].mean():.2f} wall={el:.1f}s",
                        flush=True,
                    )

    extract_wall_sec = time.perf_counter() - t_ext
    total_wall_sec = time.perf_counter() - t0

    assert np.isfinite(feats.astype(np.float32)).all(), "Non-finite values in V2.0 full radar cache!"

    # Recompute leak-free standardization stats strictly on ALL split_code == 0 & split_valid == 1
    train_valid_mask = (split_sel == 0) & (split_valid == 1)
    assert not bool((split_sel[train_valid_mask] != 0).any()), "LEAK BREACH: non-train in feat_mean/std!"
    feat_mean, feat_std = compute_train_only_stats_chunked(feats, train_valid_mask)

    payload = {
        "cache_indices": torch.from_numpy(sel_idx.astype(np.int64)),
        "ids": torch.from_numpy(ids_sel.astype(np.int64)),
        "split_code": torch.from_numpy(split_sel.astype(np.uint8)),
        "radar_3d": torch.from_numpy(feats),          # [N, 24, 38] float16
        "embed_ok": torch.from_numpy(embed_ok),       # [N] uint8
        "split_valid": torch.from_numpy(split_valid), # [N] uint8
        "extract_ms": torch.from_numpy(ms_arr),       # [N] float32 (per-mol serial latency)
        "feat_mean": torch.from_numpy(feat_mean),     # [38] float32 (train_full-only)
        "feat_std": torch.from_numpy(feat_std),       # [38] float32 (train_full-only)
        "meta": {
            "version": "v2.0_full",
            "smoke_test": bool(args.smoke_test),
            "workers": int(args.workers),
            "n_total": n_total,
            "n_train": int((split_sel == 0).sum()),
            "n_val": int((split_sel == 1).sum()),
            "n_reused": n_reused,
            "n_newly_extracted": n_new,
            "n_train_valid_for_stats": int(train_valid_mask.sum()),
            "embed_ok_pct": round(100.0 * float(embed_ok.mean()), 2),
            "split_valid_pct": round(100.0 * float(split_valid.mean()), 2),
            "mean_ms_per_mol": round(float(ms_arr.mean()), 2),
            "median_ms_per_mol": round(float(np.median(ms_arr)), 2),
            "new_mean_ms_per_mol": round(float(ms_arr[new_positions].mean()), 2) if n_new > 0 else 0.0,
            "new_extract_wall_sec": round(extract_wall_sec, 2),
            "total_wall_sec": round(total_wall_sec, 2),
            "reuse_consistency_check": reuse_chk,
            "new_axis_reversal_check": new_axis_chk,
        },
    }
    atomic_torch_save(payload, out_file)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"[SAVED] {out_file} ({size_mb:.2f} MB) | meta={json.dumps(payload['meta'])}", flush=True)


if __name__ == "__main__":
    main()
