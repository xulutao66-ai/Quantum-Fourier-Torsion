#!/usr/bin/env python3
"""Isolated external 3D evaluator worker (runs inside benchmark_70k/.conda_ext).

Supports:
  - aimnet2   : AIMNet2 (wB97M-D3, Chem. Sci. 2025) single-point energies on CPU
  - gfn2_xtb  : GFN2-xTB (xtb 6.7.1) single-point energies on CPU

Consumes pre-generated 24-point 3D geometries (.npz) and outputs zero-gauge
aligned relative energies (kJ/mol), validity mask, and exact per-scan CPU ms.
Supports per-molecule checkpointing and seamless resume.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Tuple

import numpy as np

EV_TO_KJ = 96.4853321233
HARTREE_TO_KJ = 2625.4996394798

PT_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    14: "Si", 15: "P", 16: "S", 17: "Cl", 33: "As", 34: "Se", 35: "Br", 53: "I",
}
AIMNET2_SUPPORTED_Z = set(PT_SYM.keys())

XTB_ENERGY_RE = re.compile(r"TOTAL ENERGY\s+([-+]?\d+\.\d+)\s+Eh")


def write_xyz(path: Path, numbers: np.ndarray, coords: np.ndarray) -> None:
    n = len(numbers)
    lines = [str(n), "generated"]
    for z, (x, y, zc) in zip(numbers.tolist(), coords.tolist()):
        sym = PT_SYM.get(int(z), "X")
        lines.append(f"{sym:2s} {x:14.8f} {y:14.8f} {zc:14.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_aimnet2(
    coords: np.ndarray,
    numbers: np.ndarray,
    n_atoms: np.ndarray,
    charges: np.ndarray,
    geom_ok: np.ndarray,
    out_npz: Path,
) -> None:
    import torch
    from aimnet.calculators import AIMNet2Calculator

    torch.set_num_threads(2)
    t_load = time.perf_counter()
    calc = AIMNet2Calculator("aimnet2")
    load_sec = time.perf_counter() - t_load
    print(f"[aimnet2] Loaded aimnet2_wb97m_d3_0 in {load_sec:.2f}s", flush=True)

    n_mol = coords.shape[0]
    if out_npz.is_file():
        prev = np.load(out_npz)
        preds = prev["pred_kj"].copy()
        ok = prev["ok"].copy()
        done = prev["done"].copy()
        ms_arr = prev["ms_per_scan"].copy()
    else:
        preds = np.full((n_mol, 24), np.nan, dtype=np.float32)
        ok = np.zeros(n_mol, dtype=bool)
        done = np.zeros(n_mol, dtype=bool)
        ms_arr = np.full(n_mol, np.nan, dtype=np.float64)

    for i in range(n_mol):
        if done[i]:
            continue
        if not geom_ok[i]:
            done[i] = True
            ok[i] = False
            continue
        na = int(n_atoms[i])
        nums = numbers[i, :na].astype(np.int64)
        if not set(nums.tolist()).issubset(AIMNET2_SUPPORTED_Z):
            done[i] = True
            ok[i] = False
            continue

        xyz_24 = coords[i, :, :na, :].astype(np.float32)  # [24, A, 3]
        q = float(charges[i])
        t0 = time.perf_counter()
        try:
            # Evaluate 24 conformers sequentially (or batched); sequential handles arbitrary A cleanly
            energies_ev = np.empty(24, dtype=np.float64)
            for p in range(24):
                res = calc({"coord": xyz_24[p], "numbers": nums, "charge": q})
                energies_ev[p] = float(res["energy"])
            if np.isfinite(energies_ev).all():
                rel_kj = (energies_ev - energies_ev.min()) * EV_TO_KJ
                preds[i] = rel_kj.astype(np.float32)
                ok[i] = True
            else:
                ok[i] = False
        except Exception as exc:
            print(f"[aimnet2] mol {i} failed: {exc}", flush=True)
            ok[i] = False
        ms_arr[i] = (time.perf_counter() - t0) * 1000.0
        done[i] = True

        if (i + 1) % 10 == 0 or (i + 1) == n_mol:
            np.savez_compressed(
                out_npz, pred_kj=preds, ok=ok, done=done, ms_per_scan=ms_arr, load_sec=np.array([load_sec])
            )
            print(
                f"[aimnet2] {i+1}/{n_mol} ok={int(ok.sum())} median_ms={np.nanmedian(ms_arr):.1f}",
                flush=True,
            )


def run_gfn2_xtb(
    coords: np.ndarray,
    numbers: np.ndarray,
    n_atoms: np.ndarray,
    charges: np.ndarray,
    geom_ok: np.ndarray,
    out_npz: Path,
    xtb_bin: Path,
) -> None:
    n_mol = coords.shape[0]
    if out_npz.is_file():
        prev = np.load(out_npz)
        preds = prev["pred_kj"].copy()
        ok = prev["ok"].copy()
        done = prev["done"].copy()
        ms_arr = prev["ms_per_scan"].copy()
    else:
        preds = np.full((n_mol, 24), np.nan, dtype=np.float32)
        ok = np.zeros(n_mol, dtype=bool)
        done = np.zeros(n_mol, dtype=bool)
        ms_arr = np.full(n_mol, np.nan, dtype=np.float64)

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"

    for i in range(n_mol):
        if done[i]:
            continue
        if not geom_ok[i]:
            done[i] = True
            ok[i] = False
            continue
        na = int(n_atoms[i])
        nums = numbers[i, :na].astype(np.int64)
        xyz_24 = coords[i, :, :na, :].astype(np.float64)
        q = int(round(float(charges[i])))

        t0 = time.perf_counter()
        energies_eh = np.empty(24, dtype=np.float64)
        all_good = True
        with tempfile.TemporaryDirectory(prefix="xtb_sp_") as td:
            td_p = Path(td)
            xyz_p = td_p / "mol.xyz"
            for p in range(24):
                write_xyz(xyz_p, nums, xyz_24[p])
                proc = subprocess.run(
                    [str(xtb_bin), str(xyz_p), "--gfn", "2", "--chrg", str(q), "--sp", "--norestart"],
                    cwd=td,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                m = XTB_ENERGY_RE.search(proc.stdout)
                if proc.returncode != 0 or m is None:
                    all_good = False
                    break
                energies_eh[p] = float(m.group(1))
        ms_arr[i] = (time.perf_counter() - t0) * 1000.0
        if all_good and np.isfinite(energies_eh).all():
            preds[i] = ((energies_eh - energies_eh.min()) * HARTREE_TO_KJ).astype(np.float32)
            ok[i] = True
        else:
            ok[i] = False
        done[i] = True

        if (i + 1) % 5 == 0 or (i + 1) == n_mol:
            np.savez_compressed(
                out_npz, pred_kj=preds, ok=ok, done=done, ms_per_scan=ms_arr, load_sec=np.array([0.0])
            )
            print(
                f"[gfn2_xtb] {i+1}/{n_mol} ok={int(ok.sum())} median_ms={np.nanmedian(ms_arr):.1f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated conda_ext worker for AIMNet2 / GFN2-xTB")
    parser.add_argument("--method", required=True, choices=["aimnet2", "gfn2_xtb"])
    parser.add_argument("--geom-npz", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--xtb-bin", type=Path, default=None)
    args = parser.parse_args()

    g = np.load(args.geom_npz)
    coords = g["coords"]
    numbers = g["numbers"]
    n_atoms = g["n_atoms"]
    charges = g["charges"]
    geom_ok = g["geom_ok"]

    if args.method == "aimnet2":
        run_aimnet2(coords, numbers, n_atoms, charges, geom_ok, args.out_npz)
    elif args.method == "gfn2_xtb":
        xtb_bin = args.xtb_bin or (Path(__file__).resolve().parent.parent / ".conda_ext" / "bin" / "xtb")
        run_gfn2_xtb(coords, numbers, n_atoms, charges, geom_ok, args.out_npz, xtb_bin)


if __name__ == "__main__":
    main()
