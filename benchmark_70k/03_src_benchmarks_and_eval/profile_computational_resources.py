#!/usr/bin/env python3
"""Multi-Dimensional Computational Resource & Inference Efficiency Profiler
for Molecular Torsion PES Prediction (npj Quantum Information standard).

Profiles all locked 56k internal models and external physics/MLIP/SQM baselines
under identical 2-thread CPU topology on the exact same 200-molecule stratified
benchmark cohort (benchmark_70k/01_data_and_cache/splits/stratified_test_200_dft3d.csv).

Tracks:
  - Track A: Pure 24-point PES curve / single-point energy evaluation
             (precomputed features for internal models; exact DFT-3D coords for external).
  - Track B: True 2D-to-PES end-to-end pipeline from 2D molecular graph / SMILES
             (2D featurization [+ 1-conf 3D-Lite] + NN vs 2D->MMFF constrained drive + eval).

Six Quantifiable Resource Dimensions:
  1. Single-scan FLOPs / MACs (torch.profiler with_flops=True + exact analytical/hook)
     & Angular Resolution Scaling M in {12, 24, 36, 72} (O(1) vs O(M)).
  2. Quantum Circuit Resource Static Audit (qubits, layers, rotation gates, CNOTs,
     circuit depth, 2^Nq statevector dim, delta time & memory vs classical GrappaGPS).
  3. Isolated Peak Physical Memory (Peak RSS, MB) with macOS Bytes->MB adaptation
     and 5 ms psutil recursive child-process polling (captures xtb/subprocess trees).
  4. Parameter Count, Checkpoint Disk Footprint (MB), and Parameter Efficiency (dMAE/MParams).
  5. Batch Throughput Scaling (Batch Size = 1, 8, 16, 32, 64) vs external serial ceilings.
  6. Unified Energy per Scan (mJ/scan) via CodeCarbon (offline=True) with transparent
     psutil CPU-utilization x chip baseline TDP fallback.

Strict Redlines:
  - Read-only access to all trained weights, caches, SQLite DB, and Step 5/6 results.
  - All outputs saved exclusively under benchmark_70k/results/resource_profile/.
"""

from __future__ import annotations

import os
import sys

# ==============================================================================
# A.1 STRICT THREAD PINNING (MUST RUN BEFORE NUMPY / TORCH / OPENMM IMPORTS)
# ==============================================================================
for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_var] = "2"

import argparse
import csv
import gc
import json
import math
import platform
import re
import resource
import sqlite3
import subprocess
import tempfile
import threading
import time
import zlib
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ==============================================================================
# FAST SUBCOMMAND MODES (RUN BEFORE HEAVY IMPORTS SO .conda_ext CAN CALL THEM)
# ==============================================================================
def _macos_self_maxrss_mb() -> float:
    """Return process high-water physical RSS in MB (macOS ru_maxrss is in Bytes!)."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0  # Linux ru_maxrss is in KiB


def _run_psutil_monitor_mode(argv: List[str]) -> int:
    """Subcommand invoked with benchmark_70k/.conda_ext/bin/python3 (has psutil 7.2.2).

    Launches a target command in an isolated subprocess, polls RSS + CPU times of the
    main process AND all recursive children every 5 ms, and writes telemetry JSON.
    """
    import psutil

    parser = argparse.ArgumentParser()
    parser.add_argument("--psutil-monitor", action="store_true")
    parser.add_argument("--cmd-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--poll-ms", type=float, default=5.0)
    args = parser.parse_args(argv)

    cmd = json.loads(args.cmd_json)
    env = dict(os.environ)
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[k] = "2"

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p = psutil.Process(proc.pid)

    peak_rss_bytes = 0
    rss_samples: List[int] = []
    # Track max cumulative cpu_times per seen PID so short-lived children (e.g., xtb) are captured accurately
    seen_cpu_times: Dict[int, Tuple[float, float]] = {}
    poll_s = max(0.002, args.poll_ms / 1000.0)
    stop_flag = threading.Event()

    def _sample_once() -> None:
        nonlocal peak_rss_bytes
        total_rss = 0
        procs = []
        try:
            procs.append(p)
            procs.extend(p.children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return
        for pr in procs:
            try:
                mem = pr.memory_info().rss
                total_rss += mem
                ct = pr.cpu_times()
                prev_u, prev_s = seen_cpu_times.get(pr.pid, (0.0, 0.0))
                seen_cpu_times[pr.pid] = (max(prev_u, float(ct.user)), max(prev_s, float(ct.system)))
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        if total_rss > 0:
            rss_samples.append(total_rss)
            if total_rss > peak_rss_bytes:
                peak_rss_bytes = total_rss

    def _poll_loop() -> None:
        while not stop_flag.is_set():
            _sample_once()
            time.sleep(poll_s)

    th = threading.Thread(target=_poll_loop, daemon=True)
    th.start()
    stdout, stderr = proc.communicate()
    stop_flag.set()
    th.join(timeout=1.0)
    wall_s = max(1e-6, time.perf_counter() - t0)

    cpu_user_s = sum(u for u, _ in seen_cpu_times.values())
    cpu_sys_s = sum(s for _, s in seen_cpu_times.values())
    cpu_total_s = cpu_user_s + cpu_sys_s
    avg_cpu_pct = 100.0 * cpu_total_s / wall_s

    payload = {
        "returncode": int(proc.returncode),
        "wall_s": round(wall_s, 6),
        "peak_rss_mb": round(peak_rss_bytes / (1024.0 * 1024.0), 3),
        "mean_rss_mb": round((sum(rss_samples) / max(1, len(rss_samples))) / (1024.0 * 1024.0), 3),
        "n_rss_samples": len(rss_samples),
        "poll_interval_ms": args.poll_ms,
        "cpu_user_s": round(cpu_user_s, 6),
        "cpu_sys_s": round(cpu_sys_s, 6),
        "cpu_total_s": round(cpu_total_s, 6),
        "avg_cpu_pct": round(avg_cpu_pct, 2),
        "n_pids_tracked": len(seen_cpu_times),
        "stdout_tail": stdout[-1200:] if stdout else "",
        "stderr_tail": stderr[-1200:] if stderr else "",
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return int(proc.returncode)


def _run_aimnet2_worker_mode(argv: List[str]) -> int:
    """Subcommand invoked inside benchmark_70k/.conda_ext/bin/python3 for AIMNet2 profiling.

    Supports arbitrary grid resolution M (coords shape [N, M, A, 3]) and warmup_n >= 15.
    """
    import numpy as np
    import psutil
    import torch
    from aimnet.calculators import AIMNet2Calculator

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    parser = argparse.ArgumentParser()
    parser.add_argument("--ext-aimnet2-worker", action="store_true")
    parser.add_argument("--geom-npz", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--measure-n", type=int, default=-1)
    args = parser.parse_args(argv)

    EV_TO_KJ = 96.4853321233
    SUPPORTED_Z = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}

    t_load0 = time.perf_counter()
    calc = AIMNet2Calculator("aimnet2")
    load_s = time.perf_counter() - t_load0

    g = np.load(args.geom_npz)
    coords = g["coords"]          # [N, M, A, 3]
    numbers = g["numbers"]        # [N, A]
    n_atoms = g["n_atoms"]        # [N]
    charges = g["charges"]        # [N]
    geom_ok = g["geom_ok"]        # [N]
    n_total, n_pts = int(coords.shape[0]), int(coords.shape[1])
    n_measure = n_total if args.measure_n <= 0 else min(n_total, args.measure_n)

    def _eval_one(idx: int) -> Tuple[bool, Optional[np.ndarray]]:
        if not bool(geom_ok[idx]):
            return False, None
        na = int(n_atoms[idx])
        nums = numbers[idx, :na].astype(np.int64)
        if not set(nums.tolist()).issubset(SUPPORTED_Z):
            return False, None
        xyz_m = coords[idx, :, :na, :].astype(np.float32)
        q = float(charges[idx])
        e_ev = np.empty(n_pts, dtype=np.float64)
        for p in range(n_pts):
            res = calc({"coord": xyz_m[p], "numbers": nums, "charge": q})
            e_ev[p] = float(res["energy"])
        if not np.isfinite(e_ev).all():
            return False, None
        rel_kj = (e_ev - e_ev.min()) * EV_TO_KJ
        return True, rel_kj

    # Warm-up passes (>= 15 samples in formal run)
    valid_indices = [i for i in range(n_total) if bool(geom_ok[i])]
    if valid_indices:
        for w in range(max(1, args.warmup)):
            _eval_one(valid_indices[w % len(valid_indices)])

    # Formal timed run + CPU time telemetry for exact energy estimation
    p_self = psutil.Process(os.getpid())
    ct0 = p_self.cpu_times()
    t_wall0 = time.perf_counter()

    ms_list: List[float] = []
    ok_list: List[bool] = []
    spans_list: List[float] = []
    peak_rss_bytes = p_self.memory_info().rss

    for i in range(n_measure):
        t0 = time.perf_counter()
        try:
            ok, rel_kj = _eval_one(i)
        except Exception:
            ok, rel_kj = False, None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ms_list.append(round(dt_ms, 4))
        ok_list.append(bool(ok))
        spans_list.append(round(float(rel_kj.max() - rel_kj.min()), 4) if (ok and rel_kj is not None) else float("nan"))
        cur_rss = p_self.memory_info().rss
        if cur_rss > peak_rss_bytes:
            peak_rss_bytes = cur_rss

    wall_s = max(1e-6, time.perf_counter() - t_wall0)
    ct1 = p_self.cpu_times()
    cpu_s = max(0.0, (ct1.user - ct0.user) + (ct1.system - ct0.system))

    out = {
        "n_measure": n_measure,
        "n_pts": n_pts,
        "warmup": args.warmup,
        "load_s": round(load_s, 4),
        "wall_s": round(wall_s, 6),
        "cpu_s": round(cpu_s, 6),
        "avg_cpu_pct": round(100.0 * cpu_s / wall_s, 2),
        "ru_maxrss_mb": round(_macos_self_maxrss_mb(), 3),
        "psutil_peak_rss_mb": round(peak_rss_bytes / (1024.0 * 1024.0), 3),
        "ms_per_scan": ms_list,
        "ok": ok_list,
        "pred_span_kj": spans_list,
    }
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if "--psutil-monitor" in sys.argv:
    sys.exit(_run_psutil_monitor_mode(sys.argv[1:]))
if "--ext-aimnet2-worker" in sys.argv:
    sys.exit(_run_aimnet2_worker_mode(sys.argv[1:]))


def _run_lightweight_ext_probe_mode(argv: List[str]) -> int:
    """Lightweight isolated RSS/CPU probe for non-PyTorch external baselines
    (MMFF94s, OpenFF_Sage_2.3.0, GFN2_xTB) executed BEFORE importing torch/matplotlib
    so their standalone Peak RSS is NOT inflated by unused PyTorch libraries.
    """
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--isolated-ext-probe", required=True, choices=["MMFF94s", "OpenFF_Sage_2.3.0", "GFN2_xTB"])
    parser.add_argument("--n-probe", type=int, default=12)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    eval_dir = Path(__file__).resolve().parent
    bench_dir = eval_dir.parent
    root_dir = bench_dir.parent
    db_path = root_dir / "THEMol_Torsion_Master" / "THEMol_Torsion_Master.sqlite"
    strat_csv = bench_dir / "01_data_and_cache" / "splits" / "stratified_test_200_dft3d.csv"
    geoms_npz = bench_dir / "05_results_and_figures" / "step6_external_benchmarks" / "cache" / "geoms_dft3d_n200.npz"
    xtb_bin = bench_dir / ".conda_ext" / "bin" / "xtb"

    rows = []
    with strat_csv.open(encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            rows.append({"row_idx": idx, "id": int(r["id"]), "stratum": r["stratum"]})
    by_s: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_s.setdefault(r["stratum"], []).append(r)
    picked: List[Dict[str, Any]] = []
    ri = 0
    while len(picked) < min(args.n_probe, len(rows)):
        for sk in sorted(by_s.keys()):
            if ri < len(by_s[sk]) and len(picked) < args.n_probe:
                picked.append(by_s[sk][ri])
        ri += 1

    t0 = time.perf_counter()
    if args.isolated_ext_probe == "GFN2_xTB":
        pt_sym = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl", 33: "As", 34: "Se", 35: "Br", 53: "I"}
        g = np.load(geoms_npz)
        coords_all, numbers_all, n_atoms_all, charges_all, geom_ok_all = g["coords"], g["numbers"], g["n_atoms"], g["charges"], g["geom_ok"]
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[k] = "2"
        for row in picked[: min(3, len(picked))]:
            gi = row["row_idx"]
            if not bool(geom_ok_all[gi]):
                continue
            na = int(n_atoms_all[gi])
            nums = numbers_all[gi, :na].astype(np.int64)
            q = int(round(float(charges_all[gi])))
            with tempfile.TemporaryDirectory(prefix="xtb_rss_") as td:
                xyz_p = Path(td) / "mol.xyz"
                for p in range(24):
                    lines = [str(na), "rss"]
                    for z, (x, y, zc) in zip(nums.tolist(), coords_all[gi, p, :na, :].tolist()):
                        lines.append(f"{pt_sym.get(int(z), 'X'):2s} {x:14.8f} {y:14.8f} {zc:14.8f}")
                    xyz_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    subprocess.run(
                        [str(xtb_bin), str(xyz_p), "--gfn", "2", "--chrg", str(q), "--sp", "--norestart"],
                        cwd=td, env=env, capture_output=True, text=True, timeout=30,
                    )
    else:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, rdMolTransforms
        RDLogger.DisableLog("rdApp.*")

        def _build_rdkit_mol_pure(chem: Dict[str, Any]) -> Any:
            bt_map = {
                1.0: Chem.rdchem.BondType.SINGLE,
                1.5: Chem.rdchem.BondType.AROMATIC,
                2.0: Chem.rdchem.BondType.DOUBLE,
                3.0: Chem.rdchem.BondType.TRIPLE,
            }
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
                for z, fc in zip(chem["atomic_numbers"], chem["formal_charges"]):
                    a = Chem.Atom(int(z))
                    a.SetFormalCharge(int(fc))
                    rw.AddAtom(a)
                for b in chem["bonds"]:
                    rw.AddBond(int(b[0]), int(b[1]), bt_map.get(float(b[2]), Chem.rdchem.BondType.SINGLE))
                mol = rw.GetMol()
                Chem.SanitizeMol(mol)
            return mol

        rids = [r["id"] for r in picked]
        sql_map: Dict[int, Dict[str, Any]] = {}
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA query_only = ON")
            ph = ",".join("?" for _ in rids)
            for rid, cblob in db.execute(f"SELECT id, chemistry FROM structures WHERE id IN ({ph})", rids):
                sql_map[int(rid)] = json.loads(zlib.decompress(cblob))

        if args.isolated_ext_probe == "MMFF94s":
            angs = np.linspace(-180.0, 180.0, 25)[:-1]
            for i, row in enumerate(picked):
                chem = sql_map[row["id"]]
                ti, tj, tk, tl = [int(v) for v in chem["ordered_torsion"]]
                mol = _build_rdkit_mol_pure(chem)
                ep = AllChem.ETKDGv3()
                ep.randomSeed = 2026 + i
                cid = AllChem.EmbedMolecule(mol, ep)
                if cid < 0:
                    ep.useRandomCoords = True
                    cid = AllChem.EmbedMolecule(mol, ep)
                if cid >= 0 and AllChem.MMFFHasAllMoleculeParams(mol):
                    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
                    if props is not None:
                        AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid).Minimize(maxIts=200)
                        for ang in angs:
                            rdMolTransforms.SetDihedralDeg(mol.GetConformer(cid), ti, tj, tk, tl, float(ang))
                            ffc = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
                            ffc.MMFFAddTorsionConstraint(ti, tj, tk, tl, False, float(ang), float(ang), 1.0e4)
                            ffc.Minimize(maxIts=150)
                            _ = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid).CalcEnergy()
        elif args.isolated_ext_probe == "OpenFF_Sage_2.3.0":
            import openmm
            from openmm import unit
            from openff.toolkit import ForceField, Molecule

            ff = ForceField("openff_unconstrained-2.3.0.offxml")
            cpu_plat = openmm.Platform.getPlatformByName("CPU")
            plat_props = {"Threads": "2"}
            g = np.load(geoms_npz)
            coords_all, n_atoms_all, geom_ok_all = g["coords"], g["n_atoms"], g["geom_ok"]
            for row in picked:
                gi = row["row_idx"]
                if not bool(geom_ok_all[gi]):
                    continue
                na = int(n_atoms_all[gi])
                xyz_nm = coords_all[gi, :, :na, :].astype(np.float64) * 0.1
                rd_mol = _build_rdkit_mol_pure(sql_map[row["id"]])
                off_mol = Molecule.from_rdkit(rd_mol, allow_undefined_stereo=True)
                system = ff.create_openmm_system(off_mol.to_topology())
                integrator = openmm.VerletIntegrator(1.0 * unit.femtosecond)
                ctx = openmm.Context(system, integrator, cpu_plat, plat_props)
                for p in range(24):
                    ctx.setPositions(xyz_nm[p])
                    _ = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
                del ctx, integrator, system

    out = {
        "method": args.isolated_ext_probe,
        "n_probe": len(picked),
        "work_s": round(time.perf_counter() - t0, 4),
        "ru_maxrss_mb": round(_macos_self_maxrss_mb(), 3),
    }
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if "--isolated-ext-probe" in sys.argv:
    sys.exit(_run_lightweight_ext_probe_mode(sys.argv[1:]))


# ==============================================================================
# MAIN PROFILER IMPORTS (runs inside ./THEMol_Torsion_Master/.venv/bin/python3)
# ==============================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms
from torch.profiler import ProfilerActivity, profile

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

EVAL_DIR = Path(__file__).resolve().parent
BENCH_DIR = EVAL_DIR.parent
ROOT_DIR = BENCH_DIR.parent
SRC_MODELS_DIR = BENCH_DIR / "02_src_models_and_training"
V2_SRC_DIR = SRC_MODELS_DIR / "v2_3dlite"
V2_QFH_SRC_DIR = SRC_MODELS_DIR / "v2_3dlite_qfh"
OUT_DIR = BENCH_DIR / "05_results_and_figures" / "resource_profile"

for _p in (SRC_MODELS_DIR, V2_SRC_DIR, V2_QFH_SRC_DIR, EVAL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_feature_cache import (
    ATOM_Z_IDX,
    BOND_ORDER_MAP,
    HYB_MAP,
    PT,
    build_rdkit_mol,
)
from extract_3dlite_cache import extract_single_molecule_3dlite
from heads import SymPhysQFHHeadDynAmp
from model_3dlite import GrappaGPS3DLite
from model_3dlite_qfh import GrappaGPS3DLiteQFHDynAmp
from models import GrappaGPS, LegacyAxisGNN
from train_backbone import CACHE_FILE, collate_indices, load_cache

DB_PATH = ROOT_DIR / "THEMol_Torsion_Master" / "THEMol_Torsion_Master.sqlite"
STRAT200_CSV = BENCH_DIR / "01_data_and_cache" / "splits" / "stratified_test_200_dft3d.csv"
GEOMS_DFT3D_N200 = BENCH_DIR / "05_results_and_figures" / "step6_external_benchmarks" / "cache" / "geoms_dft3d_n200.npz"
CACHE_3DLITE_TEST = BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite" / "cache_3dlite_test_7016.pt"
CONDA_EXT_PY = BENCH_DIR / ".conda_ext" / "bin" / "python3"
CONDA_EXT_XTB = BENCH_DIR / ".conda_ext" / "bin" / "xtb"

STEP5_SUMMARY = BENCH_DIR / "05_results_and_figures" / "step5_v1_final_release" / "final_test_summary.json"
STEP6_SUMMARY = BENCH_DIR / "05_results_and_figures" / "step6_external_benchmarks" / "external_benchmark_summary.json"
V2_TEST_SUMMARY = BENCH_DIR / "05_results_and_figures" / "v2_3dlite" / "v2_final_blind_test_summary.json"
V2_QFH_TEST_SUMMARY = BENCH_DIR / "05_results_and_figures" / "v2_3dlite_qfh" / "v2_qfh_final_summary.json"

CKPT_PATHS = {
    "LegacyAxisGNN": BENCH_DIR / "04_checkpoints" / "V1_2D" / "LegacyAxisGNN_train_full_s42_best.pt",
    "GrappaGPS": BENCH_DIR / "04_checkpoints" / "V1_2D" / "GrappaGPS_train_full_s42_best.pt",
    "SymPhysQFHHeadDynAmp_head": BENCH_DIR / "04_checkpoints" / "V1_QFH_and_Heads" / "head_SymPhysQFHHeadDynAmp_train_full_s42_best.pt",
    "GrappaGPS-3D-Lite": BENCH_DIR / "04_checkpoints" / "V2_3DLite" / "GrappaGPS3DLite_train_full_s42_best.pt",
    "GrappaGPS-3D-Lite-QFH-DynAmp": BENCH_DIR / "04_checkpoints" / "V2_QFH" / "GrappaGPS3DLiteQFH_stageB_s42_best.pt",
}

KCAL_TO_KJ = 4.184
HARTREE_TO_KJ = 2625.4996394798
XTB_ENERGY_RE = re.compile(r"TOTAL ENERGY\s+([-+]?\d+\.\d+)\s+Eh")
PT_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    14: "Si", 15: "P", 16: "S", 17: "Cl", 33: "As", 34: "Se", 35: "Br", 53: "I",
}


# ==============================================================================
# HARDWARE & ENERGY MONITOR (B.6: CodeCarbon offline -> psutil CPU x TDP fallback)
# ==============================================================================
def detect_hardware_specs() -> Dict[str, Any]:
    brand = platform.processor() or "Unknown CPU"
    phys_cores = os.cpu_count() or 2
    logical_cores = os.cpu_count() or 2
    mem_gb = 0.0
    if sys.platform == "darwin":
        try:
            brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            phys_cores = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True).strip())
            logical_cores = int(subprocess.check_output(["sysctl", "-n", "hw.logicalcpu"], text=True).strip())
            mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024.0 ** 3)
        except Exception:
            pass
    # Official Intel ARK TDP lookup for known chips (fallback 15.0 W for U-series mobile)
    tdp_w = 15.0
    if "i5-5350U" in brand or "U CPU" in brand:
        tdp_w = 15.0
    elif "M1" in brand or "M2" in brand or "M3" in brand:
        tdp_w = 20.0
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cpu_brand": brand,
        "physical_cores": phys_cores,
        "logical_cores": logical_cores,
        "ram_gb": round(mem_gb, 2),
        "tdp_watts_nominal": tdp_w,
        "pinned_threads": 2,
    }


class UnifiedEnergyMonitor:
    """Unified energy estimator: tries CodeCarbon (offline=True), smoothly falls back
    to CPU-utilization x chip nominal TDP integration (unified across all methods).
    """

    def __init__(self, hw_specs: Dict[str, Any]) -> None:
        self.hw = hw_specs
        self.tdp_w = float(hw_specs["tdp_watts_nominal"])
        self.phys_cores = max(1, int(hw_specs["physical_cores"]))
        self.backend = "psutil_cpu_tdp_integration"
        self._has_codecarbon = False
        try:
            from codecarbon import OfflineEmissionsTracker  # noqa: F401
            self._has_codecarbon = True
            self.backend = "codecarbon_offline"
        except Exception:
            self._has_codecarbon = False

    def estimate_mj_per_scan(
        self,
        scan_ms: float,
        avg_cpu_pct: Optional[float] = None,
        cpu_total_s: Optional[float] = None,
        wall_s: Optional[float] = None,
    ) -> Dict[str, float]:
        """Compute mJ/scan = P_est (W) * scan_ms (ms), since 1 W * 1 ms = 1 mJ.

        P_est = TDP_W * min(1.0, (cpu_total_s / wall_s) / phys_cores).
        """
        if cpu_total_s is not None and wall_s is not None and wall_s > 0:
            util_cores = cpu_total_s / wall_s
        elif avg_cpu_pct is not None:
            util_cores = avg_cpu_pct / 100.0
        else:
            util_cores = float(min(self.phys_cores, 2))
        util_frac = max(0.05, min(1.0, util_cores / float(self.phys_cores)))
        power_w = self.tdp_w * util_frac
        mj = power_w * float(scan_ms)
        return {
            "energy_mj_per_scan": round(mj, 4),
            "est_power_w": round(power_w, 3),
            "cpu_util_cores": round(util_cores, 3),
            "cpu_util_frac_of_phys": round(util_frac, 4),
        }


# ==============================================================================
# MODEL LOADING WRAPPERS (STRICTLY READ-ONLY)
# ==============================================================================
class V1GrappaWithQFH(nn.Module):
    """Read-only wrapper combining locked V1 GrappaGPS backbone + SymPhysQFHHeadDynAmp."""

    def __init__(self, backbone: GrappaGPS, head: SymPhysQFHHeadDynAmp) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        bb_out = self.backbone(batch)
        z_m = bb_out["z_m"]
        chiral_flag = batch["meta"][:, 1:2]
        angles_rad = batch["angles_rad"]
        return self.head(z_m, chiral_flag, angles_rad)


def load_internal_model(name: str) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load locked 56k seed-42 checkpoint read-only and report exact param & disk footprint."""
    if name == "LegacyAxisGNN":
        p = CKPT_PATHS["LegacyAxisGNN"]
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        model = LegacyAxisGNN(node_dim=32, edge_dim=10, hidden=32, num_layers=2, num_harmonics=6)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        total_p = sum(x.numel() for x in model.parameters())
        active_p = total_p
        disk_mb = p.stat().st_size / (1024.0 * 1024.0)
        return model, {"total_params": total_p, "active_params": active_p, "ckpt_disk_mb": round(disk_mb, 4), "ckpt_paths": [str(p)]}

    if name == "GrappaGPS":
        p = CKPT_PATHS["GrappaGPS"]
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        model = GrappaGPS(node_dim=32, edge_dim=10, hidden=64, dmpnn_layers=3, gps_layers=2, num_heads=4, latent_dim=32, num_harmonics=6, dropout=0.05)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        total_p = sum(x.numel() for x in model.parameters())
        active_p = total_p
        disk_mb = p.stat().st_size / (1024.0 * 1024.0)
        return model, {"total_params": total_p, "active_params": active_p, "ckpt_disk_mb": round(disk_mb, 4), "ckpt_paths": [str(p)]}

    if name == "GrappaGPS+SymPhysQFHHeadDynAmp":
        p_bb = CKPT_PATHS["GrappaGPS"]
        p_hd = CKPT_PATHS["SymPhysQFHHeadDynAmp_head"]
        ckpt_bb = torch.load(p_bb, map_location="cpu", weights_only=True)
        ckpt_hd = torch.load(p_hd, map_location="cpu", weights_only=True)
        bb = GrappaGPS(node_dim=32, edge_dim=10, hidden=64, dmpnn_layers=3, gps_layers=2, num_heads=4, latent_dim=32, num_harmonics=6, dropout=0.05)
        bb.load_state_dict(ckpt_bb["model_state_dict"], strict=True)
        hd = SymPhysQFHHeadDynAmp(latent_dim=32, bottleneck=12)
        hd.load_state_dict(ckpt_hd["model_state_dict"], strict=True)
        model = V1GrappaWithQFH(bb, hd).eval()
        total_p = sum(x.numel() for x in model.parameters())
        # Unused original classical heads in backbone: head_even (198) + head_odd (198) + gate_net (281) = 677
        unused = (
            sum(x.numel() for x in bb.head_even.parameters())
            + sum(x.numel() for x in bb.head_odd.parameters())
            + sum(x.numel() for x in bb.gate_net.parameters())
        )
        active_p = total_p - unused
        disk_mb = (p_bb.stat().st_size + p_hd.stat().st_size) / (1024.0 * 1024.0)
        return model, {"total_params": total_p, "active_params": active_p, "ckpt_disk_mb": round(disk_mb, 4), "ckpt_paths": [str(p_bb), str(p_hd)]}

    if name == "GrappaGPS-3D-Lite":
        p = CKPT_PATHS["GrappaGPS-3D-Lite"]
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        model = GrappaGPS3DLite(
            radar_dim=38, radar_hidden=48, fourier_ch=16, num_harmonics=6, dropout=0.05,
            feat_mean=ckpt["feat_mean"], feat_std=ckpt["feat_std"],
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        total_p = sum(x.numel() for x in model.parameters())
        active_p = total_p
        disk_mb = p.stat().st_size / (1024.0 * 1024.0)
        return model, {"total_params": total_p, "active_params": active_p, "ckpt_disk_mb": round(disk_mb, 4), "ckpt_paths": [str(p)]}

    if name == "GrappaGPS-3D-Lite-QFH-DynAmp":
        p = CKPT_PATHS["GrappaGPS-3D-Lite-QFH-DynAmp"]
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        model = GrappaGPS3DLiteQFHDynAmp(
            feat_mean=ckpt["feat_mean"], feat_std=ckpt["feat_std"], dropout=0.05,
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        total_p = sum(x.numel() for x in model.parameters())
        active_p = model.count_active_params()
        disk_mb = p.stat().st_size / (1024.0 * 1024.0)
        return model, {"total_params": total_p, "active_params": active_p, "ckpt_disk_mb": round(disk_mb, 4), "ckpt_paths": [str(p)]}

    raise ValueError(f"Unknown internal model: {name}")


# ==============================================================================
# DATA LOADING & 2D FEATURIZATION FOR TRUE TRACK B TIMING
# ==============================================================================
def load_stratified_manifest(n_samples: int) -> List[Dict[str, Any]]:
    """Load the exact 200-molecule stratified cohort from Step 6 (read-only)."""
    rows: List[Dict[str, Any]] = []
    with STRAT200_CSV.open(encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            rows.append({
                "row_idx": idx,
                "test_pos": int(r["test_pos"]),
                "cache_idx": int(r["cache_idx"]),
                "id": int(r["id"]),
                "uuid": r["uuid"],
                "group_key": r["group_key"],
                "has_chiral_tag": int(r["has_chiral_tag"]),
                "barrier_quartile": r["barrier_quartile"],
                "true_span_kj": float(r["true_span_kj"]),
                "stratum": r["stratum"],
            })
    if n_samples >= len(rows):
        return rows
    # Balanced stratified pick across the 8 strata (25 each in original order)
    by_stratum: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_stratum.setdefault(r["stratum"], []).append(r)
    strata_keys = sorted(by_stratum.keys())
    picked: List[Dict[str, Any]] = []
    round_i = 0
    while len(picked) < n_samples:
        added = False
        for sk in strata_keys:
            if round_i < len(by_stratum[sk]) and len(picked) < n_samples:
                picked.append(by_stratum[sk][round_i])
                added = True
        if not added:
            break
        round_i += 1
    return picked


def fetch_sql_chem_readonly(record_ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    """Read structures.chemistry strictly read-only from SQLite."""
    out: Dict[int, Dict[str, Any]] = {}
    id_list = [int(x) for x in record_ids]
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        for s in range(0, len(id_list), 500):
            batch = id_list[s : s + 500]
            ph = ",".join("?" for _ in batch)
            sql = f"SELECT id, chemistry FROM structures WHERE id IN ({ph})"
            for rid, cblob in db.execute(sql, batch):
                out[int(rid)] = json.loads(zlib.decompress(cblob))
    return out


def featurize_2d_single_molecule(
    chem: Dict[str, Any],
    angles_rad: np.ndarray,
    need_spd: bool = True,
) -> Dict[str, torch.Tensor]:
    """Exact online 2D graph featurization from SMILES/chem JSON matching build_feature_cache.py.
    Used in Track B so internal 2D-to-PES timing honestly includes RDKit graph construction!
    """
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
    spd = np.clip(np.rint(dist_mat), 0, 8).astype(np.int64)
    hop_to_axis = np.minimum(spd[:, tj], spd[:, tk]).clip(0, 6).astype(np.int64)

    adj: List[List[int]] = [[] for _ in range(n)]
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (u == tj and v == tk) or (u == tk and v == tj):
            continue
        adj[u].append(v)
        adj[v].append(u)

    def bfs_reach(start: int) -> set:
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

    x = np.zeros((n, 32), dtype=np.float32)
    side_id = np.full(n, 2, dtype=np.int64)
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

    src, dst, e_feat = [], [], []
    bond_lookup: Dict[Tuple[int, int], List[float]] = {}
    adj_pairs = {(ti, tj), (tj, ti), (tk, tl), (tl, tk)}
    cen_pairs = {(tj, tk), (tk, tj)}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        ef = [0.0] * 10
        ef[BOND_ORDER_MAP.get(bo, 0)] = 1.0
        ef[4] = 1.0 if b.GetIsConjugated() else 0.0
        ef[5] = 1.0 if b.IsInRing() else 0.0
        ef[6] = 1.0 if b.GetStereo() != Chem.rdchem.BondStereo.STEREONONE else 0.0
        ef[7] = 1.0 if (u, v) in cen_pairs else 0.0
        ef[8] = 1.0 if (u, v) in adj_pairs else 0.0
        ef[9] = 1.0 if (side_id[u] == side_id[v] and side_id[u] in (0, 1)) else 0.0
        src.extend([u, v])
        dst.extend([v, u])
        e_feat.extend([ef, ef])
        bond_lookup[(u, v)] = ef
        bond_lookup[(v, u)] = ef

    tb = np.zeros((3, 10), dtype=np.float32)
    for bi, pair in enumerate(((ti, tj), (tj, tk), (tk, tl))):
        if pair in bond_lookup:
            tb[bi] = bond_lookup[pair]

    has_chiral = 1.0 if any(int(c) != 0 for c in chiral_tags) else 0.0
    total_q = float(chem.get("charge", 0.0)) / 2.0

    return {
        "x": torch.from_numpy(x),
        "edge_index": torch.tensor([src, dst], dtype=torch.long),
        "edge_attr": torch.tensor(e_feat, dtype=torch.float32),
        "side_id": torch.from_numpy(side_id),
        "hop_to_axis": torch.from_numpy(hop_to_axis),
        "batch_idx": torch.zeros(n, dtype=torch.long),
        "node_local_idx": torch.arange(n, dtype=torch.long),
        "node_counts": torch.tensor([n], dtype=torch.long),
        "spd_padded": torch.from_numpy(spd).unsqueeze(0) if need_spd else torch.empty((0,), dtype=torch.long),
        "pad_mask": torch.ones((1, n), dtype=torch.bool) if need_spd else torch.empty((0,), dtype=torch.bool),
        "torsion_global": torch.tensor([[ti, tj, tk, tl]], dtype=torch.long),
        "torsion_bonds": torch.from_numpy(tb).unsqueeze(0),
        "angles_rad": torch.from_numpy(angles_rad.astype(np.float32)).unsqueeze(0),
        "meta": torch.tensor([[total_q, has_chiral]], dtype=torch.float32),
    }


def collate_with_3dlite(
    cache: Dict[str, torch.Tensor],
    indices: np.ndarray,
    radar_map: Dict[int, Tuple[torch.Tensor, int]],
    need_spd: bool = True,
    override_angles_rad: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    batch = collate_indices(cache, indices, need_spd=need_spd)
    if override_angles_rad is not None:
        batch["angles_rad"] = override_angles_rad.expand(len(indices), -1).contiguous()
    m_pts = batch["angles_rad"].shape[1]
    radars = []
    svals = []
    for g in indices.tolist():
        r, sv = radar_map[int(g)]
        if r.shape[0] == m_pts:
            radars.append(r)
        else:
            # Interpolate/tile only when used for Track A synthetic shape checks; Track B extracts exact M-pt radar
            idx_lin = torch.linspace(0, r.shape[0] - 1, m_pts).long()
            radars.append(r[idx_lin])
        svals.append(sv)
    batch["radar_3d"] = torch.stack(radars, dim=0).float()
    batch["split_valid"] = torch.tensor(svals, dtype=torch.long)
    return batch


def build_3dlite_radar_lookup() -> Dict[int, Tuple[torch.Tensor, int]]:
    d = torch.load(CACHE_3DLITE_TEST, map_location="cpu", weights_only=True)
    c_idx = d["cache_indices"].numpy().tolist()
    rad = d["radar_3d"]
    sv = d["split_valid"].numpy().tolist()
    return {int(g): (rad[i].float(), int(sv[i])) for i, g in enumerate(c_idx)}


# ==============================================================================
# B.1 FLOPS / MACS AUDIT (torch.profiler with_flops=True + Exact Analytical)
# ==============================================================================
def profile_model_flops_and_macs(
    model_name: str,
    model: nn.Module,
    sample_batches: List[Dict[str, torch.Tensor]],
) -> Dict[str, Any]:
    """Measure per-scan FLOPs & MACs via BOTH:
      (1) torch.profiler.profile(..., with_flops=True)
      (2) Exact hook-based Linear + Attention + Fourier einsum + Complex64 QFH statevector counter.
    """
    model.eval()
    n_eval = len(sample_batches)

    # 1. PyTorch built-in profiler FLOPs
    with torch.no_grad():
        for b in sample_batches[: min(5, n_eval)]:
            _ = model(b)
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
            for b in sample_batches:
                _ = model(b)
    prof_total_flops = sum(int(e.flops) for e in prof.key_averages() if getattr(e, "flops", 0))
    prof_flops_per_scan = prof_total_flops / max(1, n_eval)

    # 2. Exact hook counter for Linear layers + analytical additions (MHA, Fourier einsum, QFH complex gates)
    lin_macs = [0]

    def _lin_hook(mod: nn.Linear, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        n_rows = int(inp[0].numel() // mod.in_features)
        lin_macs[0] += n_rows * int(mod.in_features) * int(mod.out_features)

    hooks = [m.register_forward_hook(_lin_hook) for m in model.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for b in sample_batches:
            _ = model(b)
    for h in hooks:
        h.remove()

    # Analytical non-Linear ops per scan (attention Q@K^T + Attn@V, Fourier basis & einsums, QFH 4-qubit complex ops)
    extra_flops_total = 0
    qfh_flops_total = 0
    has_gps = any(isinstance(m, GrappaGPS) for m in model.modules())
    has_qfh = any(isinstance(m, SymPhysQFHHeadDynAmp) for m in model.modules())
    has_3dlite = any(isinstance(m, GrappaGPS3DLite) for m in model.modules())

    for b in sample_batches:
        n_nodes = int(b["node_counts"][0].item())
        n_pts = int(b["angles_rad"].shape[1])
        # Fourier basis synthesis: 12 * M MACs -> 24 * M FLOPs
        extra_flops_total += 2 * 12 * n_pts
        if has_gps:
            # 2 GPS layers, 4 heads, head_dim=16: Q@K^T (4 * N^2 * 16 MACs) + Attn@V (4 * N^2 * 16 MACs) = 256 * N^2 FLOPs per layer
            extra_flops_total += 2 * (2 * 2 * 4 * (n_nodes ** 2) * 16)
        if has_3dlite:
            # cos/sin projection einsum: 2 * (6 * M * 16) MACs + k=1..11 residual projection & recon: 4 * (11 * M) MACs
            extra_flops_total += 2 * (2 * 6 * n_pts * 16 + 4 * 11 * n_pts)
        if has_qfh:
            # Vectorized SymPhysQFHHeadDynAmp over 2*M angles (f(phi) and f(-phi)), state dim = 16 complex64:
            # Block 0 (P=1): 4 RY (each 4 real muls + 2 adds per 16 amps -> 6*16) + 4 RZ (complex mul = 6*16)
            # Data L1 (P=2M): 1 phase mul per 16 amps -> 6*16*(2M)
            # Block 1 (P=2M): 4 RY (6*16*2M) + 4 RZ (6*16*2M)
            # Data L2 (P=2M): 6*16*(2M)
            # Block 2 (P=2M): 4 RZ (6*16*2M) + 4 RY (6*16*2M)
            # Measurement probs (real^2 + imag^2 + mul + sum): 4*16*(2M)
            p2 = 2 * n_pts
            qf = (
                (4 + 4) * 6 * 16 * 1
                + (1 + 4 + 4 + 1 + 4 + 4) * 6 * 16 * p2
                + 4 * 16 * p2
            )
            qfh_flops_total += qf
            extra_flops_total += qf

    exact_total_flops_per_scan = (2 * lin_macs[0] + extra_flops_total) / max(1, n_eval)
    exact_macs_per_scan = exact_total_flops_per_scan / 2.0
    qfh_flops_per_scan = qfh_flops_total / max(1, n_eval)

    return {
        "n_molecules_averaged": n_eval,
        "mean_num_atoms": round(float(np.mean([int(b["node_counts"][0].item()) for b in sample_batches])), 2),
        "profiler_flops_per_scan": round(prof_flops_per_scan, 1),
        "exact_flops_per_scan": round(exact_total_flops_per_scan, 1),
        "exact_macs_per_scan": round(exact_macs_per_scan, 1),
        "exact_mflops_per_scan": round(exact_total_flops_per_scan / 1e6, 4),
        "exact_mmacs_per_scan": round(exact_macs_per_scan / 1e6, 4),
        "qfh_circuit_flops_per_scan": round(qfh_flops_per_scan, 1),
        "qfh_circuit_flops_share_pct": round(100.0 * qfh_flops_per_scan / max(1.0, exact_total_flops_per_scan), 2),
    }


# ==============================================================================
# B.2 QUANTUM CIRCUIT RESOURCE STATIC AUDIT
# ==============================================================================
def audit_quantum_circuit_resources(
    v1_qfh_model: V1GrappaWithQFH,
    v2_qfh_model: GrappaGPS3DLiteQFHDynAmp,
) -> Dict[str, Any]:
    """Programmatically introspect SymPhysQFHHeadDynAmp inside V1-QFH and V2-QFH."""

    def _inspect_qfh(head: SymPhysQFHHeadDynAmp, parent_name: str) -> Dict[str, Any]:
        n_qubits = int(head.z_signs_t.shape[0])
        state_dim = int(head.z_signs_t.shape[1])
        assert state_dim == (1 << n_qubits)

        # Infer exact gate counts from buffers & angle_net output shape
        rot_out_dim = int(head.angle_net[-1].out_features)  # 24 = 3 blocks * 4 qubits * 2 (RY, RZ)
        n_blocks = rot_out_dim // (n_qubits * 2)
        n_param_ry = n_blocks * n_qubits
        n_param_rz = n_blocks * n_qubits
        n_param_1q = n_param_ry + n_param_rz

        # Data reuploading layers: z_sum_l1 (q0,q1,q2) and z_sum_l2 (q1,q2,q3)
        n_reupload_layers = 2
        n_data_rz_l1 = 3  # {q0, q1, q2}
        n_data_rz_l2 = 3  # {q1, q2, q3}
        n_data_rz_total = n_data_rz_l1 + n_data_rz_l2

        # Ring CNOT entanglers: 3 ring layers (after Block 0, after Block 1, before Block 2)
        n_cnot_rings = 3
        cnots_per_ring = n_qubits  # (0->1, 1->2, 2->3, 3->0)
        n_cnot_total = n_cnot_rings * cnots_per_ring

        # Exact circuit depth:
        # Gate-level sequential depth: each ring CNOT cascade on 4 qubits has depth 4;
        #   Block 0 (RY=1, RZ=1, RingCNOT=4) + DataL1 (1) + Block 1 (RY=1, RZ=1, RingCNOT=4)
        #   + DataL2 (1) + RingCNOT(4) + Block 2 (RZ=1, RY=1) = 20
        # Layer-grouped depth (counting each ring-CNOT block as 1 entangling layer): 11
        depth_gate_level = (2 + 4) + 1 + (2 + 4) + 1 + (4 + 2)
        depth_layer_grouped = (2 + 1) + 1 + (2 + 1) + 1 + (1 + 2)

        qfh_params = sum(p.numel() for p in head.parameters())
        return {
            "model": parent_name,
            "head_class": type(head).__name__,
            "head_trainable_params": qfh_params,
            "n_qubits": n_qubits,
            "statevector_dim_2_pow_nq": state_dim,
            "statevector_bytes_per_angle_complex64": state_dim * 8,
            "n_reuploading_layers": n_reupload_layers,
            "n_variational_blocks": n_blocks,
            "generator_frequency_upper_bound": n_data_rz_total,
            "max_fourier_harmonic_kmax": 5,
            "n_param_rotation_gates": n_param_1q,
            "n_param_ry_gates": n_param_ry,
            "n_param_rz_gates": n_param_rz,
            "n_data_encoding_rz_gates": n_data_rz_total,
            "n_two_qubit_cnot_gates": n_cnot_total,
            "n_cnot_ring_layers": n_cnot_rings,
            "total_quantum_gates_per_eval": n_param_1q + n_data_rz_total + n_cnot_total,
            "circuit_depth_gate_level": depth_gate_level,
            "circuit_depth_layer_grouped": depth_layer_grouped,
            "observable": "O = (1/4) sum_{q=0}^{3} Z_q (bounded in [-1, 1])",
            "chiral_symmetrization": "Evaluates f(phi) and f(-phi) sharing Block 0 (2*M statevectors)",
        }

    return {
        "GrappaGPS+SymPhysQFHHeadDynAmp": _inspect_qfh(v1_qfh_model.head, "GrappaGPS+SymPhysQFHHeadDynAmp"),
        "GrappaGPS-3D-Lite-QFH-DynAmp": _inspect_qfh(v2_qfh_model.qfh_head, "GrappaGPS-3D-Lite-QFH-DynAmp"),
    }


# ==============================================================================
# ROBUST LATENCY & FAILURE STATS HELPER (A.4)
# ==============================================================================
def summarize_timings(
    ms_list: Sequence[float],
    ok_list: Sequence[bool],
    span_anomaly_list: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Compute P50, Mean ± SD, P95, Failure Rate (%), and Effective Mean Latency (Total_Time / Valid_Scans)."""
    arr = np.asarray(ms_list, dtype=np.float64)
    ok = np.asarray(ok_list, dtype=bool)
    n_total = len(arr)
    n_hard_ok = int(ok.sum())
    if span_anomaly_list is not None:
        anom = np.asarray(span_anomaly_list, dtype=bool)
        clean_ok = ok & (~anom)
        n_anom = int((ok & anom).sum())
    else:
        clean_ok = ok
        n_anom = 0

    n_valid_clean = int(clean_ok.sum())
    hard_fail_pct = 100.0 * (n_total - n_hard_ok) / max(1, n_total)
    total_fail_pct = 100.0 * (n_total - n_valid_clean) / max(1, n_total)

    valid_arr = arr[ok] if n_hard_ok > 0 else arr
    total_time_ms = float(np.nansum(arr))
    eff_mean_hard_ms = total_time_ms / max(1, n_hard_ok) if n_hard_ok > 0 else float("nan")
    eff_mean_clean_ms = total_time_ms / max(1, n_valid_clean) if n_valid_clean > 0 else float("nan")

    return {
        "n_attempted": n_total,
        "n_hard_valid": n_hard_ok,
        "n_span_anomaly": n_anom,
        "n_clean_valid": n_valid_clean,
        "hard_failure_rate_pct": round(hard_fail_pct, 2),
        "total_failure_rate_pct": round(total_fail_pct, 2),
        "p50_ms": round(float(np.nanmedian(valid_arr)), 4),
        "mean_ms": round(float(np.nanmean(valid_arr)), 4),
        "std_ms": round(float(np.nanstd(valid_arr)), 4),
        "p95_ms": round(float(np.nanpercentile(valid_arr, 95)), 4),
        "effective_mean_ms_hard": round(eff_mean_hard_ms, 4),
        "effective_mean_ms_clean": round(eff_mean_clean_ms, 4),
        "total_time_s": round(total_time_ms / 1000.0, 4),
    }


# ==============================================================================
# EXTERNAL BASELINE RUNNERS (MMFF94s, OpenFF Sage 2.3.0, AIMNet2, GFN2-xTB)
# ==============================================================================
def run_mmff94s_track_a(
    manifest: List[Dict[str, Any]],
    sql_map: Dict[int, Dict[str, Any]],
    dft_geoms: Dict[str, np.ndarray],
    warmup: int,
) -> Dict[str, Any]:
    """Track A: pure 24-pt MMFF94s single-point evaluation on exact DFT 3D geometries."""
    coords_all = dft_geoms["coords"]
    n_atoms_all = dft_geoms["n_atoms"]
    geom_ok_all = dft_geoms["geom_ok"]

    def _eval_one(row: Dict[str, Any]) -> Tuple[bool, float]:
        ridx = row["row_idx"]
        if not bool(geom_ok_all[ridx]):
            return False, float("nan")
        chem = sql_map[row["id"]]
        na = int(n_atoms_all[ridx])
        xyz_m = coords_all[ridx, :, :na, :].astype(np.float64)
        mol = build_rdkit_mol(chem)
        if not AllChem.MMFFHasAllMoleculeParams(mol):
            return False, float("nan")
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        if props is None:
            return False, float("nan")
        n_pts = xyz_m.shape[0]
        e_kcal = np.empty(n_pts, dtype=np.float64)
        for p in range(n_pts):
            conf = Chem.Conformer(na)
            for a_i in range(na):
                conf.SetAtomPosition(a_i, (float(xyz_m[p, a_i, 0]), float(xyz_m[p, a_i, 1]), float(xyz_m[p, a_i, 2])))
            mol.RemoveAllConformers()
            cid = mol.AddConformer(conf, assignId=True)
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            e_kcal[p] = float(ff.CalcEnergy())
        if not np.isfinite(e_kcal).all():
            return False, float("nan")
        rel_kj = (e_kcal - e_kcal.min()) * KCAL_TO_KJ
        return True, float(rel_kj.max() - rel_kj.min())

    for w in range(warmup):
        try:
            _eval_one(manifest[w % len(manifest)])
        except Exception:
            pass

    ms_list, ok_list, spans = [], [], []
    for row in manifest:
        t0 = time.perf_counter()
        try:
            ok, sp = _eval_one(row)
        except Exception:
            ok, sp = False, float("nan")
        ms_list.append((time.perf_counter() - t0) * 1000.0)
        ok_list.append(ok)
        spans.append(sp)
    return {"ms": ms_list, "ok": ok_list, "pred_span_kj": spans}


def run_mmff94s_drive_for_grid(
    manifest: List[Dict[str, Any]],
    sql_map: Dict[int, Dict[str, Any]],
    angles_deg_per_mol: np.ndarray,
    warmup: int,
    save_coords: bool = True,
) -> Dict[str, Any]:
    """Track B / Resolution Scaling: 2D->ETKDGv3 + M-pt constrained MMFF94s dihedral drive."""
    n_mol = len(manifest)
    n_pts = int(angles_deg_per_mol.shape[1])
    max_atoms = max(len(sql_map[r["id"]]["atomic_numbers"]) for r in manifest)

    coords = np.zeros((n_mol, n_pts, max_atoms, 3), dtype=np.float32) if save_coords else None
    numbers = np.zeros((n_mol, max_atoms), dtype=np.int16) if save_coords else None
    n_atoms_arr = np.zeros(n_mol, dtype=np.int16) if save_coords else None
    charges_arr = np.zeros(n_mol, dtype=np.float32) if save_coords else None

    def _drive_one(i: int, store: bool) -> Tuple[bool, float]:
        row = manifest[i]
        chem = sql_map[row["id"]]
        angs = angles_deg_per_mol[i].astype(np.float64)
        ti, tj, tk, tl = [int(v) for v in chem["ordered_torsion"]]
        mol = build_rdkit_mol(chem)
        na = mol.GetNumAtoms()
        if store and save_coords:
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
            return False, float("nan")
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        if props is None:
            return False, float("nan")
        ff0 = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
        ff0.Minimize(maxIts=200)

        order = np.argsort(angs)
        e_kcal = np.empty(n_pts, dtype=np.float64)
        conf_xyz = np.empty((n_pts, na, 3), dtype=np.float32) if (store and save_coords) else None
        for idx_pt in order:
            target_ang = float(angs[idx_pt])
            rdMolTransforms.SetDihedralDeg(mol.GetConformer(cid), ti, tj, tk, tl, target_ang)
            ff_con = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            ff_con.MMFFAddTorsionConstraint(ti, tj, tk, tl, False, target_ang, target_ang, 1.0e4)
            ff_con.Minimize(maxIts=150)
            ff_eval = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            e_kcal[idx_pt] = float(ff_eval.CalcEnergy())
            if store and save_coords:
                conf_xyz[idx_pt] = np.asarray(mol.GetConformer(cid).GetPositions(), dtype=np.float32)
        if not np.isfinite(e_kcal).all():
            return False, float("nan")
        if store and save_coords:
            coords[i, :, :na, :] = conf_xyz
        rel_kj = (e_kcal - e_kcal.min()) * KCAL_TO_KJ
        return True, float(rel_kj.max() - rel_kj.min())

    for w in range(warmup):
        try:
            _drive_one(w % n_mol, store=False)
        except Exception:
            pass

    ms_list, ok_list, anom_list, spans = [], [], [], []
    for i in range(n_mol):
        t0 = time.perf_counter()
        try:
            ok, sp = _drive_one(i, store=True)
        except Exception:
            ok, sp = False, float("nan")
        ms_list.append((time.perf_counter() - t0) * 1000.0)
        ok_list.append(ok)
        spans.append(sp)
        true_span = manifest[i]["true_span_kj"]
        anom_list.append(bool(ok and ((sp > 200.0) or (sp > 3.0 * max(1.0, true_span)))))

    out: Dict[str, Any] = {"ms": ms_list, "ok": ok_list, "span_anomaly": anom_list, "pred_span_kj": spans}
    if save_coords:
        out["geom_npz_dict"] = {
            "coords": coords,
            "numbers": numbers,
            "n_atoms": n_atoms_arr,
            "charges": charges_arr,
            "geom_ok": np.asarray(ok_list, dtype=bool),
        }
    return out


def run_openff_sage_eval(
    manifest: List[Dict[str, Any]],
    sql_map: Dict[int, Dict[str, Any]],
    geom_dict: Dict[str, np.ndarray],
    warmup: int,
    use_row_idx: bool = True,
) -> Dict[str, Any]:
    """Evaluate OpenFF Sage 2.3.0 (2-thread OpenMM CPU) on given M-point 3D geometries."""
    import openmm
    from openmm import unit
    from openff.toolkit import ForceField, Molecule

    ff = ForceField("openff_unconstrained-2.3.0.offxml")
    cpu_plat = openmm.Platform.getPlatformByName("CPU")
    plat_props = {"Threads": "2"}

    coords_all = geom_dict["coords"]
    n_atoms_all = geom_dict["n_atoms"]
    geom_ok_all = geom_dict["geom_ok"]
    n_pts = int(coords_all.shape[1])

    def _eval_one(i: int) -> Tuple[bool, float]:
        row = manifest[i]
        g_i = row["row_idx"] if use_row_idx else i
        if not bool(geom_ok_all[g_i]):
            return False, float("nan")
        chem = sql_map[row["id"]]
        na = int(n_atoms_all[g_i])
        xyz_nm = coords_all[g_i, :, :na, :].astype(np.float64) * 0.1
        rd_mol = build_rdkit_mol(chem)
        off_mol = Molecule.from_rdkit(rd_mol, allow_undefined_stereo=True)
        system = ff.create_openmm_system(off_mol.to_topology())
        integrator = openmm.VerletIntegrator(1.0 * unit.femtosecond)
        ctx = openmm.Context(system, integrator, cpu_plat, plat_props)
        e_kj = np.empty(n_pts, dtype=np.float64)
        for p in range(n_pts):
            ctx.setPositions(xyz_nm[p])
            e_kj[p] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        del ctx, integrator, system
        if not np.isfinite(e_kj).all():
            return False, float("nan")
        rel_kj = e_kj - e_kj.min()
        return True, float(rel_kj.max() - rel_kj.min())

    for w in range(warmup):
        try:
            _eval_one(w % len(manifest))
        except Exception:
            pass

    ms_list, ok_list, anom_list, spans = [], [], [], []
    for i in range(len(manifest)):
        t0 = time.perf_counter()
        try:
            ok, sp = _eval_one(i)
        except Exception:
            ok, sp = False, float("nan")
        ms_list.append((time.perf_counter() - t0) * 1000.0)
        ok_list.append(ok)
        spans.append(sp)
        true_span = manifest[i]["true_span_kj"]
        anom_list.append(bool(ok and ((sp > 200.0) or (sp > 3.0 * max(1.0, true_span)))))
    return {"ms": ms_list, "ok": ok_list, "span_anomaly": anom_list, "pred_span_kj": spans}


def run_aimnet2_via_conda_ext(
    geom_dict: Dict[str, np.ndarray],
    warmup: int,
    measure_n: int,
    monitor_rss: bool = True,
) -> Dict[str, Any]:
    """Invoke AIMNet2 inside isolated .conda_ext wrapped by 5 ms psutil monitor."""
    with tempfile.TemporaryDirectory(prefix="prof_aimnet2_") as td:
        td_p = Path(td)
        geom_npz = td_p / "geoms.npz"
        worker_json = td_p / "aimnet2_out.json"
        mon_json = td_p / "mon_out.json"
        np.savez_compressed(geom_npz, **geom_dict)
        worker_cmd = [
            str(CONDA_EXT_PY), "-B", str(Path(__file__).resolve()),
            "--ext-aimnet2-worker",
            "--geom-npz", str(geom_npz),
            "--out-json", str(worker_json),
            "--warmup", str(warmup),
            "--measure-n", str(measure_n),
        ]
        if monitor_rss:
            mon_cmd = [
                str(CONDA_EXT_PY), "-B", str(Path(__file__).resolve()),
                "--psutil-monitor",
                "--cmd-json", json.dumps(worker_cmd),
                "--out-json", str(mon_json),
                "--poll-ms", "5.0",
            ]
            proc = subprocess.run(mon_cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"AIMNet2 monitor failed: {proc.stderr[-500:]}")
            mon = json.loads(mon_json.read_text(encoding="utf-8"))
        else:
            proc = subprocess.run(worker_cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"AIMNet2 worker failed: {proc.stderr[-500:]}")
            mon = {}
        res = json.loads(worker_json.read_text(encoding="utf-8"))
        res["monitor"] = mon
        return res


def _write_xyz(path: Path, numbers: np.ndarray, coords: np.ndarray) -> None:
    lines = [str(len(numbers)), "prof"]
    for z, (x, y, zc) in zip(numbers.tolist(), coords.tolist()):
        sym = PT_SYM.get(int(z), "X")
        lines.append(f"{sym:2s} {x:14.8f} {y:14.8f} {zc:14.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_gfn2_xtb_profile(
    manifest_sub: List[Dict[str, Any]],
    geom_dict: Dict[str, np.ndarray],
    warmup_sp_calls: int = 15,
    use_row_idx: bool = True,
) -> Dict[str, Any]:
    """Profile GFN2-xTB (xtb 6.7.1, 2 threads) with 15 single-point warm-up calls."""
    coords_all = geom_dict["coords"]
    numbers_all = geom_dict["numbers"]
    n_atoms_all = geom_dict["n_atoms"]
    charges_all = geom_dict["charges"]
    geom_ok_all = geom_dict["geom_ok"]
    n_pts = int(coords_all.shape[1])

    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = "2"

    # Warm-up: 15 single-point xtb calls on the first valid molecule (primes dylibs/OpenMP)
    first_gi = None
    for i, row in enumerate(manifest_sub):
        gi = row["row_idx"] if use_row_idx else i
        if bool(geom_ok_all[gi]):
            first_gi = gi
            break
    if first_gi is not None:
        na = int(n_atoms_all[first_gi])
        nums = numbers_all[first_gi, :na].astype(np.int64)
        q = int(round(float(charges_all[first_gi])))
        with tempfile.TemporaryDirectory(prefix="xtb_wu_") as td:
            xyz_p = Path(td) / "mol.xyz"
            for w in range(warmup_sp_calls):
                _write_xyz(xyz_p, nums, coords_all[first_gi, w % n_pts, :na, :].astype(np.float64))
                subprocess.run(
                    [str(CONDA_EXT_XTB), str(xyz_p), "--gfn", "2", "--chrg", str(q), "--sp", "--norestart"],
                    cwd=td, env=env, capture_output=True, text=True, timeout=30,
                )

    ms_list, ok_list, anom_list, spans = [], [], [], []
    for i, row in enumerate(manifest_sub):
        gi = row["row_idx"] if use_row_idx else i
        if not bool(geom_ok_all[gi]):
            ms_list.append(0.0)
            ok_list.append(False)
            anom_list.append(False)
            spans.append(float("nan"))
            continue
        na = int(n_atoms_all[gi])
        nums = numbers_all[gi, :na].astype(np.int64)
        xyz_m = coords_all[gi, :, :na, :].astype(np.float64)
        q = int(round(float(charges_all[gi])))

        t0 = time.perf_counter()
        e_eh = np.empty(n_pts, dtype=np.float64)
        all_ok = True
        with tempfile.TemporaryDirectory(prefix="xtb_prof_") as td:
            xyz_p = Path(td) / "mol.xyz"
            for p in range(n_pts):
                _write_xyz(xyz_p, nums, xyz_m[p])
                try:
                    proc = subprocess.run(
                        [str(CONDA_EXT_XTB), str(xyz_p), "--gfn", "2", "--chrg", str(q), "--sp", "--norestart"],
                        cwd=td, env=env, capture_output=True, text=True, timeout=30,
                    )
                    m = XTB_ENERGY_RE.search(proc.stdout)
                    if proc.returncode != 0 or m is None:
                        all_ok = False
                        break
                    e_eh[p] = float(m.group(1))
                except Exception:
                    all_ok = False
                    break
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ms_list.append(dt_ms)
        if all_ok and np.isfinite(e_eh).all():
            rel_kj = (e_eh - e_eh.min()) * HARTREE_TO_KJ
            sp = float(rel_kj.max() - rel_kj.min())
            ok_list.append(True)
            spans.append(sp)
            true_span = row["true_span_kj"]
            anom_list.append(bool((sp > 200.0) or (sp > 3.0 * max(1.0, true_span))))
        else:
            ok_list.append(False)
            spans.append(float("nan"))
            anom_list.append(False)
    return {"ms": ms_list, "ok": ok_list, "span_anomaly": anom_list, "pred_span_kj": spans}


# ==============================================================================
# B.3 ISOLATED PEAK RSS & CPU/ENERGY PROBE (PER-METHOD FRESH SUBPROCESS)
# ==============================================================================
def _run_isolated_probe_subcommand(argv: List[str]) -> int:
    """Runs inside a fresh .venv subprocess monitored by 5 ms psutil parent.
    Loads ONLY the requested method and executes representative scans so Peak RSS
    and CPU utilization are 100% isolated from other models.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--isolated-probe", required=True)
    parser.add_argument("--n-probe", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    method = args.isolated_probe
    n_probe = max(2, args.n_probe)
    manifest = load_stratified_manifest(n_probe)
    c_idxs = np.array([r["cache_idx"] for r in manifest], dtype=np.int64)
    rids = [r["id"] for r in manifest]

    t_work0 = time.perf_counter()
    if method in (
        "LegacyAxisGNN",
        "GrappaGPS",
        "GrappaGPS+SymPhysQFHHeadDynAmp",
        "GrappaGPS-3D-Lite",
        "GrappaGPS-3D-Lite-QFH-DynAmp",
    ):
        model, _ = load_internal_model(method)
        need_spd = method != "LegacyAxisGNN"
        need_3d = method in ("GrappaGPS-3D-Lite", "GrappaGPS-3D-Lite-QFH-DynAmp")
        sql_map = fetch_sql_chem_readonly(rids)
        angles_24 = np.linspace(-math.pi, math.pi, 25)[:-1].astype(np.float32)
        with torch.no_grad():
            for row in manifest:
                chem = sql_map[row["id"]]
                b = featurize_2d_single_molecule(chem, angles_24, need_spd=need_spd)
                if need_3d:
                    r3d, _, sv, _, _ = extract_single_molecule_3dlite(chem, angles_24, verify_dihedral=False)
                    b["radar_3d"] = torch.from_numpy(r3d).unsqueeze(0).float()
                    b["split_valid"] = torch.tensor([sv], dtype=torch.long)
                _ = model(b)
    elif method == "MMFF94s":
        sql_map = fetch_sql_chem_readonly(rids)
        angs = np.tile(np.linspace(-180.0, 180.0, 25)[:-1], (len(manifest), 1))
        _ = run_mmff94s_drive_for_grid(manifest, sql_map, angs, warmup=2, save_coords=False)
    elif method == "OpenFF_Sage_2.3.0":
        sql_map = fetch_sql_chem_readonly(rids)
        dft_geoms = {k: v for k, v in np.load(GEOMS_DFT3D_N200).items()}
        _ = run_openff_sage_eval(manifest, sql_map, dft_geoms, warmup=2, use_row_idx=True)
    elif method == "GFN2_xTB":
        dft_geoms = {k: v for k, v in np.load(GEOMS_DFT3D_N200).items()}
        _ = run_gfn2_xtb_profile(manifest[: min(3, len(manifest))], dft_geoms, warmup_sp_calls=2, use_row_idx=True)
    else:
        raise ValueError(f"Unknown probe method: {method}")

    work_s = time.perf_counter() - t_work0
    out = {
        "method": method,
        "n_probe": n_probe,
        "work_s": round(work_s, 4),
        "ru_maxrss_mb": round(_macos_self_maxrss_mb(), 3),
    }
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if "--isolated-probe" in sys.argv:
    sys.exit(_run_isolated_probe_subcommand(sys.argv[1:]))


def measure_isolated_rss_and_cpu(method: str, n_probe: int = 12) -> Dict[str, Any]:
    """Launch method in an isolated fresh subprocess wrapped by 5 ms psutil monitor."""
    with tempfile.TemporaryDirectory(prefix=f"rss_{method}_") as td:
        td_p = Path(td)
        probe_json = td_p / "probe.json"
        mon_json = td_p / "mon.json"
        if method in ("MMFF94s", "OpenFF_Sage_2.3.0", "GFN2_xTB"):
            flag = "--isolated-ext-probe"
        else:
            flag = "--isolated-probe"
        target_cmd = [
            sys.executable, "-B", str(Path(__file__).resolve()),
            flag, method,
            "--n-probe", str(n_probe),
            "--out-json", str(probe_json),
        ]
        mon_cmd = [
            str(CONDA_EXT_PY), "-B", str(Path(__file__).resolve()),
            "--psutil-monitor",
            "--cmd-json", json.dumps(target_cmd),
            "--out-json", str(mon_json),
            "--poll-ms", "5.0",
        ]
        proc = subprocess.run(mon_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Isolated RSS probe failed for {method}: {proc.stderr[-600:]}")
        mon = json.loads(mon_json.read_text(encoding="utf-8"))
        prb = json.loads(probe_json.read_text(encoding="utf-8"))
        return {
            "peak_rss_mb_psutil": mon["peak_rss_mb"],
            "mean_rss_mb_psutil": mon["mean_rss_mb"],
            "ru_maxrss_mb_macos": prb["ru_maxrss_mb"],
            "peak_rss_mb": round(max(mon["peak_rss_mb"], prb["ru_maxrss_mb"]), 2),
            "avg_cpu_pct": mon["avg_cpu_pct"],
            "cpu_total_s": mon["cpu_total_s"],
            "wall_s": mon["wall_s"],
            "n_pids_tracked": mon["n_pids_tracked"],
            "n_rss_samples": mon["n_rss_samples"],
        }


# ==============================================================================
# INTERNAL MODEL TRACK A, TRACK B & BATCH THROUGHPUT BENCHMARKS
# ==============================================================================
def profile_internal_track_a(
    model_name: str,
    model: nn.Module,
    single_batches: List[Dict[str, torch.Tensor]],
    warmup: int,
) -> Dict[str, Any]:
    """Track A: Pure 24-pt NN forward evaluation (BS=1 serial latency)."""
    model.eval()
    n = len(single_batches)
    with torch.no_grad():
        for w in range(warmup):
            _ = model(single_batches[w % n])
        ms_list: List[float] = []
        ok_list: List[bool] = []
        for b in single_batches:
            t0 = time.perf_counter()
            out = model(b)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok = bool(torch.isfinite(out["pred_raw"]).all().item())
            ms_list.append(dt_ms)
            ok_list.append(ok)
    return {"ms": ms_list, "ok": ok_list}


def profile_internal_track_b(
    model_name: str,
    model: nn.Module,
    manifest: List[Dict[str, Any]],
    sql_map: Dict[int, Dict[str, Any]],
    angles_rad_all: np.ndarray,
    warmup: int,
) -> Dict[str, Any]:
    """Track B: Full 2D-to-PES pipeline from SMILES/chem JSON -> featurization [+ 3D-Lite] -> NN."""
    model.eval()
    need_spd = model_name != "LegacyAxisGNN"
    need_3d = model_name in ("GrappaGPS-3D-Lite", "GrappaGPS-3D-Lite-QFH-DynAmp")
    n = len(manifest)

    def _run_one(i: int) -> Tuple[bool, float, float, float]:
        chem = sql_map[manifest[i]["id"]]
        angs = angles_rad_all[i]
        t0 = time.perf_counter()
        b = featurize_2d_single_molecule(chem, angs, need_spd=need_spd)
        t_2d = (time.perf_counter() - t0) * 1000.0

        t_3d = 0.0
        if need_3d:
            t1 = time.perf_counter()
            r3d, _, sv, _, _ = extract_single_molecule_3dlite(chem, angs, verify_dihedral=False)
            b["radar_3d"] = torch.from_numpy(r3d).unsqueeze(0).float()
            b["split_valid"] = torch.tensor([sv], dtype=torch.long)
            t_3d = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        with torch.no_grad():
            out = model(b)
        t_nn = (time.perf_counter() - t2) * 1000.0
        ok = bool(torch.isfinite(out["pred_raw"]).all().item())
        return ok, t_2d, t_3d, t_nn

    for w in range(warmup):
        _run_one(w % n)

    ms_total, ms_2d, ms_3d, ms_nn, ok_list = [], [], [], [], []
    for i in range(n):
        ok, t2d, t3d, tnn = _run_one(i)
        ms_total.append(t2d + t3d + tnn)
        ms_2d.append(t2d)
        ms_3d.append(t3d)
        ms_nn.append(tnn)
        ok_list.append(ok)

    return {
        "ms": ms_total,
        "ok": ok_list,
        "breakdown_p50_ms": {
            "featurize_2d_ms": round(float(np.median(ms_2d)), 4),
            "extract_3dlite_ms": round(float(np.median(ms_3d)), 4),
            "nn_forward_ms": round(float(np.median(ms_nn)), 4),
        },
        "breakdown_mean_ms": {
            "featurize_2d_ms": round(float(np.mean(ms_2d)), 4),
            "extract_3dlite_ms": round(float(np.mean(ms_3d)), 4),
            "nn_forward_ms": round(float(np.mean(ms_nn)), 4),
        },
    }


def profile_batch_throughput(
    model_name: str,
    model: nn.Module,
    cache: Dict[str, torch.Tensor],
    cache_indices: np.ndarray,
    radar_map: Dict[int, Tuple[torch.Tensor, int]],
    batch_sizes: Sequence[int] = (1, 8, 16, 32, 64),
    warmup_steps: int = 15,
) -> Dict[str, Any]:
    """B.5: Measure batch throughput (Scans/s) and speedup vs BS=1 across BS={1,8,16,32,64}."""
    model.eval()
    need_spd = model_name != "LegacyAxisGNN"
    need_3d = model_name in ("GrappaGPS-3D-Lite", "GrappaGPS-3D-Lite-QFH-DynAmp")

    # Tile indices if dry-run has fewer samples than max batch size
    max_bs = max(batch_sizes)
    if len(cache_indices) < max_bs:
        reps = (max_bs // len(cache_indices)) + 1
        pool_idx = np.tile(cache_indices, reps)
    else:
        pool_idx = cache_indices

    res_by_bs: Dict[str, Any] = {}
    bs1_tps = None
    for bs in batch_sizes:
        # Pre-collate batches covering at least max(len(pool_idx), 128) scans (without collation overhead)
        n_batches = max(3, len(pool_idx) // bs)
        batches = []
        for bi in range(n_batches):
            sl = pool_idx[(bi * bs) % len(pool_idx) : (bi * bs) % len(pool_idx) + bs]
            if len(sl) < bs:
                sl = np.concatenate([sl, pool_idx[: bs - len(sl)]])
            if need_3d:
                batches.append(collate_with_3dlite(cache, sl, radar_map, need_spd=need_spd))
            else:
                batches.append(collate_indices(cache, sl, need_spd=need_spd))

        with torch.no_grad():
            for w in range(warmup_steps):
                _ = model(batches[w % len(batches)])

            # Run enough full sweeps for stable timing (>= 0.15s or >= 200 scans)
            n_scans_done = 0
            t0 = time.perf_counter()
            while n_scans_done < max(200, bs * 4) or (time.perf_counter() - t0) < 0.15:
                for b in batches:
                    _ = model(b)
                    n_scans_done += bs
            elapsed_s = time.perf_counter() - t0

        tps = n_scans_done / elapsed_s
        ms_per_scan = 1000.0 / tps
        if bs == 1:
            bs1_tps = tps
        speedup = tps / bs1_tps if bs1_tps else 1.0
        res_by_bs[str(bs)] = {
            "batch_size": bs,
            "scans_per_sec": round(tps, 2),
            "ms_per_scan": round(ms_per_scan, 4),
            "speedup_vs_bs1": round(speedup, 3),
            "n_scans_timed": n_scans_done,
        }
    return res_by_bs


# ==============================================================================
# B.1 ANGULAR RESOLUTION SCALING EXPERIMENT: M in {12, 24, 36, 72}
# ==============================================================================
def run_resolution_scaling_experiment(
    manifest_res: List[Dict[str, Any]],
    sql_map: Dict[int, Dict[str, Any]],
    models_dict: Dict[str, nn.Module],
    resolutions: Sequence[int] = (12, 24, 36, 72),
    warmup: int = 15,
) -> Dict[str, Any]:
    """Measure per-scan latency as a function of grid resolution M in {12, 24, 36, 72}.

    Demonstrates O(1) resolution invariance of our 2D-to-PES & 3D-Lite models vs O(M)
    linear scaling of MMFF94s, OpenFF Sage 2.3.0, and AIMNet2.
    """
    n_res = len(manifest_res)
    out: Dict[str, Any] = {
        "n_molecules": n_res,
        "resolutions": list(resolutions),
        "track_a_pure_eval_p50_ms": {},
        "track_b_e2e_p50_ms": {},
        "track_b_e2e_mean_ms": {},
    }

    internal_names = list(models_dict.keys())
    all_methods = internal_names + ["MMFF94s", "OpenFF_Sage_2.3.0", "AIMNet2_wB97M_D3"]
    for m in all_methods:
        out["track_a_pure_eval_p50_ms"][m] = {}
        out["track_b_e2e_p50_ms"][m] = {}
        out["track_b_e2e_mean_ms"][m] = {}

    # Pre-featurize 2D graphs once for Track A internal pure-eval scaling
    angles_dummy = np.linspace(-math.pi, math.pi, 25)[:-1].astype(np.float32)
    base_2d_spd = [featurize_2d_single_molecule(sql_map[r["id"]], angles_dummy, need_spd=True) for r in manifest_res]
    base_2d_nospd = [featurize_2d_single_molecule(sql_map[r["id"]], angles_dummy, need_spd=False) for r in manifest_res]

    for M in resolutions:
        m_key = str(M)
        angs_deg_1d = np.linspace(-180.0, 180.0, M + 1)[:-1].astype(np.float64)
        angs_rad_1d = np.deg2rad(angs_deg_1d).astype(np.float32)
        angs_deg_mat = np.tile(angs_deg_1d, (n_res, 1))
        angs_rad_mat = np.tile(angs_rad_1d, (n_res, 1))
        angs_rad_t = torch.from_numpy(angs_rad_1d).unsqueeze(0)

        print(f"  [ResScaling M={M:2d}] n={n_res} molecules...", flush=True)

        # 1. Internal models (Track A pure NN + Track B full 2D-to-PES)
        # Pre-extract M-point 3D-Lite radar once for Track A of V2/V2-QFH
        radars_m = []
        svals_m = []
        for r in manifest_res:
            r3d, _, sv, _, _ = extract_single_molecule_3dlite(sql_map[r["id"]], angs_rad_1d, verify_dihedral=False)
            radars_m.append(torch.from_numpy(r3d).unsqueeze(0).float())
            svals_m.append(torch.tensor([sv], dtype=torch.long))

        for mname, model in models_dict.items():
            need_spd = mname != "LegacyAxisGNN"
            need_3d = mname in ("GrappaGPS-3D-Lite", "GrappaGPS-3D-Lite-QFH-DynAmp")
            # Track A: pure NN eval at resolution M
            batches_m = []
            for i in range(n_res):
                b = dict(base_2d_spd[i] if need_spd else base_2d_nospd[i])
                b["angles_rad"] = angs_rad_t
                if need_3d:
                    b["radar_3d"] = radars_m[i]
                    b["split_valid"] = svals_m[i]
                batches_m.append(b)
            ta = profile_internal_track_a(mname, model, batches_m, warmup=min(warmup, n_res))
            out["track_a_pure_eval_p50_ms"][mname][m_key] = round(float(np.median(ta["ms"])), 4)

            # Track B: full E2E at resolution M
            tb = profile_internal_track_b(mname, model, manifest_res, sql_map, angs_rad_mat, warmup=min(warmup, n_res))
            out["track_b_e2e_p50_ms"][mname][m_key] = round(float(np.median(tb["ms"])), 4)
            out["track_b_e2e_mean_ms"][mname][m_key] = round(float(np.mean(tb["ms"])), 4)

        # 2. External MMFF94s Drive at resolution M (also produces M-point 3D geoms for OpenFF & AIMNet2)
        mmff_m = run_mmff94s_drive_for_grid(manifest_res, sql_map, angs_deg_mat, warmup=min(5, n_res), save_coords=True)
        mmff_drive_ms = np.asarray(mmff_m["ms"], dtype=np.float64)
        out["track_b_e2e_p50_ms"]["MMFF94s"][m_key] = round(float(np.median(mmff_drive_ms)), 3)
        out["track_b_e2e_mean_ms"]["MMFF94s"][m_key] = round(float(np.mean(mmff_drive_ms)), 3)

        # Track A MMFF94s pure SP on those M-pt geometries
        gdict_m = mmff_m["geom_npz_dict"]
        mmff_sp_ms = []
        for i in range(n_res):
            if not bool(gdict_m["geom_ok"][i]):
                continue
            chem = sql_map[manifest_res[i]["id"]]
            na = int(gdict_m["n_atoms"][i])
            xyz_m = gdict_m["coords"][i, :, :na, :].astype(np.float64)
            t0 = time.perf_counter()
            mol = build_rdkit_mol(chem)
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
            for p in range(M):
                conf = Chem.Conformer(na)
                for a_i in range(na):
                    conf.SetAtomPosition(a_i, (float(xyz_m[p, a_i, 0]), float(xyz_m[p, a_i, 1]), float(xyz_m[p, a_i, 2])))
                mol.RemoveAllConformers()
                cid = mol.AddConformer(conf, assignId=True)
                _ = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid).CalcEnergy()
            mmff_sp_ms.append((time.perf_counter() - t0) * 1000.0)
        out["track_a_pure_eval_p50_ms"]["MMFF94s"][m_key] = round(float(np.median(mmff_sp_ms)) if mmff_sp_ms else float("nan"), 3)

        # 3. OpenFF Sage 2.3.0 at resolution M
        off_m = run_openff_sage_eval(manifest_res, sql_map, gdict_m, warmup=min(5, n_res), use_row_idx=False)
        off_sp_ms = np.asarray(off_m["ms"], dtype=np.float64)
        off_e2e_ms = mmff_drive_ms + off_sp_ms
        out["track_a_pure_eval_p50_ms"]["OpenFF_Sage_2.3.0"][m_key] = round(float(np.median(off_sp_ms)), 3)
        out["track_b_e2e_p50_ms"]["OpenFF_Sage_2.3.0"][m_key] = round(float(np.median(off_e2e_ms)), 3)
        out["track_b_e2e_mean_ms"]["OpenFF_Sage_2.3.0"][m_key] = round(float(np.mean(off_e2e_ms)), 3)

        # 4. AIMNet2 at resolution M (isolated .conda_ext worker)
        aim_m = run_aimnet2_via_conda_ext(gdict_m, warmup=min(5, n_res), measure_n=n_res, monitor_rss=False)
        aim_sp_ms = np.asarray(aim_m["ms_per_scan"], dtype=np.float64)
        aim_e2e_ms = mmff_drive_ms + aim_sp_ms
        out["track_a_pure_eval_p50_ms"]["AIMNet2_wB97M_D3"][m_key] = round(float(np.median(aim_sp_ms)), 3)
        out["track_b_e2e_p50_ms"]["AIMNet2_wB97M_D3"][m_key] = round(float(np.median(aim_e2e_ms)), 3)
        out["track_b_e2e_mean_ms"]["AIMNet2_wB97M_D3"][m_key] = round(float(np.mean(aim_e2e_ms)), 3)

    # Compute 72/12 scaling factor for every method
    out["scaling_ratio_72_over_12_track_b"] = {}
    out["scaling_ratio_72_over_12_track_a"] = {}
    for m in all_methods:
        v12_b = out["track_b_e2e_p50_ms"][m].get("12", float("nan"))
        v72_b = out["track_b_e2e_p50_ms"][m].get("72", float("nan"))
        out["scaling_ratio_72_over_12_track_b"][m] = round(v72_b / max(1e-6, v12_b), 2) if (np.isfinite(v12_b) and np.isfinite(v72_b)) else None
        v12_a = out["track_a_pure_eval_p50_ms"][m].get("12", float("nan"))
        v72_a = out["track_a_pure_eval_p50_ms"][m].get("72", float("nan"))
        out["scaling_ratio_72_over_12_track_a"][m] = round(v72_a / max(1e-6, v12_a), 2) if (np.isfinite(v12_a) and np.isfinite(v72_a)) else None
    return out


# ==============================================================================
# AUTO-LINK FROZEN ACCURACY METRICS (FOR PARAMETER EFFICIENCY & PARETO PLOTS)
# ==============================================================================
def load_frozen_accuracy_reference() -> Dict[str, Dict[str, Optional[float]]]:
    """Read frozen test-set MAE (n=7,016 and n=200) directly from existing release JSONs."""
    acc: Dict[str, Dict[str, Optional[float]]] = {}
    try:
        s5 = json.loads(STEP5_SUMMARY.read_text(encoding="utf-8"))
        s6 = json.loads(STEP6_SUMMARY.read_text(encoding="utf-8"))
        v2 = json.loads(V2_TEST_SUMMARY.read_text(encoding="utf-8"))
        qfh = json.loads(V2_QFH_TEST_SUMMARY.read_text(encoding="utf-8"))

        p6_pri = s6["part6b_primary_dft_single_point"]["models"]
        p6_sec = s6["part6b_secondary_mmff_drive"]["models"]

        v2_n200_single = None
        for r in v2["step6_leaderboard"]["track_a_internal"]:
            if r["key"] == "V2_GrappaGPS3DLite_Single":
                v2_n200_single = float(r["all_metrics"]["curve_MAE"])

        v2_qfh_n200_single = None
        for r in qfh["step6_n200"]["leaderboard_rows"]:
            m_lbl = r.get("method", r.get("name", ""))
            if "V2.0-QFH" in m_lbl and "Mean" in m_lbl:
                v2_qfh_n200_single = float(r["all_curve_MAE"])

        acc["LegacyAxisGNN"] = {
            "test_7016_mae": float(s5["backbones"]["LegacyAxisGNN"]["train_full"]["curve_MAE_mean"]),
            "n200_track_a_mae": float(p6_pri["LegacyAxisGNN"]["curve_MAE_mean"]),
            "n200_track_b_mae": float(p6_pri["LegacyAxisGNN"]["curve_MAE_mean"]),
        }
        acc["GrappaGPS"] = {
            "test_7016_mae": float(s5["backbones"]["GrappaGPS"]["train_full"]["curve_MAE_mean"]),
            "n200_track_a_mae": float(p6_pri["GrappaGPS"]["curve_MAE_mean"]),
            "n200_track_b_mae": float(p6_pri["GrappaGPS"]["curve_MAE_mean"]),
        }
        acc["GrappaGPS+SymPhysQFHHeadDynAmp"] = {
            "test_7016_mae": float(s5["heads_56k"]["SymPhysQFHHeadDynAmp"]["curve_MAE_mean"]),
            "n200_track_a_mae": float(p6_pri["SymPhysQFHHeadDynAmp"]["curve_MAE_mean"]),
            "n200_track_b_mae": float(p6_pri["SymPhysQFHHeadDynAmp"]["curve_MAE_mean"]),
        }
        acc["GrappaGPS-3D-Lite"] = {
            "test_7016_mae": float(v2["v2_full"]["mean_std"]["curve_MAE"]),
            "n200_track_a_mae": v2_n200_single,
            "n200_track_b_mae": v2_n200_single,
        }
        acc["GrappaGPS-3D-Lite-QFH-DynAmp"] = {
            "test_7016_mae": float(qfh["blind_test_7016"]["v2_qfh"]["mean_std"]["curve_MAE"]),
            "n200_track_a_mae": v2_qfh_n200_single,
            "n200_track_b_mae": v2_qfh_n200_single,
        }
        acc["MMFF94s"] = {
            "test_7016_mae": None,
            "n200_track_a_mae": float(p6_pri["MMFF94s_DFT3D"]["curve_MAE_mean"]),
            "n200_track_b_mae": float(p6_sec["MMFF94s_Drive"]["all_samples"]["curve_MAE"]),
            "n200_track_b_clean_mae": float(p6_sec["MMFF94s_Drive"]["clash_filtered"]["curve_MAE"]),
        }
        acc["OpenFF_Sage_2.3.0"] = {
            "test_7016_mae": None,
            "n200_track_a_mae": float(p6_pri["OpenFF_Sage_2.3.0"]["curve_MAE_mean"]),
            "n200_track_b_mae": float(p6_sec["OpenFF_Sage_2.3.0_Drive"]["all_samples"]["curve_MAE"]),
            "n200_track_b_clean_mae": float(p6_sec["OpenFF_Sage_2.3.0_Drive"]["clash_filtered"]["curve_MAE"]),
        }
        acc["AIMNet2_wB97M_D3"] = {
            "test_7016_mae": None,
            "n200_track_a_mae": float(p6_pri["AIMNet2_wB97M_D3"]["curve_MAE_mean"]),
            "n200_track_b_mae": float(p6_sec["AIMNet2_Drive"]["all_samples"]["curve_MAE"]),
            "n200_track_b_clean_mae": float(p6_sec["AIMNet2_Drive"]["clash_filtered"]["curve_MAE"]),
        }
        acc["GFN2_xTB"] = {
            "test_7016_mae": None,
            "n200_track_a_mae": float(p6_pri["GFN2_xTB"]["curve_MAE_mean"]),
            "n200_track_b_mae": None,
        }
    except Exception as exc:
        print(f"[WARN] Partial accuracy reference load: {exc}", flush=True)
    return acc


# ==============================================================================
# PUBLICATION FIGURES (300 DPI PDF + PNG) & LATEX TABLES
# ==============================================================================
DISPLAY_LABELS = {
    "LegacyAxisGNN": "LegacyAxisGNN (2D)",
    "GrappaGPS": "GrappaGPS (V1, 2D)",
    "GrappaGPS+SymPhysQFHHeadDynAmp": "V1 + QFH-DynAmp (2D)",
    "GrappaGPS-3D-Lite": "GrappaGPS-3D-Lite (V2.0)",
    "GrappaGPS-3D-Lite-QFH-DynAmp": "V2.0-QFH-DynAmp",
    "MMFF94s": "MMFF94s",
    "OpenFF_Sage_2.3.0": "OpenFF Sage 2.3.0",
    "AIMNet2_wB97M_D3": "AIMNet2 (wB97M-D3)",
    "GFN2_xTB": "GFN2-xTB",
}

PALETTE = {
    "LegacyAxisGNN": "#7F7F7F",
    "GrappaGPS": "#0072B2",
    "GrappaGPS+SymPhysQFHHeadDynAmp": "#56B4E9",
    "GrappaGPS-3D-Lite": "#009E73",
    "GrappaGPS-3D-Lite-QFH-DynAmp": "#D55E00",
    "MMFF94s": "#E69F00",
    "OpenFF_Sage_2.3.0": "#CC79A7",
    "AIMNet2_wB97M_D3": "#8C564B",
    "GFN2_xTB": "#333333",
}


def _set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def generate_fig1_resolution_scaling(res_data: Dict[str, Any], out_dir: Path) -> None:
    """Fig 1: Angular resolution scaling M in {12, 24, 36, 72} (O(1) vs O(M))."""
    _set_pub_style()
    Ms = res_data["resolutions"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    plot_order = [
        ("LegacyAxisGNN", "o", "-"),
        ("GrappaGPS", "s", "-"),
        ("GrappaGPS+SymPhysQFHHeadDynAmp", "^", "--"),
        ("GrappaGPS-3D-Lite", "D", "-"),
        ("GrappaGPS-3D-Lite-QFH-DynAmp", "*", "-"),
        ("MMFF94s", "v", ":"),
        ("OpenFF_Sage_2.3.0", "P", "-."),
        ("AIMNet2_wB97M_D3", "X", "-."),
    ]

    for ax, key_map, title in (
        (ax1, "track_a_pure_eval_p50_ms", "(a) Track A: Pure Curve / Single-Point Eval"),
        (ax2, "track_b_e2e_p50_ms", "(b) Track B: End-to-End 2D-to-PES Pipeline"),
    ):
        for mname, marker, ls in plot_order:
            vals = [res_data[key_map][mname].get(str(M), np.nan) for M in Ms]
            if not np.isfinite(vals).any():
                continue
            ratio = vals[-1] / max(1e-6, vals[0]) if (np.isfinite(vals[0]) and np.isfinite(vals[-1])) else np.nan
            lbl = f"{DISPLAY_LABELS[mname]} ({ratio:.1f}x)" if np.isfinite(ratio) else DISPLAY_LABELS[mname]
            lw = 2.1 if "3D-Lite" in mname else 1.5
            msz = 8.0 if marker == "*" else 5.5
            ax.plot(Ms, vals, marker=marker, ls=ls, lw=lw, ms=msz, color=PALETTE[mname], label=lbl)

        ax.set_yscale("log")
        ax.set_xticks(Ms)
        ax.set_xlabel("Angular Grid Resolution $M$ (points / torsion scan)")
        ax.set_ylabel("Median Latency per Scan (ms, log scale)")
        ax.set_title(title)
        ax.grid(True, which="major", ls="--", alpha=0.28)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.08),
        ncol=4, fontsize=8.0, frameon=True, framealpha=0.92, edgecolor="#CCCCCC",
    )
    fig.suptitle(
        f"Resolution Scaling ($M \\in \\{{12, 24, 36, 72\\}}$, $n={res_data['n_molecules']}$, 2-Thread CPU): "
        r"$\mathcal{O}(1)$ Direct PES Models vs $\mathcal{O}(M)$ Pointwise Evaluators",
        fontsize=10.8, y=1.01,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.98])
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig1_resolution_scaling.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig2_batch_and_memory(
    batch_data: Dict[str, Any],
    summary_rows: List[Dict[str, Any]],
    out_dir: Path,
) -> None:
    """Fig 2: (a) Batch throughput scaling BS=1..64 vs external ceilings; (b) Isolated Peak RSS (MB)."""
    _set_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    bs_list = [1, 8, 16, 32, 64]
    markers = {
        "LegacyAxisGNN": "o",
        "GrappaGPS": "s",
        "GrappaGPS+SymPhysQFHHeadDynAmp": "^",
        "GrappaGPS-3D-Lite": "D",
        "GrappaGPS-3D-Lite-QFH-DynAmp": "*",
    }
    for mname, mk in markers.items():
        if mname not in batch_data:
            continue
        tps = [batch_data[mname][str(bs)]["scans_per_sec"] for bs in bs_list]
        sp64 = batch_data[mname]["64"]["speedup_vs_bs1"]
        ax1.plot(
            bs_list, tps, marker=mk, lw=2.0, ms=(8.5 if mk == "*" else 5.8),
            color=PALETTE[mname], label=f"{DISPLAY_LABELS[mname]} ({sp64:.1f}x @ BS64)",
        )

    # External serial throughput ceilings (Track B E2E P50)
    ext_ceilings = []
    for r in summary_rows:
        if r["category"] != "Internal" and r["track_b_p50_ms"] and np.isfinite(r["track_b_p50_ms"]):
            ext_ceilings.append((r["method"], 1000.0 / float(r["track_b_p50_ms"])))
    for mname, tps_ext in ext_ceilings:
        ax1.hlines(tps_ext, xmin=1, xmax=64, ls="--", lw=1.2, color=PALETTE.get(mname, "#555555"), alpha=0.85)
        ax1.text(65.5, tps_ext, f"{DISPLAY_LABELS[mname]} ({tps_ext:.2f}/s)", va="center", ha="left", fontsize=7.2, color=PALETTE.get(mname, "#444444"))

    ax1.set_yscale("log")
    ax1.set_xticks(bs_list)
    ax1.set_xlim(0, 98)
    ax1.set_xlabel("Batch Size (Scans / Forward Pass)")
    ax1.set_ylabel("Throughput (Scans / second, log scale)")
    ax1.set_title("(a) Batched NN Throughput Scaling vs External Serial Ceilings")
    ax1.grid(True, which="major", ls="--", alpha=0.28)
    ax1.legend(fontsize=7.4, loc="center left", bbox_to_anchor=(0.01, 0.52), frameon=True, framealpha=0.90, edgecolor="#CCCCCC")

    # Panel (b): Isolated Peak RSS (MB) horizontal bar chart
    names_lbl = [DISPLAY_LABELS[r["method"]] for r in summary_rows]
    rss_vals = [float(r["peak_rss_mb"]) for r in summary_rows]
    bar_cols = [PALETTE.get(r["method"], "#666666") for r in summary_rows]
    y_pos = np.arange(len(summary_rows))
    bars = ax2.barh(y_pos, rss_vals, color=bar_cols, edgecolor="#222222", lw=0.6, alpha=0.88)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names_lbl, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Isolated Peak Physical Memory — Peak RSS (MB, 5 ms psutil + macOS ru_maxrss)")
    ax2.set_title("(b) Standalone Peak RSS Memory Footprint (2-Thread CPU)")
    ax2.grid(True, axis="x", ls="--", alpha=0.28)
    for bar, v in zip(bars, rss_vals):
        ax2.text(v + max(rss_vals) * 0.015, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f} MB", va="center", fontsize=7.8)
    ax2.set_xlim(0, max(rss_vals) * 1.22)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig2_batch_throughput_memory.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig3_pareto_efficiency(summary_rows: List[Dict[str, Any]], out_dir: Path) -> None:
    """Fig 3: Accuracy (MAE) vs Track B End-to-End Latency (ms/scan) & Energy (mJ/scan)."""
    _set_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Non-overlapping annotation offsets (dx, dy in points)
    off_b_lat = {
        "LegacyAxisGNN": (6, 10),
        "GrappaGPS": (-35, -24),
        "GrappaGPS+SymPhysQFHHeadDynAmp": (10, 14),
        "GrappaGPS-3D-Lite": (-108, -24),
        "GrappaGPS-3D-Lite-QFH-DynAmp": (14, 10),
        "MMFF94s": (-92, -4),
        "OpenFF_Sage_2.3.0": (10, 0),
        "AIMNet2_wB97M_D3": (10, 0),
    }
    off_b_eng = {
        "LegacyAxisGNN": (6, 10),
        "GrappaGPS": (-35, -24),
        "GrappaGPS+SymPhysQFHHeadDynAmp": (10, 14),
        "GrappaGPS-3D-Lite": (-118, -24),
        "GrappaGPS-3D-Lite-QFH-DynAmp": (14, 10),
        "MMFF94s": (-112, -4),
        "OpenFF_Sage_2.3.0": (10, 0),
        "AIMNet2_wB97M_D3": (10, 0),
    }
    off_a = {
        "MMFF94s": (10, 4),
        "OpenFF_Sage_2.3.0": (10, 4),
        "AIMNet2_wB97M_D3": (10, -2),
        "GFN2_xTB": (-100, 14),
    }
    arrow_kw = dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=4)

    pts_lat, pts_eng = [], []
    for r in summary_rows:
        mname = r["method"]
        mae_b = r.get("n200_track_b_mae")
        lat_b = r.get("track_b_p50_ms")
        eng_b = r.get("track_b_energy_mj_p50")
        col = PALETTE.get(mname, "#444444")
        mk = "*" if "QFH" in mname else ("D" if "3D-Lite" in mname else ("o" if r["category"] == "Internal" else "s"))
        sz = 140 if mk == "*" else 78
        dx_l, dy_l = off_b_lat.get(mname, (7, 5))
        dx_e, dy_e = off_b_eng.get(mname, (7, 5))

        if mae_b is not None and lat_b is not None and np.isfinite(mae_b) and np.isfinite(lat_b):
            ax1.scatter(lat_b, mae_b, marker=mk, s=sz, color=col, edgecolor="#111111", lw=0.7, zorder=4)
            ax1.annotate(
                f"{DISPLAY_LABELS[mname]} ({mae_b:.2f})", (lat_b, mae_b),
                textcoords="offset points", xytext=(dx_l, dy_l), fontsize=7.0, arrowprops=arrow_kw,
            )
            pts_lat.append((lat_b, mae_b))

        if mae_b is not None and eng_b is not None and np.isfinite(mae_b) and np.isfinite(eng_b):
            ax2.scatter(eng_b, mae_b, marker=mk, s=sz, color=col, edgecolor="#111111", lw=0.7, zorder=4)
            ax2.annotate(
                f"{DISPLAY_LABELS[mname]} ({eng_b:.0f} mJ)", (eng_b, mae_b),
                textcoords="offset points", xytext=(dx_e, dy_e), fontsize=7.0, arrowprops=arrow_kw,
            )
            pts_eng.append((eng_b, mae_b))

        # Hollow marker for External Oracle-DFT-3D Track A reference
        if r["category"] != "Internal":
            mae_a = r.get("n200_track_a_mae")
            lat_a = r.get("track_a_p50_ms")
            eng_a = r.get("track_a_energy_mj_p50")
            dx_a, dy_a = off_a.get(mname, (7, -10))
            if mae_a is not None and lat_a is not None and np.isfinite(mae_a) and np.isfinite(lat_a):
                ax1.scatter(lat_a, mae_a, marker="^", s=68, facecolors="none", edgecolors=col, lw=1.4, zorder=3)
                ax1.annotate(
                    f"{DISPLAY_LABELS[mname]} [DFT-3D] ({mae_a:.2f})", (lat_a, mae_a),
                    textcoords="offset points", xytext=(dx_a, dy_a), fontsize=6.8, color="#444444", arrowprops=arrow_kw,
                )
            if mae_a is not None and eng_a is not None and np.isfinite(mae_a) and np.isfinite(eng_a):
                ax2.scatter(eng_a, mae_a, marker="^", s=68, facecolors="none", edgecolors=col, lw=1.4, zorder=3)
                ax2.annotate(
                    f"{DISPLAY_LABELS[mname]} [DFT-3D]", (eng_a, mae_a),
                    textcoords="offset points", xytext=(dx_a, dy_a), fontsize=6.8, color="#444444", arrowprops=arrow_kw,
                )

    for ax, pts in ((ax1, pts_lat), (ax2, pts_eng)):
        pts_s = sorted(pts, key=lambda t: t[0])
        front = []
        best_y = float("inf")
        for x, y in pts_s:
            if y < best_y:
                front.append((x, y))
                best_y = y
        if len(front) >= 2:
            fx, fy = zip(*front)
            ax.plot(fx, fy, ls="--", lw=1.5, color="#111111", alpha=0.65, zorder=2, label="2D-to-PES Pareto Frontier")
            ax.legend(fontsize=8.0, loc="upper left")
        ax.set_ylim(1.6, 25.8)

    ax1.set_xscale("log")
    ax1.set_xlabel("End-to-End 2D-to-PES Latency — Median P50 (ms / scan, log scale)")
    ax1.set_ylabel("Torsion PES Full-Curve MAE (kJ/mol, $n=200$)")
    ax1.set_title("(a) Accuracy vs End-to-End Latency (Solid: 2D-to-PES; Hollow: Oracle DFT-3D)")
    ax1.grid(True, which="major", ls="--", alpha=0.28)

    ax2.set_xscale("log")
    ax2.set_xlabel("Estimated Energy per Scan (mJ / scan, log scale)")
    ax2.set_ylabel("Torsion PES Full-Curve MAE (kJ/mol, $n=200$)")
    ax2.set_title("(b) Accuracy vs Energy Consumption per Scan (2-Thread CPU)")
    ax2.grid(True, which="major", ls="--", alpha=0.28)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_pareto_efficiency.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_publication_latex(
    summary_rows: List[Dict[str, Any]],
    q_audit: Dict[str, Any],
    res_data: Dict[str, Any],
    hw_specs: Dict[str, Any],
    energy_backend: str,
    n_main: int,
    n_xtb: int,
) -> str:
    """Generate publication-ready booktabs LaTeX tables."""
    eb_tex = energy_backend.replace("_", "\\_")
    lines = [
        "% Auto-generated by benchmark_70k/03_src_benchmarks_and_eval/profile_computational_resources.py",
        "% Requires \\usepackage{booktabs}",
        "",
        "% ===========================================================================",
        "% Table R1: Multi-Dimensional Computational Resource & Efficiency Benchmark",
        "% ===========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{Computational resource footprint and inference efficiency on 2-thread CPU "
            f"({hw_specs['cpu_brand']}, nominal TDP {hw_specs['tdp_watts_nominal']:.0f}\\,W, "
            f"$n={n_main}$ stratified benchmark cohort; GFN2-xTB evaluated on $n={n_xtb}$ stratified subset). "
            f"Track A measures pure 24-point evaluation; Track B measures full end-to-end 2D-to-PES latency "
            f"(including featurization / conformer generation). Eff.\\ Mean = Total Time / Clean Valid Scans. "
            f"Peak RSS measured via isolated 5\\,ms \\texttt{{psutil}} recursive child polling and macOS \\texttt{{ru\\_maxrss}}. "
            f"Energy estimated via unified \\texttt{{{eb_tex}}} model.}}"
        ),
        "\\label{tab:computational_resources}",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        "Method & Params & FLOPs & Track A P50 & Track B P50 & Track B P95 & Fail & Eff.\\ Mean & Peak RSS & Energy \\\\",
        " & (k) & (M/scan) & (ms) & (ms) & (ms) & (\\%) & (ms/valid) & (MB) & (mJ/scan) \\\\",
        "\\midrule",
    ]
    for r in summary_rows:
        lbl = DISPLAY_LABELS[r["method"]].replace("_", "\\_")
        p_s = f"{r['active_params']/1e3:.1f}" if r.get("active_params") else "---"
        fl_s = f"{r['exact_mflops_per_scan']:.2f}" if r.get("exact_mflops_per_scan") is not None else "---"
        ta_s = f"{r['track_a_p50_ms']:.2f}" if r.get("track_a_p50_ms") is not None else "---"
        tb_s = f"{r['track_b_p50_ms']:.2f}" if r.get("track_b_p50_ms") is not None else "---"
        p95_s = f"{r['track_b_p95_ms']:.2f}" if r.get("track_b_p95_ms") is not None else "---"
        flr_s = f"{r['track_b_total_fail_pct']:.1f}" if r.get("track_b_total_fail_pct") is not None else "---"
        eff_s = f"{r['track_b_eff_mean_clean_ms']:.2f}" if r.get("track_b_eff_mean_clean_ms") is not None else "---"
        rss_s = f"{r['peak_rss_mb']:.1f}"
        eng_s = f"{r['track_b_energy_mj_p50']:.1f}" if r.get("track_b_energy_mj_p50") is not None else "---"
        lines.append(f"{lbl} & {p_s} & {fl_s} & {ta_s} & {tb_s} & {p95_s} & {flr_s} & {eff_s} & {rss_s} & {eng_s} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    lines.extend([
        "% ===========================================================================",
        "% Table R2: Static Quantum Circuit Resource Audit",
        "% ===========================================================================",
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\caption{Static quantum circuit resource footprint of the six-encoding ($k_{\\max}=5$ reachable) data-reuploading Quantum Fourier Head (\\texttt{SymPhysQFHHeadDynAmp}).}",
        "\\label{tab:quantum_circuit_resources}",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Resource Metric & V1 + QFH-DynAmp & V2.0-QFH-DynAmp \\\\",
        "\\midrule",
    ])
    q1 = q_audit["GrappaGPS+SymPhysQFHHeadDynAmp"]
    q2 = q_audit["GrappaGPS-3D-Lite-QFH-DynAmp"]
    q_rows = [
        ("Qubits ($N_q$)", q1["n_qubits"], q2["n_qubits"]),
        ("Statevector Dimension ($2^{N_q}$)", q1["statevector_dim_2_pow_nq"], q2["statevector_dim_2_pow_nq"]),
        ("Data-Reuploading Layers", q1["n_reuploading_layers"], q2["n_reuploading_layers"]),
        ("Variational Rotation Blocks", q1["n_variational_blocks"], q2["n_variational_blocks"]),
        ("Parameterized 1Q Gates (RY + RZ)", q1["n_param_rotation_gates"], q2["n_param_rotation_gates"]),
        ("Data-Encoding $R_Z(\\phi)$ Gates", q1["n_data_encoding_rz_gates"], q2["n_data_encoding_rz_gates"]),
        ("Two-Qubit Entangling Gates (CNOT)", q1["n_two_qubit_cnot_gates"], q2["n_two_qubit_cnot_gates"]),
        ("Circuit Depth (Gate-Level / Layered)", f"{q1['circuit_depth_gate_level']} / {q1['circuit_depth_layer_grouped']}", f"{q2['circuit_depth_gate_level']} / {q2['circuit_depth_layer_grouped']}"),
        ("Quantum Head Trainable Params", q1["head_trainable_params"], q2["head_trainable_params"]),
        ("Extra Track A Latency vs Classical (ms)", f"+{q1.get('delta_track_a_ms', 0.0):.3f}", f"+{q2.get('delta_track_a_ms', 0.0):.3f}"),
        ("Extra Peak RSS vs Classical (MB)", f"{q1.get('delta_peak_rss_mb', 0.0):+.2f}", f"{q2.get('delta_peak_rss_mb', 0.0):+.2f}"),
    ]
    for lbl, v1v, v2v in q_rows:
        lines.append(f"{lbl} & {v1v} & {v2v} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    lines.extend([
        "% ===========================================================================",
        "% Table R3: Angular Grid Resolution Scaling (M in {12, 24, 36, 72})",
        "% ===========================================================================",
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        f"\\caption{{End-to-end (Track B) median latency (ms/scan) across angular grid resolutions $M \\in \\{{12, 24, 36, 72\\}}$ ($n={res_data['n_molecules']}$, 2-thread CPU).}}",
        "\\label{tab:resolution_scaling}",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Method & $M=12$ & $M=24$ & $M=36$ & $M=72$ & Ratio ($72/12$) \\\\",
        "\\midrule",
    ])
    for mname in (
        "LegacyAxisGNN", "GrappaGPS", "GrappaGPS+SymPhysQFHHeadDynAmp",
        "GrappaGPS-3D-Lite", "GrappaGPS-3D-Lite-QFH-DynAmp",
        "MMFF94s", "OpenFF_Sage_2.3.0", "AIMNet2_wB97M_D3",
    ):
        d = res_data["track_b_e2e_p50_ms"][mname]
        rat = res_data["scaling_ratio_72_over_12_track_b"][mname]
        lbl = DISPLAY_LABELS[mname].replace("_", "\\_")
        lines.append(
            f"{lbl} & {d['12']:.2f} & {d['24']:.2f} & {d['36']:.2f} & {d['72']:.2f} & {rat:.2f}$\\times$ \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


# ==============================================================================
# MAIN ORCHESTRATION
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-dimensional computational resource & efficiency profiler")
    parser.add_argument("--dry-run", action="store_true", help="Fast smoke test mode")
    parser.add_argument("--n-samples", type=int, default=200, help="Number of molecules from 200-mol stratified cohort")
    parser.add_argument("--n-res", type=int, default=30, help="Molecules for M={12,24,36,72} resolution scaling")
    parser.add_argument("--n-xtb", type=int, default=30, help="Stratified subset cap for slow GFN2-xTB")
    parser.add_argument("--warmup", type=int, default=15, help="Number of warmup iterations before formal timing")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    n_samples = min(200, args.n_samples)
    n_res = min(n_samples, args.n_res)
    n_xtb = min(n_samples, args.n_xtb)
    warmup = min(args.warmup, n_samples) if args.dry_run else max(15, args.warmup)
    out_dir = (BENCH_DIR / "06_logs_and_scratch" / "smoke_and_dryrun" / "resource_profile_dry_run") if args.dry_run else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    hw_specs = detect_hardware_specs()
    energy_mon = UnifiedEnergyMonitor(hw_specs)
    acc_ref = load_frozen_accuracy_reference()

    print("=" * 78, flush=True)
    print(f"[RESOURCE PROFILER] mode={'DRY-RUN' if args.dry_run else 'FULL'} | n={n_samples} | n_res={n_res} | n_xtb={n_xtb} | warmup={warmup}", flush=True)
    print(f"[HARDWARE] {hw_specs['cpu_brand']} ({hw_specs['physical_cores']}P/{hw_specs['logical_cores']}L, {hw_specs['ram_gb']} GB, TDP={hw_specs['tdp_watts_nominal']}W) | pinned_threads=2", flush=True)
    print(f"[ENERGY] backend={energy_mon.backend} | output={out_dir}", flush=True)
    print("=" * 78, flush=True)

    # Load same 200-mol stratified dataset & read-only caches
    manifest = load_stratified_manifest(n_samples)
    manifest_res = load_stratified_manifest(n_res)
    manifest_xtb = load_stratified_manifest(n_xtb)
    c_indices = np.array([r["cache_idx"] for r in manifest], dtype=np.int64)
    rids = [r["id"] for r in manifest]
    sql_map = fetch_sql_chem_readonly(rids)
    cache = load_cache(CACHE_FILE)
    radar_map = build_3dlite_radar_lookup()
    dft_geoms_full = {k: v for k, v in np.load(GEOMS_DFT3D_N200).items()}

    angles_rad_24 = cache["angles_rad"][torch.as_tensor(c_indices, dtype=torch.long)].float().numpy()
    angles_deg_24 = np.rad2deg(angles_rad_24).astype(np.float64)

    # ------------------------------------------------------------------
    # 1. Load all 5 internal locked 56k models (read-only)
    # ------------------------------------------------------------------
    internal_names = [
        "LegacyAxisGNN",
        "GrappaGPS",
        "GrappaGPS+SymPhysQFHHeadDynAmp",
        "GrappaGPS-3D-Lite",
        "GrappaGPS-3D-Lite-QFH-DynAmp",
    ]
    models_dict: Dict[str, nn.Module] = {}
    model_meta: Dict[str, Dict[str, Any]] = {}
    for mname in internal_names:
        m, meta = load_internal_model(mname)
        models_dict[mname] = m
        model_meta[mname] = meta
        print(f"  [Loaded] {mname:32s} | total={meta['total_params']:,} active={meta['active_params']:,} ckpt={meta['ckpt_disk_mb']:.3f} MB", flush=True)

    # ------------------------------------------------------------------
    # 2. B.1 FLOPs / MACs + B.2 Quantum Circuit Static Audit
    # ------------------------------------------------------------------
    print("\n[STAGE 1/6] FLOPs/MACs Profiling & Quantum Circuit Static Audit...", flush=True)
    n_flops_avg = min(20, n_samples)
    single_batches_spd = [collate_indices(cache, c_indices[i : i + 1], need_spd=True) for i in range(n_samples)]
    single_batches_nospd = [collate_indices(cache, c_indices[i : i + 1], need_spd=False) for i in range(n_samples)]
    single_batches_3d = [collate_with_3dlite(cache, c_indices[i : i + 1], radar_map, need_spd=True) for i in range(n_samples)]

    flops_audit: Dict[str, Any] = {}
    for mname in internal_names:
        if mname == "LegacyAxisGNN":
            sb = single_batches_nospd[:n_flops_avg]
        elif "3D-Lite" in mname:
            sb = single_batches_3d[:n_flops_avg]
        else:
            sb = single_batches_spd[:n_flops_avg]
        flops_audit[mname] = profile_model_flops_and_macs(mname, models_dict[mname], sb)
        fa = flops_audit[mname]
        print(
            f"  [FLOPs] {mname:32s} | profiler={fa['profiler_flops_per_scan']/1e6:.3f}M | exact={fa['exact_mflops_per_scan']:.3f} MFLOPs ({fa['exact_mmacs_per_scan']:.3f} MMACs) | QFH={fa['qfh_circuit_flops_share_pct']:.2f}%",
            flush=True,
        )

    quantum_audit = audit_quantum_circuit_resources(
        models_dict["GrappaGPS+SymPhysQFHHeadDynAmp"],
        models_dict["GrappaGPS-3D-Lite-QFH-DynAmp"],
    )

    # ------------------------------------------------------------------
    # 3. Internal Models: Track A, Track B, and B.5 Batch Throughput Scaling
    # ------------------------------------------------------------------
    print("\n[STAGE 2/6] Internal Models Track A, Track B & Batch Throughput (BS=1..64)...", flush=True)
    internal_results: Dict[str, Any] = {}
    batch_results: Dict[str, Any] = {}
    for mname in internal_names:
        gc.collect()
        sb = single_batches_nospd if mname == "LegacyAxisGNN" else (single_batches_3d if "3D-Lite" in mname else single_batches_spd)
        ta = profile_internal_track_a(mname, models_dict[mname], sb, warmup=warmup)
        tb = profile_internal_track_b(mname, models_dict[mname], manifest, sql_map, angles_rad_24, warmup=warmup)
        bs_res = profile_batch_throughput(mname, models_dict[mname], cache, c_indices, radar_map, warmup_steps=warmup)
        ta_sum = summarize_timings(ta["ms"], ta["ok"])
        tb_sum = summarize_timings(tb["ms"], tb["ok"])
        internal_results[mname] = {
            "track_a": ta_sum,
            "track_b": tb_sum,
            "track_b_breakdown_p50_ms": tb["breakdown_p50_ms"],
            "track_b_breakdown_mean_ms": tb["breakdown_mean_ms"],
            "raw_track_a_ms": [round(x, 4) for x in ta["ms"]],
            "raw_track_b_ms": [round(x, 4) for x in tb["ms"]],
        }
        batch_results[mname] = bs_res
        print(
            f"  [Internal] {mname:32s} | TrackA P50={ta_sum['p50_ms']:.3f}ms | TrackB P50={tb_sum['p50_ms']:.2f}ms (P95={tb_sum['p95_ms']:.2f}) | BS64={bs_res['64']['scans_per_sec']:.1f} scans/s ({bs_res['64']['speedup_vs_bs1']:.2f}x)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. External Baselines: Track A & Track B on Same Cohort
    # ------------------------------------------------------------------
    print("\n[STAGE 3/6] External Baselines (MMFF94s, OpenFF Sage 2.3.0, AIMNet2, GFN2-xTB)...", flush=True)
    external_results: Dict[str, Any] = {}

    # 4a. MMFF94s Track A (DFT-3D SP) & Track B (2D->ETKDGv3 + 24-pt constrained drive)
    mmff_ta = run_mmff94s_track_a(manifest, sql_map, dft_geoms_full, warmup=warmup)
    mmff_tb = run_mmff94s_drive_for_grid(manifest, sql_map, angles_deg_24, warmup=warmup, save_coords=True)
    mmff_drive_geoms = mmff_tb["geom_npz_dict"]
    mmff_drive_ms = np.asarray(mmff_tb["ms"], dtype=np.float64)
    external_results["MMFF94s"] = {
        "n_evaluated": n_samples,
        "track_a": summarize_timings(mmff_ta["ms"], mmff_ta["ok"]),
        "track_b": summarize_timings(mmff_tb["ms"], mmff_tb["ok"], mmff_tb["span_anomaly"]),
        "raw_track_a_ms": [round(x, 4) for x in mmff_ta["ms"]],
        "raw_track_b_ms": [round(x, 4) for x in mmff_tb["ms"]],
    }
    print(
        f"  [External] {'MMFF94s':32s} | TrackA P50={external_results['MMFF94s']['track_a']['p50_ms']:.2f}ms | TrackB P50={external_results['MMFF94s']['track_b']['p50_ms']:.2f}ms | Fail={external_results['MMFF94s']['track_b']['total_failure_rate_pct']:.1f}%",
        flush=True,
    )

    # 4b. OpenFF Sage 2.3.0 Track A (DFT-3D SP) & Track B (MMFF drive + OpenFF SP)
    off_ta = run_openff_sage_eval(manifest, sql_map, dft_geoms_full, warmup=warmup, use_row_idx=True)
    off_tb_sp = run_openff_sage_eval(manifest, sql_map, mmff_drive_geoms, warmup=warmup, use_row_idx=False)
    off_tb_total_ms = (mmff_drive_ms + np.asarray(off_tb_sp["ms"], dtype=np.float64)).tolist()
    off_tb_ok = [bool(a and b) for a, b in zip(mmff_tb["ok"], off_tb_sp["ok"])]
    external_results["OpenFF_Sage_2.3.0"] = {
        "n_evaluated": n_samples,
        "track_a": summarize_timings(off_ta["ms"], off_ta["ok"]),
        "track_b": summarize_timings(off_tb_total_ms, off_tb_ok, off_tb_sp["span_anomaly"]),
        "raw_track_a_ms": [round(x, 4) for x in off_ta["ms"]],
        "raw_track_b_ms": [round(x, 4) for x in off_tb_total_ms],
    }
    print(
        f"  [External] {'OpenFF_Sage_2.3.0':32s} | TrackA P50={external_results['OpenFF_Sage_2.3.0']['track_a']['p50_ms']:.2f}ms | TrackB P50={external_results['OpenFF_Sage_2.3.0']['track_b']['p50_ms']:.2f}ms | Fail={external_results['OpenFF_Sage_2.3.0']['track_b']['total_failure_rate_pct']:.1f}%",
        flush=True,
    )

    # 4c. AIMNet2 Track A (DFT-3D SP) & Track B (MMFF drive + AIMNet2 SP) via isolated .conda_ext
    row_idxs_np = np.array([r["row_idx"] for r in manifest], dtype=np.int64)
    dft_geoms_sub = {k: v[row_idxs_np] for k, v in dft_geoms_full.items()}
    aim_ta = run_aimnet2_via_conda_ext(dft_geoms_sub, warmup=warmup, measure_n=n_samples, monitor_rss=True)
    aim_tb_sp = run_aimnet2_via_conda_ext(mmff_drive_geoms, warmup=warmup, measure_n=n_samples, monitor_rss=False)
    aim_tb_total_ms = (mmff_drive_ms + np.asarray(aim_tb_sp["ms_per_scan"], dtype=np.float64)).tolist()
    aim_tb_ok = [bool(a and b) for a, b in zip(mmff_tb["ok"], aim_tb_sp["ok"])]
    aim_tb_anom = [
        bool(ok and np.isfinite(sp) and ((sp > 200.0) or (sp > 3.0 * max(1.0, manifest[i]["true_span_kj"]))))
        for i, (ok, sp) in enumerate(zip(aim_tb_ok, aim_tb_sp["pred_span_kj"]))
    ]
    external_results["AIMNet2_wB97M_D3"] = {
        "n_evaluated": n_samples,
        "track_a": summarize_timings(aim_ta["ms_per_scan"], aim_ta["ok"]),
        "track_b": summarize_timings(aim_tb_total_ms, aim_tb_ok, aim_tb_anom),
        "raw_track_a_ms": aim_ta["ms_per_scan"],
        "raw_track_b_ms": [round(x, 4) for x in aim_tb_total_ms],
        "isolated_telemetry": {
            "peak_rss_mb_psutil": aim_ta["monitor"]["peak_rss_mb"],
            "mean_rss_mb_psutil": aim_ta["monitor"]["mean_rss_mb"],
            "ru_maxrss_mb_macos": aim_ta["ru_maxrss_mb"],
            "peak_rss_mb": round(max(aim_ta["monitor"]["peak_rss_mb"], aim_ta["ru_maxrss_mb"]), 2),
            "avg_cpu_pct": aim_ta["avg_cpu_pct"],
            "cpu_total_s": aim_ta["cpu_s"],
            "wall_s": aim_ta["wall_s"],
            "n_pids_tracked": aim_ta["monitor"]["n_pids_tracked"],
        },
    }
    print(
        f"  [External] {'AIMNet2_wB97M_D3':32s} | TrackA P50={external_results['AIMNet2_wB97M_D3']['track_a']['p50_ms']:.2f}ms | TrackB P50={external_results['AIMNet2_wB97M_D3']['track_b']['p50_ms']:.2f}ms | Fail={external_results['AIMNet2_wB97M_D3']['track_b']['total_failure_rate_pct']:.1f}%",
        flush=True,
    )

    # 4d. GFN2-xTB Track A (DFT-3D SP, n_xtb stratified) & Track B (MMFF drive + GFN2-xTB SP, n_xtb stratified)
    xtb_wu = min(5, n_xtb * 2) if args.dry_run else 15
    xtb_ta = run_gfn2_xtb_profile(manifest_xtb, dft_geoms_full, warmup_sp_calls=xtb_wu, use_row_idx=True)
    # Build matching MMFF-drive subset for manifest_xtb
    id_to_pos = {r["id"]: i for i, r in enumerate(manifest)}
    xtb_pos_in_main = np.array([id_to_pos[r["id"]] for r in manifest_xtb], dtype=np.int64)
    mmff_drive_geoms_xtb = {k: v[xtb_pos_in_main] for k, v in mmff_drive_geoms.items()}
    mmff_drive_ms_xtb = mmff_drive_ms[xtb_pos_in_main]
    mmff_ok_xtb = [mmff_tb["ok"][int(p)] for p in xtb_pos_in_main]
    xtb_tb_sp = run_gfn2_xtb_profile(manifest_xtb, mmff_drive_geoms_xtb, warmup_sp_calls=0, use_row_idx=False)
    xtb_tb_total_ms = (mmff_drive_ms_xtb + np.asarray(xtb_tb_sp["ms"], dtype=np.float64)).tolist()
    xtb_tb_ok = [bool(a and b) for a, b in zip(mmff_ok_xtb, xtb_tb_sp["ok"])]
    external_results["GFN2_xTB"] = {
        "n_evaluated": n_xtb,
        "sampling_note": f"Stratified n={n_xtb} subset (capped because single 24-pt scan ~10s on 2-thread CPU)",
        "track_a": summarize_timings(xtb_ta["ms"], xtb_ta["ok"]),
        "track_b": summarize_timings(xtb_tb_total_ms, xtb_tb_ok, xtb_tb_sp["span_anomaly"]),
        "raw_track_a_ms": [round(x, 2) for x in xtb_ta["ms"]],
        "raw_track_b_ms": [round(x, 2) for x in xtb_tb_total_ms],
    }
    print(
        f"  [External] {'GFN2_xTB':32s} (n={n_xtb}) | TrackA P50={external_results['GFN2_xTB']['track_a']['p50_ms']:.1f}ms | TrackB P50={external_results['GFN2_xTB']['track_b']['p50_ms']:.1f}ms | Fail={external_results['GFN2_xTB']['track_b']['total_failure_rate_pct']:.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. B.3 Isolated Peak RSS & CPU/Energy Telemetry (5 ms psutil polling)
    # ------------------------------------------------------------------
    print("\n[STAGE 4/6] Isolated Peak RSS & CPU Telemetry (5 ms psutil recursive polling + macOS ru_maxrss)...", flush=True)
    rss_telemetry: Dict[str, Any] = {}
    n_probe = min(4, n_samples) if args.dry_run else 12
    for mname in internal_names + ["MMFF94s", "OpenFF_Sage_2.3.0", "GFN2_xTB"]:
        tel = measure_isolated_rss_and_cpu(mname, n_probe=n_probe)
        rss_telemetry[mname] = tel
        print(
            f"  [RSS/CPU] {mname:32s} | PeakRSS={tel['peak_rss_mb']:.1f} MB (psutil={tel['peak_rss_mb_psutil']:.1f}, ru_maxrss={tel['ru_maxrss_mb_macos']:.1f}) | CPU={tel['avg_cpu_pct']:.1f}% | PIDs={tel['n_pids_tracked']}",
            flush=True,
        )
    rss_telemetry["AIMNet2_wB97M_D3"] = external_results["AIMNet2_wB97M_D3"]["isolated_telemetry"]
    t_aim = rss_telemetry["AIMNet2_wB97M_D3"]
    print(
        f"  [RSS/CPU] {'AIMNet2_wB97M_D3':32s} | PeakRSS={t_aim['peak_rss_mb']:.1f} MB (psutil={t_aim['peak_rss_mb_psutil']:.1f}, ru_maxrss={t_aim['ru_maxrss_mb_macos']:.1f}) | CPU={t_aim['avg_cpu_pct']:.1f}% | PIDs={t_aim['n_pids_tracked']}",
        flush=True,
    )

    # Add delta latency & memory to Quantum Circuit Audit vs pure classical counterparts
    quantum_audit["GrappaGPS+SymPhysQFHHeadDynAmp"]["delta_track_a_ms"] = round(
        internal_results["GrappaGPS+SymPhysQFHHeadDynAmp"]["track_a"]["p50_ms"] - internal_results["GrappaGPS"]["track_a"]["p50_ms"], 4
    )
    quantum_audit["GrappaGPS+SymPhysQFHHeadDynAmp"]["delta_track_b_ms"] = round(
        internal_results["GrappaGPS+SymPhysQFHHeadDynAmp"]["track_b"]["p50_ms"] - internal_results["GrappaGPS"]["track_b"]["p50_ms"], 4
    )
    quantum_audit["GrappaGPS+SymPhysQFHHeadDynAmp"]["delta_peak_rss_mb"] = round(
        rss_telemetry["GrappaGPS+SymPhysQFHHeadDynAmp"]["peak_rss_mb"] - rss_telemetry["GrappaGPS"]["peak_rss_mb"], 2
    )
    quantum_audit["GrappaGPS-3D-Lite-QFH-DynAmp"]["delta_track_a_ms"] = round(
        internal_results["GrappaGPS-3D-Lite-QFH-DynAmp"]["track_a"]["p50_ms"] - internal_results["GrappaGPS-3D-Lite"]["track_a"]["p50_ms"], 4
    )
    quantum_audit["GrappaGPS-3D-Lite-QFH-DynAmp"]["delta_track_b_ms"] = round(
        internal_results["GrappaGPS-3D-Lite-QFH-DynAmp"]["track_b"]["p50_ms"] - internal_results["GrappaGPS-3D-Lite"]["track_b"]["p50_ms"], 4
    )
    quantum_audit["GrappaGPS-3D-Lite-QFH-DynAmp"]["delta_peak_rss_mb"] = round(
        rss_telemetry["GrappaGPS-3D-Lite-QFH-DynAmp"]["peak_rss_mb"] - rss_telemetry["GrappaGPS-3D-Lite"]["peak_rss_mb"], 2
    )

    # ------------------------------------------------------------------
    # 6. B.1 Angular Resolution Scaling Experiment: M in {12, 24, 36, 72}
    # ------------------------------------------------------------------
    print(f"\n[STAGE 5/6] Angular Grid Resolution Scaling (M in {{12, 24, 36, 72}}, n={n_res})...", flush=True)
    res_scaling = run_resolution_scaling_experiment(
        manifest_res, sql_map, models_dict, resolutions=(12, 24, 36, 72), warmup=warmup,
    )
    print("  [ResScaling 72/12 Ratio Track B]:", res_scaling["scaling_ratio_72_over_12_track_b"], flush=True)

    # ------------------------------------------------------------------
    # 7. Assemble Unified Summary Rows + Parameter Efficiency + Energy (B.4, B.6)
    # ------------------------------------------------------------------
    print("\n[STAGE 6/6] Exporting CSV, JSON, LaTeX Tables & 300 DPI Figures...", flush=True)
    legacy_mae_7016 = acc_ref.get("LegacyAxisGNN", {}).get("test_7016_mae")
    mmff_mae_n200 = acc_ref.get("MMFF94s", {}).get("n200_track_b_mae")

    summary_rows: List[Dict[str, Any]] = []
    all_methods_ordered = internal_names + ["MMFF94s", "OpenFF_Sage_2.3.0", "AIMNet2_wB97M_D3", "GFN2_xTB"]
    for mname in all_methods_ordered:
        is_int = mname in internal_names
        res_src = internal_results[mname] if is_int else external_results[mname]
        ta = res_src["track_a"]
        tb = res_src["track_b"]
        tel = rss_telemetry[mname]
        eng_a = energy_mon.estimate_mj_per_scan(ta["p50_ms"], avg_cpu_pct=tel["avg_cpu_pct"])
        eng_b = energy_mon.estimate_mj_per_scan(tb["p50_ms"], avg_cpu_pct=tel["avg_cpu_pct"])
        eng_b_eff = energy_mon.estimate_mj_per_scan(tb["effective_mean_ms_clean"], avg_cpu_pct=tel["avg_cpu_pct"])

        a_info = acc_ref.get(mname, {})
        mae_7016 = a_info.get("test_7016_mae")
        mae_n200_a = a_info.get("n200_track_a_mae")
        mae_n200_b = a_info.get("n200_track_b_mae")

        tot_p = model_meta[mname]["total_params"] if is_int else None
        act_p = model_meta[mname]["active_params"] if is_int else None
        disk_mb = model_meta[mname]["ckpt_disk_mb"] if is_int else None
        dmae_per_mparam_vs_legacy = None
        dmae_per_mparam_vs_mmff = None
        if is_int and act_p:
            if legacy_mae_7016 is not None and mae_7016 is not None:
                dmae_per_mparam_vs_legacy = round((legacy_mae_7016 - mae_7016) / (act_p / 1e6), 2)
            if mmff_mae_n200 is not None and mae_n200_b is not None:
                dmae_per_mparam_vs_mmff = round((mmff_mae_n200 - mae_n200_b) / (act_p / 1e6), 2)

        fa = flops_audit.get(mname, {})
        bs_info = batch_results.get(mname, {})
        row = {
            "method": mname,
            "display_name": DISPLAY_LABELS[mname],
            "category": "Internal" if is_int else "External",
            "n_evaluated": n_samples if is_int else external_results[mname]["n_evaluated"],
            "total_params": tot_p,
            "active_params": act_p,
            "ckpt_disk_mb": disk_mb,
            "profiler_mflops_per_scan": round(fa["profiler_flops_per_scan"] / 1e6, 4) if fa else None,
            "exact_mflops_per_scan": fa.get("exact_mflops_per_scan"),
            "exact_mmacs_per_scan": fa.get("exact_mmacs_per_scan"),
            "track_a_p50_ms": ta["p50_ms"],
            "track_a_mean_ms": ta["mean_ms"],
            "track_a_std_ms": ta["std_ms"],
            "track_a_p95_ms": ta["p95_ms"],
            "track_a_fail_pct": ta["hard_failure_rate_pct"],
            "track_b_p50_ms": tb["p50_ms"],
            "track_b_mean_ms": tb["mean_ms"],
            "track_b_std_ms": tb["std_ms"],
            "track_b_p95_ms": tb["p95_ms"],
            "track_b_hard_fail_pct": tb["hard_failure_rate_pct"],
            "track_b_total_fail_pct": tb["total_failure_rate_pct"],
            "track_b_eff_mean_hard_ms": tb["effective_mean_ms_hard"],
            "track_b_eff_mean_clean_ms": tb["effective_mean_ms_clean"],
            "peak_rss_mb": tel["peak_rss_mb"],
            "peak_rss_mb_psutil": tel["peak_rss_mb_psutil"],
            "ru_maxrss_mb_macos": tel["ru_maxrss_mb_macos"],
            "avg_cpu_pct": tel["avg_cpu_pct"],
            "est_power_w": eng_b["est_power_w"],
            "track_a_energy_mj_p50": eng_a["energy_mj_per_scan"],
            "track_b_energy_mj_p50": eng_b["energy_mj_per_scan"],
            "track_b_energy_mj_eff_mean": eng_b_eff["energy_mj_per_scan"],
            "bs1_scans_per_sec": bs_info["1"]["scans_per_sec"] if bs_info else round(1000.0 / max(1e-6, tb["p50_ms"]), 3),
            "bs64_scans_per_sec": bs_info["64"]["scans_per_sec"] if bs_info else round(1000.0 / max(1e-6, tb["p50_ms"]), 3),
            "bs64_speedup": bs_info["64"]["speedup_vs_bs1"] if bs_info else 1.0,
            "res_scale_72_over_12_track_b": res_scaling["scaling_ratio_72_over_12_track_b"].get(mname),
            "test_7016_mae": mae_7016,
            "n200_track_a_mae": mae_n200_a,
            "n200_track_b_mae": mae_n200_b,
            "dmae_per_mparam_vs_legacy_7016": dmae_per_mparam_vs_legacy,
            "dmae_per_mparam_vs_mmff_n200": dmae_per_mparam_vs_mmff,
        }
        summary_rows.append(row)

    # Save resource_summary.csv
    csv_path = out_dir / "resource_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)

    # Save resource_raw_metrics.json
    elapsed_min = round((time.perf_counter() - t_global0) / 60.0, 2)
    raw_payload = {
        "mode": "DRY_RUN" if args.dry_run else "FULL",
        "elapsed_min": elapsed_min,
        "hardware": hw_specs,
        "energy_model": {
            "backend": energy_mon.backend,
            "codecarbon_available": energy_mon._has_codecarbon,
            "formula": "P_est = TDP_W * min(1.0, (cpu_total_s / wall_s) / phys_cores); E_scan(mJ) = P_est(W) * latency(ms)",
            "tdp_watts_nominal": hw_specs["tdp_watts_nominal"],
            "physical_cores": hw_specs["physical_cores"],
        },
        "protocol": {
            "source_manifest": str(STRAT200_CSV),
            "n_samples_main": n_samples,
            "n_samples_resolution_scaling": n_res,
            "n_samples_gfn2_xtb": n_xtb,
            "warmup_samples": warmup,
            "pinned_env_threads": 2,
            "macos_ru_maxrss_unit": "Bytes divided by 1024^2 -> MB",
            "psutil_poll_interval_ms": 5.0,
        },
        "summary_table": summary_rows,
        "flops_and_macs_audit": flops_audit,
        "quantum_circuit_audit": quantum_audit,
        "batch_throughput_scaling": batch_results,
        "resolution_scaling": res_scaling,
        "isolated_rss_and_cpu_telemetry": rss_telemetry,
        "internal_detailed": internal_results,
        "external_detailed": external_results,
    }
    json_path = out_dir / "resource_raw_metrics.json"
    json_path.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")

    # Save resource_table_publication.tex
    tex_str = generate_publication_latex(
        summary_rows, quantum_audit, res_scaling, hw_specs, energy_mon.backend, n_samples, n_xtb
    )
    tex_path = out_dir / "resource_table_publication.tex"
    tex_path.write_text(tex_str, encoding="utf-8")

    # Generate 3 publication-grade figures (PDF + PNG, 300 DPI)
    generate_fig1_resolution_scaling(res_scaling, out_dir)
    generate_fig2_batch_and_memory(batch_results, summary_rows, out_dir)
    generate_fig3_pareto_efficiency(summary_rows, out_dir)

    print(f"\n[DONE] All outputs saved to {out_dir} in {elapsed_min:.2f} min.", flush=True)
    for fn in (
        "resource_summary.csv",
        "resource_raw_metrics.json",
        "resource_table_publication.tex",
        "fig1_resolution_scaling.pdf",
        "fig1_resolution_scaling.png",
        "fig2_batch_throughput_memory.pdf",
        "fig2_batch_throughput_memory.png",
        "fig3_pareto_efficiency.pdf",
        "fig3_pareto_efficiency.png",
    ):
        fp = out_dir / fn
        assert fp.is_file() and fp.stat().st_size > 0, f"Missing or empty output: {fp}"
        print(f"  OK: {fp.name} ({fp.stat().st_size / 1024.0:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
