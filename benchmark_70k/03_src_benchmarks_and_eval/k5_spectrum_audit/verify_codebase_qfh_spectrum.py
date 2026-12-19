#!/usr/bin/env python3
"""Step 0: Exact Fourier spectrum verification (reachable K5 vs generator bound 6) on real repo QFH code & checkpoints.

Imports the actual repository modules (SymPhysQFHHead, SymPhysQFHHeadSingleScalar,
SymPhysQFHHeadDynAmp, GrappaGPS3DLiteQFHDynAmp) without modifying any existing file,
and evaluates 128-point uniform-grid rfft magnitudes (normalized by /128) across k=1..8:
  - Test A: Random parameters (100 random z_m) in native complex64 AND promoted complex128.
  - Test B: Real locked trained checkpoints (V1 SymPhysQFHHeadDynAmp, V1 SymPhysQFH_2Scalar_100ep,
            V1 SymPhysQFH_1Scalar_100ep, and V2 GrappaGPS3DLiteQFHDynAmp Stage B) on first 64 test molecules.
  - Test C: Code audit of verify_qfh_fft_and_axis_symmetry (model_3dlite_qfh.py),
            verify_qfh_spectrum_and_gradients (heads.py), and verify_model_axis_and_fft (rebuttal_models.py).

Outputs: benchmark_70k/06_logs_and_scratch/k5_spectrum_audit_work/results/spectrum_verification.json
         (configurable via --output; supports --random-only for checkpoint-free verification).
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_SRC = SCRIPT_DIR.parent
BENCH_DIR = SCRIPT_DIR.parents[1]
REPO_ROOT = BENCH_DIR.parent
SRC_MODELS = BENCH_DIR / "02_src_models_and_training"
V2_SRC = SRC_MODELS / "v2_3dlite"
QFH_SRC = SRC_MODELS / "v2_3dlite_qfh"
DEFAULT_CKPT_DIR = BENCH_DIR / "04_checkpoints"
DEFAULT_RESULTS_DIR = BENCH_DIR / "05_results_and_figures" / "rebuttal_suite" / "k5_spectrum_audit"
DEFAULT_CACHE_FILE = BENCH_DIR / "01_data_and_cache" / "cache" / "core_2d" / "themol_70k_features.pt"

for p in (SRC_MODELS, V2_SRC, QFH_SRC, EVAL_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from heads import SymPhysQFHHead, SymPhysQFHHeadDynAmp, verify_qfh_spectrum_and_gradients
from model_3dlite_qfh import GrappaGPS3DLiteQFHDynAmp, verify_qfh_fft_and_axis_symmetry
from rebuttal_models import SymPhysQFHHeadSingleScalar, verify_model_axis_and_fft


@torch.no_grad()
def eval_circuit_raw_precision(
    head: SymPhysQFHHead,
    z_m: torch.Tensor,
    angles_rad: torch.Tensor,
    use_float64: bool = False,
) -> torch.Tensor:
    """Evaluate the exact same circuit gates as head.eval_circuit_raw in complex64 or complex128.

    For use_float64=False, calls head.eval_circuit_raw directly (zero abstraction).
    For use_float64=True, deep-copies the module to float64 and replays the exact same
    gate sequence (Block 0 RY/RZ + ring CNOT -> L1 RZ(phi) on {q0,q1,q2} -> Block 1 RY/RZ
    + ring CNOT -> L2 RZ(phi) on {q1,q2,q3} -> ring CNOT -> Block 2 RZ/RY -> mean(Z_q))
    using torch.complex128 statevector.
    """
    if not use_float64:
        return head.eval_circuit_raw(z_m, angles_rad)

    h64 = copy.deepcopy(head).double()
    h64.eval()
    z = h64.z_norm(z_m.double())
    if hasattr(h64, "angle_net"):
        rot = h64.angle_net(z).view(z.shape[0], 3, 4, 2)
    else:
        rot = h64.angle_proj(z).view(z.shape[0], 3, 4, 2)

    ang64 = angles_rad.double()
    bsz, _ = ang64.shape
    state = torch.zeros((bsz, 1, 16), dtype=torch.complex128, device=z.device)
    state[..., 0] = 1.0

    # Block 0
    for q in range(4):
        state = h64._apply_ry(state, rot[:, 0, q, 0].view(bsz, 1, 1), q)
        state = h64._apply_rz(state, rot[:, 0, q, 1].view(bsz, 1, 1), q)
    state = state[..., h64.cnot_inv_perm]

    # Data Layer 1: RZ(phi) on {q0, q1, q2}
    state = h64._apply_rz_data(state, ang64, h64.z_sum_l1)

    # Block 1
    for q in range(4):
        state = h64._apply_ry(state, rot[:, 1, q, 0].view(bsz, 1, 1), q)
        state = h64._apply_rz(state, rot[:, 1, q, 1].view(bsz, 1, 1), q)
    state = state[..., h64.cnot_inv_perm]

    # Data Layer 2: RZ(phi) on {q1, q2, q3}
    state = h64._apply_rz_data(state, ang64, h64.z_sum_l2)

    # Ring CNOT then Block 2: RZ then RY
    state = state[..., h64.cnot_inv_perm]
    for q in range(4):
        state = h64._apply_rz(state, rot[:, 2, q, 1].view(bsz, 1, 1), q)
        state = h64._apply_ry(state, rot[:, 2, q, 0].view(bsz, 1, 1), q)

    probs = state.real.square() + state.imag.square()
    return (probs * h64.o_diag.view(1, 1, 16)).sum(dim=-1)


def spectrum_stats_128(curves: torch.Tensor) -> Dict[str, Any]:
    """Compute 128-point rfft magnitudes (/128) across k=0..8 and tail k=6..64."""
    assert curves.shape[-1] == 128, f"Expected 128 points, got {curves.shape}"
    # Use float64 FFT even on float32 curves so FFT itself adds zero rounding distortion
    fft_mag = torch.fft.rfft(curves.double(), dim=-1).abs() / 128.0  # [B, 65]
    max_by_k = {f"k{k}": float(f"{fft_mag[:, k].max().item():.4e}") for k in range(1, 9)}
    mean_by_k = {f"k{k}": float(f"{fft_mag[:, k].mean().item():.4e}") for k in range(1, 9)}
    return {
        "n_samples": int(curves.shape[0]),
        "max_abs_by_k": max_by_k,
        "mean_abs_by_k": mean_by_k,
        "max_k1_to_k5": float(f"{fft_mag[:, 1:6].max().item():.4e}"),
        "max_k6_to_k64": float(f"{fft_mag[:, 6:].max().item():.4e}"),
        "ratio_k5_over_k6": float(
            f"{(fft_mag[:, 5].max().item() / max(fft_mag[:, 6].max().item(), 1e-30)):.3e}"
        ),
    }


def verify_f64_wrapper_equivalence() -> float:
    """Sanity check: confirm eval_circuit_raw_precision matches native eval_circuit_raw to float32 precision."""
    torch.manual_seed(0)
    h = SymPhysQFHHeadDynAmp(32, bottleneck=12)
    h.eval()
    z = torch.randn(8, 32)
    phi = torch.linspace(-math.pi, math.pi, 129)[:-1].unsqueeze(0).expand(8, 128)
    c32 = h.eval_circuit_raw(z, phi).double()
    c64 = eval_circuit_raw_precision(h, z, phi, use_float64=True)
    max_diff = float((c32 - c64).abs().max().item())
    assert max_diff < 1e-5, f"f32 vs f64 discrepancy too large: {max_diff:.2e}"
    return max_diff


def run_test_a(n_samples: int = 100) -> Dict[str, Any]:
    """Test A: Random parameters, n_samples random z_m vectors, complex64 and complex128."""
    print(f"=== [Test A] Random Parameters ({n_samples} random z_m, 128-pt rfft) ===", flush=True)
    phi_128 = torch.linspace(-math.pi, math.pi, 129, dtype=torch.float64)[:-1]
    phi_batch_32 = phi_128.float().unsqueeze(0).expand(n_samples, 128)
    phi_batch_64 = phi_128.unsqueeze(0).expand(n_samples, 128)

    torch.manual_seed(42)
    z_rand = torch.randn(n_samples, 32)
    chiral_rand = torch.tensor([[float(i % 2)] for i in range(n_samples)], dtype=torch.float32)

    results: Dict[str, Any] = {}
    for name, ctor in (
        ("SymPhysQFHHead", lambda: SymPhysQFHHead(32)),
        ("SymPhysQFHHeadSingleScalar", lambda: SymPhysQFHHeadSingleScalar(32)),
        ("SymPhysQFHHeadDynAmp", lambda: SymPhysQFHHeadDynAmp(32, bottleneck=12)),
    ):
        torch.manual_seed(42)
        head = ctor()
        head.eval()
        with torch.no_grad():
            raw_c64 = eval_circuit_raw_precision(head, z_rand, phi_batch_32, use_float64=False)
            raw_c128 = eval_circuit_raw_precision(head, z_rand, phi_batch_64, use_float64=True)
            fwd_c64 = head(z_rand, chiral_rand, phi_batch_32)["pred_raw"]

        st_c64 = spectrum_stats_128(raw_c64)
        st_c128 = spectrum_stats_128(raw_c128)
        st_fwd = spectrum_stats_128(fwd_c64)
        results[name] = {
            "raw_complex64": st_c64,
            "raw_complex128": st_c128,
            "forward_pred_raw_complex64": st_fwd,
        }
        print(
            f"  {name:28s} | c64: k5={st_c64['max_abs_by_k']['k5']:.3e}, k6={st_c64['max_abs_by_k']['k6']:.3e} | "
            f"c128: k5={st_c128['max_abs_by_k']['k5']:.3e}, k6={st_c128['max_abs_by_k']['k6']:.3e}",
            flush=True,
        )
    return results


def run_test_b(
    ckpt_dir: Path,
    cache_file: Path,
    v2_test_cache: Path,
    n_eval: int = 64,
) -> Dict[str, Any]:
    """Test B: Real trained checkpoints on first n_eval test molecules."""
    print(f"\n=== [Test B] Real Trained Checkpoints (first {n_eval} test molecules, 128-pt rfft) ===", flush=True)
    from run_v2_10k_pilot import collate_3dlite
    from train_backbone import load_cache

    cache = load_cache(cache_file)
    split_code = cache["split_code"].numpy()
    test_idx = np.nonzero(split_code == 2)[0]
    n_eval = min(n_eval, len(test_idx))
    chiral_64 = cache["meta"][torch.as_tensor(test_idx[:n_eval], dtype=torch.long), 1:2].float()

    phi_128 = torch.linspace(-math.pi, math.pi, 129, dtype=torch.float64)[:-1]
    phi_32 = phi_128.float().unsqueeze(0).expand(n_eval, 128)
    phi_64 = phi_128.unsqueeze(0).expand(n_eval, 128)

    results: Dict[str, Any] = {}

    # 1. V1 Frozen SymPhysQFHHeadDynAmp (s42, s43, s44)
    for seed in (42, 43, 44):
        z_test = torch.load(
            ckpt_dir / "Rebuttal_Controls" / "phase3_runs" / f"v1_z_test_s{seed}.pt",
            map_location="cpu",
            weights_only=True,
        )["z_test"][:n_eval].float()
        ck_path = ckpt_dir / "V1_QFH_and_Heads" / f"head_SymPhysQFHHeadDynAmp_train_full_s{seed}_best.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        sd = ck["model_state_dict"] if "model_state_dict" in ck else ck["head_state_dict"]
        head = SymPhysQFHHeadDynAmp(32, bottleneck=12)
        head.load_state_dict(sd, strict=True)
        head.eval()
        with torch.no_grad():
            r64 = eval_circuit_raw_precision(head, z_test, phi_32, use_float64=False)
            r128 = eval_circuit_raw_precision(head, z_test, phi_64, use_float64=True)
            fwd = head(z_test, chiral_64, phi_32)["pred_raw"]
        key = f"V1_SymPhysQFHHeadDynAmp_s{seed}"
        results[key] = {
            "checkpoint": str(ck_path.relative_to(REPO_ROOT)) if ck_path.is_relative_to(REPO_ROOT) else str(ck_path),
            "raw_complex64": spectrum_stats_128(r64),
            "raw_complex128": spectrum_stats_128(r128),
            "forward_pred_raw_complex64": spectrum_stats_128(fwd),
        }
        print(
            f"  {key:34s} | c64: k5={results[key]['raw_complex64']['max_abs_by_k']['k5']:.3e}, "
            f"k6={results[key]['raw_complex64']['max_abs_by_k']['k6']:.3e} | "
            f"c128: k5={results[key]['raw_complex128']['max_abs_by_k']['k5']:.3e}, "
            f"k6={results[key]['raw_complex128']['max_abs_by_k']['k6']:.3e}",
            flush=True,
        )

    # 2. V1 Frozen SymPhysQFH_2Scalar_100ep & 1Scalar_100ep (s42, s43, s44)
    for arm, ctor in (
        ("SymPhysQFH_2Scalar_100ep", lambda: SymPhysQFHHead(32)),
        ("SymPhysQFH_1Scalar_100ep", lambda: SymPhysQFHHeadSingleScalar(32)),
    ):
        for seed in (42, 43, 44):
            z_test = torch.load(
                ckpt_dir / "Rebuttal_Controls" / "phase3_runs" / f"v1_z_test_s{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )["z_test"][:n_eval].float()
            ck_path = ckpt_dir / "Rebuttal_Controls" / "phase3_runs" / f"exp2a_{arm}_s{seed}_best.pt"
            ck = torch.load(ck_path, map_location="cpu", weights_only=True)
            head = ctor()
            head.load_state_dict(ck["head_state_dict"], strict=True)
            head.eval()
            with torch.no_grad():
                r64 = eval_circuit_raw_precision(head, z_test, phi_32, use_float64=False)
                r128 = eval_circuit_raw_precision(head, z_test, phi_64, use_float64=True)
                fwd = head(z_test, chiral_64, phi_32)["pred_raw"]
            key = f"V1_{arm}_s{seed}"
            results[key] = {
                "checkpoint": str(ck_path.relative_to(REPO_ROOT)) if ck_path.is_relative_to(REPO_ROOT) else str(ck_path),
                "raw_complex64": spectrum_stats_128(r64),
                "raw_complex128": spectrum_stats_128(r128),
                "forward_pred_raw_complex64": spectrum_stats_128(fwd),
            }
            print(
                f"  {key:34s} | c64: k5={results[key]['raw_complex64']['max_abs_by_k']['k5']:.3e}, "
                f"k6={results[key]['raw_complex64']['max_abs_by_k']['k6']:.3e} | "
                f"c128: k5={results[key]['raw_complex128']['max_abs_by_k']['k5']:.3e}, "
                f"k6={results[key]['raw_complex128']['max_abs_by_k']['k6']:.3e}",
                flush=True,
            )

    # 3. V2_QFH_DynAmp Stage B checkpoints (s42, s123, s2026)
    test_pack = torch.load(v2_test_cache, map_location="cpu", weights_only=True)
    t_idx = test_pack["cache_indices"].numpy()
    t_pos = {int(ci): p for p, ci in enumerate(t_idx.tolist())}
    batch64 = collate_3dlite(cache, test_pack["radar_3d"], test_pack["split_valid"], t_pos, t_idx[:n_eval])
    chiral_v2_64 = batch64["meta"][:, 1:2].float()

    for seed in (42, 123, 2026):
        ck_path = ckpt_dir / "V2_QFH" / f"GrappaGPS3DLiteQFH_stageB_s{seed}_best.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        model = GrappaGPS3DLiteQFHDynAmp(dropout=0.05)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()
        with torch.no_grad():
            z_m, _, _ = model.extract_3d_corr_and_latent(batch64)
            r64 = eval_circuit_raw_precision(model.qfh_head, z_m, phi_32, use_float64=False)
            r128 = eval_circuit_raw_precision(model.qfh_head, z_m, phi_64, use_float64=True)
            fwd = model.qfh_head(z_m, chiral_v2_64, phi_32)["pred_raw"]
        key = f"V2_QFH_DynAmp_StageB_s{seed}"
        results[key] = {
            "checkpoint": str(ck_path.relative_to(REPO_ROOT)) if ck_path.is_relative_to(REPO_ROOT) else str(ck_path),
            "raw_complex64": spectrum_stats_128(r64),
            "raw_complex128": spectrum_stats_128(r128),
            "forward_pred_raw_complex64": spectrum_stats_128(fwd),
        }
        print(
            f"  {key:34s} | c64: k5={results[key]['raw_complex64']['max_abs_by_k']['k5']:.3e}, "
            f"k6={results[key]['raw_complex64']['max_abs_by_k']['k6']:.3e} | "
            f"c128: k5={results[key]['raw_complex128']['max_abs_by_k']['k5']:.3e}, "
            f"k6={results[key]['raw_complex128']['max_abs_by_k']['k6']:.3e}",
            flush=True,
        )

    return results


def run_test_c() -> Dict[str, Any]:
    """Test C: Inspect original preflight FFT check functions to document why k=6=0 was not flagged."""
    print("\n=== [Test C] Code Inspection of Original FFT Preflight Checks ===", flush=True)
    audited = {}
    for fn_name, fn in (
        ("verify_qfh_fft_and_axis_symmetry", verify_qfh_fft_and_axis_symmetry),
        ("verify_qfh_spectrum_and_gradients", verify_qfh_spectrum_and_gradients),
        ("verify_model_axis_and_fft", verify_model_axis_and_fft),
    ):
        fn_u = inspect.unwrap(fn)
        src_lines, start_line = inspect.getsourcelines(fn_u)
        src_p = Path(inspect.getsourcefile(fn_u)).resolve()
        src_file = str(src_p.relative_to(REPO_ROOT)) if src_p.is_relative_to(REPO_ROOT) else str(src_p)
        key_lines = []
        for offset, line in enumerate(src_lines):
            if any(tok in line for tok in ("rfft", "1:7", "7:", "fft_k", "k1_6", "k7_12")):
                key_lines.append({"line": start_line + offset, "code": line.rstrip()})
        audited[fn_name] = {
            "source_file": src_file,
            "start_line": start_line,
            "key_fft_lines": key_lines,
        }
        print(f"  {fn_name} ({src_file}:{start_line}): {len(key_lines)} FFT lines inspected", flush=True)

    return {
        "functions_audited": audited,
        "root_cause_diagnosis": (
            "All three preflight validators checked only (1) max_{k in 1..6} |c_k| > 1e-4 and "
            "(2) max_{k in 7..12} |c_k| < 1e-5. Because harmonics k=1..5 have O(1e-2..1e-1) amplitude, "
            "the aggregate slice fft_mag[:, 1:7].max() always passed > 1e-4 even though k=6 is "
            "algebraically identically zero (float32 ~1e-8..1e-7, float64 ~1e-17..1e-16). "
            "No per-harmonic lower-bound assertion on k=6 was present."
        ),
        "algebraic_explanation": (
            "Although the circuit contains 6 data-encoding RZ(phi) gates (3 in layer 1 on {q0,q1,q2} "
            "with eigenvalues in {-3/2, -1/2, +1/2, +3/2} and 3 in layer 2 on {q1,q2,q3} with the same "
            "eigenvalue spectrum), the maximal frequency difference Delta_lambda = 6 can only arise "
            "between computational basis paths reaching +3 (all three qubits |0> in L1 and L2) and -3 "
            "(all three qubits |1> in L1 and L2). After Layer 2, a single sequential ring-CNOT "
            "(q0->q1->q2->q3->q0) followed by single-qubit RZ/RY and single-body mean(Z_q) observable "
            "maps local readout terms to strings with at most two X/Y flips on the "
            "Layer-2 output qubits; specifically, no term in U_tail^dagger (mean_q Z_q) U_tail flips "
            "all three qubits {q1,q2,q3} simultaneously (weight-3 X/Y operator required to couple "
            "|000> <-> |111> on {q1,q2,q3}), so the k=6 Fourier amplitude vanishes identically for "
            "all variational parameters."
        ),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Verify exact k_max=5 Fourier spectrum of QFH circuits.")
    ap.add_argument(
        "--random-only",
        action="store_true",
        help="Run only Test A (random parameters in complex64/complex128) and Test C (code inspection); requires no checkpoints or data cache.",
    )
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR, help="Path to 04_checkpoints directory.")
    ap.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE_FILE, help="Path to themol_70k_features.pt.")
    ap.add_argument(
        "--v2-test-cache",
        type=Path,
        default=BENCH_DIR / "01_data_and_cache" / "cache" / "v2_3dlite" / "cache_3dlite_test_7016.pt",
        help="Path to cache_3dlite_test_7016.pt.",
    )
    ap.add_argument("--n-samples", type=int, default=100, help="Number of random z_m vectors for Test A.")
    ap.add_argument("--n-eval", type=int, default=64, help="Number of test molecules for Test B.")
    ap.add_argument(
        "--output",
        type=Path,
        default=BENCH_DIR / "06_logs_and_scratch/k5_spectrum_audit_work/results/spectrum_verification.json",
        help="Output JSON path (default: results directory spectrum_verification.json).",
    )
    ap.add_argument("--no-write", action="store_true", help="Do not write output JSON file to disk.")
    return ap.parse_args(argv)


def valid_bins(row):
    for precision, tolerance in (("raw_complex64", 1e-5), ("raw_complex128", 1e-14)):
        spec = row[precision]
        bins = spec["max_abs_by_k"]
        if not (spec["n_samples"] > 0 and 0 <= spec["max_k6_to_k64"] < tolerance
                and all(math.isfinite(bins[f"k{i}"]) and bins[f"k{i}"] > 0 for i in range(1, 6))
                and all(0 <= bins[f"k{i}"] < tolerance for i in range(6, 9))):
            return False
    return row["raw_complex128"]["max_abs_by_k"]["k5"] > 1e-10


def complete_spectrum(data):
    """Accept the archived schema without status only if all expected spectra exist."""
    expected = {f"V1_{arm}_s{seed}" for arm in ("SymPhysQFHHeadDynAmp",
                "SymPhysQFH_2Scalar_100ep", "SymPhysQFH_1Scalar_100ep") for seed in (42, 43, 44)}
    expected.update(f"V2_QFH_DynAmp_StageB_s{s}" for s in (42, 123, 2026))
    try:
        a, b = data["test_a_random_params"], data["test_b_trained_checkpoints"]
        v = data["verdict"]
        return (v["confirmed_exact_k_max_equals_5"] is True
                and v.get("test_b_status", "completed") == "completed"
                and 0 <= v["test_b_c128_max_k6"] < 1e-14
                and v["test_a_c128_min_of_max_k5"] > 1e-3
                and 0 <= v["test_a_c128_max_k6"] < 1e-14
                and 0 <= v["all_tests_c64_max_k6"] < 1e-5
                and bool(data["test_c_code_inspection"]["root_cause_diagnosis"])
                and set(a) == {"SymPhysQFHHead", "SymPhysQFHHeadSingleScalar", "SymPhysQFHHeadDynAmp"}
                and set(b) == expected and len({row["checkpoint"] for row in b.values()}) == 12
                and all(valid_bins(row) for row in [*a.values(), *b.values()]))
    except (KeyError, TypeError, AttributeError, ValueError):
        return False


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    f64_equiv_err = verify_f64_wrapper_equivalence()
    test_a = run_test_a(n_samples=args.n_samples)

    can_run_b = (
        (not args.random_only)
        and args.ckpt_dir.is_dir()
        and args.cache_file.is_file()
        and args.v2_test_cache.is_file()
    )
    if not can_run_b and not args.random_only:
        raise FileNotFoundError("Full audit requires the checkpoints and both caches. See ZENODO_FILES.csv or use --random-only --no-write.")
    if can_run_b:
        test_b: Dict[str, Any] = run_test_b(
            ckpt_dir=args.ckpt_dir,
            cache_file=args.cache_file,
            v2_test_cache=args.v2_test_cache,
            n_eval=args.n_eval,
        )
        test_b_status = "completed"
    else:
        reason = "random_only_flag" if args.random_only else "missing_checkpoints_or_cache"
        print(f"\n=== [Test B] Skipped ({reason}) ===", flush=True)
        test_b = {}
        test_b_status = f"skipped:{reason}"

    test_c = run_test_c()

    # Global assertions summarizing the verified finding
    c128_k5_min = min(v["raw_complex128"]["max_abs_by_k"]["k5"] for v in test_a.values())
    c128_k6_max_a = max(v["raw_complex128"]["max_abs_by_k"]["k6"] for v in test_a.values())
    c128_k6_max_b = max((v["raw_complex128"]["max_abs_by_k"]["k6"] for v in test_b.values()), default=0.0)
    c64_k6_max_all = max(
        [v["raw_complex64"]["max_abs_by_k"]["k6"] for v in test_a.values()]
        + [v["raw_complex64"]["max_abs_by_k"]["k6"] for v in test_b.values()]
    )

    verdict = {
        "confirmed_exact_k_max_equals_5": bool(c128_k5_min > 1e-3 and max(c128_k6_max_a, c128_k6_max_b) < 1e-14),
        "test_a_c128_min_of_max_k5": float(f"{c128_k5_min:.4e}"),
        "test_a_c128_max_k6": float(f"{c128_k6_max_a:.4e}"),
        "test_b_status": test_b_status,
        "test_b_c128_max_k6": float(f"{c128_k6_max_b:.4e}") if test_b else None,
        "all_tests_c64_max_k6": float(f"{c64_k6_max_all:.4e}"),
        "f32_vs_f64_wrapper_max_diff": float(f"{f64_equiv_err:.4e}"),
    }

    payload = {
        "environment": {
            "python_executable": Path(sys.executable).name,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "verdict": verdict,
        "test_a_random_params": test_a,
        "test_b_trained_checkpoints": test_b,
        "test_c_code_inspection": test_c,
    }
    if not verdict["confirmed_exact_k_max_equals_5"] or not all(valid_bins(row) for row in [*test_a.values(), *test_b.values()]):
        raise ValueError("128-point spectrum check failed")
    if args.random_only:
        verdict["test_b_status"] = "skipped:random_only_flag"
        if args.output.name == "spectrum_verification.json":
            args.output = args.output.with_name("spectrum_random_only.json")
    elif not complete_spectrum(payload):
        raise ValueError("Incomplete 12-checkpoint spectrum")
    if not args.no_write:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\n[STEP 0 DONE] Saved {args.output} in {payload['elapsed_sec']:.2f}s")
    else:
        print(f"\n[STEP 0 DONE] (--no-write) Completed in {payload['elapsed_sec']:.2f}s")
    print(f"[VERDICT] {json.dumps(verdict, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
