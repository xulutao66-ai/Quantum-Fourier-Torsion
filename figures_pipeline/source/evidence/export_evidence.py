#!/usr/bin/env python3
"""Read-only evidence exporter for npj Quantum Information figure redrawing.

Reads ONLY archived source files, split manifests, JSON/CSV summaries, and
already-cached prediction tensors under benchmark_70k/. Never trains models,
never loads model weights for inference, never recomputes external methods,
and never writes outside benchmark_70k/06_logs_and_scratch/exported_evidence/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[2]
OUT_DIR = ROOT / "benchmark_70k/06_logs_and_scratch/exported_evidence"
BENCH = ROOT / "benchmark_70k"
SRC_MOD = BENCH / "02_src_models_and_training"
SRC_V2 = SRC_MOD / "v2_3dlite"
SRC_QFH = SRC_MOD / "v2_3dlite_qfh"
SRC_EVAL = BENCH / "03_src_benchmarks_and_eval"
RES_DIR = BENCH / "05_results_and_figures"
SPLIT_DIR = BENCH / "01_data_and_cache" / "splits"
MS_CSV = ROOT / "manuscript" / "tables_and_figures" / "csv_tables"

for p in (SRC_MOD, SRC_V2, SRC_QFH):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import heads as heads_mod
import model_3dlite as m3d_mod
import model_3dlite_qfh as mqfh_mod
import models as models_mod
import rebuttal_models as reb_mod


def rel_path(p: Path) -> str:
    return p.resolve().relative_to(ROOT.resolve()).as_posix()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            clean = {}
            for k in fieldnames:
                v = r.get(k, "")
                if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                    clean[k] = ""
                else:
                    clean[k] = v
            w.writerow(clean)
    return len(rows)


def read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv_rows(p: Path) -> List[Dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def extract_snippet(src: Path, start_line: int, end_line: int, label: str) -> str:
    lines = src.read_text(encoding="utf-8").splitlines()
    end_line = min(end_line, len(lines))
    header = f"# === {label} | source: {rel_path(src)} (L{start_line}-L{end_line}) ===\n"
    body = "\n".join(f"{ln:4d}: {lines[ln - 1]}" for ln in range(start_line, end_line + 1))
    return header + body + "\n\n"


def export_code_excerpts() -> List[Dict[str, Any]]:
    code_dir = OUT_DIR / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "code/01_models_backbones.py.txt",
            [
                (SRC_MOD / "models.py", 23, 60, "fourier_basis, align_zero_gauge, reverse_batch_axis"),
                (SRC_MOD / "models.py", 129, 191, "SPDTransformerLayer"),
                (SRC_MOD / "models.py", 193, 371, "GrappaGPS (3-layer D-MPNN + 2-layer SPD Transformer + 1-4 steric + symmetric readout + head_even/head_odd/gate_net)"),
            ],
        ),
        (
            "code/02_heads_and_qfh_circuit.py.txt",
            [
                (SRC_MOD / "heads.py", 37, 81, "ChiralGate (281 params) & FourierMLPHead"),
                (SRC_MOD / "heads.py", 171, 385, "_build_4qubit_tables, SymPhysQFHHead (1,139 params), SymPhysQFHHeadDynAmp (1,143 params)"),
            ],
        ),
        (
            "code/03_v2_3dlite_radar_and_model.py.txt",
            [
                (SRC_V2 / "extract_3dlite_cache.py", 48, 251, "split_rotor_sides, rodrigues_rotate_batch, compute_3dlite_radar_from_conformer (38 features)"),
                (SRC_V2 / "model_3dlite.py", 32, 200, "reverse_batch_3dlite & GrappaGPS3DLite (k=1..6 Fourier fusion + k=1..11 residual + achiral protection)"),
            ],
        ),
        (
            "code/04_v2_qfh_hybrid.py.txt",
            [
                (SRC_QFH / "model_3dlite_qfh.py", 41, 259, "GrappaGPS3DLiteQFHDynAmp (Stage A/B, E_3d_corr + QFH base, axis & FFT preflight)"),
            ],
        ),
        (
            "code/05_rebuttal_control_heads.py.txt",
            [
                (SRC_MOD / "rebuttal_models.py", 46, 261, "SymPhysQFHHeadSingleScalar, BoundedClassicalFourierHead, ClassicDynAmpFourierHead, GrappaGPSWithHead"),
                (SRC_MOD / "rebuttal_models.py", 263, 365, "GrappaGPS3DLiteClassDyn"),
            ],
        ),
        (
            "code/06_loss_ensemble_top3_protocol.py.txt",
            [
                (SRC_MOD / "train_backbone.py", 145, 195, "compute_composite_loss (L1 + Boltz + Span + CircDiff + AchiralGate L1)"),
                (SRC_EVAL / "eval_v2_final_blind_test.py", 540, 603, "3-seed ensemble mean(pred_raw) before Zero-Gauge alignment"),
                (SRC_EVAL / "run_phase1_audits.py", 256, 273, "top3_prescreening_arrays (np.argsort[:3] & 1RT hit / regret)"),
                (SRC_EVAL / "run_step5_final_test.py", 669, 730, "select_representative_molecules (median-MAE deterministic selector)"),
                (SRC_EVAL / "run_step5_final_test.py", 1376, 1405, "Step 5 frozen head seed-averaged curve aggregation"),
            ],
        ),
    ]
    manifest_entries = []
    for rel_out, parts in specs:
        out_p = OUT_DIR / rel_out
        txt = "".join(extract_snippet(src, s, e, lbl) for src, s, e, lbl in parts)
        out_p.write_text(txt, encoding="utf-8")
        src_list = "; ".join(f"{rel_path(src)}:L{s}-L{e}" for src, s, e, _ in parts)
        manifest_entries.append({
            "export_relpath": rel_out,
            "source_relpath": src_list,
            "version": "locked_70k_v1_v2",
            "script_line_or_key": "line_excerpts",
            "split": "code_only",
            "model": "all_locked_architectures",
            "units": "source_lines",
            "sha256": sha256_file(out_p),
            "row_count": len(txt.splitlines()),
            "aggregation": "verbatim_excerpt",
            "missing_reason": "",
        })
    return manifest_entries


def export_circuit_ops() -> Tuple[int, Dict[str, Any]]:
    """Expand the exact physical gate sequence of SymPhysQFHHead / SymPhysQFHHeadDynAmp."""
    rows: List[Dict[str, Any]] = []
    seq = 0

    def add_gate(block: str, op: str, wire: Any, ctrl: Any, tgt: Any, angle_expr: str, theta_idx: Any, sline: str) -> None:
        nonlocal seq
        seq += 1
        rows.append({
            "seq": seq,
            "block": block,
            "op": op,
            "wire": wire,
            "control": ctrl,
            "target": tgt,
            "angle_expr": angle_expr,
            "theta_index": theta_idx,
            "source_file": "benchmark_70k/02_src_models_and_training/heads.py",
            "source_line": sline,
        })

    # rot shape: [B, 3, 4, 2] -> flattened index = block*8 + q*2 + {0:ry, 1:rz}
    # Block 0 (phi-independent): for q in 0..3: RY then RZ; then ring CNOT (0->1, 1->2, 2->3, 3->0)
    for q in range(4):
        add_gate("block0_var", "RY", q, "", "", f"theta_b0_q{q}_ry", 0 * 8 + q * 2 + 0, "L246-L247;L331-L332")
        add_gate("block0_var", "RZ", q, "", "", f"theta_b0_q{q}_rz", 0 * 8 + q * 2 + 1, "L246-L248;L331-L333")
    for q in range(4):
        add_gate("block0_ent", "CNOT", "", q, (q + 1) % 4, "", "", "L179-L183;L249;L334")

    # Data Re-uploading Layer 1: RZ(phi) on {q0, q1, q2} (applied simultaneously as diagonal phase)
    for q in (0, 1, 2):
        add_gate("data_layer1", "RZ", q, "", "", "phi_rad", "", "L213;L229-L233;L252;L336")

    # Block 1: for q in 0..3: RY then RZ; then ring CNOT
    for q in range(4):
        add_gate("block1_var", "RY", q, "", "", f"theta_b1_q{q}_ry", 1 * 8 + q * 2 + 0, "L255-L256;L338-L339")
        add_gate("block1_var", "RZ", q, "", "", f"theta_b1_q{q}_rz", 1 * 8 + q * 2 + 1, "L255-L257;L338-L340")
    for q in range(4):
        add_gate("block1_ent", "CNOT", "", q, (q + 1) % 4, "", "", "L179-L183;L258;L341")

    # Data Re-uploading Layer 2: RZ(phi) on {q1, q2, q3}
    for q in (1, 2, 3):
        add_gate("data_layer2", "RZ", q, "", "", "phi_rad", "", "L214;L229-L233;L261;L343")

    # Pre-Block-2 Ring CNOT, then Block 2: RZ then RY (reversed order so both active before Z measurement)
    for q in range(4):
        add_gate("block2_ent", "CNOT", "", q, (q + 1) % 4, "", "", "L179-L183;L264;L345")
    for q in range(4):
        add_gate("block2_var", "RZ", q, "", "", f"theta_b2_q{q}_rz", 2 * 8 + q * 2 + 1, "L265-L266;L346-L347")
        add_gate("block2_var", "RY", q, "", "", f"theta_b2_q{q}_ry", 2 * 8 + q * 2 + 0, "L265-L267;L346-L348")

    n_rows = write_csv(
        OUT_DIR / "circuit_ops.csv",
        ["seq", "block", "op", "wire", "control", "target", "angle_expr", "theta_index", "source_file", "source_line"],
        rows,
    )
    summary = {
        "total_gates": len(rows),
        "n_data_rz": sum(1 for r in rows if r["block"].startswith("data_")),
        "n_param_ry": sum(1 for r in rows if r["op"] == "RY"),
        "n_param_rz": sum(1 for r in rows if r["op"] == "RZ" and not r["block"].startswith("data_")),
        "n_cnot": sum(1 for r in rows if r["op"] == "CNOT"),
    }
    return n_rows, summary


def export_head_params() -> Tuple[int, Dict[str, int]]:
    """Instantiate standalone modules (no checkpoint weights loaded) and export exact named_parameters."""
    modules = [
        ("SymPhysQFHHead", heads_mod.SymPhysQFHHead(latent_dim=32), "benchmark_70k/02_src_models_and_training/heads.py:L187-L207"),
        ("SymPhysQFHHeadDynAmp", heads_mod.SymPhysQFHHeadDynAmp(latent_dim=32, bottleneck=12), "benchmark_70k/02_src_models_and_training/heads.py:L291-L313"),
        ("SymPhysQFHHeadSingleScalar", reb_mod.SymPhysQFHHeadSingleScalar(latent_dim=32), "benchmark_70k/02_src_models_and_training/rebuttal_models.py:L46-L67"),
        ("FourierMLPHead", heads_mod.FourierMLPHead(latent_dim=32), "benchmark_70k/02_src_models_and_training/heads.py:L54-L65"),
        ("OutputFastKANHead", heads_mod.OutputFastKANHead(latent_dim=32), "benchmark_70k/02_src_models_and_training/heads.py:L83-L107"),
        ("ImplicitPeriodicFiLMHead", heads_mod.ImplicitPeriodicFiLMHead(latent_dim=32), "benchmark_70k/02_src_models_and_training/heads.py:L129-L143"),
        ("LatentZ4Head", heads_mod.LatentZ4Head(latent_dim=32), "benchmark_70k/02_src_models_and_training/heads.py:L387-L406"),
        ("BoundedClassicalFourierHead_global", reb_mod.BoundedClassicalFourierHead(latent_dim=32, mode="global"), "benchmark_70k/02_src_models_and_training/rebuttal_models.py:L105-L139"),
        ("BoundedClassicalFourierHead_dynamp", reb_mod.BoundedClassicalFourierHead(latent_dim=32, mode="dynamp"), "benchmark_70k/02_src_models_and_training/rebuttal_models.py:L105-L139"),
        ("ClassicDynAmpFourierHead", reb_mod.ClassicDynAmpFourierHead(latent_dim=32), "benchmark_70k/02_src_models_and_training/rebuttal_models.py:L183-L202"),
        ("GrappaGPS_full_backbone", models_mod.GrappaGPS(), "benchmark_70k/02_src_models_and_training/models.py:L193-L272"),
        ("GrappaGPS3DLite_full", m3d_mod.GrappaGPS3DLite(), "benchmark_70k/02_src_models_and_training/v2_3dlite/model_3dlite.py:L42-L128"),
        ("GrappaGPS3DLiteQFHDynAmp_full", mqfh_mod.GrappaGPS3DLiteQFHDynAmp(), "benchmark_70k/02_src_models_and_training/v2_3dlite_qfh/model_3dlite_qfh.py:L41-L68"),
    ]
    rows: List[Dict[str, Any]] = []
    totals: Dict[str, int] = {}
    for mod_name, mod, src in modules:
        is_full = mod_name.endswith("_full") or mod_name.endswith("_backbone")
        tot_all = sum(p.numel() for p in mod.parameters())
        tot_tr = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        totals[mod_name] = tot_tr
        if not is_full:
            for pname, p in mod.named_parameters():
                rows.append({
                    "module_name": mod_name,
                    "tensor_name": pname,
                    "shape": "x".join(str(x) for x in p.shape),
                    "numel": int(p.numel()),
                    "requires_grad": bool(p.requires_grad),
                    "is_total_row": False,
                    "source_ref": src,
                })
        else:
            # Summarize full backbones by top-level submodule to keep CSV compact
            sub_map: Dict[str, List[Tuple[int, bool]]] = {}
            for pname, p in mod.named_parameters():
                top = pname.split(".")[0]
                if top in ("v2_net", "backbone") and len(pname.split(".")) > 1:
                    top = ".".join(pname.split(".")[:2])
                sub_map.setdefault(top, []).append((int(p.numel()), bool(p.requires_grad)))
            for sub_name, items in sub_map.items():
                n_all = sum(x[0] for x in items)
                n_tr = sum(x[0] for x in items if x[1])
                rows.append({
                    "module_name": mod_name,
                    "tensor_name": f"{sub_name}.*",
                    "shape": "submodule_group",
                    "numel": n_all,
                    "requires_grad": n_tr == n_all,
                    "is_total_row": False,
                    "source_ref": src,
                })
        rows.append({
            "module_name": mod_name,
            "tensor_name": "TOTAL_TRAINABLE",
            "shape": f"all={tot_all}",
            "numel": int(tot_tr),
            "requires_grad": True,
            "is_total_row": True,
            "source_ref": src,
        })
    n_rows = write_csv(
        OUT_DIR / "head_params.csv",
        ["module_name", "tensor_name", "shape", "numel", "requires_grad", "is_total_row", "source_ref"],
        rows,
    )
    return n_rows, totals


def export_cases() -> Tuple[int, int, Dict[str, Any]]:
    """Export 4x24=96 rows for cases 15011, 72018, 83115, 78942 + cases_meta.csv."""
    s5 = read_json(RES_DIR / "step5_v1_final_release" / "final_test_summary.json")
    splits_path = SPLIT_DIR / "themol_70k_scaffold_splits_v2.csv"
    v2_pt = torch.load(RES_DIR / "v2_3dlite" / "v2_test_per_mol_predictions.pt", map_location="cpu", weights_only=True)
    v2q_pt = torch.load(RES_DIR / "v2_3dlite_qfh" / "v2_qfh_test_per_mol_predictions.pt", map_location="cpu", weights_only=True)

    target_ids = [15011, 72018, 83115, 78942]
    split_lookup: Dict[int, Dict[str, str]] = {}
    with splits_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rid = int(r["id"])
            if rid in target_ids:
                split_lookup[rid] = r

    ids_v2 = v2_pt["ids"].numpy().tolist()
    id_to_v2pos = {int(rid): i for i, rid in enumerate(ids_v2)}
    ids_q = v2q_pt["ids"].numpy().tolist()
    id_to_qpos = {int(rid): i for i, rid in enumerate(ids_q)}

    rep_by_id = {int(m["record_id"]): m for m in s5["representative_molecules"]}
    case_rows: List[Dict[str, Any]] = []
    meta_rows: List[Dict[str, Any]] = []
    mae_checks: Dict[str, Any] = {}

    for rid in target_ids:
        m = rep_by_id[rid]
        sp = split_lookup[rid]
        assert sp["split"] == "test", f"Case {rid} is not in test split!"
        v2i = id_to_v2pos[rid]
        qi = id_to_qpos[rid]

        # Original cache order angles & targets in v2_pt (24 points before sorting)
        orig_ang_deg = np.rad2deg(v2_pt["angles_rad"][v2i].float().numpy())
        orig_dft_kj = v2_pt["targets_kj"][v2i].float().numpy()
        orig_dft_zg = orig_dft_kj - orig_dft_kj.min()
        order = np.argsort(orig_ang_deg)

        # Cross-verify angle & target alignment against final_test_summary.json
        s5_ang = np.asarray(m["angles_deg"], dtype=np.float64)
        s5_dft = np.asarray(m["dft_kj"], dtype=np.float64)
        max_ang_diff = float(np.max(np.abs(orig_ang_deg[order] - s5_ang)))
        max_dft_diff = float(np.max(np.abs(orig_dft_zg[order] - s5_dft)))
        assert max_ang_diff < 1e-3, f"Angle mismatch for {rid}: {max_ang_diff}"
        assert max_dft_diff < 1e-3, f"DFT mismatch for {rid}: {max_dft_diff}"

        # V1/V2/V2-QFH ensemble curves from cached .pt (separate regime from Step 5 frozen V1 heads!)
        v1_ens = v2_pt["v1_ens_pred_zg"][v2i].float().numpy()[order]
        v2_ens = v2_pt["v2_ens_pred_zg"][v2i].float().numpy()[order]
        v2q_ens = v2q_pt["v2_qfh_ens_pred_zg"][qi].float().numpy()[order]

        mlp_c = np.asarray(m["FourierMLPHead_kj"], dtype=np.float64)
        dyn_c = np.asarray(m["SymPhysQFHHeadDynAmp_kj"], dtype=np.float64)
        glob60_c = np.asarray(m["SymPhysQFHHead_kj"], dtype=np.float64)
        z4_c = np.asarray(m["LatentZ4Head_kj"], dtype=np.float64)

        for sort_idx in range(24):
            case_rows.append({
                "scan_id": rid,
                "source_index": int(sp["source_index"]),
                "cache_index": int(v2_pt["cache_indices"][v2i].item()),
                "sorted_index": sort_idx,
                "point_index": int(order[sort_idx]),
                "measured_angle_deg": round(float(s5_ang[sort_idx]), 6),
                "dft_rel_kjmol": round(float(s5_dft[sort_idx]), 6),
                "FourierMLP_rel_kjmol": round(float(mlp_c[sort_idx]), 6),
                "QFH_DynAmp_rel_kjmol": round(float(dyn_c[sort_idx]), 6),
                "QFH_Global_60ep_exploratory_rel_kjmol": round(float(glob60_c[sort_idx]), 6),
                "LatentZ4_rel_kjmol": round(float(z4_c[sort_idx]), 6),
                "V1_GrappaGPS_Ens_rel_kjmol": round(float(v1_ens[sort_idx]), 6),
                "V2_Classical_Ens_rel_kjmol": round(float(v2_ens[sort_idx]), 6),
                "V2_QFH_DynAmp_Ens_rel_kjmol": round(float(v2q_ens[sort_idx]), 6),
            })

        recomp_mlp = float(np.mean(np.abs(mlp_c - s5_dft)))
        recomp_dyn = float(np.mean(np.abs(dyn_c - s5_dft)))
        recomp_glob60 = float(np.mean(np.abs(glob60_c - s5_dft)))
        recomp_z4 = float(np.mean(np.abs(z4_c - s5_dft)))
        recomp_v1 = float(np.mean(np.abs(v1_ens - s5_dft)))
        recomp_v2 = float(np.mean(np.abs(v2_ens - s5_dft)))
        recomp_v2q = float(np.mean(np.abs(v2q_ens - s5_dft)))

        mae_checks[str(rid)] = {
            "max_ang_diff_deg": max_ang_diff,
            "max_dft_diff_kj": max_dft_diff,
            "FourierMLP_recomp_vs_json": (round(recomp_mlp, 4), m["mae"]["FourierMLPHead"]),
            "QFH_DynAmp_recomp_vs_json": (round(recomp_dyn, 4), m["mae"]["SymPhysQFHHeadDynAmp"]),
            "QFH_Global60_recomp_vs_json": (round(recomp_glob60, 4), m["mae"]["SymPhysQFHHead"]),
            "LatentZ4_recomp_vs_json": (round(recomp_z4, 4), m["mae"]["LatentZ4Head"]),
        }

        meta_rows.append({
            "scan_id": rid,
            "id_type": "sqlite_record_id",
            "source_index": int(sp["source_index"]),
            "cache_index": int(v2_pt["cache_indices"][v2i].item()),
            "test_eval_pos": int(m["eval_pos"]),
            "split": sp["split"],
            "group_key_sha256_prefix": hashlib.sha256(sp["group_key"].encode("utf-8")).hexdigest()[:12],
            "panel_title": m["panel_title"],
            "selection_rule": "median_FourierMLP_MAE_in_subgroup_non_cherry_picked (run_step5_final_test.py:L687-L702)",
            "dft_span_kjmol": round(float(m["true_span_kj"]), 4),
            "heavy_atoms": int(sp["heavy_atoms"]),
            "formal_charge": int(sp["formal_charge"]),
            "is_chiral": bool(m["is_chiral"]),
            "is_acyclic": bool(m["is_acyclic"]),
            "is_conjugated": bool(m["is_conjugated"]),
            "chiral_conj_basis": "RDKit_chiral_tags_in_meta[1]_and_central_bond_feature[4]",
            "primary_v1_frozen_regime": "Step5_frozen_V1_GrappaGPS_56k_mean_of_3seed_zg_curves_(s42/43/44);_QFH_Global_is_60ep_1seed_s42_exploratory",
            "FourierMLP_budget_seeds": "60ep_3seeds_s42_43_44_mean_zg",
            "QFH_DynAmp_budget_seeds": "100ep_3seeds_s42_43_44_mean_zg",
            "QFH_Global_60ep_budget_seeds": "60ep_1seed_s42_exploratory_NOT_matched_100ep",
            "LatentZ4_budget_seeds": "60ep_3seeds_s42_43_44_mean_zg",
            "bounded_classical_and_100ep_global_per_scan_status": "missing_not_saved_on_disk_no_recompute",
            "v2_columns_regime": "V1/V2/V2-QFH_3seed_raw_mean_then_ZeroGauge_separate_from_frozen_V1_comparison",
            "mae_FourierMLP": round(recomp_mlp, 4),
            "mae_QFH_DynAmp": round(recomp_dyn, 4),
            "mae_QFH_Global_60ep": round(recomp_glob60, 4),
            "mae_LatentZ4": round(recomp_z4, 4),
            "mae_V1_GrappaGPS_Ens": round(recomp_v1, 4),
            "mae_V2_Classical_Ens": round(recomp_v2, 4),
            "mae_V2_QFH_DynAmp_Ens": round(recomp_v2q, 4),
        })

    n_cases = write_csv(
        OUT_DIR / "cases.csv",
        [
            "scan_id", "source_index", "cache_index", "sorted_index", "point_index",
            "measured_angle_deg", "dft_rel_kjmol",
            "FourierMLP_rel_kjmol", "QFH_DynAmp_rel_kjmol",
            "QFH_Global_60ep_exploratory_rel_kjmol", "LatentZ4_rel_kjmol",
            "V1_GrappaGPS_Ens_rel_kjmol", "V2_Classical_Ens_rel_kjmol", "V2_QFH_DynAmp_Ens_rel_kjmol",
        ],
        case_rows,
    )
    n_meta = write_csv(OUT_DIR / "cases_meta.csv", list(meta_rows[0].keys()), meta_rows)
    return n_cases, n_meta, mae_checks


def export_calibration() -> int:
    """Export archived barrier-quartile & span calibration metrics (strictly separating matched 100ep vs exploratory 60ep)."""
    s5 = read_json(RES_DIR / "step5_v1_final_release" / "final_test_summary.json")
    p3 = read_json(RES_DIR / "rebuttal_suite" / "phase3_summary.json")
    v2_pt = torch.load(RES_DIR / "v2_3dlite" / "v2_test_per_mol_predictions.pt", map_location="cpu", weights_only=True)
    v2q_pt = torch.load(RES_DIR / "v2_3dlite_qfh" / "v2_qfh_test_per_mol_predictions.pt", map_location="cpu", weights_only=True)

    rows: List[Dict[str, Any]] = []
    q_edges = s5["chemical_subgroups"]["quartile_edges_kj"]  # [19.87, 30.48, 48.27]

    # 1. Matched 100-epoch, 3-seed (s42/43/44) Exp 2A + SymPhysQFHHeadDynAmp on frozen V1 56k (archived summary stats)
    exp2a_arms = p3["exp2a_v1_bounded_controls"]["arms"]
    for arm_name, d in exp2a_arms.items():
        sa_scales = [x["learned_scales"][0] for x in d.get("scale_audit_per_seed", [])]
        sa_ex = [x["pct_test_exceeding_2s_all"] for x in d.get("scale_audit_per_seed", [])]
        sa_q4 = [x["pct_exceeding_2s_by_quartile"]["Q4"] for x in d.get("scale_audit_per_seed", [])]
        rows.append({
            "regime": "V1_frozen_56k_100ep_3seed_matched",
            "model": arm_name,
            "epochs": 100,
            "n_seeds": d["n_seeds"],
            "seed_agg": "mean_over_3_seeds_42_43_44",
            "bin_type": "all_test_summary",
            "bin_label": "ALL_7016",
            "bin_low_kj": 0.0,
            "bin_high_kj": "",
            "n_scans": 7016,
            "dft_span_median_kj": 30.48,
            "pred_span_median_kj": "",
            "pred_span_p25_kj": "",
            "pred_span_p75_kj": "",
            "span_ratio_median": d["span_ratio_median_mean"],
            "curve_mae_kj": d["curve_MAE_mean"],
            "low_mae_1rt_kj": d["low_mae_1RT_mean"],
            "barrier_mae_kj": d["barrier_MAE_mean"],
            "q4_curve_mae_kj": d["Q4_curve_MAE_mean"],
            "learned_scale_even_mean_kj": round(statistics.mean(sa_scales), 4) if sa_scales else "",
            "exceed_2s_all_pct": round(statistics.mean(sa_ex), 4) if sa_ex else "",
            "exceed_2s_q4_pct": round(statistics.mean(sa_q4), 4) if sa_q4 else "",
            "source_ref": "rebuttal_suite/phase3_summary.json:exp2a_v1_bounded_controls",
            "note": "11-bin quantile curve not archived on disk (not recomputed); Q1-Q3 per-quartile MAE not saved in Exp 2A JSON",
        })

    # 2. Step 5 frozen V1 56k barrier quartiles Q1-Q4 (archived in final_test_summary.json)
    q_axis = s5["chemical_subgroups"]["axes"]["barrier_quartile"]
    q_bounds = [
        ("Q1 (<19.9 kJ/mol)", 0.0, q_edges[0]),
        ("Q2 (19.9-30.5)", q_edges[0], q_edges[1]),
        ("Q3 (30.5-48.3)", q_edges[1], q_edges[2]),
        ("Q4 (>=48.3 kJ/mol)", q_edges[2], ""),
    ]
    step5_model_specs = [
        ("SymPhysQFHHeadDynAmp", "V1_frozen_56k_100ep_3seed_matched", 100, 3, "mean_over_3_seeds_42_43_44"),
        ("FourierMLPHead", "V1_frozen_56k_60ep_3seed", 60, 3, "mean_over_3_seeds_42_43_44"),
        ("OutputFastKANHead", "V1_frozen_56k_60ep_3seed", 60, 3, "mean_over_3_seeds_42_43_44"),
        ("ImplicitPeriodicFiLMHead", "V1_frozen_56k_60ep_3seed", 60, 3, "mean_over_3_seeds_42_43_44"),
        ("LatentZ4Head", "V1_frozen_56k_60ep_3seed", 60, 3, "mean_over_3_seeds_42_43_44"),
        ("SymPhysQFHHead", "V1_frozen_56k_60ep_1seed_EXPLORATORY_DO_NOT_MIX", 60, 1, "single_seed_s42_only"),
    ]
    for mname, regime, ep, ns, sagg in step5_model_specs:
        for qlabel, lo, hi in q_bounds:
            qd = q_axis[qlabel]
            md = qd["models"][mname]
            rows.append({
                "regime": regime,
                "model": mname,
                "epochs": ep,
                "n_seeds": ns,
                "seed_agg": sagg,
                "bin_type": "barrier_quartile",
                "bin_label": qlabel.split(" ")[0],
                "bin_low_kj": lo,
                "bin_high_kj": hi,
                "n_scans": qd["n"],
                "dft_span_median_kj": qd["true_span_median"],
                "pred_span_median_kj": "",
                "pred_span_p25_kj": "",
                "pred_span_p75_kj": "",
                "span_ratio_median": md["span_ratio_median"],
                "curve_mae_kj": md["curve_MAE"],
                "low_mae_1rt_kj": md["low_mae_1RT"],
                "barrier_mae_kj": "",
                "q4_curve_mae_kj": md["curve_MAE"] if qlabel.startswith("Q4") else "",
                "learned_scale_even_mean_kj": "",
                "exceed_2s_all_pct": "",
                "exceed_2s_q4_pct": "",
                "source_ref": "step5_v1_final_release/final_test_summary.json:chemical_subgroups.barrier_quartile",
                "note": "11-bin pred_span curve in old Fig S1 was computed in memory without dumping JSON",
            })

    # 3. Archived cached per-scan predictions for V1, V2 Classical, V2-QFH Ensembles -> exact 11-quantile-bin calibration
    #    (computed strictly from already-archived .pt predictions; zero model inference!)
    targs = v2_pt["targets_kj"].float().numpy()
    t_zg = targs - targs.min(axis=1, keepdims=True)
    true_span = t_zg.max(axis=1)
    bins = np.unique(np.quantile(true_span, np.linspace(0.0, 0.98, 12)))

    cached_models = [
        ("V1_GrappaGPS_Ens", v2_pt["v1_ens_pred_zg"].float().numpy(), "V1_56k_3seed_ensemble_archived_pt"),
        ("V2_Classical_Ens", v2_pt["v2_ens_pred_zg"].float().numpy(), "V2_56k_3seed_ensemble_archived_pt"),
        ("V2_QFH_DynAmp_Ens", v2q_pt["v2_qfh_ens_pred_zg"].float().numpy(), "V2_QFH_56k_3seed_ensemble_archived_pt"),
    ]
    for mname, pred_zg, reg in cached_models:
        p_span = pred_zg.max(axis=1) - pred_zg.min(axis=1)
        scan_mae = np.abs(pred_zg - t_zg).mean(axis=1)
        bar_err = np.abs(p_span - true_span)
        for bi, (lo, hi) in enumerate(zip(bins[:-1], bins[1:]), 1):
            mask = (true_span >= lo) & (true_span < hi)
            if mask.sum() < 5:
                continue
            ts_m = true_span[mask]
            ps_m = p_span[mask]
            rows.append({
                "regime": reg,
                "model": mname,
                "epochs": "",
                "n_seeds": 3,
                "seed_agg": "3seed_raw_mean_then_ZeroGauge",
                "bin_type": "quantile_11bin_0_to_98pct",
                "bin_label": f"B{bi:02d}",
                "bin_low_kj": round(float(lo), 4),
                "bin_high_kj": round(float(hi), 4),
                "n_scans": int(mask.sum()),
                "dft_span_median_kj": round(float(np.median(ts_m)), 4),
                "pred_span_median_kj": round(float(np.median(ps_m)), 4),
                "pred_span_p25_kj": round(float(np.percentile(ps_m, 25)), 4),
                "pred_span_p75_kj": round(float(np.percentile(ps_m, 75)), 4),
                "span_ratio_median": round(float(np.median(ps_m / np.maximum(ts_m, 1e-6))), 4),
                "curve_mae_kj": round(float(np.mean(scan_mae[mask])), 4),
                "low_mae_1rt_kj": "",
                "barrier_mae_kj": round(float(np.mean(bar_err[mask])), 4),
                "q4_curve_mae_kj": "",
                "learned_scale_even_mean_kj": "",
                "exceed_2s_all_pct": "",
                "exceed_2s_q4_pct": "",
                "source_ref": "v2_3dlite/v2_test_per_mol_predictions.pt;v2_3dlite_qfh/v2_qfh_test_per_mol_predictions.pt",
                "note": "Derived directly from archived .pt test predictions without re-running inference; separate from V1 frozen heads",
            })

    return write_csv(
        OUT_DIR / "calibration.csv",
        [
            "regime", "model", "epochs", "n_seeds", "seed_agg", "bin_type", "bin_label",
            "bin_low_kj", "bin_high_kj", "n_scans", "dft_span_median_kj", "pred_span_median_kj",
            "pred_span_p25_kj", "pred_span_p75_kj", "span_ratio_median", "curve_mae_kj",
            "low_mae_1rt_kj", "barrier_mae_kj", "q4_curve_mae_kj", "learned_scale_even_mean_kj",
            "exceed_2s_all_pct", "exceed_2s_q4_pct", "source_ref", "note",
        ],
        rows,
    )


def export_grid_and_batch() -> Tuple[int, int]:
    """Export grid.csv (M=12,24,36,72, n=30) and batch.csv (BS=1..64 + external serial ceilings)."""
    raw = read_json(RES_DIR / "resource_profile" / "resource_raw_metrics.json")
    res_d = raw["resolution_scaling"]
    batch_d = raw["batch_throughput_scaling"]
    sum_rows = {r["method"]: r for r in raw["summary_table"]}
    n_mol = int(res_d["n_molecules"])
    threads = int(raw["hardware"]["pinned_threads"])

    grid_rows: List[Dict[str, Any]] = []
    proto_map = [
        ("pure_evaluation", "track_a_pure_eval_p50_ms", "median_p50"),
        ("end_to_end_2d_to_pes", "track_b_e2e_p50_ms", "median_p50"),
        ("end_to_end_2d_to_pes", "track_b_e2e_mean_ms", "mean"),
    ]
    for proto, jkey, stat in proto_map:
        for model_k, mvals in res_d[jkey].items():
            for M in res_d["resolutions"]:
                v = mvals.get(str(M))
                grid_rows.append({
                    "model": model_k,
                    "protocol": proto,
                    "M": int(M),
                    "n": n_mol,
                    "statistic": stat,
                    "latency_ms": "" if v is None else round(float(v), 4),
                    "threads": threads,
                })
    n_grid = write_csv(
        OUT_DIR / "grid.csv",
        ["model", "protocol", "M", "n", "statistic", "latency_ms", "threads"],
        grid_rows,
    )

    batch_rows: List[Dict[str, Any]] = []
    for mname, bs_map in batch_d.items():
        rss = sum_rows[mname]["peak_rss_mb"]
        for bs_str in ("1", "8", "16", "32", "64"):
            if bs_str in bs_map:
                b = bs_map[bs_str]
                batch_rows.append({
                    "model": mname,
                    "batch_size": int(bs_str),
                    "scope": "neural_forward_only_excludes_1conf_embedding_and_2d_featurization",
                    "scans_per_s": round(float(b["scans_per_sec"]), 4),
                    "speedup_vs_bs1": round(float(b["speedup_vs_bs1"]), 4),
                    "peak_rss_mb": round(float(rss), 2),
                    "threads": threads,
                })
    for mname in ("MMFF94s", "OpenFF_Sage_2.3.0", "AIMNet2_wB97M_D3", "GFN2_xTB"):
        r = sum_rows[mname]
        p50 = float(r["track_b_p50_ms"])
        batch_rows.append({
            "model": mname,
            "batch_size": 1,
            "scope": "external_serial_end_to_end_ceiling_from_p50_ms",
            "scans_per_s": round(1000.0 / p50, 4),
            "speedup_vs_bs1": 1.0,
            "peak_rss_mb": round(float(r["peak_rss_mb"]), 2),
            "threads": threads,
        })
    n_batch = write_csv(
        OUT_DIR / "batch.csv",
        ["model", "batch_size", "scope", "scans_per_s", "speedup_vs_bs1", "peak_rss_mb", "threads"],
        batch_rows,
    )
    return n_grid, n_batch


def export_frozen() -> int:
    """Export frozen.csv: V1 frozen 56k (both Step 5 suite and Phase 3 100-ep matched controls + Step 5 paired CI)."""
    s5 = read_json(RES_DIR / "step5_v1_final_release" / "final_test_summary.json")
    p3 = read_json(RES_DIR / "rebuttal_suite" / "phase3_summary.json")
    t4 = {r["model"]: r for r in read_csv_rows(MS_CSV / "table4_part6a_downstream_thermo_test_7016.csv")}
    t4_map = {
        "FourierMLPHead": "FourierMLP (56k)",
        "OutputFastKANHead": "OutputFastKAN (56k)",
        "ImplicitPeriodicFiLMHead": "ImplicitFiLM (56k)",
        "LatentZ4Head": "LatentZ4 (Q) (56k)",
        "SymPhysQFHHead": "SymPhysQFH (Global) (56k)",
        "SymPhysQFHHeadDynAmp": "SymPhysQFH-DynAmp (Q) (56k)",
    }
    epochs_map = {
        "FourierMLPHead": 60,
        "OutputFastKANHead": 60,
        "ImplicitPeriodicFiLMHead": 60,
        "LatentZ4Head": 60,
        "SymPhysQFHHead": 60,
        "SymPhysQFHHeadDynAmp": 100,
    }

    rows: List[Dict[str, Any]] = []
    # Step 5 frozen V1 56k heads
    for hname, d in s5["heads_56k"].items():
        r4 = t4.get(t4_map.get(hname, ""), {})
        ci_mae = s5["paired_bootstrap_56k_curve_MAE"].get(f"{hname}_minus_FourierMLPHead", {})
        ci_1rt = s5["paired_bootstrap_56k_low_mae_1RT"].get(f"{hname}_minus_FourierMLPHead", {})
        rows.append({
            "suite": "step5_v1_frozen_56k",
            "is_exploratory": hname.startswith("SymPhysQFHHead") and hname != "SymPhysQFHHeadDynAmp",
            "model": hname,
            "params": d["params"],
            "epochs": epochs_map.get(hname, 60),
            "lr_schedule": "grouped_3e-3_1e-2" if hname == "SymPhysQFHHeadDynAmp" else "single_3e-3_cosine",
            "n_seeds": d["n_seeds"],
            "seeds": ";".join(str(x) for x in d["seeds"]),
            "split": "test",
            "n_scans": 7016,
            "curve_mae_mean": d["curve_MAE_mean"],
            "curve_mae_std": "" if d["n_seeds"] == 1 else d["curve_MAE_std"],
            "curve_rmse_mean": d["curve_RMSE_mean"],
            "low_mae_1rt_mean": d["low_mae_1RT_mean"],
            "low_mae_1rt_std": "" if d["n_seeds"] == 1 else d["low_mae_1RT_std"],
            "barrier_mae_mean": r4.get("barrier_MAE", ""),
            "achiral_mae_mean": d["achiral_MAE_mean"],
            "chiral_mae_mean": d["chiral_MAE_mean"],
            "span_ratio_median_mean": d["span_ratio_median_mean"],
            "curve_bias_mean": d["curve_bias_mean"],
            "boltzmann_jsd_298k": r4.get("boltzmann_JSD_298K", ""),
            "paired_diff_vs_FourierMLP_mae": ci_mae.get("diff_mean", ""),
            "paired_ci95_low_mae": ci_mae.get("ci95_low", ""),
            "paired_ci95_high_mae": ci_mae.get("ci95_high", ""),
            "paired_diff_vs_FourierMLP_1rt": ci_1rt.get("diff_mean", ""),
            "paired_ci95_low_1rt": ci_1rt.get("ci95_low", ""),
            "paired_ci95_high_1rt": ci_1rt.get("ci95_high", ""),
            "source_ref": "step5_v1_final_release/final_test_summary.json",
        })

    # Phase 3 Exp 2A matched 100-epoch 3-seed bounded classical & global quantum controls
    for arm, d in p3["exp2a_v1_bounded_controls"]["arms"].items():
        rows.append({
            "suite": "phase3_exp2a_100ep_matched_controls",
            "is_exploratory": False,
            "model": arm,
            "params": d["params"],
            "epochs": 100,
            "lr_schedule": "grouped_3e-3_1e-2_cosine",
            "n_seeds": d["n_seeds"],
            "seeds": "42;43;44",
            "split": "test",
            "n_scans": 7016,
            "curve_mae_mean": d["curve_MAE_mean"],
            "curve_mae_std": d["curve_MAE_std"],
            "curve_rmse_mean": d["curve_RMSE_mean"],
            "low_mae_1rt_mean": d["low_mae_1RT_mean"],
            "low_mae_1rt_std": d["low_mae_1RT_std"],
            "barrier_mae_mean": d["barrier_MAE_mean"],
            "achiral_mae_mean": d["achiral_MAE_mean"],
            "chiral_mae_mean": d["chiral_MAE_mean"],
            "span_ratio_median_mean": d["span_ratio_median_mean"],
            "curve_bias_mean": d["curve_bias_mean"],
            "boltzmann_jsd_298k": d["boltzmann_JSD_298K_mean"],
            "paired_diff_vs_FourierMLP_mae": "",
            "paired_ci95_low_mae": "",
            "paired_ci95_high_mae": "",
            "paired_diff_vs_FourierMLP_1rt": "",
            "paired_ci95_low_1rt": "",
            "paired_ci95_high_1rt": "",
            "source_ref": "rebuttal_suite/phase3_summary.json:exp2a_v1_bounded_controls",
        })

    return write_csv(OUT_DIR / "frozen.csv", list(rows[0].keys()), rows)


def export_scaling() -> int:
    """Export scaling.csv: per-seed & aggregate LegacyAxisGNN and GrappaGPS across 2k/10k/56k."""
    s5 = read_json(RES_DIR / "step5_v1_final_release" / "final_test_summary.json")
    n_map = {"train_2k": 2000, "train_10k": 10000, "train_full": 56120}
    rows: List[Dict[str, Any]] = []
    for model_name in ("LegacyAxisGNN", "GrappaGPS"):
        for sk in ("train_2k", "train_10k", "train_full"):
            d = s5["backbones"][model_name][sk]
            # Per-seed rows
            for s_str, sd in sorted(d["per_seed"].items(), key=lambda kv: int(kv[0])):
                rows.append({
                    "model": model_name,
                    "scale": sk,
                    "n_train": n_map[sk],
                    "record_type": "per_seed",
                    "seed": int(s_str),
                    "n_seeds": 1,
                    "params": d["params"],
                    "split": "test",
                    "n_eval": 7016,
                    "curve_mae": sd["curve_MAE"],
                    "curve_mae_std": "",
                    "curve_rmse": sd["curve_RMSE"],
                    "low_mae_1rt": sd["low_mae_1RT"],
                    "low_mae_1rt_std": "",
                    "achiral_mae": sd["achiral_MAE"],
                    "chiral_mae": sd["chiral_MAE"],
                })
            # Aggregate row
            is_single = d["n_seeds"] == 1
            rows.append({
                "model": model_name,
                "scale": sk,
                "n_train": n_map[sk],
                "record_type": "aggregate",
                "seed": ";".join(str(x) for x in d["seeds"]),
                "n_seeds": d["n_seeds"],
                "params": d["params"],
                "split": "test",
                "n_eval": 7016,
                "curve_mae": d["curve_MAE_mean"],
                "curve_mae_std": "" if is_single else d["curve_MAE_std"],
                "curve_rmse": d["curve_RMSE_mean"],
                "low_mae_1rt": d["low_mae_1RT_mean"],
                "low_mae_1rt_std": "" if is_single else d["low_mae_1RT_std"],
                "achiral_mae": d["achiral_MAE_mean"],
                "chiral_mae": d["chiral_MAE_mean"],
            })
    return write_csv(OUT_DIR / "scaling.csv", list(rows[0].keys()), rows)


def export_fewshot() -> int:
    """Export fewshot.csv: N=50..1000 per-seed & aggregate + fixed-head paired diffs (NO Best Quantum)."""
    p2 = read_json(RES_DIR / "rebuttal_suite" / "phase2_summary.json")
    fs_dir = BENCH / "04_checkpoints" / "Rebuttal_Controls" / "phase2_fewshot_runs"
    seeds = [int(s) for s in p2["seeds"]]
    grid: Dict[Tuple[int, str, int], Dict[str, Any]] = {}
    for jf in fs_dir.glob("*.json"):
        d = read_json(jf)
        grid[(int(d["n_train"]), d["head_name"], int(d["seed"]))] = d["test_metrics"]

    rows: List[Dict[str, Any]] = []
    for n_tr in (50, 100, 250, 500, 1000):
        # Per-seed rows with exact per-seed paired diffs against FourierMLPHead
        for hname in ("FourierMLPHead", "SymPhysQFHHead", "SymPhysQFHHeadDynAmp"):
            for s in seeds:
                tm = grid[(n_tr, hname, s)]
                cf = grid[(n_tr, "FourierMLPHead", s)]
                d_curve = "" if hname == "FourierMLPHead" else round(tm["curve_MAE"] - cf["curve_MAE"], 6)
                d_chiral = "" if hname == "FourierMLPHead" else round(tm["chiral_MAE"] - cf["chiral_MAE"], 6)
                rows.append({
                    "N_train": n_tr,
                    "record_type": "per_seed",
                    "model": f"GrappaGPS+{hname}",
                    "head": hname,
                    "seed": s,
                    "n_seeds": 1,
                    "shared_subset_rng": 42,
                    "epochs": 100,
                    "split": "test",
                    "n_eval": 7016,
                    "curve_mae": tm["curve_MAE"],
                    "curve_mae_std": "",
                    "chiral_mae": tm["chiral_MAE"],
                    "chiral_mae_std": "",
                    "low_mae_1rt": tm["low_mae_1RT"],
                    "barrier_mae": tm["barrier_MAE"],
                    "diff_vs_FourierMLP_curve_mae": d_curve,
                    "diff_vs_FourierMLP_curve_sd_pop": "",
                    "diff_vs_FourierMLP_curve_sd_samp": "",
                    "diff_vs_FourierMLP_chiral_mae": d_chiral,
                    "seed_wins_vs_FourierMLP": "" if hname == "FourierMLPHead" else (1 if d_curve < 0 else 0),
                })
            # Aggregate row
            dm = p2["by_n_train"][str(n_tr)]["models"][hname]
            if hname == "FourierMLPHead":
                dc_m = dc_sdp = dc_sds = dch_m = wins = ""
            else:
                dcs = [grid[(n_tr, hname, s)]["curve_MAE"] - grid[(n_tr, "FourierMLPHead", s)]["curve_MAE"] for s in seeds]
                dchs = [grid[(n_tr, hname, s)]["chiral_MAE"] - grid[(n_tr, "FourierMLPHead", s)]["chiral_MAE"] for s in seeds]
                dc_m = round(statistics.mean(dcs), 6)
                dc_sdp = round(statistics.pstdev(dcs), 6)
                dc_sds = round(statistics.stdev(dcs), 6)
                dch_m = round(statistics.mean(dchs), 6)
                wins = sum(1 for x in dcs if x < 0)
            rows.append({
                "N_train": n_tr,
                "record_type": "aggregate_5seed",
                "model": f"GrappaGPS+{hname}",
                "head": hname,
                "seed": ";".join(str(s) for s in seeds),
                "n_seeds": len(seeds),
                "shared_subset_rng": 42,
                "epochs": 100,
                "split": "test",
                "n_eval": 7016,
                "curve_mae": dm["curve_MAE_mean"],
                "curve_mae_std": dm["curve_MAE_std"],
                "chiral_mae": dm["chiral_MAE_mean"],
                "chiral_mae_std": dm["chiral_MAE_std"],
                "low_mae_1rt": dm["low_mae_1RT_mean"],
                "barrier_mae": dm["barrier_MAE_mean"],
                "diff_vs_FourierMLP_curve_mae": dc_m,
                "diff_vs_FourierMLP_curve_sd_pop": dc_sdp,
                "diff_vs_FourierMLP_curve_sd_samp": dc_sds,
                "diff_vs_FourierMLP_chiral_mae": dch_m,
                "seed_wins_vs_FourierMLP": wins,
            })
    return write_csv(OUT_DIR / "fewshot.csv", list(rows[0].keys()), rows)


def export_continuation_and_paired_ci() -> Tuple[int, int]:
    """Export continuation.csv (V1, V2 orig, V2 Cont, ClassDyn, V2 QFH) and paired_ci.csv."""
    p1 = read_json(RES_DIR / "rebuttal_suite" / "phase1_summary.json")
    p2 = read_json(RES_DIR / "rebuttal_suite" / "phase2_summary.json")
    p3 = read_json(RES_DIR / "rebuttal_suite" / "phase3_summary.json")
    s5 = read_json(RES_DIR / "step5_v1_final_release" / "final_test_summary.json")
    v2q = read_json(RES_DIR / "v2_3dlite_qfh" / "v2_qfh_final_summary.json")

    cont_rows: List[Dict[str, Any]] = []
    # 1. From Phase 1 full test 7016 audit (V1, V2 orig, V2-QFH)
    ft = p1["exp4_full_test_7016"]
    arm_meta = [
        ("V1_GrappaGPS", "mean_std", "V1_GrappaGPS_3seed_mean", "V1_GrappaGPS_original", "3seed_mean", "25ep", "42;43;44", 232086),
        ("V1_GrappaGPS", "ensemble", "V1_GrappaGPS_3seed_ensemble", "V1_GrappaGPS_original", "3seed_ensemble", "25ep", "42;43;44", 232086),
        ("V2_Classical", "mean_std", "V2_Classical_3seed_mean", "V2_GrappaGPS3DLite_original", "3seed_mean", "40ep", "42;123;2026", 243705),
        ("V2_Classical", "ensemble", "V2_Classical_3seed_ensemble", "V2_GrappaGPS3DLite_original", "3seed_ensemble", "40ep", "42;123;2026", 243705),
        ("V2_QFH_DynAmp", "mean_std", "V2_QFH_DynAmp_3seed_mean", "V2_QFH_DynAmp_60plus12", "3seed_mean", "40ep_then_60frozen+12e2e", "42;123;2026", 244452),
        ("V2_QFH_DynAmp", "ensemble", "V2_QFH_DynAmp_3seed_ensemble", "V2_QFH_DynAmp_60plus12", "3seed_ensemble", "40ep_then_60frozen+12e2e", "42;123;2026", 244452),
    ]
    for m_k, sub_k, key, family, agg, sched, seeds_s, params in arm_meta:
        d = ft[m_k][sub_k]
        cont_rows.append({
            "family": family,
            "arm_key": key,
            "aggregation": agg,
            "schedule": sched,
            "seeds": seeds_s,
            "active_params": params,
            "split": "test",
            "n_eval": 7016,
            "curve_mae": d["curve_MAE"],
            "curve_mae_std": d.get("curve_MAE_std", ""),
            "curve_rmse": d["curve_RMSE"],
            "low_mae_1rt": d["low_mae_1RT"],
            "barrier_mae": d["barrier_MAE"],
            "minima_angle_err_deg": d.get("minima_angle_err_deg", ""),
            "chiral_mae": d["chiral_MAE"],
            "achiral_mae": d["achiral_MAE"],
            "boltzmann_jsd_298k": d["boltzmann_JSD_298K"],
            "source_ref": f"rebuttal_suite/phase1_summary.json:exp4_full_test_7016.{m_k}.{sub_k}",
        })

    # 2. From Phase 3 Exp 2B equal-budget continuation controls (V2_Classical_Cont, V2_ClassDyn_Control)
    t17 = read_csv_rows(MS_CSV / "table17_v2_56k_fair_continuation_controls.csv")
    for r in t17:
        if r["arm"].startswith("V2_QFH_DynAmp"):
            continue  # already included above (verified identical!)
        is_ens = "ensemble" in r["arm"]
        fam = "V2_Classical_Cont_60plus12" if "Classical_Cont" in r["arm"] else "V2_ClassDyn_Control_60plus12"
        params = 243705 if "Classical_Cont" in r["arm"] else 244452
        cont_rows.append({
            "family": fam,
            "arm_key": r["arm"],
            "aggregation": "3seed_ensemble" if is_ens else "3seed_mean",
            "schedule": "40ep_then_60frozen+12e2e",
            "seeds": "42;123;2026",
            "active_params": params,
            "split": "test",
            "n_eval": 7016,
            "curve_mae": float(r["curve_MAE"]),
            "curve_mae_std": "",
            "curve_rmse": float(r["curve_RMSE"]),
            "low_mae_1rt": float(r["MAE_1RT"]),
            "barrier_mae": float(r["barrier_MAE"]),
            "minima_angle_err_deg": "",
            "chiral_mae": float(r["chiral_MAE"]),
            "achiral_mae": float(r["achiral_MAE"]),
            "boltzmann_jsd_298k": float(r["JSD_298K"]),
            "source_ref": "manuscript/tables_and_figures/csv_tables/table17_v2_56k_fair_continuation_controls.csv",
        })

    n_cont = write_csv(OUT_DIR / "continuation.csv", list(cont_rows[0].keys()), cont_rows)

    # Paired bootstrap CI table (all archived scaffold-group bootstrap draws)
    ci_rows: List[Dict[str, Any]] = []

    def push_ci(section: str, comp: str, metric: str, b: Dict[str, Any], direction: str, src: str) -> None:
        delta = b.get("delta", b.get("diff_mean", b.get("did_chiral_minus_achiral", "")))
        pboot = b.get("P_boot", b.get("prob_a_better", b.get("P_boot_chiral_gain_larger", "")))
        ci_rows.append({
            "section": section,
            "comparison_a_minus_b": comp,
            "metric": metric,
            "delta": delta,
            "ci95_low": b.get("ci95_low", ""),
            "ci95_high": b.get("ci95_high", ""),
            "n_scans": b.get("n_scans", b.get("n_eval", 7016)),
            "n_groups": b.get("n_groups", ""),
            "n_boot": b.get("n_boot", 5000),
            "direction_favors_a": direction,
            "p_boot": pboot,
            "win_rate_pct": b.get("win_rate_pct", ""),
            "source_ref": src,
        })

    # A. Phase 1 full test (n=7016, G=5990, B=5000)
    for comp, mdict in p1["exp4_scaffold_group_bootstrap_7016"].items():
        for mk, mv in mdict.items():
            push_ci("full_test_7016_v1_v2_uncontinued", comp, mk, mv, "negative_delta_better", "rebuttal_suite/phase1_summary.json:exp4_scaffold_group_bootstrap_7016")

    # B. Phase 3 Exp 2B equal-budget continuation (n=7016, G=5990, B=5000)
    for comp, mdict in p3["exp2b_v2_fair_continuation"]["bootstrap"].items():
        for mk, mv in mdict.items():
            push_ci("full_test_7016_v2_continuation_controls", comp, mk, mv, "negative_delta_better", "rebuttal_suite/phase3_summary.json:exp2b_v2_fair_continuation.bootstrap")

    # C. Phase 3 Exp 2A bounded controls (n=7016, G=5990, B=5000)
    for comp, mdict in p3["exp2a_v1_bounded_controls"]["bootstrap"].items():
        for mk, mv in mdict.items():
            push_ci("full_test_7016_v1_bounded_controls", comp, mk, mv, "negative_delta_better", "rebuttal_suite/phase3_summary.json:exp2a_v1_bounded_controls.bootstrap")

    # D. Step 5 V1 backbone & frozen heads (n=7016, G=5990, B=5000)
    for mk, mv in s5["paired_bootstrap_56k_backbone"].items():
        push_ci("step5_56k_backbone", "GrappaGPS_minus_LegacyAxisGNN", mk, {**mv, "n_groups": 5990, "n_boot": 5000}, "negative_delta_better", "step5_v1_final_release/final_test_summary.json")
    for comp, mv in s5["paired_bootstrap_56k_curve_MAE"].items():
        push_ci("step5_56k_frozen_heads", comp, "curve_MAE", {**mv, "n_groups": 5990, "n_boot": 5000}, "negative_delta_better", "step5_v1_final_release/final_test_summary.json")
    for comp, mv in s5["paired_bootstrap_56k_low_mae_1RT"].items():
        push_ci("step5_56k_frozen_heads", comp, "low_mae_1RT", {**mv, "n_groups": 5990, "n_boot": 5000}, "negative_delta_better", "step5_v1_final_release/final_test_summary.json")

    # E. Phase 1 Common-Clean n=138 external comparisons (G=126, B=5000)
    for comp, mdict in p1["exp4_track_a_common_clean"]["bootstrap"].items():
        for mk, mv in mdict.items():
            push_ci("external_common_clean_n138", comp, mk, mv, "negative_delta_better", "rebuttal_suite/phase1_summary.json:exp4_track_a_common_clean.bootstrap")

    # F. Phase 2 Few-Shot bootstrap (N=50..1000, n=7016, G=5990, B=5000)
    for n_str in ("50", "100", "250", "500", "1000"):
        for comp, mdict in p2["by_n_train"][n_str]["bootstrap"].items():
            for mk, mv in mdict.items():
                push_ci(f"fewshot_N{n_str}", comp, mk, mv, "negative_delta_better", f"rebuttal_suite/phase2_summary.json:by_n_train.{n_str}.bootstrap")

    n_ci = write_csv(OUT_DIR / "paired_ci.csv", list(ci_rows[0].keys()), ci_rows)
    return n_cont, n_ci


def export_external_resources_top3() -> Tuple[int, int, int]:
    """Export external.csv, resources.csv (with timing reconciliation), and top3.csv."""
    p1 = read_json(RES_DIR / "rebuttal_suite" / "phase1_summary.json")
    v2f = read_json(RES_DIR / "v2_3dlite" / "v2_final_blind_test_summary.json")
    v2q = read_json(RES_DIR / "v2_3dlite_qfh" / "v2_qfh_final_summary.json")
    raw_res = read_json(RES_DIR / "resource_profile" / "resource_raw_metrics.json")
    res_csv = read_csv_rows(RES_DIR / "resource_profile" / "resource_summary.csv")
    t5 = {r["method"]: r for r in read_csv_rows(MS_CSV / "table5_track_a_real2d_external_n200.csv")}
    t6 = {r["method"]: r for r in read_csv_rows(MS_CSV / "table6_track_b_oracle_dft3d_external_n200.csv")}

    # 1. external.csv (explicit protocol names, NO Track A/B keys!)
    ext_rows: List[Dict[str, Any]] = []
    den = p1["exp4_track_a_denominator_audit"]
    cc_m = p1["exp4_track_a_common_clean"]["metrics"]

    # Real 2D Screening External (n=200 & Common-Clean n=138)
    ext_map = [
        ("MMFF94s (Drive)", "MMFF94s_Drive"),
        ("OpenFF Sage 2.3.0 (Drive)", "OpenFF_Sage_2.3.0_Drive"),
        ("AIMNet2 wB97M-D3 (Drive)", "AIMNet2_Drive"),
    ]
    for t5k, dk in ext_map:
        r5 = t5[t5k]
        da = den[dk]
        cm = cc_m[dk]
        ext_rows.append({
            "protocol": "real_2d_screening_end_to_end",
            "cohort": "step6_stratified_n200",
            "model": dk,
            "model_scope": "single_external_drive",
            "n_attempted": da["n_attempted"],
            "n_valid_eval": da["n_valid_eval"],
            "n_span_anomaly": da["n_span_anomaly"],
            "span_anomaly_rate_pct": da["span_anomaly_rate_pct"],
            "n_clean_retained": da["n_clean_retained"],
            "anomaly_definition": "pred_span > 200 kJ/mol OR pred_span > 3 * true_span",
            "all_curve_mae": da["all_curve_MAE"],
            "clean_curve_mae": da["clean_curve_MAE"],
            "clean_low_mae_1rt": da["clean_MAE_1RT"],
            "clean_barrier_mae": da["clean_barrier_MAE"],
            "clean_pearson_r": float(r5["clean_Pearson_r"]),
            "clean_jsd_298k": da["clean_JSD_298K"],
            "common_clean_n138_curve_mae": cm["curve_MAE"],
            "common_clean_n138_low_mae_1rt": cm["low_mae_1RT"],
            "common_clean_n138_jsd_298k": cm["boltzmann_JSD_298K"],
            "table2_latency_ms": float(r5["e2e_ms_per_scan"]),
            "timing_scope": "step6_n200_mmff_drive_plus_sp_mean_or_median",
        })

    # Real 2D Screening Internal (n=200 & Common-Clean n=138)
    qfh_lb = {r["method"]: r for r in v2q["step6_n200"]["leaderboard_rows"]}
    int_specs = [
        ("V1_GrappaGPS_Ens", "V1 GrappaGPS (56k, 3-seed Ensemble)", "3seed_ensemble", t5["V1 GrappaGPS (56k, 3-seed Ensemble)"], cc_m["V1_GrappaGPS_Ens"], "batched_nn_3seed_sum_bs128_excludes_2d_featurization"),
        ("V2_Classical_Mean", "V2.0 GrappaGPS-3D-Lite (56k, 3-seed Mean)", "3seed_mean", t5["V2.0 GrappaGPS-3D-Lite (56k, 3-seed Mean)"], None, "n7016_extract_median_42.11ms_plus_bs128_nn_mean_0.96ms"),
        ("V2_Classical_Ens", "V2.0 GrappaGPS-3D-Lite (56k, 3-seed Ensemble)", "3seed_ensemble", t5["V2.0 GrappaGPS-3D-Lite (56k, 3-seed Ensemble)"], cc_m["V2_Classical_Ens"], "n7016_extract_median_42.11ms_plus_bs128_3seed_nn_2.87ms"),
        ("V2_QFH_DynAmp_Mean", "V2.0-QFH-DynAmp (56k, 3-seed Mean)", "3seed_mean", qfh_lb["V2.0-QFH-DynAmp (56k, 3-seed Mean)"], None, "n7016_extract_median_42.11ms_plus_bs128_nn_mean_1.04ms"),
        ("V2_QFH_DynAmp_Ens", "V2.0-QFH-DynAmp (56k, 3-seed Ensemble)", "3seed_ensemble", qfh_lb["V2.0-QFH-DynAmp (56k, 3-seed Ensemble)"], cc_m["V2_QFH_DynAmp_Ens"], "n7016_extract_median_42.11ms_plus_bs128_3seed_nn_3.12ms"),
    ]
    for mkey, disp, scope, rd, cm, tscope in int_specs:
        lat = float(rd.get("e2e_ms_per_scan", rd.get("ms_per_scan")))
        ext_rows.append({
            "protocol": "real_2d_screening_end_to_end",
            "cohort": "step6_stratified_n200",
            "model": mkey,
            "model_scope": scope,
            "n_attempted": 200,
            "n_valid_eval": 200,
            "n_span_anomaly": 0,
            "span_anomaly_rate_pct": 0.0,
            "n_clean_retained": 200,
            "anomaly_definition": "pred_span > 200 kJ/mol OR pred_span > 3 * true_span",
            "all_curve_mae": float(rd["all_curve_MAE"]),
            "clean_curve_mae": float(rd["clean_curve_MAE"]),
            "clean_low_mae_1rt": float(rd["clean_low_mae_1RT"]),
            "clean_barrier_mae": "",
            "clean_pearson_r": float(rd["clean_Pearson_r"]),
            "clean_jsd_298k": float(rd.get("clean_boltzmann_JSD_298K", rd.get("clean_JSD_298K"))),
            "common_clean_n138_curve_mae": "" if cm is None else cm["curve_MAE"],
            "common_clean_n138_low_mae_1rt": "" if cm is None else cm["low_mae_1RT"],
            "common_clean_n138_jsd_298k": "" if cm is None else cm["boltzmann_JSD_298K"],
            "table2_latency_ms": lat,
            "timing_scope": tscope,
        })

    # Oracle DFT-3D Reference (n=200)
    for k6 in ("MMFF94s (DFT-3D SP)", "OpenFF Sage 2.3.0 (DFT-3D SP)", "GFN2-xTB (DFT-3D SP)", "AIMNet2 wB97M-D3 (DFT-3D SP)"):
        r6 = t6[k6]
        ext_rows.append({
            "protocol": "oracle_dft3d_reference",
            "cohort": "step6_stratified_n200",
            "model": k6,
            "model_scope": "single_external_oracle_dft3d",
            "n_attempted": 200,
            "n_valid_eval": 200,
            "n_span_anomaly": 0,
            "span_anomaly_rate_pct": 0.0,
            "n_clean_retained": 200,
            "anomaly_definition": "oracle_precomputed_dft_3d_geometries",
            "all_curve_mae": float(r6["curve_MAE"]),
            "clean_curve_mae": float(r6["curve_MAE"]),
            "clean_low_mae_1rt": float(r6["low_mae_1RT"]),
            "clean_barrier_mae": float(r6["barrier_MAE"]),
            "clean_pearson_r": float(r6["Pearson_r"]),
            "clean_jsd_298k": float(r6["boltzmann_JSD_298K"]),
            "common_clean_n138_curve_mae": "",
            "common_clean_n138_low_mae_1rt": "",
            "common_clean_n138_jsd_298k": "",
            "table2_latency_ms": float(r6["ms_per_scan_cpu"]),
            "timing_scope": "step6_n200_oracle_dft3d_single_point",
        })
    n_ext = write_csv(OUT_DIR / "external.csv", list(ext_rows[0].keys()), ext_rows)

    # 2. resources.csv (Table 3 independent 2-thread profiler + timing reconciliation notes)
    p1_wt = p1["exp4_true_wallclock_timing_n200"]
    res_rows: List[Dict[str, Any]] = []
    for r in res_csv:
        m = r["method"]
        n_eval = 30 if m == "GFN2_xTB" else 200
        t2_ref = ""
        p1_ref = ""
        diff_note = ""
        if m == "GrappaGPS-3D-Lite":
            t2_ref = 43.07
            p1_ref = p1_wt["V2_Classical_Single"]["median_ms"]
            diff_note = "Table3 49.19ms is serial BS=1 single-seed n=200 E2E (2D featurization + fresh 1-conf radar + NN); Table2 43.07ms(single)/44.98ms(ens) is composite n=7016 extract median 42.11ms + BS=128 NN mean (excluding 2D featurization); Phase1 44.33ms(single)/58.62ms(ens) is serial BS=1 n=200 using pre-cached 2D features"
        elif m == "GrappaGPS-3D-Lite-QFH-DynAmp":
            t2_ref = 43.16
            p1_ref = p1_wt["V2_QFH_DynAmp_Single"]["median_ms"]
            diff_note = "Table3 49.24ms is serial BS=1 single-seed n=200 E2E (2D featurization + fresh 1-conf radar + NN); Table2 43.16ms(single)/45.23ms(ens) is composite n=7016 extract median 42.11ms + BS=128 NN mean (excluding 2D featurization); Phase1 46.47ms(single)/66.37ms(ens) is serial BS=1 n=200 using pre-cached 2D features"
        res_rows.append({
            "model": m,
            "display_name": r["display_name"],
            "category": r["category"],
            "model_scope": "single_seed_bs1_serial" if r["category"] == "Internal" else "single_external_serial",
            "n_eval": n_eval,
            "warmup_passes": 15,
            "threads": 2,
            "active_params": r["active_params"],
            "ckpt_size_mb": r["ckpt_disk_mb"],
            "exact_mflops_per_scan": r["exact_mflops_per_scan"],
            "pure_24pt_eval_p50_ms": r["track_a_p50_ms"],
            "real_2d_e2e_p50_ms": r["track_b_p50_ms"],
            "real_2d_e2e_mean_ms": r["track_b_mean_ms"],
            "real_2d_e2e_p95_ms": r["track_b_p95_ms"],
            "hard_and_anomaly_fail_pct": r["track_b_total_fail_pct"],
            "eff_mean_ms_per_valid_clean": r["track_b_eff_mean_clean_ms"],
            "peak_rss_mb": r["peak_rss_mb"],
            "bs64_nn_forward_or_ext_serial_scans_per_s": r["bs64_scans_per_sec"],
            "estimated_energy_mj_p50": r["track_b_energy_mj_p50"],
            "energy_method": "estimated_psutil_cpu_tdp_integration: E=P_est*t, P_est=15W*min(1,cpu_util/2)",
            "scale_72_over_12_e2e_ratio": r["res_scale_72_over_12_track_b"],
            "table2_composite_single_ms_ref": t2_ref,
            "phase1_n200_serial_single_ms_ref": p1_ref,
            "timing_reconciliation_note": diff_note,
        })
    n_res = write_csv(OUT_DIR / "resources.csv", list(res_rows[0].keys()), res_rows)

    # 3. top3.csv (all cohorts: 7016, 32, 691, 200, 19, and common-clean 138)
    top3_rows: List[Dict[str, Any]] = []
    for sec_key in ("exp3_material_prescreening_7016", "exp3_material_prescreening_n200"):
        for sub_name, sub_d in p1[sec_key].items():
            ns = int(sub_d["n_scans"])
            ng = int(sub_d["n_groups"])
            for mname, mv in sub_d["models"].items():
                nv = int(mv.get("n_valid", ns))
                pct = float(mv["top3_hit_1RT_pct"])
                hits = int(round(pct / 100.0 * nv))
                top3_rows.append({
                    "cohort": sub_name,
                    "n_scans_cohort": ns,
                    "n_groups": ng,
                    "model": mname,
                    "model_scope": "3seed_ensemble" if "Ens" in mname else "external_mmff_drive",
                    "budget_points": 3,
                    "total_grid_points": 24,
                    "n_valid_eval": nv,
                    "hit_1rt_count": hits,
                    "hit_1rt_pct": pct,
                    "top3_regret_mean_kj": mv["top3_regret_mean_kj"],
                    "top3_regret_median_kj": mv["top3_regret_median_kj"],
                    "source_ref": f"rebuttal_suite/phase1_summary.json:{sec_key}.{sub_name}",
                })

    # Common-clean n=138 Top-3 computed directly from archived Step 6 .npz & V2/V2-QFH .pt (zero inference)
    ext_cache = RES_DIR / "step6_external_benchmarks" / "cache"
    v2_pt = torch.load(RES_DIR / "v2_3dlite" / "v2_test_per_mol_predictions.pt", map_location="cpu", weights_only=True)
    v2q_pt = torch.load(RES_DIR / "v2_3dlite_qfh" / "v2_qfh_test_per_mol_predictions.pt", map_location="cpu", weights_only=True)
    pos_map = {int(ci): idx for idx, ci in enumerate(v2_pt["cache_indices"].numpy().tolist())}
    man_rows = read_csv_rows(SPLIT_DIR / "stratified_test_200_dft3d.csv")
    sub_pos = np.array([pos_map[int(r.get("cache_idx", r.get("cache_index")))] for r in man_rows], dtype=np.int64)
    t_zg = v2_pt["targets_kj"].numpy()[sub_pos].astype(np.float64)
    t_zg = t_zg - t_zg.min(axis=1, keepdims=True)
    true_span = t_zg.max(axis=1)

    ext_preds = {}
    cc_mask = np.ones(len(man_rows), dtype=bool)
    for ename, fname in (
        ("MMFF94s_Drive", "geoms_mmffdrive_n200.npz"),
        ("OpenFF_Sage_2.3.0_Drive", "openff_sage230_mmffdrive_n200.npz"),
        ("AIMNet2_Drive", "aimnet2_mmffdrive_n200.npz"),
    ):
        d = np.load(ext_cache / fname)
        pk = "pred_kj" if "pred_kj" in d else [k for k in d.files if "kj" in k or "pred" in k][0]
        ok_k = "ok" if "ok" in d else [k for k in d.files if "ok" in k][0]
        pr = d[pk].astype(np.float64)
        ok = d[ok_k].astype(bool) & np.all(np.isfinite(pr), axis=1)
        p_zg = np.where(ok[:, None], pr - np.nanmin(pr, axis=1, keepdims=True), np.nan)
        pspan = np.nanmax(p_zg, axis=1)
        anom = ok & ((pspan > 200.0) | (pspan > 3.0 * np.maximum(true_span, 1e-6)))
        cc_mask &= ok & (~anom)
        ext_preds[ename] = pr

    assert int(cc_mask.sum()) == 138
    cc_idx = np.nonzero(cc_mask)[0]
    cc_models = [
        ("V1_GrappaGPS_Ens", v2_pt["v1_ens_pred_zg"].numpy()[sub_pos], "3seed_ensemble"),
        ("V2_Classical_Ens", v2_pt["v2_ens_pred_zg"].numpy()[sub_pos], "3seed_ensemble"),
        ("V2_QFH_DynAmp_Ens", v2q_pt["v2_qfh_ens_pred_zg"].numpy()[sub_pos], "3seed_ensemble"),
        ("MMFF94s_Drive", ext_preds["MMFF94s_Drive"], "external_mmff_drive"),
        ("OpenFF_Sage_2.3.0_Drive", ext_preds["OpenFF_Sage_2.3.0_Drive"], "external_mmff_drive"),
        ("AIMNet2_Drive", ext_preds["AIMNet2_Drive"], "external_mmff_drive"),
    ]
    rt_kj = 2.478957
    for mname, pr, mscope in cc_models:
        hits = 0
        regs = []
        for i in cc_idx:
            top3 = np.argsort(pr[i])[:3]
            bt = float(t_zg[i, top3].min())
            if bt <= rt_kj:
                hits += 1
            regs.append(bt)
        top3_rows.append({
            "cohort": "Step6_n138_Common_Clean",
            "n_scans_cohort": 138,
            "n_groups": 126,
            "model": mname,
            "model_scope": mscope,
            "budget_points": 3,
            "total_grid_points": 24,
            "n_valid_eval": 138,
            "hit_1rt_count": hits,
            "hit_1rt_pct": round(100.0 * hits / 138.0, 2),
            "top3_regret_mean_kj": round(float(np.mean(regs)), 4),
            "top3_regret_median_kj": round(float(np.median(regs)), 4),
            "source_ref": "derived_readonly_from_step6_npz_and_v2_pt_caches",
        })

    n_top3 = write_csv(OUT_DIR / "top3.csv", list(top3_rows[0].keys()), top3_rows)
    return n_ext, n_res, n_top3


def export_synthetic_example() -> None:
    """Create a 100% synthetic copyright-free torsion axis example (NO THEMol geometry)."""
    ex_dir = OUT_DIR / "example"
    ex_dir.mkdir(parents=True, exist_ok=True)

    demo = {
        "note": "100% synthetic textbook example (NOT from THEMol; zero external dataset coordinates).",
        "name": "(2R)-butan-2-ol",
        "isomeric_smiles_explicit_h_order": "C(C)[C@H](O)C",
        "indexing_base": "0-based atom indices",
        "has_chiral_tag": 1,
        "central_torsion_ijkl": [0, 1, 2, 3],
        "atoms": [
            {"idx": 0, "symbol": "C", "role": "anchor_i", "side": "Side-A (j-side, excl j)"},
            {"idx": 1, "symbol": "C", "role": "axis_j", "side": "Axis (excluded from Side-A/B pairs)"},
            {"idx": 2, "symbol": "C", "role": "axis_k (chiral center R)", "side": "Axis (excluded from Side-A/B pairs)"},
            {"idx": 3, "symbol": "O", "role": "anchor_l (H-bond acceptor)", "side": "Side-B (k-side, excl k)"},
            {"idx": 4, "symbol": "C", "role": "substituent_on_k", "side": "Side-B (k-side, excl k)"},
            {"idx": 5, "symbol": "H", "role": "substituent_on_k", "side": "Side-B (k-side, excl k)"},
            {"idx": 6, "symbol": "H", "role": "donor_H_on_O3", "side": "Side-B (k-side, excl k)"},
            {"idx": 7, "symbol": "H", "role": "substituent_on_j", "side": "Side-A (j-side, excl j)"},
            {"idx": 8, "symbol": "H", "role": "substituent_on_j", "side": "Side-A (j-side, excl j)"},
            {"idx": 9, "symbol": "H", "role": "substituent_on_i", "side": "Side-A (j-side, excl j)"},
            {"idx": 10, "symbol": "H", "role": "substituent_on_i", "side": "Side-A (j-side, excl j)"},
            {"idx": 11, "symbol": "H", "role": "substituent_on_i", "side": "Side-A (j-side, excl j)"},
            {"idx": 12, "symbol": "H", "role": "substituent_on_C4", "side": "Side-B (k-side, excl k)"},
            {"idx": 13, "symbol": "H", "role": "substituent_on_C4", "side": "Side-B (k-side, excl k)"},
            {"idx": 14, "symbol": "H", "role": "substituent_on_C4", "side": "Side-B (k-side, excl k)"},
        ],
        "split_rotor_sides_output": {
            "split_valid": 1,
            "side_a_indices": [0, 7, 8, 9, 10, 11],
            "side_b_indices": [3, 4, 5, 6, 12, 13, 14],
            "excluded_axis_atoms": [1, 2],
            "cross_axis_pair_count": 42,
        },
        "macrocycle_fallback_rule": "If BFS from j without bond (j,k) still reaches k, split_valid=0 and Side-A/Side-B are empty; all 3D-Lite pathways zero out and model falls back to 2D backbone + QFH/Fourier base.",
    }
    (ex_dir / "synthetic_demo_molecule.json").write_text(json.dumps(demo, indent=2), encoding="utf-8")

    spec_md = """# Abstract Torsion Axis & Synthetic Example Specification (`example/`)

> **Data Licensing Note**: Raw THEMol 3D geometries (CC BY-NC 4.0) are **not** redistributed in this evidence bundle. Instead, this folder provides:
> 1. The exact graph-theoretic specification of the 0-based 4-atom torsion axis `(i, j, k, l)` and `split_rotor_sides` partition (`benchmark_70k/02_src_models_and_training/v2_3dlite/extract_3dlite_cache.py:L64-L100`).
> 2. A 100% synthetic textbook chiral example (`(2R)-butan-2-ol`, `synthetic_demo_molecule.json` + `synthetic_demo_schematic.svg`) demonstrating every atom role, rotor cut, and rigid-rotation step without redistributing any external dataset geometry.

## 1. Four-Atom Torsion Axis & Side Partition
- **Input indexing**: 0-based atom indices `(ti, tj, tk, tl)` corresponding to torsion path `i - j - k - l`, where `(j, k)` is the central rotatable bond.
- **Bond cut (`split_rotor_sides`)**:
  1. Remove undirected bond `(j, k)` from molecular adjacency list.
  2. Run BFS from `j` -> `j_side`. If `k in j_side` (bond lies inside a ring/macrocycle), return `split_valid = 0, side_a = [], side_b = []` (triggers exact 2D fallback in `GrappaGPS3DLite` and `GrappaGPS3DLiteQFHDynAmp`).
  3. Otherwise run BFS from `k` -> `k_side`.
  4. Define `Side-A = sorted(j_side \\ {j})` and `Side-B = sorted(k_side \\ {k})`. Excluding `j` and `k` ensures every cross-side pair `(a, b) in Side-A x Side-B` is a **1-4 or longer** non-bonded interaction whose interatomic distance varies with dihedral rotation around `(j, k)`.
- **Rodrigues rigid rotation (`rodrigues_rotate_batch`, L103-L122)**:
  - Measure initial dihedral `phi_0` from the single RDKit ETKDGv3 conformer (`rdMolTransforms.GetDihedralRad(conf, ti, tj, tk, tl)`).
  - For each target query angle `phi_m` (`m = 0..M-1`), rotate `Side-B` by `delta_m = phi_m - phi_0` around unit axis `u = (r_k - r_j) / ||r_k - r_j||` passing through `origin = r_j`.
  - Compute 19 strictly axis-reversal-invariant cross-side features (`Side-A <-> Side-B` symmetric: 6 soft steric repulsion/overlap, 2 inverse min-distance, 8 Gaussian RBF bins in `[1.5, 5.5] A`, 2 signed Gasteiger Coulomb rep/att, 1 smooth N/O/F H-bond proximity) + 19 per-molecule zero-gauge relative channels = 38 features.
- **Axis-reversal invariance `(i, j, k, l) <-> (l, k, j, i)`**:
  - Under reversal, `Side-A` and `Side-B` swap, `u -> -u`, `phi_0` is preserved (IUPAC dihedral is axis-reversal invariant), rotating `Side-A` by `delta_m` around `-u` produces the exact rigid-body equivalent relative distances to rotating `Side-B` by `delta_m` around `+u`, and every feature channel aggregates symmetrically over `Side-A x Side-B`.
"""
    (ex_dir / "abstract_torsion_axis_spec.md").write_text(spec_md, encoding="utf-8")

    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="760" height="320" viewBox="0 0 760 320">
  <rect width="760" height="320" fill="#ffffff"/>
  <text x="380" y="28" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#1a1a1a">Synthetic Torsion Example: (2R)-butan-2-ol — 4-Atom Axis (i=0, j=1, k=2, l=3) &amp; Rotor Split</text>
  <!-- Side-A shaded box -->
  <rect x="40" y="55" width="235" height="215" rx="14" fill="#eef6fc" stroke="#2b7bba" stroke-width="1.8" stroke-dasharray="6,4"/>
  <text x="157" y="78" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#1b5e91">Side-A (j-side, excl. j=1)</text>
  <text x="157" y="95" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10.5" fill="#1b5e91">indices: {0, 7, 8, 9, 10, 11}</text>
  <!-- Side-B shaded box -->
  <rect x="485" y="55" width="235" height="215" rx="14" fill="#fdf2e9" stroke="#d55e00" stroke-width="1.8" stroke-dasharray="6,4"/>
  <text x="602" y="78" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#a84300">Side-B (k-side, excl. k=2)</text>
  <text x="602" y="95" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10.5" fill="#a84300">rotated by Rodrigues(Δφ) around u_jk</text>
  <!-- Bonds -->
  <line x1="165" y1="185" x2="315" y2="185" stroke="#222" stroke-width="3"/>
  <line x1="315" y1="185" x2="445" y2="185" stroke="#b30000" stroke-width="4.2"/>
  <line x1="445" y1="185" x2="585" y2="135" stroke="#222" stroke-width="3"/>
  <line x1="445" y1="185" x2="585" y2="230" stroke="#555" stroke-width="2.4"/>
  <line x1="445" y1="185" x2="530" y2="185" stroke="#888" stroke-width="1.8" stroke-dasharray="3,2"/>
  <line x1="585" y1="135" x2="660" y2="135" stroke="#555" stroke-width="2"/>
  <!-- Cut line on central bond -->
  <line x1="380" y1="120" x2="380" y2="250" stroke="#b30000" stroke-width="1.6" stroke-dasharray="5,4"/>
  <text x="380" y="112" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="bold" fill="#b30000">Cut bond (j=1, k=2)</text>
  <text x="380" y="266" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10.5" fill="#b30000">axis unit vector u_jk = (r_k - r_j)/||r_k - r_j||</text>
  <!-- Cross-axis interaction arc -->
  <path d="M 165 162 Q 380 85 572 128" fill="none" stroke="#009e73" stroke-width="1.8" stroke-dasharray="4,3"/>
  <text x="380" y="138" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="bold" fill="#007354">1-4+ cross-axis pairs (Side-A × Side-B)</text>
  <!-- Atoms -->
  <circle cx="165" cy="185" r="20" fill="#2b7bba" stroke="#111" stroke-width="1.5"/>
  <text x="165" y="189" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#fff">C0 (i)</text>
  <circle cx="315" cy="185" r="20" fill="#444444" stroke="#111" stroke-width="1.5"/>
  <text x="315" y="189" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#fff">C1 (j)</text>
  <circle cx="445" cy="185" r="20" fill="#444444" stroke="#111" stroke-width="1.5"/>
  <text x="445" y="189" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#fff">C2* (k)</text>
  <circle cx="585" cy="135" r="20" fill="#d55e00" stroke="#111" stroke-width="1.5"/>
  <text x="585" y="139" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#fff">O3 (l)</text>
  <circle cx="660" cy="135" r="14" fill="#f2b880" stroke="#111" stroke-width="1.2"/>
  <text x="660" y="139" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="bold" fill="#111">H6</text>
  <circle cx="585" cy="230" r="17" fill="#e69f00" stroke="#111" stroke-width="1.3"/>
  <text x="585" y="234" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#111">C4</text>
  <circle cx="530" cy="185" r="13" fill="#f2b880" stroke="#111" stroke-width="1.2"/>
  <text x="530" y="189" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="9.5" font-weight="bold" fill="#111">H5</text>
  <!-- Footer -->
  <text x="380" y="302" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#555">Synthetic textbook diagram (0-based indices; C2* chiral center; no THEMol coordinates). If bond (j,k) lies in a ring: split_valid=0 -> 2D fallback.</text>
</svg>
"""
    (ex_dir / "synthetic_demo_schematic.svg").write_text(svg, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    code_manifest = export_code_excerpts()
    n_ops, circuit_sum = export_circuit_ops()
    n_hp, hp_totals = export_head_params()
    n_cases, n_cmeta, mae_checks = export_cases()
    n_cal = export_calibration()
    n_grid, n_batch = export_grid_and_batch()
    n_frozen = export_frozen()
    n_scaling = export_scaling()
    n_fewshot = export_fewshot()
    n_cont, n_ci = export_continuation_and_paired_ci()
    n_ext, n_res, n_top3 = export_external_resources_top3()
    export_synthetic_example()

    summary = {
        "code_files": len(code_manifest),
        "circuit_ops_rows": n_ops,
        "circuit_summary": circuit_sum,
        "head_params_rows": n_hp,
        "head_param_totals": hp_totals,
        "cases_rows": n_cases,
        "cases_meta_rows": n_cmeta,
        "cases_mae_checks": mae_checks,
        "calibration_rows": n_cal,
        "grid_rows": n_grid,
        "batch_rows": n_batch,
        "frozen_rows": n_frozen,
        "scaling_rows": n_scaling,
        "fewshot_rows": n_fewshot,
        "continuation_rows": n_cont,
        "paired_ci_rows": n_ci,
        "external_rows": n_ext,
        "resources_rows": n_res,
        "top3_rows": n_top3,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
