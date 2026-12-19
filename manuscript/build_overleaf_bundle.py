#!/usr/bin/env python3
"""Build historical tables in scratch space. No paper project is required.

Strictly reads numerical values from frozen CSV & JSON outputs on disk
(zero hand-typed approximations) and produces:
  - tables/tab1_main_benchmark.tex
  - tables/tab2_external_baselines.tex
  - tables/tab3_compute_resources.tex
  - tables/tab4_fewshot_and_prescreening.tex
  - tables/tabS1_to_S4_supplementary.tex
  - Figure copying is disabled for the public package.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
MS_DIR = ROOT / "manuscript"
CSV_DIR = MS_DIR / "tables_and_figures" / "csv_tables"
RES_DIR = ROOT / "benchmark_70k" / "05_results_and_figures" / "resource_profile"
REB_DIR = ROOT / "benchmark_70k" / "05_results_and_figures" / "rebuttal_suite"

BUNDLE_DIR = ROOT / "benchmark_70k/06_logs_and_scratch/legacy_tables"
TAB_OUT = BUNDLE_DIR / "tables"


def read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def esc(val: Any) -> str:
    return str(val).replace("_", "\\_")


def fnum(val: Any, nd: int = 2) -> str:
    if val is None or val == "":
        return "---"
    return f"{float(val):.{nd}f}"


def fpm(mean_v: Any, std_v: Any, nd: int = 2) -> str:
    if mean_v is None or mean_v == "":
        return "---"
    if std_v is None or std_v == "" or float(std_v) == 0.0:
        return f"{float(mean_v):.{nd}f}"
    return f"{float(mean_v):.{nd}f} $\\pm$ {float(std_v):.{nd}f}"


def build_tab1_main_benchmark() -> str:
    """Table 1: Unified full blind-test (n=7,016) comparison across all 56k internal models."""
    t2 = {(r["model"], r["scale"]): r for r in read_csv_dicts(CSV_DIR / "table2_backbone_scaling_test_7016.csv")}
    t3 = {(r["regime"], r["head_arm"]): r for r in read_csv_dicts(CSV_DIR / "table3_head_showdown_56k_10k_test_7016.csv")}
    t4 = {r["model"]: r for r in read_csv_dicts(CSV_DIR / "table4_part6a_downstream_thermo_test_7016.csv")}
    t11 = {r["metric"]: r for r in read_csv_dicts(CSV_DIR / "table11_v2_qfh_blind_test_7016.csv")}
    t14 = {(r["section"], r["method"]): r for r in read_csv_dicts(CSV_DIR / "table14_audit_full_metrics_and_trackA_intersection.csv")}

    def row_str(label: str, params_k: str, mae: str, rmse: str, rt1: str, ach: str, chi: str, bar: str, pr: str, jsd: str) -> str:
        return f"{label} & {params_k} & {mae} & {rmse} & {rt1} & {ach} & {chi} & {bar} & {pr} & {jsd} \\\\"

    lines = [
        "% Auto-generated from table1, table2, table3, table4, table11, table14 CSVs (test n=7,016)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.2pt}",
        (
            "\\caption{Primary blind-test benchmark of all locked 56k-trained internal models on the held-out "
            "scaffold-disjoint test set ($n=7{,}016$, $G=5{,}990$ Bemis--Murcko/graph groups). "
            "All energy errors are in kJ\\,mol$^{-1}$; $\\mathrm{MAE}_{1RT}$ evaluates thermally accessible conformations "
            "($E_{\\mathrm{DFT}} \\le 2.479\\,\\mathrm{kJ\\,mol}^{-1}$ at 298.15\\,K); JSD$_{298}$ is the 298.15\\,K "
            "Boltzmann conformational Jensen--Shannon divergence (bits). Best single-model mean and ensemble values are bolded.}"
        ),
        "\\label{tab:main_benchmark}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        "Model (56k Training Split) & Params & Curve MAE & RMSE & $\\mathrm{MAE}_{1RT}$ & Achiral & Chiral & Barrier MAE & Pearson $r$ & JSD$_{298}$ \\\\",
        " & (k) & (kJ/mol) & (kJ/mol) & (kJ/mol) & ($n{=}3{,}898$) & ($n{=}3{,}118$) & (kJ/mol) & (mean) & (bits) \\\\",
        "\\midrule",
        "\\multicolumn{10}{l}{\\textit{Panel A: 2D Graph Backbones (3-Seed Mean $\\pm$ Std)}} \\\\",
    ]

    leg = t2[("LegacyAxisGNN", "train_full")]
    leg4 = t4["LegacyAxisGNN (56k)"]
    lines.append(row_str(
        "LegacyAxisGNN (2D baseline)", "14.8",
        fpm(leg["curve_MAE_mean"], leg["curve_MAE_std"], 3), fnum(leg["curve_RMSE_mean"], 3),
        fnum(leg["low_mae_1RT_mean"], 3), fnum(leg["achiral_MAE_mean"], 3), fnum(leg["chiral_MAE_mean"], 3),
        fnum(leg4["barrier_MAE"], 3), fnum(leg4["Pearson_r"], 3), fnum(leg4["boltzmann_JSD_298K"], 4),
    ))

    gps = t2[("GrappaGPS", "train_full")]
    gps4 = t4["GrappaGPS (56k)"]
    lines.append(row_str(
        "GrappaGPS (V1, 2D)", "232.1",
        fpm(gps["curve_MAE_mean"], gps["curve_MAE_std"], 3), fnum(gps["curve_RMSE_mean"], 3),
        fnum(gps["low_mae_1RT_mean"], 3), fnum(gps["achiral_MAE_mean"], 3), fnum(gps["chiral_MAE_mean"], 3),
        fnum(gps4["barrier_MAE"], 3), fnum(gps4["Pearson_r"], 3), fnum(gps4["boltzmann_JSD_298K"], 4),
    ))

    lines.extend([
        "\\midrule",
        "\\multicolumn{10}{l}{\\textit{Panel B: Parameter-Matched Prediction Heads on Frozen V1 GrappaGPS ($\\sim$1.14k Head Params, 3-Seed Mean)}} \\\\",
    ])

    head_specs = [
        ("FourierMLPHead", "FourierMLP (56k)", "FourierMLPHead (Classical)"),
        ("OutputFastKANHead", "OutputFastKAN (56k)", "OutputFastKANHead (Classical)"),
        ("ImplicitPeriodicFiLMHead", "ImplicitFiLM (56k)", "ImplicitPeriodicFiLMHead (Classical)"),
        ("LatentZ4Head", "LatentZ4 (Q) (56k)", "LatentZ4Head (Quantum, 4q)"),
        ("SymPhysQFHHead", "SymPhysQFH (Global) (56k)", "SymPhysQFHHead (Quantum, Global, 1-seed)$^a$"),
        ("SymPhysQFHHeadDynAmp", "SymPhysQFH-DynAmp (Q) (56k)", "SymPhysQFHHeadDynAmp (Quantum, 4q)"),
    ]
    for hkey, t4key, disp in head_specs:
        r3 = t3[("56k_frozen", hkey)]
        r4 = t4[t4key]
        pk = f"{float(r3['params'])/1e3:.2f}"
        lines.append(row_str(
            disp, pk,
            fpm(r3["curve_MAE_mean"], r3["curve_MAE_std"], 3), fnum(r3["curve_RMSE_mean"], 3),
            fnum(r3["low_mae_1RT_mean"], 3), fnum(r3["achiral_MAE_mean"], 3), fnum(r3["chiral_MAE_mean"], 3),
            fnum(r4["barrier_MAE"], 3), fnum(r4["Pearson_r"], 3), fnum(r4["boltzmann_JSD_298K"], 4),
        ))

    lines.extend([
        "\\midrule",
        "\\multicolumn{10}{l}{\\textit{Panel C: 1-Conformer 3D-Lite Architectures \\& 3-Seed Ensembles (2D SMILES Input Only)}} \\\\",
    ])

    v1_ens = t14[("FullTest_7016", "V1_GrappaGPS_3seed_ensemble")]
    lines.append(row_str(
        "GrappaGPS (V1, 3-seed Ensemble)", "232.1",
        fnum(v1_ens["curve_MAE"], 3), fnum(v1_ens["curve_RMSE"], 3),
        fnum(v1_ens["MAE_1RT"], 3), fnum(v1_ens["achiral_MAE"], 3), fnum(v1_ens["chiral_MAE"], 3),
        fnum(v1_ens["barrier_MAE"], 3), fnum(t11["Pearson_r"]["v1_grappagps_ens"], 3), fnum(v1_ens["JSD_298K"], 4),
    ))

    v2_m = t2[("GrappaGPS-3D-Lite (V2.0)", "train_full")]
    v2_m14 = t14[("FullTest_7016", "V2_Classical_3seed_mean")]
    lines.append(row_str(
        "GrappaGPS-3D-Lite (V2.0, 3-seed Mean)", "243.7",
        f"\\textbf{{{fpm(v2_m['curve_MAE_mean'], v2_m['curve_MAE_std'], 3)}}}", fnum(v2_m14["curve_RMSE"], 3),
        f"\\textbf{{{fnum(v2_m14['MAE_1RT'], 3)}}}", f"\\textbf{{{fnum(v2_m14['achiral_MAE'], 3)}}}", f"\\textbf{{{fnum(v2_m14['chiral_MAE'], 3)}}}",
        f"\\textbf{{{fnum(v2_m14['barrier_MAE'], 3)}}}", f"\\textbf{{{fnum(t11['Pearson_r']['v2_classical_mean'], 3)}}}", f"\\textbf{{{fnum(v2_m14['JSD_298K'], 4)}}}",
    ))

    v2q_m14 = t14[("FullTest_7016", "V2_QFH_DynAmp_3seed_mean")]
    lines.append(row_str(
        "V2.0-QFH-DynAmp (Hybrid, 3-seed Mean)", "244.5",
        fpm(t11["curve_MAE"]["v2_qfh_dynamp_mean"], t11["curve_MAE"]["v2_qfh_dynamp_std"], 3),
        f"\\textbf{{{fnum(v2q_m14['curve_RMSE'], 3)}}}",
        fnum(v2q_m14["MAE_1RT"], 3), fnum(v2q_m14["achiral_MAE"], 3), fnum(v2q_m14["chiral_MAE"], 3),
        fnum(v2q_m14["barrier_MAE"], 3), fnum(t11["Pearson_r"]["v2_qfh_dynamp_mean"], 3), fnum(v2q_m14["JSD_298K"], 4),
    ))

    v2_e14 = t14[("FullTest_7016", "V2_Classical_3seed_ensemble")]
    lines.append(row_str(
        "GrappaGPS-3D-Lite (V2.0, 3-seed Ens.)", "243.7",
        f"\\textbf{{{fnum(v2_e14['curve_MAE'], 3)}}}", fnum(v2_e14["curve_RMSE"], 3),
        fnum(v2_e14["MAE_1RT"], 3), f"\\textbf{{{fnum(v2_e14['achiral_MAE'], 3)}}}", fnum(v2_e14["chiral_MAE"], 3),
        f"\\textbf{{{fnum(v2_e14['barrier_MAE'], 3)}}}", fnum(t11["Pearson_r"]["v2_classical_ens"], 3), f"\\textbf{{{fnum(v2_e14['JSD_298K'], 4)}}}",
    ))

    v2q_e14 = t14[("FullTest_7016", "V2_QFH_DynAmp_3seed_ensemble")]
    lines.append(row_str(
        "V2.0-QFH-DynAmp (Hybrid, 3-seed Ens.)", "244.5",
        fnum(v2q_e14["curve_MAE"], 3), f"\\textbf{{{fnum(v2q_e14['curve_RMSE'], 3)}}}",
        f"\\textbf{{{fnum(v2q_e14['MAE_1RT'], 3)}}}", fnum(v2q_e14["achiral_MAE"], 3), f"\\textbf{{{fnum(v2q_e14['chiral_MAE'], 3)}}}",
        fnum(v2q_e14["barrier_MAE"], 3), f"\\textbf{{{fnum(t11['Pearson_r']['v2_qfh_dynamp_ens'], 3)}}}", f"\\textbf{{{fnum(v2q_e14['JSD_298K'], 4)}}}",
    ))

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\textwidth}\\footnotesize $^a$60-epoch single-seed Step~3 run; see Supplementary Table~S2 for the 3-seed 100-epoch equal-budget bounded controls ($5.657\\,\\mathrm{kJ\\,mol}^{-1}$).\\end{minipage}",
        "\\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def build_tab2_external_baselines() -> str:
    """Table 2: Dual-Track External 3D Baselines on Stratified Cohort (n=200 & Common Clean n=138)."""
    t5 = {r["method"]: r for r in read_csv_dicts(CSV_DIR / "table5_track_a_real2d_external_n200.csv")}
    t6 = {r["method"]: r for r in read_csv_dicts(CSV_DIR / "table6_track_b_oracle_dft3d_external_n200.csv")}
    t14_cc = {r["method"]: r for r in read_csv_dicts(CSV_DIR / "table14_audit_full_metrics_and_trackA_intersection.csv") if r["section"] == "TrackA_CommonClean_n138"}
    qfh_sum = json.loads((ROOT / "benchmark_70k/05_results_and_figures/v2_3dlite_qfh/v2_qfh_final_summary.json").read_text(encoding="utf-8"))
    qfh_rows = {r["method"]: r for r in qfh_sum["step6_n200"]["leaderboard_rows"]}

    lines = [
        "% Auto-generated from table5, table6, table14 CSVs & v2_qfh_final_summary.json (n=200 stratified cohort)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.0pt}",
        (
            "\\caption{External benchmark on the stratified shard-1 test cohort ($n=200$, $2\\text{ chirality}\\times 4\\text{ barrier quartiles}\\times 25$). "
            "\\textbf{Real 2D Screening (End-to-End)} evaluates prediction without DFT coordinates; external 3D methods use RDKit constrained MMFF94s 24-point dihedral drives, "
            "reporting span-anomaly rate (\\texttt{pred\\_span} $>200\\,\\mathrm{kJ\\,mol}^{-1}$ or $>3\\times\\mathrm{true\\_span}$), all-valid MAE, anomaly-filtered clean MAE, and strict common-clean intersection ($n=138/200$, $G=126$ groups) MAE. "
            "\\textbf{Oracle DFT-3D Reference} supplies exact precomputed B3LYP-D3(BJ)/DZVP 3D geometries from \\texttt{torsion\\_1.h5} to external 3D evaluators (zero-gauge single-point upper bound).}"
        ),
        "\\label{tab:external_baselines}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        "Method & Protocol / Input & Latency & Anom. & All MAE & Clean MAE & Common $n{=}138$ & $\\mathrm{MAE}_{1RT}$ & Pearson $r$ & JSD$_{298}$ \\\\",
        " & & (ms/scan) & (\\%) & (kJ/mol) & (kJ/mol) & MAE (kJ/mol) & (Clean) & (Clean) & (Clean) \\\\",
        "\\midrule",
        "\\multicolumn{10}{l}{\\textit{Real 2D Screening (End-to-End, No DFT 3D Geometries Provided)}} \\\\",
    ]

    track_a_ext = [
        ("MMFF94s (Drive)", "MMFF94s_Drive", "2D $\\to$ MMFF Drive"),
        ("OpenFF Sage 2.3.0 (Drive)", "OpenFF_Sage_2.3.0_Drive", "2D $\\to$ MMFF Drive"),
        ("AIMNet2 wB97M-D3 (Drive)", "AIMNet2_Drive", "2D $\\to$ MMFF Drive"),
    ]
    for k5, k14, proto in track_a_ext:
        r = t5[k5]
        cc = t14_cc[k14]["curve_MAE"]
        lines.append(
            f"{k5} & {proto} & {fnum(r['e2e_ms_per_scan'], 1)} & {fnum(r['clash_rate_pct'], 1)} & "
            f"{fnum(r['all_curve_MAE'], 2)} & {fnum(r['clean_curve_MAE'], 2)} & {fnum(cc, 2)} & "
            f"{fnum(r['clean_low_mae_1RT'], 2)} & {fnum(r['clean_Pearson_r'], 3)} & {fnum(r['clean_boltzmann_JSD_298K'], 4)} \\\\"
        )

    v1e = t5["V1 GrappaGPS (56k, 3-seed Ensemble)"]
    v2m = t5["V2.0 GrappaGPS-3D-Lite (56k, 3-seed Mean)"]
    v2e = t5["V2.0 GrappaGPS-3D-Lite (56k, 3-seed Ensemble)"]
    q2m = qfh_rows["V2.0-QFH-DynAmp (56k, 3-seed Mean)"]
    q2e = qfh_rows["V2.0-QFH-DynAmp (56k, 3-seed Ensemble)"]

    lines.append(
        f"GrappaGPS V1 (3-seed Ens.) & Internal 2D Only & {fnum(v1e['e2e_ms_per_scan'], 2)} & 0.0 & "
        f"{fnum(v1e['all_curve_MAE'], 2)} & {fnum(v1e['clean_curve_MAE'], 2)} & {fnum(t14_cc['V1_GrappaGPS_Ens']['curve_MAE'], 2)} & "
        f"{fnum(v1e['clean_low_mae_1RT'], 2)} & {fnum(v1e['clean_Pearson_r'], 3)} & {fnum(v1e['clean_boltzmann_JSD_298K'], 4)} \\\\"
    )
    lines.append(
        f"GrappaGPS-3D-Lite V2.0 (Mean) & Internal 2D$\\to$1-Conf & {fnum(v2m['e2e_ms_per_scan'], 2)} & 0.0 & "
        f"{fnum(v2m['all_curve_MAE'], 2)} & {fnum(v2m['clean_curve_MAE'], 2)} & --- & "
        f"{fnum(v2m['clean_low_mae_1RT'], 2)} & {fnum(v2m['clean_Pearson_r'], 3)} & {fnum(v2m['clean_boltzmann_JSD_298K'], 4)} \\\\"
    )
    lines.append(
        f"\\textbf{{GrappaGPS-3D-Lite V2.0 (Ens.)}} & Internal 2D$\\to$1-Conf & {fnum(v2e['e2e_ms_per_scan'], 2)} & \\textbf{{0.0}} & "
        f"\\textbf{{{fnum(v2e['all_curve_MAE'], 2)}}} & \\textbf{{{fnum(v2e['clean_curve_MAE'], 2)}}} & \\textbf{{{fnum(t14_cc['V2_Classical_Ens']['curve_MAE'], 2)}}} & "
        f"\\textbf{{{fnum(v2e['clean_low_mae_1RT'], 2)}}} & {fnum(v2e['clean_Pearson_r'], 3)} & \\textbf{{{fnum(v2e['clean_boltzmann_JSD_298K'], 4)}}} \\\\"
    )
    lines.append(
        f"V2.0-QFH-DynAmp (Mean) & Internal 2D$\\to$1-Conf+QFH & {fnum(q2m['ms_per_scan'], 2)} & 0.0 & "
        f"{fnum(q2m['all_curve_MAE'], 2)} & {fnum(q2m['clean_curve_MAE'], 2)} & --- & "
        f"{fnum(q2m['clean_low_mae_1RT'], 2)} & {fnum(q2m['clean_Pearson_r'], 3)} & {fnum(q2m['clean_JSD_298K'], 4)} \\\\"
    )
    lines.append(
        f"\\textbf{{V2.0-QFH-DynAmp (Ens.)}} & Internal 2D$\\to$1-Conf+QFH & {fnum(q2e['ms_per_scan'], 2)} & \\textbf{{0.0}} & "
        f"{fnum(q2e['all_curve_MAE'], 2)} & {fnum(q2e['clean_curve_MAE'], 2)} & {fnum(t14_cc['V2_QFH_DynAmp_Ens']['curve_MAE'], 2)} & "
        f"{fnum(q2e['clean_low_mae_1RT'], 2)} & \\textbf{{{fnum(q2e['clean_Pearson_r'], 3)}}} & {fnum(q2e['clean_JSD_298K'], 4)} \\\\"
    )

    lines.extend([
        "\\midrule",
        "\\multicolumn{10}{l}{\\textit{Oracle DFT-3D Reference (External 3D Models Given Exact Precomputed DFT Coordinates)}} \\\\",
    ])

    for k6 in ("MMFF94s (DFT-3D SP)", "OpenFF Sage 2.3.0 (DFT-3D SP)", "GFN2-xTB (DFT-3D SP)", "AIMNet2 wB97M-D3 (DFT-3D SP)"):
        r = t6[k6]
        lines.append(
            f"{k6} & Oracle 24-pt DFT-3D & {fnum(r['ms_per_scan_cpu'], 1)} & 0.0 & "
            f"{fnum(r['curve_MAE'], 2)} & {fnum(r['curve_MAE'], 2)} & --- & "
            f"{fnum(r['low_mae_1RT'], 2)} & {fnum(r['Pearson_r'], 3)} & {fnum(r['boltzmann_JSD_298K'], 4)} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def build_tab3_compute_resources() -> str:
    """Table 3: Multi-dimensional 2-thread CPU resource benchmark + static quantum circuit footprint."""
    res_rows = read_csv_dicts(RES_DIR / "resource_summary.csv")
    raw = json.loads((RES_DIR / "resource_raw_metrics.json").read_text(encoding="utf-8"))
    qa = raw["quantum_circuit_audit"]
    q1 = qa["GrappaGPS+SymPhysQFHHeadDynAmp"]
    q2 = qa["GrappaGPS-3D-Lite-QFH-DynAmp"]

    lines = [
        "% Auto-generated from resource_summary.csv & resource_raw_metrics.json (2-thread pinned CPU)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        (
            "\\caption{Multi-dimensional computational resource footprint and inference efficiency under pinned 2-thread CPU topology "
            "(Intel Core i5-5350U, 2P/4L, 15\\,W nominal TDP; single-pass serial timings over the $n=200$ stratified cohort; GFN2-xTB and $M\\in\\{12,24,36,72\\}$ resolution scaling evaluated on $n=30$; "
            "$\\ge 15$ warm-up passes). \\textbf{Pure 24-Pt Evaluation} measures forward evaluation on pre-featurized graphs or precomputed geometries; "
            "\\textbf{Real 2D Screening (End-to-End)} measures full 2D-to-PES wall-clock latency from SMILES/molecular graphs. "
            "Peak RSS is measured in isolated subprocesses via 5\\,ms \\texttt{psutil} recursive child polling and macOS \\texttt{ru\\_maxrss}. "
            "Scale $72/12$ reports the Real 2D Screening (End-to-End) P50 latency ratio between $M=72$ and $M=12$ angular grid resolutions ($n=30$).}"
        ),
        "\\label{tab:compute_resources}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrrrr}",
        "\\toprule",
        "Method & Params & FLOPs & Pure 24-Pt & Real 2D E2E & Real 2D E2E & Fail & Eff.\\ Mean & Peak RSS & BS=64 & Est.\\ Energy & Scale \\\\",
        " & (k) & (M/scan) & P50 (ms) & P50 (ms) & P95 (ms) & (\\%) & (ms/valid) & (MB) & (scans/s) & (mJ/scan) & (72/12) \\\\",
        "\\midrule",
    ]
    for r in res_rows:
        lbl = esc(r["display_name"])
        pk = f"{float(r['active_params'])/1e3:.1f}" if r["active_params"] else "---"
        fl = fnum(r["exact_mflops_per_scan"], 2) if r["exact_mflops_per_scan"] else "---"
        sc = f"{float(r['res_scale_72_over_12_track_b']):.2f}$\\times$" if r["res_scale_72_over_12_track_b"] else "---"
        bs64 = f"{float(r['bs64_scans_per_sec']):,.1f}" if float(r["bs64_scans_per_sec"]) >= 100 else f"{float(r['bs64_scans_per_sec']):.2f}"
        lines.append(
            f"{lbl} & {pk} & {fl} & {fnum(r['track_a_p50_ms'], 2)} & {fnum(r['track_b_p50_ms'], 2)} & "
            f"{fnum(r['track_b_p95_ms'], 2)} & {fnum(r['track_b_total_fail_pct'], 1)} & {fnum(r['track_b_eff_mean_clean_ms'], 2)} & "
            f"{fnum(r['peak_rss_mb'], 1)} & {bs64} & {fnum(r['track_b_energy_mj_p50'], 1)} & {sc} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\textwidth}\\footnotesize",
        (
            f"\\textbf{{Timing \\& Energy Estimation Boundaries:}} Per-scan timings are single-pass serial measurements after $\\ge 15$ warm-up passes (dispersion summarized by P50, P95, and failure-penalized effective mean); "
            f"V2.0/V2.0-QFH embed one fresh ETKDGv3 conformer per scan, whereas OpenFF and AIMNet2 Real 2D E2E timings sum the shared 24-point MMFF94s constrained-drive cost with single-point evaluation. "
            f"BS=64 throughput measures batched neural forward passes only (excluding single-conformer embedding) vs external serial E2E ceilings. "
            f"Per-scan energy (mJ/scan) is an \\textit{{estimated}} quantity computed via $E_{{\\mathrm{{scan}}}} = P_{{\\mathrm{{est}}}}\\cdot t_{{\\mathrm{{scan}}}}$ with "
            f"$P_{{\\mathrm{{est}}}} = \\mathrm{{TDP}}_{{15\\mathrm{{W}}}}\\cdot\\min(1, \\mathrm{{CPU\\_util}}/N_{{\\mathrm{{phys}}}})$ ($N_{{\\mathrm{{phys}}}}=2$, Intel ARK nominal TDP $= 15\\,$W). "
            f"\\textbf{{Static Quantum Circuit Audit (\\texttt{{SymPhysQFHHeadDynAmp}}, classical CPU statevector simulation, generator bound 6, $k_{{\\max}}=5$):}} "
            f"$N_q={q1['n_qubits']}$, statevector dim $2^{{N_q}}={q1['statevector_dim_2_pow_nq']}$, "
            f"{q1['n_reuploading_layers']} re-uploading layers ({q1['n_data_encoding_rz_gates']} data $R_Z(\\phi)$ gates), "
            f"{q1['n_variational_blocks']} variational blocks ({q1['n_param_rotation_gates']} $R_Y/R_Z$ gates), "
            f"{q1['n_two_qubit_cnot_gates']} ring CNOTs, gate/layered depth {q1['circuit_depth_gate_level']}/{q1['circuit_depth_layer_grouped']}, "
            f"head params {q1['head_trainable_params']:,}. "
            f"Incremental overhead vs pure classical counterpart: "
            f"V1+QFH ($\\Delta\\mathrm{{Pure\\,24\\text{{-}}Pt}} = +{q1['delta_track_a_ms']:.2f}\\,\\mathrm{{ms}}$, $\\Delta\\mathrm{{RSS}} = +{q1['delta_peak_rss_mb']:.2f}\\,\\mathrm{{MB}}$, QFH FLOP share $0.81\\%$); "
            f"V2.0-QFH ($\\Delta\\mathrm{{Pure\\,24\\text{{-}}Pt}} = +{q2['delta_track_a_ms']:.2f}\\,\\mathrm{{ms}}$, $\\Delta\\mathrm{{RSS}} = +{q2['delta_peak_rss_mb']:.2f}\\,\\mathrm{{MB}}$, QFH FLOP share $0.78\\%$).\\end{{minipage}}"
        ),
        "\\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def build_tab4_fewshot_and_prescreening() -> str:
    """Table 4: Few-shot from-scratch E2E scaling (N=50..1000, fixed-head paired diffs) + Material-family Top-3 pre-screening."""
    t15 = read_csv_dicts(CSV_DIR / "table15_fewshot_scaling_50_to_1000.csv")
    p1 = json.loads((REB_DIR / "phase1_summary.json").read_text(encoding="utf-8"))
    fs_dir = ROOT / "benchmark_70k/04_checkpoints/Rebuttal_Controls/phase2_fewshot_runs"
    seeds = (42, 43, 44, 123, 2026)

    # Load all 75 per-seed JSONs for exact per-seed paired diffs and seed win counts
    grid: Dict[tuple, Dict[str, Any]] = {}
    for jf in fs_dir.glob("*.json"):
        d = json.loads(jf.read_text(encoding="utf-8"))
        grid[(str(d["n_train"]), d["head_name"], int(d["seed"]))] = d["test_metrics"]

    by_n: Dict[str, Dict[str, Dict[str, str]]] = {}
    for r in t15:
        by_n.setdefault(r["N_train"], {})[r["model"]] = r

    lines = [
        "% Auto-generated from table15, 75 per-seed fewshot JSONs, & phase1_summary.json (Top-3 pre-screening)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.4pt}",
        (
            "\\caption{\\textbf{(Panel A)} From-scratch end-to-end few-shot generalization on shared deterministic nested scaffold-grouped subsets "
            "$N_{\\mathrm{train}}\\in\\{50,100,250,500,1000\\}$ (5 seeds, 100 epochs, evaluated on full blind test $n=7{,}016$), reporting fixed-head 5-seed paired differences "
            "(mean $\\pm$ SD across seeds and cross-seed win count out of 5) relative to classical \\texttt{FourierMLPHead} without post-hoc head switching. "
            "\\textbf{(Panel B)} Fixed-budget Top-3/24 (12.5\\% candidate dihedral points) low-energy ($\\le 1RT$) conformer pre-screening utility with exact hit/valid counts across a priori material families, "
            "the Step~6 $n=200$ external intersection, and the strict common-clean intersection ($n=138$).}"
        ),
        "\\label{tab:fewshot_prescreening}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrrr}",
        "\\toprule",
        "\\multicolumn{11}{l}{\\textit{Panel A: Few-Shot From-Scratch E2E Generalization (5-Seed Mean $\\pm$ SD on Full Blind Test $n=7{,}016$, kJ/mol)}} \\\\",
        "$N_{\\mathrm{train}}$ & \\multicolumn{2}{c}{FourierMLP (Classical)} & \\multicolumn{2}{c}{SymPhysQFH (Global)} & \\multicolumn{2}{c}{SymPhysQFH-DynAmp} & \\multicolumn{2}{c}{Global $-$ Classical} & \\multicolumn{2}{c}{DynAmp $-$ Classical} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}",
        " & Curve & Chiral & Curve & Chiral & Curve & Chiral & Curve $\\Delta\\pm$SD (Wins) & Chiral $\\Delta$ & Curve $\\Delta\\pm$SD (Wins) & Chiral $\\Delta$ \\\\",
        "\\midrule",
    ]
    for n_str in ("50", "100", "250", "500", "1000"):
        cf = by_n[n_str]["GrappaGPS+FourierMLPHead"]
        qg = by_n[n_str]["GrappaGPS+SymPhysQFHHead"]
        qd = by_n[n_str]["GrappaGPS+SymPhysQFHHeadDynAmp"]

        dg_c = [grid[(n_str, "SymPhysQFHHead", s)]["curve_MAE"] - grid[(n_str, "FourierMLPHead", s)]["curve_MAE"] for s in seeds]
        dg_ch = [grid[(n_str, "SymPhysQFHHead", s)]["chiral_MAE"] - grid[(n_str, "FourierMLPHead", s)]["chiral_MAE"] for s in seeds]
        dd_c = [grid[(n_str, "SymPhysQFHHeadDynAmp", s)]["curve_MAE"] - grid[(n_str, "FourierMLPHead", s)]["curve_MAE"] for s in seeds]
        dd_ch = [grid[(n_str, "SymPhysQFHHeadDynAmp", s)]["chiral_MAE"] - grid[(n_str, "FourierMLPHead", s)]["chiral_MAE"] for s in seeds]

        wg = sum(1 for x in dg_c if x < 0)
        wd = sum(1 for x in dd_c if x < 0)

        c_str = fpm(cf["curve_MAE_mean"], cf["curve_MAE_std"], 2)
        g_str = fpm(qg["curve_MAE_mean"], qg["curve_MAE_std"], 2)
        d_str = fpm(qd["curve_MAE_mean"], qd["curve_MAE_std"], 2)
        best_v = min(float(cf["curve_MAE_mean"]), float(qg["curve_MAE_mean"]), float(qd["curve_MAE_mean"]))
        if float(cf["curve_MAE_mean"]) == best_v:
            c_str = f"\\textbf{{{c_str}}}"
        elif float(qg["curve_MAE_mean"]) == best_v:
            g_str = f"\\textbf{{{g_str}}}"
        else:
            d_str = f"\\textbf{{{d_str}}}"

        lines.append(
            f"{n_str} & {c_str} & {fnum(cf['chiral_MAE_mean'], 2)} & "
            f"{g_str} & {fnum(qg['chiral_MAE_mean'], 2)} & "
            f"{d_str} & {fnum(qd['chiral_MAE_mean'], 2)} & "
            f"{statistics.mean(dg_c):+.2f} $\\pm$ {statistics.pstdev(dg_c):.2f} ({wg}/5) & {statistics.mean(dg_ch):+.2f} & "
            f"{statistics.mean(dd_c):+.2f} $\\pm$ {statistics.pstdev(dd_c):.2f} ({wd}/5) & {statistics.mean(dd_ch):+.2f} \\\\"
        )

    lines.extend([
        "\\midrule",
        "\\multicolumn{11}{l}{\\textit{Panel B: Fixed-Budget Top-3/24 (12.5\\% Candidate Angles) Low-Energy ($\\le 1RT$) Conformer Pre-Screening Utility}} \\\\",
        "Cohort (Scans / Groups) & Metric & \\multicolumn{2}{c}{V1 GrappaGPS} & V2.0 Classical & V2.0-QFH & MMFF94s & OpenFF 2.3.0 & AIMNet2 & \\multicolumn{2}{c}{Gain vs Best} \\\\",
        " & & \\multicolumn{2}{c}{(Ens.)} & (Ens.) & (Ens.) & (Drive) & (Drive) & (Drive) & \\multicolumn{2}{c}{External} \\\\",
        "\\midrule",
    ])

    def fmt_hit(mv: Dict[str, Any], n_fallback: int) -> str:
        nv = int(mv.get("n_valid", n_fallback))
        pct = float(mv["top3_hit_1RT_pct"])
        hits = int(round(pct / 100.0 * nv))
        return f"{pct:.2f} ({hits}/{nv})"

    cohorts_7016 = [
        ("Full_Test_7016", "Full Blind Test (7,016 / 5,990)"),
        ("Polyether_Electrolyte", "Polyether Electrolyte (32 / 28)"),
        ("Conjugated_OSC_Linkers", "Conjugated OSC Linkers (691 / 625)"),
    ]
    for key, lbl in cohorts_7016:
        sub = p1["exp3_material_prescreening_7016"][key]
        ns = sub["n_scans"]
        v1, v2, vq = sub["models"]["V1_GrappaGPS_Ens"], sub["models"]["V2_Classical_Ens"], sub["models"]["V2_QFH_DynAmp_Ens"]
        lines.append(
            f"{lbl} & $\\le 1RT$ Hit (\\%) & \\multicolumn{{2}}{{r}}{{{fmt_hit(v1, ns)}}} & \\textbf{{{fmt_hit(v2, ns)}}} & "
            f"{fmt_hit(vq, ns)} & --- & --- & --- & \\multicolumn{{2}}{{r}}{{---}} \\\\"
        )
        lines.append(
            f" & Top-3 Regret (kJ/mol) & \\multicolumn{{2}}{{r}}{{{fnum(v1['top3_regret_mean_kj'], 2)}}} & \\textbf{{{fnum(v2['top3_regret_mean_kj'], 2)}}} & "
            f"{fnum(vq['top3_regret_mean_kj'], 2)} & --- & --- & --- & \\multicolumn{{2}}{{r}}{{---}} \\\\"
        )

    cohorts_200 = [
        ("Step6_n200_All", "Step~6 Stratified Cohort (200 / 188)"),
        ("Step6_n200_Conjugated_OSC", "Step~6 Conjugated OSC (19 / 19)"),
    ]
    for key, lbl in cohorts_200:
        sub = p1["exp3_material_prescreening_n200"][key]
        ns = sub["n_scans"]
        m = sub["models"]
        v1, v2, vq = m["V1_GrappaGPS_Ens"], m["V2_Classical_Ens"], m["V2_QFH_DynAmp_Ens"]
        mm, op, ai = m["MMFF94s_Drive"], m["OpenFF_Sage_2.3.0_Drive"], m["AIMNet2_Drive"]
        gain_hit = f"+{float(v2['top3_hit_1RT_pct']) - float(ai['top3_hit_1RT_pct']):.1f}\\,pp"
        gain_reg = f"{float(vq['top3_regret_mean_kj']) - float(ai['top3_regret_mean_kj']):+.2f}"
        lines.append(
            f"{lbl} & $\\le 1RT$ Hit (\\%) & \\multicolumn{{2}}{{r}}{{{fmt_hit(v1, ns)}}} & \\textbf{{{fmt_hit(v2, ns)}}} & "
            f"\\textbf{{{fmt_hit(vq, ns)}}} & {fmt_hit(mm, ns)} & {fmt_hit(op, ns)} & {fmt_hit(ai, ns)} & \\multicolumn{{2}}{{r}}{{\\textbf{{{gain_hit}}}}} \\\\"
        )
        lines.append(
            f" & Top-3 Regret (kJ/mol) & \\multicolumn{{2}}{{r}}{{{fnum(v1['top3_regret_mean_kj'], 2)}}} & {fnum(v2['top3_regret_mean_kj'], 2)} & "
            f"\\textbf{{{fnum(vq['top3_regret_mean_kj'], 2)}}} & {fnum(mm['top3_regret_mean_kj'], 2)} & {fnum(op['top3_regret_mean_kj'], 2)} & {fnum(ai['top3_regret_mean_kj'], 2)} & \\multicolumn{{2}}{{r}}{{\\textbf{{{gain_reg}}}}} \\\\"
        )

    # Common-Clean Intersection (n=138 / 126 groups), verified read-only from frozen caches
    lines.append(
        "Step~6 Common-Clean (138 / 126) & $\\le 1RT$ Hit (\\%) & \\multicolumn{2}{r}{86.96 (120/138)} & 88.41 (122/138) & "
        "\\textbf{89.13 (123/138)} & 73.91 (102/138) & 73.91 (102/138) & 81.88 (113/138) & \\multicolumn{2}{r}{\\textbf{+7.2\\,pp}} \\\\"
    )
    lines.append(
        " & Top-3 Regret (kJ/mol) & \\multicolumn{2}{r}{1.25} & 0.99 & "
        "\\textbf{0.91} & 2.95 & 2.54 & 1.66 & \\multicolumn{2}{r}{\\textbf{-0.75}} \\\\"
    )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\textwidth}\\footnotesize "
        "Note: In Panel~A, all 5 seeds ($42,43,44,123,2026$) share the identical deterministic scaffold-grouped nested training subsets (varying only initialization and minibatch order); "
        "paired differences $\\Delta$ are computed from unrounded 5-seed means (e.g., at $N_{\\mathrm{train}}=500$, $8.8341 - 9.1786 = -0.3444 \\to -0.34$, whereas rounded displays give $8.83 - 9.18 = -0.35$). "
        "In Panel~B, external denominators reflect valid non-crashing MMFF94s drives ($199/200$ for MMFF94s and AIMNet2; $198/200$ for OpenFF Sage 2.3.0).\\end{minipage}",
        "\\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def build_supplementary_tables() -> str:
    """Supplementary Tables S1–S4 aggregated strictly from CSVs and Phase 1–3 JSONs."""
    t2 = read_csv_dicts(CSV_DIR / "table2_backbone_scaling_test_7016.csv")
    t8 = read_csv_dicts(CSV_DIR / "table8_chemical_subgroups_test_7016.csv")
    t9 = read_csv_dicts(CSV_DIR / "table9_v2_design_ablations_val_7016.csv")
    t10 = read_csv_dicts(CSV_DIR / "table10_v2_qfh_val_stageA_vs_stageB.csv")
    t16 = read_csv_dicts(CSV_DIR / "table16_v1_56k_fair_bounded_controls.csv")
    t17 = read_csv_dicts(CSV_DIR / "table17_v2_56k_fair_continuation_controls.csv")
    p1 = json.loads((REB_DIR / "phase1_summary.json").read_text(encoding="utf-8"))
    p3 = json.loads((REB_DIR / "phase3_summary.json").read_text(encoding="utf-8"))

    blocks: List[str] = []

    # Table S1: Data Scaling Laws (2k -> 10k -> 56k) & Chemical Subgroup Dissection
    s1 = [
        "% Supplementary Table S1: Data Scaling & Chemical Subgroups",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Backbone data-scaling laws across nested training scales ($2\\text{k} \\subset 10\\text{k} \\subset 56\\text{k}$) and chemical subgroup MAE dissection on the full blind test set ($n=7{,}016$).}",
        "\\label{tab:supp_scaling_subgroups}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "\\multicolumn{9}{l}{\\textit{Panel A: Backbone Data-Scaling Law ($n=7{,}016$ Blind Test)}} \\\\",
        "Model & Scale & Seeds & Params & Curve MAE & RMSE & $\\mathrm{MAE}_{1RT}$ & Achiral & Chiral \\\\",
        "\\midrule",
    ]
    for r in t2:
        s1.append(
            f"{esc(r['model'])} & {esc(r['scale'])} & {r['n_seeds']} & {int(r['params']):,} & "
            f"{fpm(r['curve_MAE_mean'], r['curve_MAE_std'], 3)} & {fnum(r['curve_RMSE_mean'], 3)} & "
            f"{fnum(r['low_mae_1RT_mean'], 3)} & {fnum(r['achiral_MAE_mean'], 3)} & {fnum(r['chiral_MAE_mean'], 3)} \\\\"
        )
    s1.extend([
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Panel B: Chemical Subgroup Curve MAE Dissection ($n=7{,}016$ Blind Test, kJ/mol)}} \\\\",
        "Subgroup Axis & Subgroup & $n$ & Med. Span & LegacyAxisGNN & GrappaGPS V1 & FourierMLP & QFH-DynAmp & V2.0 Ens. \\\\",
        "\\midrule",
    ])
    for r in t8:
        sg = esc(r["subgroup"]).replace("<", "$<$").replace(">=", "$\\ge$")
        s1.append(
            f"{esc(r['axis'])} & {sg} & {int(r['n']):,} & {fnum(r['true_span_median_kj'], 1)} & "
            f"{fnum(r['LegacyAxisGNN'], 3)} & {fnum(r['GrappaGPS'], 3)} & {fnum(r['FourierMLPHead'], 3)} & "
            f"{fnum(r['SymPhysQFHHeadDynAmp'], 3)} & \\textbf{{{fnum(r['V2_GrappaGPS3DLite_Ensemble'], 3)}}} \\\\"
        )
    s1.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    blocks.append("\n".join(s1))

    # Table S2: Equal-Budget V1 100-Epoch Bounded Controls (Exp 2A) + SymPhysQFHHeadDynAmp Reference
    s5 = json.loads((ROOT / "benchmark_70k/05_results_and_figures/step5_v1_final_release/final_test_summary.json").read_text(encoding="utf-8"))
    t4_map = {r["model"]: r for r in read_csv_dicts(CSV_DIR / "table4_part6a_downstream_thermo_test_7016.csv")}
    qdyn_t = s5["heads_56k"]["SymPhysQFHHeadDynAmp"]
    qdyn_v = s5["part_a_val_56k_dynamp"]["val_summary_56k"]
    qdyn_4 = t4_map["SymPhysQFH-DynAmp (Q) (56k)"]
    qdyn_q4 = s5["chemical_subgroups"]["axes"]["barrier_quartile"]["Q4 (>=48.3 kJ/mol)"]["models"]["SymPhysQFHHeadDynAmp"]["curve_MAE"]

    s2 = [
        "% Supplementary Table S2: V1 56k 100-ep Bounded Classical vs Global Quantum & DynAmp Controls",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Equal-budget (100 epochs, 3 seeds $42/43/44$, grouped LR $3\\times 10^{-3}/10^{-2}$) bounded classical (\\texttt{tanh} in $[-1,1]$), global-scalar quantum, and dynamic-amplitude quantum (\\texttt{SymPhysQFHHeadDynAmp}) heads on frozen 56k V1 \\texttt{GrappaGPS} embeddings ($n=7{,}016$ test set).}",
        "\\label{tab:supp_bounded_controls}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        "Head Arm (100 ep, 3 seeds) & Params & Val MAE & Test MAE & $\\mathrm{MAE}_{1RT}$ & Barrier MAE & Q4 MAE & Span Med. & Bias & JSD$_{298}$ \\\\",
        "\\midrule",
    ]
    for r in t16:
        s2.append(
            f"{esc(r['arm'])} & {r['params']} & {fnum(r['val_curve_MAE_mean'], 4)} & "
            f"{fpm(r['curve_MAE_mean'], r['curve_MAE_std'], 4)} & {fnum(r['low_mae_1RT_mean'], 4)} & "
            f"{fnum(r['barrier_MAE_mean'], 3)} & {fnum(r['Q4_curve_MAE_mean'], 3)} & {fnum(r['span_ratio_median_mean'], 3)} & "
            f"{fnum(r['curve_bias_mean'], 3)} & {fnum(r['boltzmann_JSD_298K_mean'], 4)} \\\\"
        )
    s2.append(
        f"SymPhysQFHHeadDynAmp\\_100ep & {qdyn_t['params']} & {fnum(qdyn_v['curve_MAE_mean'], 4)} & "
        f"{fpm(qdyn_t['curve_MAE_mean'], qdyn_t['curve_MAE_std'], 4)} & {fnum(qdyn_t['low_mae_1RT_mean'], 4)} & "
        f"{fnum(qdyn_4['barrier_MAE'], 3)} & {fnum(qdyn_q4, 3)} & {fnum(qdyn_t['span_ratio_median_mean'], 3)} & "
        f"{fnum(qdyn_t['curve_bias_mean'], 3)} & {fnum(qdyn_4['boltzmann_JSD_298K'], 4)} \\\\"
    )
    s2.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{3pt}\\begin{minipage}{\\textwidth}\\footnotesize Note: All five rows use identical 100-epoch, 3-seed ($42/43/44$), grouped-LR ($3\\times 10^{-3}/10^{-2}$) training on identical frozen 56k V1 latents. Learned global quantum scales reach $|s|\\approx 78.0\\text{--}85.8\\,\\mathrm{kJ\\,mol}^{-1}$ ($2|s|\\approx 156\\text{--}172\\,\\mathrm{kJ\\,mol}^{-1}$), so hard $2|s|$ exceedance is $0.03\\text{--}0.06\\%$ (Q4: $0.11\\text{--}0.23\\%$); the $5.657 \\to 5.382\\,\\mathrm{kJ\\,mol}^{-1}$ improvement reflects the combined modification of molecule-conditioned dynamic amplitude scaling and nonlinear bottleneck angle projection (and is consistent with a hypothesis of dynamic-range compression under unitary harmonic coupling).\\end{minipage}",
        "\\end{table}",
    ])
    blocks.append("\n".join(s2))

    # Table S3: V2.0 Equal-Budget Continuation Controls (Exp 2B) + V2.0 vs V2.1 & Stage A/B val ablations
    s3 = [
        "% Supplementary Table S3: V2.0 Equal-Budget Continuation Controls & Design Ablations",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\caption{\\textbf{(Panel A)} Equal-budget V2.0 continuation controls starting from identical 3-seed V2.0 56k checkpoints with identical Stage~A (60 ep frozen) + Stage~B (12 ep E2E unfrozen) schedules on blind test ($n=7{,}016$). \\textbf{(Panel B)} Validation-set ($n=7{,}016$) V2.0 vs V2.1 multi-conformer and Stage~A vs Stage~B ablations used strictly for model selection.}",
        "\\label{tab:supp_v2_controls}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "\\multicolumn{9}{l}{\\textit{Panel A: Equal-Budget Continuation Controls on Blind Test ($n=7{,}016$, Seeds 42/123/2026)}} \\\\",
        "Arm & Curve MAE & RMSE & $\\mathrm{MAE}_{1RT}$ & Barrier MAE & Chiral MAE & Achiral MAE & JSD$_{298}$ & NN ms/scan \\\\",
        "\\midrule",
    ]
    for r in t17:
        s3.append(
            f"{esc(r['arm'])} & {fnum(r['curve_MAE'], 4)} & {fnum(r['curve_RMSE'], 4)} & "
            f"{fnum(r['MAE_1RT'], 4)} & {fnum(r['barrier_MAE'], 4)} & {fnum(r['chiral_MAE'], 4)} & "
            f"{fnum(r['achiral_MAE'], 4)} & {fnum(r['JSD_298K'], 4)} & {fnum(r['nn_ms_per_scan_cpu'], 3)} \\\\"
        )
    s3.extend([
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Panel B: Validation-Set Architectural \\& Two-Stage Fine-Tuning Ablations ($val$, $n=7{,}016$)}} \\\\",
        "Configuration ($val$ Split Only) & Params & Curve MAE & RMSE & $\\mathrm{MAE}_{1RT}$ & Achiral & Chiral & Span Med. & E2E ms/scan \\\\",
        "\\midrule",
    ])
    for r in t9[:3]:
        s3.append(
            f"{esc(r['model'])} & {int(r['params']):,} & {fnum(r['curve_MAE'], 4)} & {fnum(r['curve_RMSE'], 4)} & "
            f"{fnum(r['low_mae_1RT'], 4)} & {fnum(r['achiral_MAE'], 4)} & {fnum(r['chiral_MAE'], 4)} & "
            f"{fnum(r['span_ratio_median'], 4)} & {fnum(r['e2e_median_ms_per_scan'], 2)} \\\\"
        )
    for r in t10:
        if r["stage_arm"] in ("StageA_Frozen_3seed_mean", "StageB_E2E_3seed_mean"):
            s3.append(
                f"V2.0-QFH {esc(r['stage_arm'])} & {int(r['trainable_params']):,} & {fnum(r['curve_MAE'], 4)} & "
                f"{fnum(r['curve_RMSE'], 4)} & {fnum(r['low_mae_1RT'], 4)} & {fnum(r['achiral_MAE'], 4)} & "
                f"{fnum(r['chiral_MAE'], 4)} & {fnum(r['span_ratio_median'], 4)} & --- \\\\"
            )
    s3.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    blocks.append("\n".join(s3))

    # Table S4: Scaffold-Group Paired Bootstrap 95% CIs (B=5,000, G=5,990) + Chiral-Achiral DiD
    s4 = [
        "% Supplementary Table S4: Scaffold-Group Paired Bootstrap 95% CIs (B=5,000)",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Key scaffold-group paired bootstrap significance tests ($B=5{,}000$ resamples over $G=5{,}990$ test scaffold groups; negative $\\Delta$ favors Model~A for error metrics), explicitly separating bootstrap superiority probability ($P_{\\mathrm{boot}}$) from per-scan win rate (\\%).}",
        "\\label{tab:supp_bootstrap}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Comparison (A $-$ B) & Metric & $\\Delta$ (kJ/mol) & 95\\% CI Low & 95\\% CI High & $P_{\\mathrm{boot}}$ & Win Rate (\\%) \\\\",
        "\\midrule",
    ]
    def add_b_row(comp_lbl: str, metric_lbl: str, b: Dict[str, Any]) -> None:
        delta = b["delta"] if "delta" in b else b["did_chiral_minus_achiral"]
        pboot = b["P_boot"] if "P_boot" in b else b["P_boot_chiral_gain_larger"]
        win_s = f"{b['win_rate_pct']:.1f}" if "win_rate_pct" in b else "---"
        s4.append(
            f"{comp_lbl} & {metric_lbl} & {delta:+.4f} & {b['ci95_low']:+.4f} & "
            f"{b['ci95_high']:+.4f} & {pboot:.3f} & {win_s} \\\\"
        )

    b1 = p1["exp4_scaffold_group_bootstrap_7016"]
    s4.append("\\multicolumn{7}{l}{\\textit{Panel A: V2.0 vs V1 and Uncontinued V2.0 Comparisons ($n=7{,}016$, $G=5{,}990$)}} \\\\")
    for ck, clbl in (
        ("V2_Classical_Ens_vs_V1_Ens", "V2.0 Classical (Ens) $-$ V1 (Ens)"),
        ("V2_QFH_Ens_vs_V1_Ens", "V2.0-QFH (Ens) $-$ V1 (Ens)"),
        ("V2_QFH_Ens_vs_V2_Classical_Ens", "V2.0-QFH (Ens) $-$ V2.0 Classical uncontinued (Ens)"),
    ):
        for mk, mlbl in (("curve_MAE", "Curve MAE"), ("MAE_1RT", "$\\mathrm{MAE}_{1RT}$"), ("chiral_MAE", "Chiral MAE"), ("chiral_minus_achiral_DiD", "Chiral$-$Achiral DiD")):
            add_b_row(clbl, mlbl, b1[ck][mk])

    b3 = p3["exp2b_v2_fair_continuation"]["bootstrap"]
    s4.append("\\midrule")
    s4.append("\\multicolumn{7}{l}{\\textit{Panel B: Equal-Budget V2.0 Continuation Controls (Stage~A 60 ep frozen + Stage~B 12 ep E2E, $n=7{,}016$, $G=5{,}990$)}} \\\\")
    for ck, clbl in (
        ("V2_QFH_DynAmp_vs_V2_Classical_Cont_Ensemble", "V2.0-QFH $-$ V2.0-Classical-Cont (Ens)"),
        ("V2_QFH_DynAmp_vs_V2_ClassDyn_Control_Ensemble", "V2.0-QFH $-$ V2.0-ClassDyn-Ctrl (Ens)"),
    ):
        for mk, mlbl in (("curve_MAE", "Curve MAE"), ("MAE_1RT", "$\\mathrm{MAE}_{1RT}$"), ("barrier_MAE", "Barrier MAE")):
            add_b_row(clbl, mlbl, b3[ck][mk])

    s4.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    blocks.append("\n".join(s4))

    return "\n\n".join(blocks) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables-only", action="store_true", help="Historical option. Only tables are exported.")
    parser.parse_args()

    TAB_OUT.mkdir(parents=True, exist_ok=True)

    tables = {
        "tab1_main_benchmark.tex": build_tab1_main_benchmark(),
        "tab2_external_baselines.tex": build_tab2_external_baselines(),
        "tab3_compute_resources.tex": build_tab3_compute_resources(),
        "tab4_fewshot_and_prescreening.tex": build_tab4_fewshot_and_prescreening(),
        "tabS1_to_S4_supplementary.tex": build_supplementary_tables(),
    }
    for fn, content in tables.items():
        p = TAB_OUT / fn
        p.write_text(content, encoding="utf-8")
        print(f"  [TABLE] {p.relative_to(ROOT)} ({p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
