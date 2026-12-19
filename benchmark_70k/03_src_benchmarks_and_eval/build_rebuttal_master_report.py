#!/usr/bin/env python3
"""Assemble paper_materials/07_rebuttal_and_fair_controls.md from completed Phase 1, 2, 3 JSONs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

EVAL_DIR = Path(__file__).resolve().parent
BENCH_DIR = EVAL_DIR.parent
ROOT_DIR = BENCH_DIR.parent
SUITE_DIR = BENCH_DIR / "05_results_and_figures" / "rebuttal_suite"
OUT_MD = ROOT_DIR / "manuscript" / "drafts" / "07_rebuttal_and_fair_controls.md"


def fci(b: Dict[str, Any]) -> str:
    return (
        f"{b['delta']:+.4f} [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] "
        f"(P_boot={b['P_boot']:.3f}, win={b['win_rate_pct']:.1f}%)"
    )


def main() -> None:
    lines = [
        "# 07. Reviewer Rebuttal Experiments & Fair Controls Summary",
        "",
        "All metrics below are strictly extracted from `benchmark_70k/reviewer_rebuttal_suite/phase{1,2,3}_summary.json` "
        "and correspond to `paper_materials/tables/table13..17_*.csv`. Every paired 95% CI uses **scaffold-group paired bootstrap (`B = 5,000`, `G = 5,990` on full blind test)** explicitly separating `P_boot` from per-scan `win_rate%`.",
        "",
    ]

    p1_path = SUITE_DIR / "phase1_summary.json"
    if p1_path.is_file():
        p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        lines.extend([
            "---",
            "## Phase 1 — Material Pre-Screening (Exp 3) & Full Statistical/Audit Suite (Exp 4)",
            f"*Completed: `{p1['finished_at']}` (elapsed `{p1['elapsed_min']:.2f} min`)*",
            "",
            "### Exp 3: Fixed-Budget Top-3/24 (12.5%) Low-Energy Pre-Screening (`table13_material_prescreening_top3.csv`)",
            "| Subset (`n` scans / `G` groups) | Method | Top-3 `<=1RT` Hit (%) | Top-3 Regret Mean (kJ/mol) | Top-3 Regret Med. (kJ/mol) |",
            "|---|---|---:|---:|---:|",
        ])
        for sname, sd in p1["exp3_material_prescreening_7016"].items():
            for mname, md in sd["models"].items():
                lines.append(
                    f"| `{sname}` (`{sd['n_scans']}` / `{sd['n_groups']}`) | `{mname}` | "
                    f"{md['top3_hit_1RT_pct']:.2f}% | {md['top3_regret_mean_kj']:.4f} | {md['top3_regret_median_kj']:.4f} |"
                )
        lines.extend([
            "",
            "#### Exp 3 Scaffold-Group Bootstrap 95% CI (`B = 5,000`)",
            "| Subset | Comparison | Δ Top-3 `<=1RT` Hit (pp) | Δ Top-3 Regret (kJ/mol) |",
            "|---|---|---|---|",
        ])
        for sname, sd in p1["exp3_material_prescreening_7016"].items():
            for pl, bd in sd["bootstrap"].items():
                lines.append(f"| `{sname}` | `{pl}` | {fci(bd['top3_hit_1RT_diff'])} | {fci(bd['top3_regret_diff_kj'])} |")

        lines.extend([
            "",
            "#### Exp 3 on Step 6 `n = 200` Intersection (Track A External vs Internal)",
            "| Subset | Method | Valid `n` | Top-3 `<=1RT` Hit (%) | Top-3 Regret Mean (kJ/mol) | Top-3 Regret Med. |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for sname, sd in p1["exp3_material_prescreening_n200"].items():
            for mname, md in sd.get("models", {}).items():
                lines.append(
                    f"| `{sname}` (`n={sd['n_scans']}`) | `{mname}` | {md['n_valid']} | "
                    f"{md['top3_hit_1RT_pct']:.2f}% | {md['top3_regret_mean_kj']:.4f} | {md['top3_regret_median_kj']:.4f} |"
                )

        # Exp 4.1
        lines.extend([
            "",
            "### Exp 4.1: Full Blind-Test Audit (`n = 7,016`, `G = 5,990` Scaffold Groups; `table14_*.csv`)",
            "| Model | Mode | `curve_MAE` | `RMSE` | `MAE_1RT` | `barrier_MAE` | `Q4_curve_MAE` | `minima_err°` | `JSD_298K` | `chiral_MAE` | `achiral_MAE` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for ml, md in p1["exp4_full_test_7016"].items():
            for mod, d in (("3-seed Mean", md["mean_std"]), ("3-seed Ens", md["ensemble"])):
                lines.append(
                    f"| `{ml}` | {mod} | {d['curve_MAE']:.4f} | {d['curve_RMSE']:.4f} | {d['low_mae_1RT']:.4f} | "
                    f"{d['barrier_MAE']:.4f} | {d['Q4_curve_MAE']:.4f} | {d['minima_angle_err_deg']:.2f}° | "
                    f"{d['boltzmann_JSD_298K']:.4f} | {d['chiral_MAE']:.4f} | {d['achiral_MAE']:.4f} |"
                )

        lines.extend([
            "",
            "#### Scaffold-Group Bootstrap (`B = 5,000`, `G = 5,990`) & Chiral–Achiral Interaction DiD",
            "| Comparison | `curve_MAE` | `MAE_1RT` | `barrier_MAE` | `JSD_298K` | `Δ_chiral - Δ_achiral` DiD [95% CI] |",
            "|---|---|---|---|---|---|",
        ])
        for cname, bd in p1["exp4_scaffold_group_bootstrap_7016"].items():
            did = bd["chiral_minus_achiral_DiD"]
            did_str = f"{did['did_chiral_minus_achiral']:+.4f} [{did['ci95_low']:+.4f}, {did['ci95_high']:+.4f}] (P={did['P_boot_chiral_gain_larger']:.3f})"
            lines.append(
                f"| `{cname}` | {fci(bd['curve_MAE'])} | {fci(bd['MAE_1RT'])} | {fci(bd['barrier_MAE'])} | {fci(bd['JSD_298K'])} | {did_str} |"
            )

        # Exp 4.2 Macrocycle & severe errors
        lines.extend([
            "",
            "### Exp 4.2: Macrocycle Fallback (`split_valid == 0`, `21 / 7,016`) & Severe-Error (`>15 kJ/mol`) Audit",
            "| Model (Ens) | `split_valid==0` MAE (`n=21`) | `split_valid==1` MAE (`n=6,995`) | `MAE > 15` Count (%) | Percentiles `[p50, p90, p95, p99, max]` |",
            "|---|---:|---:|---:|---|",
        ])
        for ml, d in p1["exp4_macrocycle_and_severe_error"].items():
            lines.append(
                f"| `{ml}` | {d['mae_split_valid_0']:.4f} | {d['mae_split_valid_1']:.4f} | "
                f"{d['count_mae_gt_15']} ({d['pct_mae_gt_15']:.2f}%) | `{d['percentiles_50_90_95_99_max']}` |"
            )

        # Exp 4.3 Track A Denominator & Common Clean Intersection
        cc = p1["exp4_track_a_common_clean"]
        lines.extend([
            "",
            f"### Exp 4.3: Track A Denominator Audit (Span-Anomaly Rate) & Strict Common Clean Intersection (`n = {cc['n_common']} / 200`, `{cc['n_groups']}` groups)",
            "| External Method | Attempted | Valid Eval | Span-Anomaly (`>200` or `>3×true`) | Span-Anomaly Rate | Clean Retained | All `curve_MAE` | Clean `curve_MAE` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for ek, d in p1["exp4_track_a_denominator_audit"].items():
            lines.append(
                f"| `{ek}` | {d['n_attempted']} | {d['n_valid_eval']} | {d['n_span_anomaly']} | "
                f"{d['span_anomaly_rate_pct']:.2f}% | {d['n_clean_retained']} | {d['all_curve_MAE']:.4f} | {d['clean_curve_MAE']:.4f} |"
            )
        lines.extend([
            "",
            f"#### Strict Common Clean Intersection (`n = {cc['n_common']}` exact shared scans)",
            "| Method | `curve_MAE` | `MAE_1RT` | `barrier_MAE` | `Pearson_r` | `JSD_298K` |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for mn, cm in cc["metrics"].items():
            lines.append(
                f"| `{mn}` | {cm['curve_MAE']:.4f} | {cm['low_mae_1RT']:.4f} | {cm['barrier_MAE']:.4f} | "
                f"{cm['Pearson_r']:.4f} | {cm['boltzmann_JSD_298K']:.4f} |"
            )

        # Exp 4.4 True Same-Batch Wall-Clock Timing
        tm = p1["exp4_true_wallclock_timing_n200"]
        lines.extend([
            "",
            f"### Exp 4.4: True Same-Batch Per-Scan Wall-Clock Latency (`n = {tm['n_scans']}`, 2 CPU Threads, embed fails=`{tm['embed_fail_count']}`, split invalid=`{tm['split_invalid_count']}`)",
            "| Pipeline | Median (`ms/scan`) | Mean (`ms/scan`) | P95 (`ms/scan`) |",
            "|---|---:|---:|---:|",
        ])
        for k in ("extract_1conf_radar_only", "V1_GrappaGPS_Single", "V1_GrappaGPS_Ensemble", "V2_Classical_Single", "V2_Classical_Ensemble", "V2_QFH_DynAmp_Single", "V2_QFH_DynAmp_Ensemble"):
            s = tm[k]
            lines.append(f"| `{k}` | {s['median_ms']:.2f} | {s['mean_ms']:.2f} | {s['p95_ms']:.2f} |")

    # Phase 2
    p2_path = SUITE_DIR / "phase2_summary.json"
    if p2_path.is_file():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        lines.extend([
            "",
            "---",
            "## Phase 2 — Few-Shot From-Scratch E2E Generalization (Exp 1; `table15_fewshot_scaling_50_to_1000.csv`)",
            f"*Completed: `{p2['finished_at']}` (elapsed `{p2['elapsed_min']:.2f} min`, 5 seeds `{p2['seeds']}`, `100` epochs, val-locked)*",
            "",
            "| `N_train` | Model | `curve_MAE` (Mean ± Std) | `MAE_1RT` | `barrier_MAE` | `chiral_MAE` |",
            "|---:|---|---:|---:|---:|---:|",
        ])
        for n_str, nd in p2["by_n_train"].items():
            for hname, d in nd["models"].items():
                lines.append(
                    f"| `{n_str}` | `GrappaGPS+{hname}` | {d['curve_MAE_mean']:.4f} ± {d['curve_MAE_std']:.4f} | "
                    f"{d['low_mae_1RT_mean']:.4f} ± {d['low_mae_1RT_std']:.4f} | "
                    f"{d['barrier_MAE_mean']:.4f} ± {d['barrier_MAE_std']:.4f} | "
                    f"{d['chiral_MAE_mean']:.4f} ± {d['chiral_MAE_std']:.4f} |"
                )
        lines.extend([
            "",
            "#### Few-Shot Paired Scaffold-Group Bootstrap 95% CI (`B = 5,000`, `test n = 7,016`)",
            "| `N_train` | Comparison | `curve_MAE` | `MAE_1RT` | `barrier_MAE` | `chiral_MAE` |",
            "|---:|---|---|---|---|---|",
        ])
        for n_str, nd in p2["by_n_train"].items():
            for pl, bd in nd["bootstrap"].items():
                lines.append(
                    f"| `{n_str}` | `{pl}` | {fci(bd['curve_MAE'])} | {fci(bd['MAE_1RT'])} | "
                    f"{fci(bd['barrier_MAE'])} | {fci(bd['chiral_MAE'])} |"
                )

    # Phase 3
    p3_path = SUITE_DIR / "phase3_summary.json"
    if p3_path.is_file():
        p3 = json.loads(p3_path.read_text(encoding="utf-8"))
        e2a = p3["exp2a_v1_bounded_controls"]
        e2b = p3["exp2b_v2_fair_continuation"]
        lines.extend([
            "",
            "---",
            "## Phase 3 — Equal-Budget Fair Bounded & Continuation Controls (Exp 2A & Exp 2B)",
            f"*Completed: `{p3['finished_at']}` (elapsed `{p3['elapsed_min']:.2f} min`)*",
            "",
            "### Exp 2A: V1 56k Frozen 100-Epoch Equal-Budget Bounded Controls (`table16_v1_56k_fair_bounded_controls.csv`)",
            "| Head Arm | Params | `val` MAE | `test` `curve_MAE` | `MAE_1RT` | `barrier_MAE` | `Q4_MAE` | `span_med` | `bias` | `JSD_298K` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for aname, d in e2a["arms"].items():
            lines.append(
                f"| `{aname}` | {d['params']} | {d['val_curve_MAE_mean']:.4f} | "
                f"{d['curve_MAE_mean']:.4f} ± {d['curve_MAE_std']:.4f} | {d['low_mae_1RT_mean']:.4f} | "
                f"{d['barrier_MAE_mean']:.4f} | {d['Q4_curve_MAE_mean']:.4f} | "
                f"{d['span_ratio_median_mean']:.4f} | {d['curve_bias_mean']:.4f} | {d['boltzmann_JSD_298K_mean']:.4f} |"
            )
        lines.extend([
            "",
            "#### Exp 2A Physical Upper-Bound Exceedance Audit (`2|s|` vs True DFT Barrier Spans)",
        ])
        for aname, d in e2a["arms"].items():
            if d.get("scale_audit_per_seed"):
                lines.append(f"- **`{aname}`**: `{json.dumps(d['scale_audit_per_seed'])}`")
        lines.extend([
            "",
            "#### Exact Layer-by-Layer Parameter Audit (`SymPhysQFHHead 1,139` vs `SymPhysQFHHeadDynAmp 1,143`)",
            "```json",
            json.dumps(e2a["param_breakdown"], indent=2),
            "```",
            "",
            "### Exp 2B: V2.0 56k Equal-Budget Continuation Controls (`Stage A 60ep + Stage B 12ep`; `table17_*.csv`)",
            "| Arm | Mode | `curve_MAE` | `RMSE` | `MAE_1RT` | `barrier_MAE` | `chiral_MAE` | `achiral_MAE` | `JSD_298K` | NN `ms/scan` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for aname, d in e2b["arms"].items():
            for mod, m in (("3-seed Mean", d["mean_std"]), ("3-seed Ens", d["ensemble"])):
                lines.append(
                    f"| `{aname}` | {mod} | {m['curve_MAE']:.4f} | {m['curve_RMSE']:.4f} | {m['low_mae_1RT']:.4f} | "
                    f"{m['barrier_MAE']:.4f} | {m['chiral_MAE']:.4f} | {m['achiral_MAE']:.4f} | "
                    f"{m['boltzmann_JSD_298K']:.4f} | {d['nn_ms_per_scan']:.2f} |"
                )
        lines.extend([
            "",
            "#### Exp 2B Paired Scaffold-Group Bootstrap 95% CI (`B = 5,000`, `test n = 7,016`)",
            "| Comparison | `curve_MAE` | `MAE_1RT` | `barrier_MAE` | `chiral_MAE` | `JSD_298K` |",
            "|---|---|---|---|---|---|",
        ])
        for cname, bd in e2b["bootstrap"].items():
            lines.append(
                f"| `{cname}` | {fci(bd['curve_MAE'])} | {fci(bd['MAE_1RT'])} | "
                f"{fci(bd['barrier_MAE'])} | {fci(bd['chiral_MAE'])} | {fci(bd['JSD_298K'])} |"
            )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_MD.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, OUT_MD)
    print(f"[MASTER REPORT UPDATED] {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
