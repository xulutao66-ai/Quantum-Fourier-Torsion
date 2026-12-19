#!/usr/bin/env python3
"""Stratify acyclic molecules 80/10/10 and cap group size in train_2k / train_10k."""

import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "06_logs_and_scratch/splits"
SRC_CSV = OUT / "themol_70k_scaffold_splits.csv"
DST_CSV = OUT / "themol_70k_scaffold_splits_v2.csv"
DST_JSON = OUT / "split_summary_v2.json"

SEED = 42
RANK_PREFIX = f"THEMol-70k-scaffold-v2:{SEED}:"
GLOBAL_TARGETS = {"train": 56_120, "val": 7_016, "test": 7_016}


def rank_groups(sizes, prefix):
    return sorted(
        sizes,
        key=lambda k: (hashlib.sha256((prefix + k).encode("utf-8")).digest(), k),
    )


def assign_groups(group_sizes, targets, prefix):
    ranked = rank_groups(group_sizes, prefix)
    assigned = dict.fromkeys(targets, 0)
    mapping = {}
    for g in ranked:
        sz = group_sizes[g]
        eligible = [name for name, lim in targets.items() if assigned[name] + sz <= lim]
        if eligible:
            sp = min(eligible, key=lambda name: (assigned[name] + sz) / targets[name])
        else:
            sp = min(targets, key=lambda name: (assigned[name] + sz) / targets[name])
        mapping[g] = sp
        assigned[sp] += sz
    return mapping, assigned


def take_groups_capped(ranked, sizes, target, max_group_size=None, exclude=()):
    excl = set(exclude)
    chosen = set()
    rem = target
    for g in ranked:
        if g in excl:
            continue
        sz = sizes[g]
        if max_group_size is not None and sz > max_group_size:
            continue
        if sz <= rem:
            chosen.add(g)
            rem -= sz
            if rem == 0:
                break
    if rem != 0:
        raise RuntimeError(f"Could not fill target {target}, remaining={rem}")
    return chosen


def main():
    with SRC_CSV.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    acyc_sizes = Counter(r["group_key"] for r in rows if int(r["is_acyclic"]) == 1)
    cyc_sizes = Counter(r["group_key"] for r in rows if int(r["is_acyclic"]) == 0)

    n_acyc = sum(acyc_sizes.values())
    acyc_val = round(n_acyc * 0.10)
    acyc_test = round(n_acyc * 0.10)
    acyc_targets = {"train": n_acyc - acyc_val - acyc_test, "val": acyc_val, "test": acyc_test}
    acyc_map, acyc_assigned = assign_groups(acyc_sizes, acyc_targets, RANK_PREFIX + "acyc:")

    cyc_targets = {k: GLOBAL_TARGETS[k] - acyc_assigned[k] for k in GLOBAL_TARGETS}
    cyc_map, cyc_assigned = assign_groups(cyc_sizes, cyc_targets, RANK_PREFIX + "cyc:")

    group_to_split = {**acyc_map, **cyc_map}
    for r in rows:
        r["split"] = group_to_split[r["group_key"]]

    train_sizes = Counter(r["group_key"] for r in rows if r["split"] == "train")
    train_ranked = rank_groups(train_sizes, RANK_PREFIX + "sub:")
    sub_2k = take_groups_capped(train_ranked, train_sizes, 2_000, max_group_size=30)
    sub_10k_add = take_groups_capped(train_ranked, train_sizes, 8_000, max_group_size=150, exclude=sub_2k)

    for r in rows:
        if r["split"] != "train":
            r["train_subset"] = ""
        elif r["group_key"] in sub_2k:
            r["train_subset"] = "train_2k"
        elif r["group_key"] in sub_10k_add:
            r["train_subset"] = "train_10k"
        else:
            r["train_subset"] = "train_full"

    # Zero-overlap verification
    graphs = {sp: {r["graph_key"] for r in rows if r["split"] == sp} for sp in GLOBAL_TARGETS}
    scaffs = {
        sp: {r["group_key"] for r in rows if r["split"] == sp and int(r["is_acyclic"]) == 0}
        for sp in GLOBAL_TARGETS
    }
    overlaps = {}
    for a, b in combinations(GLOBAL_TARGETS, 2):
        g_ov = len(graphs[a] & graphs[b])
        s_ov = len(scaffs[a] & scaffs[b])
        overlaps[f"{a}_vs_{b}"] = {"graph_key_overlap": g_ov, "scaffold_overlap": s_ov}
        assert g_ov == 0 and s_ov == 0, f"Overlap detected: {a} vs {b}"

    with DST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    summary = {"splits": {}, "train_subsets": {}, "overlaps": overlaps}
    for sp in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == sp]
        gs = Counter(r["group_key"] for r in sub)
        summary["splits"][sp] = {
            "records": len(sub),
            "groups": len(gs),
            "acyclic_records": sum(int(r["is_acyclic"]) for r in sub),
            "acyclic_fraction": round(sum(int(r["is_acyclic"]) for r in sub) / len(sub), 4),
            "cross_shard_pilot": sum(int(r["is_cross_shard_pilot"]) for r in sub),
            "largest_group": max(gs.values()),
        }
    for name, labs in (
        ("train_2k", {"train_2k"}),
        ("train_10k", {"train_2k", "train_10k"}),
        ("train_full", {"train_2k", "train_10k", "train_full"}),
    ):
        sub = [r for r in rows if r["train_subset"] in labs]
        gs = Counter(r["group_key"] for r in sub)
        summary["train_subsets"][name] = {
            "records": len(sub),
            "groups": len(gs),
            "largest_group": max(gs.values()),
        }

    DST_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
