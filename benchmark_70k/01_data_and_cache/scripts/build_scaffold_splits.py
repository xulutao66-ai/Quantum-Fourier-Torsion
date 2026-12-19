#!/usr/bin/env python3
"""Profile the frozen THEMol cohort and assign whole scaffold groups."""

import csv
import hashlib
import json
import sqlite3
import struct
import tempfile
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

SCRIPT_DIR = Path(__file__).resolve().parent
BENCH_DIR = SCRIPT_DIR.parent.parent
OUT = BENCH_DIR / "06_logs_and_scratch" / "splits"
ROOT = BENCH_DIR.parent
HANDOFF = OUT
COHORT = HANDOFF / "themol_70k_splits.csv"
COHORT_SHA256 = "71462a7512ecf4712b5f2a2eec7405618d202f3342907b8d72ba168eb10962b9"
DB = ROOT / "THEMol_Torsion_Master/THEMol_Torsion_Master.sqlite"
FOLDS = ROOT / "THEMol_Torsion_Master/reference/folds.csv"
STAGE7 = ROOT / "THEMol_Torsion_Master/reference"
EXTERNAL = STAGE7 / "external_data_manifest.csv"
SCANS = 70_152
POINT = struct.Struct("<iddfB")
MEASURED_TOLERANCE_DEG = 2.0
HARMONICS = np.arange(1, 7)
SEED = 42
RANK_PREFIX = f"THEMol-70k-scaffold-v1:{SEED}:"
TARGETS = {"train": 56_120, "val": 7_016, "test": 7_016}
SUBSET_TARGETS = {"train_2k": 2_000, "train_10k": 10_000}
FIELDS = (
    "id", "uuid", "shard", "source_index", "graph_key", "axis_key", "group_key",
    "is_acyclic", "heavy_atoms", "formal_charge", "has_chiral_tag", "span_kj",
    "is_cross_shard_pilot", "split", "train_subset",
)
META_FIELDS = ("id", "uuid", "shard", "source_index", "is_ring", "graph_key", "axis_key")
QUERY = """
    SELECT s.id, lower(hex(s.uuid)), s.shard, s.source_index, s.is_ring,
           lower(hex(s.graph_key)), lower(hex(s.axis_key)), s.a2_relation, s.chemistry,
           d.a2_compatible, d.flags, d.points, d.valid_points
    FROM structures AS s JOIN dft_targets AS d USING (id)
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sqlite_snapshot():
    files = {}
    for suffix in ("", "-wal", "-journal", "-shm"):
        path = DB.with_name(DB.name + suffix)
        if path.exists():
            stat = path.stat()
            require(suffix not in {"-wal", "-journal"} or stat.st_size == 0,
                    f"Uncheckpointed SQLite data in {path}")
            files[suffix] = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    require("" in files, f"Missing SQLite database {DB}")
    return files


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_frozen_cohort():
    require(sha256(COHORT) == COHORT_SHA256, "Frozen cohort CSV checksum mismatch")
    members = {}
    for row in read_csv(COHORT):
        values = tuple(int(row[field]) if field in {"id", "shard", "source_index", "is_ring"} else row[field]
                       for field in META_FIELDS)
        require(values[0] not in members, f"Duplicate frozen ID {values[0]}")
        members[values[0]] = values
    require(len(members) == SCANS, f"Expected {SCANS} frozen IDs")
    return members


def protected_graph_keys(db):
    stored_folds = db.execute("SELECT value FROM metadata WHERE key = 'a2_frozen_sources'").fetchone()
    require(json.loads(stored_folds[0])["folds_sha256"] == sha256(FOLDS), "A2 fold checksum mismatch")
    cv = {row[0] for row in db.execute(
        "SELECT DISTINCT lower(hex(graph_key)) FROM a2_reference WHERE fold BETWEEN 1 AND 5")}
    freeze = read_json(STAGE7 / "independent_model_freeze.json")
    require(freeze["independent_table_sha256"] == sha256(EXTERNAL), "Stage 7 external manifest checksum mismatch")
    holdout = {hashlib.sha256(row["protected_identity"].encode("utf-8")).hexdigest()
               for row in read_csv(EXTERNAL) if row["partition"] == "C_independent"}
    require(len(cv) == 394 and len(holdout) == 5 and all(len(key) == 64 for key in cv | holdout),
            "Unexpected protected graph roster sizes or key encoding")
    return {"A2-406": cv, "Holdout-C": holdout}


@lru_cache(maxsize=None)
def canonical_scaffold(protected_graph):
    mol = Chem.MolFromSmiles(protected_graph)
    require(mol is not None, f"RDKit could not parse protected graph {protected_graph!r}")
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=True)


def point_arrays(payload, valid_points):
    points = list(POINT.iter_unpack(zlib.decompress(payload)))
    selected = [(angle, relative) for _, angle, _, relative, mask in points if mask & 4]
    require(len(points) == len(selected) == valid_points == 24, "Expected 24 valid stored points")
    angles, energy = np.asarray(selected, dtype=np.float64).T
    require(np.all(np.isfinite(energy)) and np.all((angles >= -180) & (angles < 180)),
            "Invalid relative energy or measured angle")
    return angles, energy * 4.184


def curve_symmetry(angles, energy):
    # Adding the two measured angles gives the circular error from reflection.
    distance = np.abs((angles[:, None] + angles[None, :] + 180.0) % 360.0 - 180.0)
    nearest = distance.argmin(axis=1)
    matched = np.min(distance, axis=1) <= MEASURED_TOLERANCE_DEG
    match_count = int(matched.sum())
    asymmetry = float(np.max(np.abs(energy[matched] - energy[nearest[matched]]))) if match_count else None

    phase = np.deg2rad(angles)[:, None] * HARMONICS
    basis = np.column_stack((np.ones(len(angles)), np.cos(phase), np.sin(phase)))
    coeff, _, rank, _ = np.linalg.lstsq(basis, energy, rcond=None)
    require(rank == 13, "Rank-deficient Fourier fit on a compatible scan")
    even = float(np.dot(coeff[1:7], coeff[1:7]))
    odd = float(np.dot(coeff[7:], coeff[7:]))
    power = even + odd
    return asymmetry, match_count, odd / power if power else None, even / power if power else None


def scan_rows(db, members, fatal_flags, protected):
    records = []
    symmetry = defaultdict(list)
    ids = list(members)
    for start in range(0, len(ids), 800):
        batch = ids[start:start + 800]
        placeholders = ",".join("?" for _ in batch)
        query = QUERY + f" WHERE s.id IN ({placeholders}) ORDER BY s.source_index"
        for row in db.execute(query, batch):
            ident, uid, shard, source, ring, graph, axis, relation, payload, compatible, flags, points, valid = row
            require(row[:7] == members[ident], f"SQLite identity differs from frozen cohort for id {ident}")
            require(source is not None and ring == 0 and relation == "novel" and compatible == 1
                    and not fatal_flags.intersection(json.loads(zlib.decompress(flags)))
                    and graph not in protected and len(graph) == len(axis) == 64,
                    f"Record {ident} failed frozen clean-cohort criteria")
            chem = json.loads(zlib.decompress(payload))
            protected_graph = chem["protected_graph"]
            require(hashlib.sha256(protected_graph.encode("utf-8")).hexdigest() == graph,
                    f"Protected graph SMILES disagrees with graph_key for id {ident}")
            scaffold = canonical_scaffold(protected_graph)
            heavy = sum(z > 1 for z in chem["atomic_numbers"])
            charge = int(chem["charge"])
            require(sum(chem["formal_charges"]) == charge, f"Formal charge mismatch for id {ident}")
            chiral = any(tag != 0 for tag in chem["chiral_tags"])
            angles, energy = point_arrays(points, valid)
            symmetry[chiral].append(curve_symmetry(angles, energy))
            records.append({
                "id": ident, "uuid": uid, "shard": shard, "source_index": source, "graph_key": graph,
                "axis_key": axis, "group_key": scaffold or graph, "is_acyclic": not scaffold,
                "heavy_atoms": heavy, "formal_charge": charge, "has_chiral_tag": chiral,
                "span_kj": float(np.ptp(energy)), "is_cross_shard_pilot": shard >= 2,
            })
    require(len(records) == len(members), "SQLite read did not cover all frozen IDs")
    return records, symmetry


def percentiles(values, levels):
    result = {f"p{q}": float(v) for q, v in
              zip(levels, np.percentile(values, levels, method="linear"), strict=True)}
    return result | {"max": float(max(values))}


def symmetry_profile(values, count):
    asymmetry = [value for value, _, _, _ in values if value is not None]
    odd = [value for _, _, value, _ in values if value is not None]
    even = [value for _, _, _, value in values if value is not None]
    matched_points = sum(matches for _, matches, _, _ in values)
    return {
        "count": len(values),
        "fraction": len(values) / count,
        "reflected_asymmetry_kj_mol": {
            "median": float(np.median(asymmetry)) if asymmetry else None,
            "p90": float(np.percentile(asymmetry, 90, method="linear")) if asymmetry else None,
            "records_with_match": len(asymmetry),
            "records_without_match": len(values) - len(asymmetry),
            "matched_points": matched_points,
            "fraction_of_points_matched": matched_points / (24 * len(values)),
        },
        "fourier_non_dc_power": {
            "median_sin_odd_fraction": float(np.median(odd)) if odd else None,
            "median_cos_even_fraction": float(np.median(even)) if even else None,
            "records_with_nonzero_power": len(odd),
        },
    }


def data_profile(records, symmetry):
    count = len(records)
    shards = Counter(row["shard"] for row in records)
    scaffolds = {row["group_key"] for row in records if not row["is_acyclic"]}
    empty_count = sum(row["is_acyclic"] for row in records)
    spans = [row["span_kj"] for row in records]
    charge = Counter(row["formal_charge"] for row in records)
    return {
        "cohort_sha256": COHORT_SHA256,
        "records": count,
        "distinct_graph_keys": len({row["graph_key"] for row in records}),
        "distinct_axis_keys": len({row["axis_key"] for row in records}),
        "shard_breakdown": {"shard_0": shards[0], "shard_1": shards[1],
                            "shard_ge_2": sum(n for shard, n in shards.items() if shard >= 2)},
        "scaffolds": {
            "distinct_non_empty": len(scaffolds),
            "distinct_including_empty": len(scaffolds) + bool(empty_count),
            "acyclic_records_empty_scaffold": empty_count,
            "acyclic_distinct_graph_keys": len({row["graph_key"] for row in records if row["is_acyclic"]}),
        },
        "formal_charge_counts": {str(k): n for k, n in sorted(charge.items())},
        "heavy_atom_count": percentiles([row["heavy_atoms"] for row in records], [25, 50, 75, 90, 99]),
        "barrier_span_kj_mol": percentiles(spans, [5, 25, 50, 75, 90, 95, 99]) | {
            "count_gt_100": sum(span > 100.0 for span in spans),
            "count_gt_200": sum(span > 200.0 for span in spans),
        },
        "by_has_chiral_tag": {str(flag).lower(): symmetry_profile(symmetry[flag], count) for flag in (False, True)},
        "methods": {
            "heavy_atoms": "Count stored source atomic numbers Z > 1.",
            "formal_charge": "Stored chemistry.charge, checked against summed atom formal charges.",
            "has_chiral_tag": "Any nonzero stored chemistry.chiral_tags entry.",
            "scaffold": "RDKit canonical Bemis-Murcko SMILES from chemistry.protected_graph.",
            "span": "Maximum minus minimum of the 24 valid stored relative energies, converted using 4.184 kJ/kcal.",
            "reflection": "Nearest measured point by wrapped distance to -phi, with a 2 degree inclusive tolerance. Scan maximum uses matched points. Scan-level medians and p90 exclude scans with zero matches.",
            "fourier": "Least squares on the measured signed angles with an intercept and cos/sin harmonics 1 to 6. Divide squared sine or cosine coefficients by total non-DC squared coefficient power.",
            "percentiles": "Linear interpolation over records.",
        },
        "rdkit_version": rdBase.rdkitVersion,
        "numpy_version": np.__version__,
    }


def take_groups(ranked, sizes, target):
    chosen = set()
    remaining = target
    for group in ranked:
        size = sizes[group]
        if size <= remaining:
            chosen.add(group)
            remaining -= size
        if remaining == 0:
            break
    require(remaining == 0, f"Whole groups could not reach {target} records ({remaining} remaining)")
    return chosen


def assign_splits(records):
    sizes = Counter(row["group_key"] for row in records)
    ranked = sorted(sizes, key=lambda key: (hashlib.sha256((RANK_PREFIX + key).encode("utf-8")).digest(), key))
    assigned = dict.fromkeys(TARGETS, 0)
    splits = {}
    for group in ranked:
        size = sizes[group]
        eligible = [name for name, limit in TARGETS.items() if assigned[name] + size <= limit]
        require(eligible, f"Whole group of {size} records does not fit the remaining targets")
        split = min(eligible, key=lambda name: (assigned[name] + size) / TARGETS[name])
        splits[group] = split
        assigned[split] += size
    require(assigned == TARGETS, f"Unexpected split counts: {assigned}")
    train = {group for group, split in splits.items() if split == "train"}
    subset_2k = take_groups((group for group in ranked if group in train), sizes, SUBSET_TARGETS["train_2k"])
    subset_additional = take_groups((group for group in ranked if group in train and group not in subset_2k),
                                    sizes, SUBSET_TARGETS["train_10k"] - SUBSET_TARGETS["train_2k"])
    for row in records:
        group = row["group_key"]
        split = splits[group]
        if split == "train":
            subset = "train_2k" if group in subset_2k else "train_10k" if group in subset_additional else "train_full"
        else:
            subset = ""
        row.update(split=split, train_subset=subset)


def verify_splits(records, protected):
    counts = {}
    graph_sets = {}
    scaffolds = {}
    all_groups = {}
    subset_groups = defaultdict(set)
    subsets = Counter()
    seen_graph_group = {}
    for split in TARGETS:
        rows = [row for row in records if row["split"] == split]
        graph_sets[split] = {row["graph_key"] for row in rows}
        scaffolds[split] = {row["group_key"] for row in rows if not row["is_acyclic"]}
        all_groups[split] = {row["group_key"] for row in rows}
        group_sizes = Counter(row["group_key"] for row in rows)
        for row in rows:
            graph = row["graph_key"]
            require(seen_graph_group.setdefault(graph, row["group_key"]) == row["group_key"],
                    f"Inconsistent scaffold group for graph {graph}")
            if split == "train":
                subsets[row["train_subset"]] += 1
                subset_groups[row["train_subset"]].add(row["group_key"])
        counts[split] = {
            "records": len(rows),
            "fraction": len(rows) / len(records),
            "graph_keys": len(graph_sets[split]),
            "scaffold_groups": len(all_groups[split]),
            "non_empty_scaffolds": len(scaffolds[split]),
            "largest_group_records": max(group_sizes.values()),
            "acyclic_records": sum(row["is_acyclic"] for row in rows),
            "is_cross_shard_pilot": sum(row["is_cross_shard_pilot"] for row in rows),
        }
    require(sum(item["records"] for item in counts.values()) == len(records), "Record coverage differs")
    require(len({row["id"] for row in records}) == len(records), "Repeated record ID")
    for sets in (graph_sets, scaffolds, all_groups, subset_groups):
        require(not any(sets[left] & sets[right] for left, right in combinations(sets, 2)),
                "Unexpected graph, scaffold or subset-group overlap")
    require(set.union(*subset_groups.values()) == all_groups["train"], "Training group coverage differs")
    require(all(not keys & roster for keys in graph_sets.values() for roster in protected.values()),
            "Overlap with a protected external graph")
    cumulative = {
        "train_2k": subsets["train_2k"], "train_10k": subsets["train_2k"] + subsets["train_10k"],
        "train_full": sum(subsets.values()),
    }
    require(cumulative == SUBSET_TARGETS | {"train_full": counts["train"]["records"]},
            "Unexpected nested subset sizes")
    return {
        "cohort_sha256": COHORT_SHA256,
        "seed": SEED,
        "records": len(records),
        "splits": counts,
        "train_subsets": {
            "exclusive_label_counts": dict(sorted(subsets.items())),
            "cumulative_record_counts": cumulative,
            "cumulative_group_counts": {
                "train_2k": len(subset_groups["train_2k"]),
                "train_10k": len(subset_groups["train_2k"] | subset_groups["train_10k"]),
                "train_full": len(all_groups["train"]),
            },
            "membership": {
                "train_2k": ["train_2k"], "train_10k": ["train_2k", "train_10k"],
                "train_full": ["train_2k", "train_10k", "train_full"],
            },
        },
        "verification": {
            "pairwise": {
                f"{left}_vs_{right}": {
                    "graph_key_overlap": len(graph_sets[left] & graph_sets[right]),
                    "non_empty_scaffold_overlap": len(scaffolds[left] & scaffolds[right]),
                }
                for left, right in combinations(TARGETS, 2)
            },
            "protected_graph_key_overlap_by_split": {
                name: {roster: len(keys & protected_keys) for roster, protected_keys in protected.items()}
                for name, keys in graph_sets.items()
            },
            "total_is_cross_shard_pilot": sum(item["is_cross_shard_pilot"] for item in counts.values()),
        },
        "group_key": "Canonical non-empty scaffold SMILES, or lower-hex graph_key if the scaffold is empty.",
        "assignment": {
            "rank_prefix": RANK_PREFIX,
            "order": "In hash rank order, assign each whole group to the split with the lowest post-placement fraction of its target among splits where it fits. Break ties in train, val, test order. Inside train, use the same ranking to fill 2k, then add 8k for the cumulative 10k.",
            "target_records": TARGETS,
        },
    }


def write_outputs(records, profile, splits):
    output_csv = OUT / "themol_70k_scaffold_splits.csv"
    with tempfile.TemporaryDirectory(prefix=".scaffold-build-", dir=OUT) as temp:
        staged = Path(temp) / output_csv.name
        with staged.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            for row in sorted(records, key=lambda row: row["source_index"]):
                writer.writerow(row | {name: int(row[name]) for name in
                                       ("is_acyclic", "has_chiral_tag", "is_cross_shard_pilot")})
        splits["csv_sha256"] = sha256(staged)
        for name, value in (("data_profile.json", profile), ("split_summary.json", splits)):
            (Path(temp) / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in (output_csv.name, "data_profile.json", "split_summary.json"):
            (Path(temp) / name).replace(OUT / name)


def main():
    snapshot = sqlite_snapshot()
    members = read_frozen_cohort()
    import ast
    tree = ast.parse((DB.parent / "chemistry.py").read_text(encoding="utf-8"))
    fatal_flags = set(next(ast.literal_eval(node.value) for node in tree.body
                           if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "FATAL"))
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        require(db.execute("PRAGMA query_only").fetchone()[0] == 1, "SQLite query_only unavailable")
        protected = protected_graph_keys(db)
        records, symmetry = scan_rows(db, members, fatal_flags, set.union(*protected.values()))

    profile = data_profile(records, symmetry)
    assign_splits(records)
    splits = verify_splits(records, protected)
    require(sqlite_snapshot() == snapshot, "SQLite changed during the read-only profile")
    require(sha256(COHORT) == COHORT_SHA256, "Frozen cohort changed during the read-only profile")
    write_outputs(records, profile, splits)
    print(json.dumps(splits, indent=2))
    key_numbers = {key: value for key, value in profile.items() if key not in
                   {"methods", "cohort_sha256", "rdkit_version", "numpy_version"}}
    print(json.dumps({"data_profile": key_numbers}, indent=2))


if __name__ == "__main__":
    main()
