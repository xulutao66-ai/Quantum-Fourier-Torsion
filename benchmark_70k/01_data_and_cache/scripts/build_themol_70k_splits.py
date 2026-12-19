#!/usr/bin/env python3
"""Freeze the clean THEMol cohort by graph key using only read-only SQLite access."""

import argparse
import ast
import csv
import hashlib
import json
import sqlite3
import tempfile
import zlib
from collections import Counter
from contextlib import closing
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MASTER = ROOT / "THEMol_Torsion_Master"
DB = MASTER / "THEMol_Torsion_Master.sqlite"
FOLDS = MASTER / "reference/folds.csv"
STAGE7 = MASTER / "reference"
EXTERNAL = STAGE7 / "external_data_manifest.csv"
STAGE7_FREEZE = STAGE7 / "independent_model_freeze.json"
SEED = 42
VALIDATION_TARGET = 5_160
FIELDS = ("id", "uuid", "shard", "source_index", "is_ring", "graph_key", "axis_key", "split")

CANDIDATES = """
SELECT s.id, s.uuid, s.shard, s.source_index, s.is_ring, s.graph_key, s.axis_key
FROM structures AS s
JOIN dft_targets AS d USING (id)
WHERE s.source_index IS NOT NULL
  AND d.a2_compatible = 1
  AND fatal_mask(d.flags) = 0
  AND s.a2_relation = 'novel'
ORDER BY s.source_index
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def snapshot(path):
    files = {}
    for suffix in ("", "-wal", "-journal", "-shm"):
        file = path.with_name(path.name + suffix)
        if file.exists():
            stats = file.stat()
            require(suffix not in {"-wal", "-journal"} or stats.st_size == 0,
                    f"SQLite sidecar has uncheckpointed data: {file}")
            files[suffix] = (stats.st_ino, stats.st_size, stats.st_mtime_ns, stats.st_ctime_ns)
    require("" in files, f"Missing SQLite database: {path}")
    return files


def fatal_mask_function():
    # Read the canonical flag set without importing the extraction pipeline.
    source = ast.parse((MASTER / "chemistry.py").read_text(encoding="utf-8"))
    names = next(ast.literal_eval(node.value) for node in source.body
                 if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "FATAL"
                         for target in node.targets))
    bits = {name: 1 << index for index, name in enumerate(sorted(names))}

    def fatal_mask(blob):
        flags = set(json.loads(zlib.decompress(blob)))
        return sum(bits[flag] for flag in names & flags)

    return fatal_mask


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def scan_key(dataset, specification, record, dihedral):
    return int(dataset), specification, int(record), tuple(json.loads(dihedral))


def cv_graph_keys(db, folds_sha256):
    frozen = {}
    for row in csv_rows(FOLDS):
        key = scan_key(row["dataset_id"], row["specification_name"], row["record_id"], row["dihedral"])
        frozen[key] = int(row["fold"]), row["molecule_graph_group"]

    checksum_record = db.execute("SELECT value FROM metadata WHERE key = 'a2_frozen_sources'").fetchone()
    require(checksum_record and json.loads(checksum_record[0])["folds_sha256"] == folds_sha256,
            "Frozen folds CSV checksum differs from THEMol reference metadata")
    references = {}
    graphs_by_group = {}
    groups_by_graph = {}
    for dataset, spec, record, dihedral, fold, group, graph in db.execute("""
        SELECT dataset_id, specification_name, record_id, dihedral, fold,
               protected_graph_group, graph_key
        FROM a2_reference
        WHERE fold BETWEEN 1 AND 5
    """):
        key = scan_key(dataset, spec, record, dihedral)
        require(key not in references and isinstance(graph, bytes) and len(graph) == 32,
                f"Missing graph key or duplicate identity in THEMol reference: {key}")
        references[key] = fold, group
        require(graphs_by_group.setdefault(group, graph) == graph and
                groups_by_graph.setdefault(graph, group) == group,
                f"Frozen A2 group does not map bijectively to its graph key: {group}")

    require(len(frozen) == len(references) == 406 and references == frozen,
            "THEMol reference identities, folds or groups differ from the frozen A2 CSV")
    require(len(groups_by_graph) == 394, "Expected 394 distinct A2-406 graph keys")
    return set(groups_by_graph)


def holdout_graph_keys(db, external_sha256):
    freeze = json.loads(STAGE7_FREEZE.read_text(encoding="utf-8"))
    require(freeze["independent_table_sha256"] == external_sha256,
            "Stage 7 external manifest checksum differs from the frozen manifest")
    keyed_uuids = {}
    for row in csv_rows(EXTERNAL):
        if row["partition"] == "C_independent":
            identity = row["protected_identity"]
            require(bool(identity), f"Missing Stage 7 protected identity for {row['uuid']}")
            keyed_uuids[bytes.fromhex(row["uuid"])] = hashlib.sha256(identity.encode("utf-8")).digest()

    graphs = set(keyed_uuids.values())
    require(len(keyed_uuids) == len(graphs) == 5, "Expected five frozen Stage 7 C UUIDs and graph keys")
    for uid, graph in keyed_uuids.items():
        match = db.execute("SELECT graph_key FROM structures WHERE uuid = ?", (uid,)).fetchone()
        require(match is None or match[0] == graph,
                f"Stage 7 protected identity disagrees with THEMol graph key: {uid.hex()}")
    return graphs


def validation_graph_keys(group_sizes):
    prefix = f"THEMol-70k-split-v1:{SEED}:".encode("ascii")
    ranked = sorted(group_sizes, key=lambda graph: (hashlib.sha256(prefix + graph).digest(), graph))
    chosen = set()
    remaining = VALIDATION_TARGET
    for graph in ranked:
        size = group_sizes[graph]
        if size <= remaining:
            chosen.add(graph)
            remaining -= size
            if remaining == 0:
                break
    require(remaining == 0, f"Whole graph groups could not fill validation target: {remaining} unfilled")
    return chosen


def write_csv(path, rows, validation):
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as handle:
            staged = Path(handle.name)
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(FIELDS)
            for record, uid, shard, source, ring, graph, axis in rows:
                split = "val_5k" if graph in validation else "train_65k"
                writer.writerow((record, uid.hex(), shard, source, ring, graph.hex(), axis.hex(), split))
        try:
            path.hardlink_to(staged)
        except FileExistsError:
            require(fingerprint(path) == fingerprint(staged),
                    f"Frozen CSV differs from this snapshot: {path}. Choose a new --output path.")
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def build(output):
    require(output.suffix == ".csv" and output not in {FOLDS, EXTERNAL},
            "The output must be a CSV destination distinct from the frozen roster inputs")
    initial = snapshot(DB)
    input_digests = {path: fingerprint(path) for path in (FOLDS, EXTERNAL, STAGE7_FREEZE)}
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        db.create_function("fatal_mask", 1, fatal_mask_function(), deterministic=True)
        cv = cv_graph_keys(db, input_digests[FOLDS])
        holdout = holdout_graph_keys(db, input_digests[EXTERNAL])
        candidates = db.execute(CANDIDATES).fetchall()

    removed = {"A2-406": 0, "Holdout-C": 0}
    rows = []
    for row in candidates:
        graph, axis = row[5:7]
        require(isinstance(graph, bytes) and len(graph) == 32 and
                isinstance(axis, bytes) and len(axis) == 32,
                f"Missing graph or axis key for candidate id {row[0]}")
        removed["A2-406"] += graph in cv
        removed["Holdout-C"] += graph in holdout
        if graph not in cv and graph not in holdout:
            rows.append(row)

    group_sizes = Counter(row[5] for row in rows)
    validation = validation_graph_keys(group_sizes)
    train = group_sizes.keys() - validation
    cohorts = {"train_65k": train, "val_5k": validation, "A2-406": cv, "Holdout-C": holdout}
    overlaps = {f"{left} vs {right}": len(cohorts[left] & cohorts[right])
                for left, right in combinations(cohorts, 2)}
    require(not any(overlaps.values()), f"Protected graph overlap: {overlaps}")
    counts = {name: {"records": sum(group_sizes[g] for g in cohorts[name]),
                     "graph_keys": len(cohorts[name])}
              for name in ("train_65k", "val_5k")}
    require(sum(count["records"] for count in counts.values()) == len(rows) and
            counts["train_65k"]["records"] > 0, "Split did not cover the entire eligible cohort")

    require(snapshot(DB) == initial, "SQLite files changed during the read-only scan")
    require(all(fingerprint(path) == digest for path, digest in input_digests.items()),
            "A frozen roster source changed during the read-only scan")
    write_csv(output, rows, validation)
    return {
        "seed": SEED,
        "sql_candidates": len(candidates),
        "excluded_by_explicit_graph_key": removed,
        "records_written": len(rows),
        "splits": counts,
        "protected_graph_keys": {"A2-406": len(cv), "Holdout-C": len(holdout)},
        "pairwise_graph_key_overlap": overlaps,
        "source_sha256": {str(path.relative_to(ROOT)): digest for path, digest in input_digests.items()},
        "manifest": str(output),
        "manifest_sha256": fingerprint(output),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark_70k/06_logs_and_scratch/splits/themol_70k_splits.csv",
                        help="CSV destination (defaults to the handoff directory)")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(build(args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
