#!/usr/bin/env python3
"""Restartable TorsionScan extraction and verification."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import logging
import math
import os
import resource
import sqlite3
import sys
import time
import zlib
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

sys.dont_write_bytecode = True

import h5py
import numpy as np
from rdkit import rdBase

from chemistry import (A2Index, ANGLE, FATAL, FINITE, POINT, RAW64, VALID, a2_inputs, extract,
                       mapped, pack, unpack)
from manifest import MANIFEST, REVISION
from source import (FIELDS, GB, INDEX, POINTS, TOTAL, UUID, RemoteFile, Transport,
                    TRANSFER_BLOCK, cached_records, hdf_record, index_rows, now, require, retry, space)

ROOT = Path(__file__).resolve().parent
STAGE = ROOT.parent / "A2_Stage7_Conformation_Aware_QNN"
VERSION = 1
SHARDS = sorted((name for name in MANIFEST if name.endswith(".h5")), key=lambda s: int(s[8:-3]))
MILESTONES = (1000, 10_000, 100_000, 1_000_000, TOTAL)
BATCH = 500
RAM_GATE = 2*GB
SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pending(
    idx INTEGER PRIMARY KEY, shard INTEGER NOT NULL, uuid BLOB NOT NULL, expected INTEGER NOT NULL,
    metadata BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS pending_shard ON pending(shard,idx);
CREATE TABLE IF NOT EXISTS pilot(idx INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS structures(
    id INTEGER PRIMARY KEY, uuid BLOB UNIQUE NOT NULL, shard INTEGER NOT NULL,
    source_index INTEGER UNIQUE, is_ring INTEGER, graph_key BLOB, stereo_key BLOB, axis_key BLOB,
    a2_relation TEXT NOT NULL, chemistry BLOB NOT NULL, a2_hits BLOB NOT NULL, sha256 BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS dft_targets(
    id INTEGER PRIMARY KEY REFERENCES structures(id), expected INTEGER NOT NULL, observed INTEGER NOT NULL,
    finite_energies INTEGER NOT NULL, valid_points INTEGER NOT NULL, complete24 INTEGER NOT NULL,
    a2_compatible INTEGER NOT NULL, flags BLOB NOT NULL, phase BLOB NOT NULL, points BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS a2_reference(
    dataset_id INTEGER NOT NULL, specification_name TEXT NOT NULL, record_id INTEGER NOT NULL,
    dihedral TEXT NOT NULL, fold INTEGER, protected_graph_group TEXT, graph_key BLOB,
    stereo_key BLOB, axis_key BLOB, possible_key BLOB, mapping_error TEXT);
CREATE TABLE IF NOT EXISTS batches(
    id INTEGER PRIMARY KEY, at TEXT, mode TEXT, shard INTEGER, records INTEGER,
    observed INTEGER, finite_energies INTEGER, valid_points INTEGER, anomalies TEXT,
    network_bytes INTEGER, seconds REAL, core_bytes INTEGER);
CREATE TABLE IF NOT EXISTS totals(
    id INTEGER PRIMARY KEY CHECK(id=1), records INTEGER, observed INTEGER,
    finite_energies INTEGER, valid_points INTEGER);
INSERT OR IGNORE INTO totals VALUES(1,0,0,0,0);
CREATE TRIGGER IF NOT EXISTS add_counts AFTER INSERT ON dft_targets BEGIN
    UPDATE totals SET records=records+1, observed=observed+new.observed,
    finite_energies=finite_energies+new.finite_energies, valid_points=valid_points+new.valid_points;
END;
CREATE TRIGGER IF NOT EXISTS remove_counts AFTER DELETE ON dft_targets BEGIN
    UPDATE totals SET records=records-1, observed=observed-old.observed,
    finite_energies=finite_energies-old.finite_energies, valid_points=valid_points-old.valid_points;
END;
CREATE VIEW IF NOT EXISTS STRUCTURE_ONLY AS
    SELECT id,lower(hex(uuid)) AS uuid,shard,source_index,is_ring,graph_key,stereo_key,axis_key,a2_relation,chemistry,a2_hits
      FROM structures;
CREATE VIEW IF NOT EXISTS "ALL" AS SELECT * FROM STRUCTURE_ONLY;
CREATE VIEW IF NOT EXISTS COMPLETE24 AS SELECT s.* FROM STRUCTURE_ONLY s JOIN dft_targets d USING(id) WHERE d.complete24=1;
CREATE VIEW IF NOT EXISTS PARTIAL AS SELECT s.* FROM STRUCTURE_ONLY s JOIN dft_targets d USING(id) WHERE d.complete24=0;
CREATE VIEW IF NOT EXISTS NONRING AS SELECT * FROM STRUCTURE_ONLY WHERE is_ring=0;
CREATE VIEW IF NOT EXISTS RING AS SELECT * FROM STRUCTURE_ONLY WHERE is_ring=1;
CREATE VIEW IF NOT EXISTS A2_COMPATIBLE AS SELECT s.* FROM STRUCTURE_ONLY s JOIN dft_targets d USING(id) WHERE d.a2_compatible=1;
CREATE VIEW IF NOT EXISTS A2_NOVEL AS SELECT * FROM STRUCTURE_ONLY WHERE a2_relation='novel';
"""


def peak_ram():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw*1024


def atomic(path, data):
    part = path.with_suffix(path.suffix+".part")
    part.write_text(data, encoding="utf-8")
    part.replace(path)


def get(db, key, default=None):
    row = db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def put(db, key, value):
    db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, json.dumps(value, allow_nan=False)))


def record_hash(structure, target):
    sha = hashlib.sha256()
    for value in structure+target:
        if isinstance(value, bool):
            value = int(value)
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        sha.update(len(data).to_bytes(8, "little"))
        sha.update(data)
    return sha.digest()


def shards_number(name):
    require(name in SHARDS, f"unknown shard name {name}")
    return int(name[8:-3])


def state(db, root):
    rows, points, finite, valid = db.execute("SELECT records,observed,finite_energies,valid_points FROM totals").fetchone()
    cached = db.execute("SELECT count(*) FROM structures WHERE source_index IS NULL").fetchone()[0]
    estimate = get(db, "estimated_total_bytes")
    disk = sum(p.stat().st_size for p in root.iterdir() if p.is_file())
    for tmp in (root/".shard",root/".index"):
        if tmp.exists():
            disk += sum(p.stat().st_size for p in tmp.iterdir() if p.is_file())
    anomalies = Counter()
    for (anomaly,) in db.execute("SELECT anomalies FROM batches"):
        anomalies.update(json.loads(anomaly))
    totals = db.execute("SELECT COALESCE(sum(records),0), COALESCE(sum(seconds),0), COALESCE(sum(network_bytes),0) FROM batches").fetchone()
    metrics = dict(extracted=rows, original_index_verified=rows-cached, stage7_cached=cached,
                   observed_points=points, finite_energies=finite, valid_points=valid, disk_bytes=disk,
                   free_disk_bytes=os.statvfs(root).f_bavail*os.statvfs(root).f_frsize,
                   estimated_total_bytes=estimate, peak_rss_bytes=max(get(db,"peak_rss",0),peak_ram()),
                   source_bytes_processing=totals[2], processing_records_per_second=totals[0]/totals[1] if totals[1] else None)
    return dict(revision=REVISION, total_expected=TOTAL, units={"energy":"kcal mol^-1","coordinates":"Å","angle":"degree"},
                updated_utc=now(), **metrics, pilot=get(db,"pilot_result"), cache_audit=get(db,"cache_audit"),
                benchmark=get(db,"benchmark"), preflight=get(db,"preflight"), milestones=get(db,"milestones",[]),
                index_ingest=get(db,"index_ingest"), index_quarantined=get(db,"index",{}).get("quarantined",0),
                stopped=get(db,"stopped"),
                anomalies_in_batches=dict(anomalies.most_common()), completed=get(db,"completed",False))


def report(db, root):
    info = state(db, root)
    atomic(root/"SUMMARY.json", json.dumps(info, indent=2, ensure_ascii=False)+"\n")
    estimate = info["estimated_total_bytes"]
    estimate_text = f"{estimate/GB:.2f} GB" if estimate else "待测"
    message = (f'{info["extracted"]:,}/{TOTAL:,} 条，{info["valid_points"]:,} 个有效配对点，'
               f'{info["disk_bytes"]/GB:.3f} GB，预计全量 {estimate_text}')
    content = (f"# THEMol 进度\n\n{message}\n\n"
               f"原始 CSV 行号已核验 {info['original_index_verified']:,} 条。"
               f"Stage 7 局部核验 {info['stage7_cached']:,} 条。\n")
    if info["stopped"]:
        content += f"\n停止原因 {info['stopped']}\n"
    if info["index_quarantined"]:
        content += f"\n分片位置待核验，已在 index_quarantine 保留 {info['index_quarantined']:,} 条原始索引记录。\n"
    atomic(root/"PROGRESS.md", content)
    return message


def initialize(db, root, a2_root):
    db.execute("PRAGMA cache_size=-65536")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA foreign_keys=ON")
    if not db.execute("PRAGMA user_version").fetchone()[0]:
        db.execute("PRAGMA auto_vacuum=INCREMENTAL")
        db.executescript(SCHEMA)
        with db:
            db.execute(f"PRAGMA user_version={VERSION}")
            put(db, "revision", REVISION)
            put(db, "manifest", MANIFEST)
            put(db, "environment", {"python":sys.version.split()[0], "h5py":h5py.__version__,
                                    "hdf5":h5py.version.hdf5_version, "numpy":np.__version__, "rdkit":rdBase.rdkitVersion})
    require(db.execute("PRAGMA user_version").fetchone()[0] == VERSION and get(db, "revision") == REVISION,
            "database schema or version differs")
    require(get(db,"environment")["rdkit"] == rdBase.rdkitVersion, "RDKit version differs from frozen graph keys")
    db.execute("PRAGMA wal_autocheckpoint=2048")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    if not get(db, "a2_frozen_sources"):
        a2_inputs(db, a2_root)


def preflight(db, root, transport):
    free = space(root, 2*GB)
    name = SHARDS[0]
    start = time.monotonic()
    before = transport.bytes
    with db:
        put(db, "preflight", dict(available_bytes=free, full_shards=len(SHARDS), revision=REVISION,
                                  source_index_bytes=MANIFEST[INDEX][0], source=transport.base,
                                  environment=get(db,"environment"), network="checking"))
    try:
        require(transport.range(name, 0, 7) == b"\x89HDF\r\n\x1a\n", "remote HDF5 signature mismatch")
        header = transport.range(INDEX, 0, 1023).splitlines()[0].decode("utf-8-sig")
        require(set(FIELDS) <= set(next(csv.reader([header]))), "remote CSV header mismatch")
    except (OSError, ValueError) as exc:
        with db:
            put(db,"preflight", get(db, "preflight") | dict(network="failed", failure=str(exc),
                   received_bytes=transport.bytes-before, seconds=time.monotonic()-start))
        raise
    with db:
        put(db, "preflight", get(db,"preflight") | dict(network="ok", received_bytes=transport.bytes-before,
                                                       seconds=time.monotonic()-start))


def load_index(db, root, transport):
    cache = root/".index"
    if get(db,"index"):
        cleanup_index(cache)
        return
    cache.mkdir(exist_ok=True)
    before, start = transport.bytes, time.monotonic()

    def ingest():
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS index_quarantine("
                       "idx INTEGER PRIMARY KEY, reason TEXT NOT NULL, raw_fields BLOB NOT NULL)")
            db.execute("DELETE FROM pending")
            db.execute("DELETE FROM index_quarantine")
        pending = []
        quarantined = []
        counts = Counter()
        expected = 0
        unknown_expected = 0
        n_quarantined = 0
        seen = 0

        def flush():
            space(root, 128*1024**2)
            with db:
                db.executemany("INSERT INTO pending VALUES (?,?,?,?,?)", pending)
                db.executemany("INSERT INTO index_quarantine VALUES (?,?,?)", quarantined)
                if pending or quarantined:
                    put(db,"index_ingest",dict(rows=seen, received_bytes=transport.bytes-before,
                                                seconds=time.monotonic()-start, sha256_verified=False))
            pending.clear()
            quarantined.clear()

        def consume(idx, row):
            nonlocal expected, unknown_expected, n_quarantined, seen
            seen = idx+1
            name = row.get("h5_file")
            if name not in SHARDS:
                raw_count = row.get("num_constraints")
                if raw_count is not None and raw_count.isdecimal():
                    expected += int(raw_count)
                else:
                    unknown_expected += 1
                reason = "missing_h5_file" if name is None or not name.strip() else "unknown_h5_file"
                quarantined.append((idx,reason,pack(list(row.items()))))
                n_quarantined += 1
            else:
                shard = shards_number(name)
                require(UUID.fullmatch(row["uuid"]), f"invalid index UUID at {idx}")
                count = int(row["num_constraints"])
                counts[shard] += 1
                expected += count
                compact = [row[key] for key in (*FIELDS,"torsion_indices")]
                pending.append((idx,shard,bytes.fromhex(row["uuid"]),count,pack(compact)))
            if len(pending)+len(quarantined) >= 10_000:
                flush()

        index_rows(transport, consume, cache)
        flush()
        require(sum(counts.values())+n_quarantined == TOTAL
                and (expected <= POINTS if unknown_expected else expected == POINTS),
                "pinned CSV population or point total differs")
        with db:
            put(db,"index",dict(rows=seen, points=POINTS, counts=dict(counts), quarantined=n_quarantined,
                                sha256=MANIFEST[INDEX][1], received_bytes=transport.bytes-before,
                                seconds=time.monotonic()-start))
            put(db,"index_ingest",get(db,"index_ingest") | {"sha256_verified":True})
            rng = np.random.default_rng(733718)
            for name in SHARDS:
                shard = shards_number(name)
                count = counts[shard]
                # Sample source ordinals without replacement within each shard.
                quota = MILESTONES[0]//len(SHARDS)
                require(count >= quota and MILESTONES[0] % len(SHARDS) == 0, "invalid pilot allocation")
                indexes = np.sort(rng.choice(count, size=quota, replace=False))
                wanted = iter(indexes)
                following = next(wanted, None)
                for ordinal,(idx,) in enumerate(db.execute("SELECT idx FROM pending WHERE shard=? ORDER BY idx", (shard,))):
                    if ordinal == following:
                        db.execute("INSERT INTO pilot VALUES (?)", (idx,))
                        following = next(wanted, None)
                        if following is None:
                            break
    retry(ingest)
    cleanup_index(cache)
    report(db,root)


def cleanup_index(cache):
    for start in range(0,MANIFEST[INDEX][0],TRANSFER_BLOCK):
        (cache/f"{start:012d}.zlib").unlink(missing_ok=True)
    if cache.is_dir() and not any(cache.iterdir()):
        cache.rmdir()


def metadata_row(item):
    idx, shard, uid, expected, payload = item
    data = dict(zip((*FIELDS,"torsion_indices"),unpack(payload),strict=True))
    data.update(uuid=uid.hex(), h5_file=SHARDS[shard], num_constraints=expected)
    return idx, shard, data


@contextmanager
def reader(transport, name, path=None):
    if path:
        with h5py.File(path,"r") as hdf:
            yield hdf
    else:
        with RemoteFile(transport,name) as raw, h5py.File(raw, "r", driver="fileobj") as hdf:
            yield hdf


def verified_payload(structure, target):
    info = unpack(structure[-2])
    check_flags = set(unpack(target[6]))
    if not check_flags.intersection({"mapping_failed","group_missing"}) and info["atomic_numbers"] is not None:
        require(info["atom_maps"] == list(range(1,len(info["atomic_numbers"])+1)) and
                info["parsed_atomic_numbers"] == info["atomic_numbers"], "stored atom maps are inconsistent")
    phase = unpack(target[7])
    blob = zlib.decompress(target[8])
    require(len(blob) == target[1]*POINT.size, "stored point count mismatch")
    rows = list(POINT.iter_unpack(blob))
    ids = [r[0] for r in rows]
    finite = [r[2] for r in rows if r[4] & FINITE]
    min_e = min(finite, default=math.nan)
    for cid, angle, absolute, relative, mask in rows:
        require(bool(mask & FINITE) == math.isfinite(absolute)
                and (not mask & ANGLE or -180 <= angle < 180)
                and (not mask & VALID or mask & (RAW64|ANGLE|FINITE) == (RAW64|ANGLE|FINITE) and cid >= 0),
                "stored masks or angle units are inconsistent")
        if mask & FINITE:
            predicted = float(np.float32(np.float64(absolute)-np.float64(min_e)))
            require(relative == predicted, "stored float64 to float32 energy relative conversion differs")
    require(len(finite) == target[2] and sum(bool(r[4]&VALID) for r in rows)==target[3],
            "stored valid point count differs")
    require(phase["observed_missing_from_0_to_23"] == sorted(set(range(24))-set(ids)),
            "stored constraint missingness differs")
    return check_flags


def assemble(idx, shard, meta, record, frames, a2, check_angle):
    s,t = extract(meta, record, frames, a2, check_angle)
    s = (bytes.fromhex(s[0]),shard,idx,*s[1:])
    return s,t


def pilot_ids():
    # Pilot workers finish in arbitrary order. Preserve the original ID namespace.
    with (ROOT / "reference/pilot_ids.csv").open(encoding="utf-8", newline="") as f:
        ids = {(bytes.fromhex(r["uuid"]), int(r["source_index"])): int(r["id"])
               for r in csv.DictReader(f)}
    require(len(ids) == 1000 and set(ids.values()) == set(range(201, 1201)), "Invalid pilot IDs")
    return ids


def commit(db, root, data, mode, shard, elapsed, traffic):
    locked = pilot_ids() if mode == "pilot" else None
    anomalies = Counter()
    sizes = 0
    for s,t in data:
        flags = verified_payload(s,t)
        anomalies.update(flags)
        if flags & FATAL:
            anomalies["quality_fatal"] += 1
        sizes += sum(len(val) for val in s+t if isinstance(val,bytes)) + 96
    space(root,128*1024**2)
    require(peak_ram() < RAM_GATE, f"RAM gate exceeded {peak_ram()} bytes")
    with db:
        for s,t in data:
            exists = db.execute("SELECT id,source_index FROM structures WHERE uuid=?", (s[0],)).fetchone()
            if exists:
                require(exists[1] is None and s[2] is not None, f"duplicate source UUID {s[0].hex()}")
                rowid = exists[0]
                db.execute("DELETE FROM dft_targets WHERE id=?", (rowid,))
                db.execute("DELETE FROM structures WHERE id=?", (rowid,))
            cursor = db.execute("INSERT INTO structures(id,uuid,shard,source_index,is_ring,graph_key,stereo_key,axis_key,"
                                "a2_relation,chemistry,a2_hits,sha256) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                                (locked[(s[0], s[2])] if locked else None, *s, record_hash(s,t)))
            db.execute("INSERT INTO dft_targets VALUES (?,?,?,?,?,?,?,?,?,?)", (cursor.lastrowid,*t))
            if s[2] is not None:
                db.execute("DELETE FROM pending WHERE idx=?", (s[2],))
        db.execute("INSERT INTO batches(at,mode,shard,records,observed,finite_energies,valid_points,anomalies,"
                   "network_bytes,seconds,core_bytes) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (now(),mode,shard,len(data),sum(t[1] for _,t in data),sum(t[2] for _,t in data),sum(t[3] for _,t in data),
                    json.dumps(anomalies),traffic,elapsed,sizes))
        put(db,"peak_rss",max(get(db,"peak_rss",0),peak_ram()))
    report(db,root)
    return anomalies


def batch_read(hdf, items, a2, check_angle):
    data = []
    for item in items:
        idx,shard,meta = metadata_row(item)
        record,frames = hdf_record(hdf,meta["uuid"])
        data.append(assemble(idx,shard,meta,record,frames,a2,check_angle))
    return data


def cache_audit(db,root,a2,a2_root):
    start = time.monotonic()
    scanned = 0
    by_shard = Counter()
    data = []
    for meta,record,frames in cached_records(a2_root/STAGE.name):
        scanned += 1
        uid = bytes.fromhex(meta["uuid"])
        shard = shards_number(meta["h5_file"])
        by_shard[shard] += 1
        if db.execute("SELECT 1 FROM structures WHERE uuid=?", (uid,)).fetchone():
            continue
        data.append(assemble(None,shard,meta,record,frames,a2,True))
        if len(data) == 50:
            commit(db,root,data,"stage7-cache",None,time.monotonic()-start,0)
            start = time.monotonic()
            data.clear()
    if data:
        commit(db,root,data,"stage7-cache",None,time.monotonic()-start,0)
    require(scanned, "Stage 7 cache is absent")
    sizes, n = db.execute("SELECT sum(core_bytes),sum(records) FROM batches WHERE mode='stage7-cache'").fetchone()
    with db:
        put(db,"cache_audit",dict(records=scanned, by_shard=dict(by_shard), complete_pilot=False,
                                  original_index_verified=False, executed_utc=now()))
        if n and not get(db,"pilot_result"):
            put(db,"estimated_total_bytes",int(sizes/n*TOTAL*1.18))


def gate(db, mode, expected=None):
    fields = db.execute("SELECT sum(records),sum(observed),sum(valid_points),sum(core_bytes) FROM batches WHERE mode=?",
                        (mode,)).fetchone()
    n,observed,valid,sizes = (v or 0 for v in fields)
    anomalies = Counter()
    for (value,) in db.execute("SELECT anomalies FROM batches WHERE mode=?", (mode,)):
        anomalies.update(json.loads(value))
    require(expected is None or n == expected, f"{mode} coverage {n}/{expected}")
    require(n and observed and valid/observed >= .98 and anomalies["quality_fatal"]/n <= .01,
            f"{mode} quality gate: {valid}/{observed} valid points, {anomalies['quality_fatal']}/{n} source anomalies")
    return sizes/n


def sample_shard(mirror,name,items,a2):
    transport = Transport(mirror)
    start = time.monotonic()
    def read():
        with reader(transport,name) as hdf:
            return batch_read(hdf,items,a2,True)
    data = retry(read)
    return data,time.monotonic()-start,transport.bytes,peak_ram()


def pilot(db,root,transport,a2):
    if get(db,"pilot_result"):
        return
    jobs = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name in SHARDS:
            shard = shards_number(name)
            items = db.execute("SELECT p.* FROM pending p JOIN pilot q USING(idx) WHERE p.shard=? ORDER BY p.idx",
                               (shard,)).fetchall()
            if items:
                future = pool.submit(sample_shard,"hf-mirror.com" in transport.base,name,items,a2)
                jobs[future] = shard
        for future in as_completed(jobs):
            data,seconds,traffic,ram = future.result()
            require(6*ram+peak_ram()<RAM_GATE, "pilot worker RAM gate")
            with db:
                put(db,"peak_rss",max(get(db,"peak_rss",0),6*ram+peak_ram()))
            commit(db,root,data,"pilot",jobs[future],seconds,traffic)
    ratio = gate(db,"pilot",1000)
    sampled = db.execute("SELECT count(distinct shard) FROM batches WHERE mode='pilot'").fetchone()[0]
    require(sampled == len(SHARDS), "pilot did not cover every shard")
    estimates = db.execute("SELECT sum(network_bytes),sum(seconds) FROM batches WHERE mode='pilot'").fetchone()
    with db:
        put(db,"estimated_total_bytes",int(ratio*TOTAL*1.18))
        put(db,"pilot_result",dict(records=1000, shards=sampled, range_network_bytes=estimates[0],
                                   seconds=estimates[1], peak_rss_bytes=peak_ram(), quality="passed"))
        put(db,"milestones",[1000])
    report(db,root)


def storage_gate(db,root,shard_bytes=0):
    estimate = get(db,"estimated_total_bytes")
    if estimate:
        available_pages = db.execute("PRAGMA freelist_count").fetchone()[0]
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
        already = db.execute("SELECT COALESCE(sum(core_bytes),0) FROM batches WHERE mode!='stage7-cache'").fetchone()[0]
        space(root, max(0,int(estimate-already*1.18)-available_pages*page_size) + shard_bytes + 256*1024**2)


def benchmark(db,root,transport,a2):
    saved = get(db,"benchmark")
    if saved and saved.get("selected"):
        return saved["selected"]
    scratch = root/".shard"
    scratch.mkdir(exist_ok=True)
    # Compare identical consecutive records after the cross-shard random pilot.
    name = SHARDS[0]
    shard = shards_number(name)
    size = MANIFEST[name][0]
    count = get(db,"index")["counts"][str(shard)]
    items = db.execute("SELECT * FROM pending WHERE shard=? ORDER BY idx LIMIT 128", (shard,)).fetchall()
    require(len(items)==128, "benchmark needs 128 pending records")
    start,before = time.monotonic(),transport.bytes
    with reader(transport,name) as hdf:
        remote = batch_read(hdf,items,a2,False)
    seconds = time.monotonic()-start
    remote_bytes = transport.bytes-before
    measurements = dict(shard=name, records=len(items), range_bytes=remote_bytes, range_seconds=seconds,
                        projected_range_seconds=seconds*count/len(items), projected_range_bytes=int(remote_bytes*count/len(items)))
    with db:
        put(db,"benchmark",measurements)
    part = scratch/name
    partial = part.with_suffix(".h5.part")
    cached = part.stat().st_size if part.exists() else partial.stat().st_size if partial.exists() else 0
    if not cached:
        try:
            storage_gate(db,root,size)
        except OSError as exc:
            measurements.update(full_download_skipped=str(exc), selected="range")
            with db:
                put(db,"benchmark",measurements)
            return "range"

    start,before = time.monotonic(),transport.bytes
    path = transport.download(name,scratch)
    download_seconds = time.monotonic()-start
    start = time.monotonic()
    with reader(transport,name,path) as hdf:
        local = batch_read(hdf,items,a2,False)
    extraction_seconds = time.monotonic()-start
    require(all(record_hash(*r)==record_hash(*l) for r,l in zip(remote,local,strict=True)),
            "Range and checksummed full-shard extraction disagree")
    # An existing task-owned download is useful immediately. Time its network cost
    # only when this attempt actually transferred the full file.
    full_bytes = transport.bytes-before
    projected_full = download_seconds+extraction_seconds*count/len(items)
    if full_bytes != size:
        measured_bps = full_bytes/download_seconds if full_bytes else None
        projected_full = (size/measured_bps+extraction_seconds*count/len(items)) if measured_bps else None
    selected = "download" if projected_full is None or projected_full < measurements["projected_range_seconds"] else "range"
    measurements.update(full_bytes=full_bytes, download_and_sha256_seconds=download_seconds,
                        local_extraction_seconds=extraction_seconds, projected_full_seconds=projected_full,
                        full_sha256=MANIFEST[name][1], scratch_peak_bytes=size, payloads_equal=True, selected=selected)
    with db:
        put(db,"benchmark",measurements)
    # The benchmark shard remains available for its own production extraction.
    return selected


def read_sql(db,where="",args=()):
    return db.execute("SELECT s.uuid,s.shard,s.source_index,s.is_ring,s.graph_key,s.stereo_key,s.axis_key,"
                      "s.a2_relation,s.chemistry,s.a2_hits,s.sha256,d.expected,d.observed,d.finite_energies,"
                      "d.valid_points,d.complete24,d.a2_compatible,d.flags,d.phase,d.points "
                      "FROM structures s JOIN dft_targets d USING(id) "+where,args)


def verify_records(db,where="",args=(),mapping=False):
    counts = [0,0,0,0]
    for row in read_sql(db,where,args):
        s, expected_sha, t = row[:10],row[10],row[11:]
        require(len(s[0]) == 16 and s[1] in range(len(SHARDS))
                and (s[2] is None or 0<=s[2]<TOTAL) and record_hash(s,t)==expected_sha,
                f"identity or SHA-256 mismatch for {s[0].hex()}")
        flags = verified_payload(s,t)
        if mapping and "mapping_failed" not in flags:
            chemistry = unpack(s[-2])
            text = chemistry["hdf_smiles_differences"].get(FIELDS[0],chemistry["index_mapped_smiles"][FIELDS[0]])
            mol = mapped(text)
            require([a.GetAtomMapNum() for a in mol.GetAtoms()] == chemistry["atom_maps"] and
                    [a.GetAtomicNum() for a in mol.GetAtoms()] == chemistry["parsed_atomic_numbers"],
                    f"reparsed atom mapping differs for {s[0].hex()}")
        counts[0] += 1
        for i in range(1,4):
            counts[i] += t[i]
    return counts


def verify(db,root,mapping=True):
    require(db.execute("PRAGMA integrity_check").fetchone()[0]=="ok", "SQLite integrity check failed")
    require(db.execute("PRAGMA foreign_key_check").fetchone() is None, "SQLite foreign-key check failed")
    require(verify_records(db,mapping=mapping)==list(db.execute("SELECT records,observed,finite_energies,valid_points FROM totals").fetchone()),
            "database checkpoint totals disagree")
    if get(db,"completed"):
        require(db.execute("SELECT count(*) FROM pending").fetchone()[0]==0, "completed database has queued rows")
        count = db.execute("SELECT count(source_index),sum(d.expected) FROM structures JOIN dft_targets d USING(id)").fetchone()
        require(count==(TOTAL,POINTS), "completed database source identity or expected angles disagree")


def verify_shard(db,name):
    counts = verify_records(db,"WHERE s.shard=? AND s.source_index IS NOT NULL",(shards_number(name),))
    require(counts[0]==get(db,"index")["counts"][str(shards_number(name))], f"{name}: incomplete verified shard")


def processed_count(db):
    n = db.execute("SELECT records FROM totals").fetchone()[0]
    cached = db.execute("SELECT count(*) FROM structures WHERE source_index IS NULL").fetchone()[0]
    return n-cached


def process(db,root,transport,a2,limit):
    n = processed_count(db)
    if n >= limit and n < TOTAL:
        return
    method = benchmark(db,root,transport,a2) if n < TOTAL else None
    scratch = root/".shard"
    for name in SHARDS:
        n = processed_count(db)
        shard = shards_number(name)
        candidate = scratch/name
        initial_pending = db.execute("SELECT 1 FROM pending WHERE shard=? LIMIT 1",(shard,)).fetchone()
        if not initial_pending:
            if candidate.exists():
                verify_shard(db,name)
                candidate.unlink()
            continue
        if n >= limit:
            break
        local = None
        start,before = time.monotonic(),transport.bytes
        if candidate.exists() or method=="download":
            space(root, 128*1024**2)
            if not candidate.exists():
                partial = candidate.with_suffix(".h5.part")
                remaining = MANIFEST[name][0] - (partial.stat().st_size if partial.exists() else 0)
                storage_gate(db,root,remaining)
            local = transport.download(name,scratch)
        with reader(transport,name,local) as hdf:
            while n < limit:
                milestone = next(v for v in MILESTONES if v>n)
                batch_size = min(BATCH,milestone-n,limit-n)
                items = db.execute("SELECT * FROM pending WHERE shard=? ORDER BY idx LIMIT ?",
                                   (shard,batch_size)).fetchall()
                if not items:
                    break
                data = retry(lambda: batch_read(hdf,items,a2,False))
                stats = commit(db,root,data,"production",shard,time.monotonic()-start,transport.bytes-before)
                start,before = time.monotonic(),transport.bytes
                n += len(items)
                if stats["quality_fatal"] > max(2,len(items)*.03):
                    logging.warning(
                        "%s batch ending at source index %d has %d/%d FATAL records. Continuing with cumulative quality checks.",
                        name, items[-1][0], stats["quality_fatal"], len(items))
                if n == milestone:
                    gate(db,"production",n-1000)
                    storage_gate(db,root)
                    with db:
                        existing = get(db,"milestones",[])
                        if n not in existing:
                            put(db,"milestones",existing+[n])
                    report(db,root)
        if local and db.execute("SELECT 1 FROM pending WHERE shard=? LIMIT 1",(shard,)).fetchone() is None:
            verify_shard(db,name)
            local.unlink()
    n = processed_count(db)
    quarantined = get(db,"index",{}).get("quarantined",0)
    if limit == TOTAL and quarantined and n+quarantined == TOTAL:
        raise ValueError(f"all readable rows processed; {quarantined} source rows remain in index_quarantine")
    if n == TOTAL:
        require(db.execute("SELECT count(*) FROM pending").fetchone()[0]==0, "pending rows remain after full extraction")
        require(db.execute("SELECT count(source_index),sum(d.expected) FROM structures JOIN dft_targets d USING(id)").fetchone()
                == (TOTAL,POINTS), "final source coverage differs")
        verify(db,root,mapping=False)
        db.execute("PRAGMA incremental_vacuum")
        with db:
            put(db,"completed",True)


def run_pipeline(db,root,transport,a2,limit):
    if get(db,"completed"):
        return
    if not get(db,"index"):
        preflight(db,root,transport)
    load_index(db,root,transport)
    pilot(db,root,transport,a2)
    if limit>1000:
        stats = processed_count(db)
        if stats>1000:
            gate(db,"production",stats-1000)
        process(db,root,transport,a2,limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight","pilot","run","resume","status","verify"))
    parser.add_argument("--db-dir",type=Path,default=ROOT)
    parser.add_argument("--a2-root",type=Path,default=ROOT.parent)
    parser.add_argument("--stage7-cache",action="store_true",help="bounded local pilot, no full-run authorization")
    parser.add_argument("--mirror",action="store_true",help="read the pinned revision through hf-mirror.com")
    parser.add_argument("--limit",type=int,choices=MILESTONES,default=TOTAL)
    args = parser.parse_args()
    root = args.db_dir.resolve()
    root.mkdir(parents=True,exist_ok=True)
    db_file = root/"THEMol_Torsion_Master.sqlite"
    if args.command == "status":
        if not db_file.is_file():
            parser.exit(1,"THEMol 数据库尚未初始化\n")
        with closing(sqlite3.connect(db_file.as_uri()+"?mode=ro",uri=True)) as db:
            info = state(db,root)
            idx = info["index_ingest"]
            phase = (f"源索引流式核验 {idx['rows']:,}/{TOTAL:,}" if idx and not idx["sha256_verified"]
                     else "已记录检查点")
            print(f'{info["extracted"]:,}/{TOTAL:,} 条，{info["valid_points"]:,} 有效点，'
                  f'{info["disk_bytes"]/GB:.3f} GB，{info["stopped"] or phase}')
        return
    if args.stage7_cache and args.command!="pilot":
        parser.error("--stage7-cache requires pilot")
    logging.basicConfig(filename=root/"PROGRESS.log",level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    with (root/".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1,"THEMol 已有写入进程\n")
        space(root,128*1024**2)
        with closing(sqlite3.connect(db_file)) as db:
            transport = Transport(args.mirror)
            try:
                initialize(db,root,args.a2_root.resolve())
                a2 = A2Index(db)
                with db:
                    put(db,"stopped",None)
                if args.command == "preflight":
                    preflight(db,root,transport)
                elif args.command == "verify":
                    verify(db,root)
                elif args.stage7_cache:
                    cache_audit(db,root,a2,args.a2_root.resolve())
                else:
                    run_pipeline(db,root,transport,a2,1000 if args.command=="pilot" else args.limit)
                if not args.stage7_cache and args.command!="verify":
                    with db:
                        put(db,"stopped",None)
                logging.info("%s succeeded; %s received bytes; %s requests",
                             args.command,transport.bytes,transport.requests)
            except (Exception,KeyboardInterrupt) as exc:
                logging.exception("%s stopped; %s received bytes; %s requests",
                                  args.command,transport.bytes,transport.requests)
                with db:
                    put(db,"stopped",f"{type(exc).__name__}: {exc}")
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                print(report(db,root))
                parser.exit(1,f"{type(exc).__name__}: {exc}\n")
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            print(report(db,root))


if __name__ == "__main__":
    main()
