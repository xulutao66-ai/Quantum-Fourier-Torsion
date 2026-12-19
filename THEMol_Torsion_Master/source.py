"""Pinned TorsionScan I/O, with Stage 7's HDF5 file-object Range reader."""
import csv
import hashlib
import io
import os
import re
import shutil
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from datetime import datetime, timezone
from http.client import HTTPException, HTTPSConnection
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from manifest import MANIFEST, REVISION

BASE = f"https://huggingface.co/datasets/ByteDance-Seed/THEMol/resolve/{REVISION}/TorsionScan/"
INDEX = "torsion_dataset.csv"
TOTAL = 4_192_791
POINTS = 93_994_576
UUID = re.compile(r"[0-9a-f]{32}")
CONSTRAINT = re.compile(r"constraint (\d+)")
FIELDS = ("mapped_isomeric_smiles", "mapped_nonisomeric_smiles")
GB = 10**9
RESERVE = 15 * GB
BLOCK = 256 * 1024
CACHE_BYTES = 64 * 1024**2
TRANSFER_BLOCK = 16 * 1024**2


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def space(root, extra=0):
    free = shutil.disk_usage(root).free
    if free - extra < RESERVE:
        raise OSError(f"disk gate: {free} bytes free, {extra} additional bytes required above {RESERVE}")
    return free


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def retry(action, errors=(OSError, URLError, HTTPException)):
    for attempt in range(3):
        try:
            return action()
        except errors:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


class Transport:
    def __init__(self, mirror=False):
        self.base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
        self.bytes = 0
        self.requests = 0
        self.signed = {}
        self.connection = threading.local()

    def response(self, name, span=None):
        headers = {"Accept-Encoding": "identity", "User-Agent": "THEMol-Torsion-Master/1"}
        if span:
            headers["Range"] = f"bytes={span[0]}-{span[1]}"
        self.requests += 1
        signed = self.signed.get(name) if span else None
        if signed:
            url = urlsplit(signed)
            require(url.scheme == "https", "non-HTTPS range redirect")
            connection = getattr(self.connection, "active", None)
            if not connection or connection.host != url.netloc:
                if connection:
                    connection.close()
                connection = HTTPSConnection(url.netloc, timeout=30)
                self.connection.active = connection
            path = url.path+("?" + url.query if url.query else "")
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            response.url = signed
            return response
        return urlopen(Request(self.base+name, headers=headers), timeout=30)

    def read(self, response, length):
        chunk = response.read(length)
        self.bytes += len(chunk)
        return chunk

    def range(self, name, start, end):
        def get():
            try:
                with self.response(name, (start, end)) as response:
                    expected = f"bytes {start}-{end}/{MANIFEST[name][0]}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError(f"{name}: mismatched HTTP Range response")
                    body = self.read(response, end-start+2)
                    if len(body) != end-start+1:
                        raise OSError(f"{name}: truncated HTTP Range")
                    self.signed[name] = response.url
                    return body
            except (OSError, HTTPException):
                connection = getattr(self.connection, "active", None)
                if connection:
                    connection.close()
                self.signed.pop(name, None)
                raise
        return retry(get)

    def download(self, name, root):
        size, expected = MANIFEST[name]
        target = root / name
        part = target.with_suffix(".h5.part")
        if target.is_file():
            require(target.stat().st_size == size and digest(target) == expected,
                    f"{name}: cached download checksum mismatch")
            return target
        self.signed.pop(name, None)

        offset = part.stat().st_size if part.exists() else 0
        require(offset <= size, f"{name}: partial download is oversized")
        space(root, size-offset+128*1024**2)
        with part.open("ab") as f:
            for data in self.chunks(name, offset):
                space(root, len(data)+16*1024**2)
                f.write(data)
                f.flush()
            os.fsync(f.fileno())
        require(digest(part) == expected, f"{name}: downloaded SHA-256 mismatch")
        part.replace(target)
        return target


    def chunks(self, name, offset=0, cache=None):
        """Ordered bounded Range pipeline. Each failed request has its own retry budget."""
        size = MANIFEST[name][0]

        def block(start):
            end = min(start+TRANSFER_BLOCK, size)-1
            path = cache / f"{start:012d}.zlib" if cache else None
            if path and path.exists():
                data = zlib.decompress(path.read_bytes())
                require(len(data)==end-start+1, "cached CSV block size mismatch")
                return data
            data = self.range(name, start, end)
            if path:
                space(cache, len(data)+16*1024**2)
                part = path.with_suffix(".part")
                part.write_bytes(zlib.compress(data,1))
                part.replace(path)
            return data

        with ThreadPoolExecutor(max_workers=4) as pool:
            offsets = iter(range(offset,size,TRANSFER_BLOCK))
            pending = []
            for _ in range(4):
                start = next(offsets,None)
                if start is not None:
                    pending.append(pool.submit(block,start))
            while pending:
                data = pending.pop(0).result()
                start = next(offsets,None)
                if start is not None:
                    pending.append(pool.submit(block,start))
                yield data


class RemoteFile(io.RawIOBase):
    """Aligned blocks and bounded RAM replace the Stage 7 persistent byte cache."""
    def __init__(self, transport, name):
        self.transport = transport
        self.name = name
        self.size = MANIFEST[name][0]
        self.pos = 0
        self.blocks = OrderedDict()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        origin = (0, self.pos, self.size)[whence]
        self.pos = origin + offset
        if self.pos < 0:
            raise OSError("negative HDF5 offset")
        return self.pos

    def readinto(self, dest):
        count = max(0, min(len(dest), self.size-self.pos))
        done = 0
        while done < count:
            number, offset = divmod(self.pos, BLOCK)
            block = self.blocks.get(number)
            if block is None:
                start = number*BLOCK
                block = self.transport.range(self.name, start, min(start+BLOCK, self.size)-1)
                if len(self.blocks) == CACHE_BYTES//BLOCK:
                    self.blocks.popitem(last=False)
                self.blocks[number] = block
            else:
                self.blocks.move_to_end(number)
            take = min(count-done, len(block)-offset)
            dest[done:done+take] = block[offset:offset+take]
            done += take
            self.pos += take
        return done


class IndexStream:
    """Hash the original bytes and yield complete decoded CSV lines."""
    def __init__(self, chunks):
        self.chunks = chunks
        self.sha = hashlib.sha256()
        self.size = 0

    def __iter__(self):
        tail = b""
        for chunk in self.chunks:
            self.sha.update(chunk)
            self.size += len(chunk)
            raw_lines = (tail+chunk).split(b"\n")
            tail = raw_lines.pop()
            for row in raw_lines:
                yield row.decode("utf-8-sig")+"\n"
        expected_size = MANIFEST[INDEX][0]
        if self.size != expected_size:
            raise OSError(f"TorsionScan CSV transfer truncated at {self.size}/{expected_size} bytes")
        if tail:
            yield tail.decode("utf-8")

    def verify(self):
        require((self.size, self.sha.hexdigest()) == MANIFEST[INDEX], "TorsionScan CSV SHA-256 or size mismatch")


def index_rows(transport, consume, cache):
    stream = IndexStream(transport.chunks(INDEX, cache=cache))
    reader = csv.DictReader(stream, strict=True)
    require(set(reader.fieldnames or []) >= set(FIELDS) | {"uuid", "h5_file", "torsion_indices", "num_constraints"},
            "Unexpected TorsionScan CSV header")
    for number, row in enumerate(reader):
        consume(number, row)
    stream.verify()


def hdf_record(hdf, uid):
    if uid not in hdf:
        return {}, []
    group = hdf[uid]
    record = {}
    for field in FIELDS:
        if field in group:
            text = group[field][()]
            record[field] = text.decode("utf-8") if isinstance(text, bytes) else str(text)
    for field in ("atomic_numbers", "torsion_atom_indices"):
        if field in group:
            record[field] = group[field][()].reshape(-1).tolist()
    frames = []
    for name in group:
        if name.startswith("constraint"):
            entry = group[name]
            energy = entry["energy"][()] if "energy" in entry else None
            coords = entry["coords"][()] if "coords" in entry else None
            frames.append((name, energy, coords))
    return record, frames


def cached_records(stage):
    for path in sorted((stage / "external/raw").glob("*.json")):
        import json
        value = json.loads(path.read_text())
        frames = [(r["constraint"], r["kcal_mol"], r["coords_A"]) for r in value["frames"]]
        yield value["source_metadata"], value["record"], frames
