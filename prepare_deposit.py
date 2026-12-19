"""Maintainer tool. Stage only listed companion files from a trusted study workspace."""
import argparse
import csv
import hashlib
from pathlib import Path
import pickletools
import shutil
import struct
import zipfile

ROOT = Path(__file__).resolve().parent


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def clean_checkpoint(src, dest):
    """Rewrite only absolute path strings in protocol-2 metadata. Copy tensor bytes verbatim."""
    with zipfile.ZipFile(src) as old, zipfile.ZipFile(dest, 'x') as new:
        for item in old.infolist():
            data = old.read(item)
            if item.filename.endswith('/data.pkl'):
                if not data.startswith(b'\x80\x02'):
                    raise ValueError('Unexpected checkpoint protocol')
                for op, value, pos in reversed(list(pickletools.genops(data))):
                    if op.name == 'BINUNICODE' and value.startswith("/"):
                        name = Path(value).name.encode()
                        data = data[:pos+1] + struct.pack('<I', len(name)) + name + data[pos+5+len(value.encode()):]
            entry = zipfile.ZipInfo(item.filename)
            entry.create_system = 3
            new.writestr(entry, data)
    with zipfile.ZipFile(src) as old, zipfile.ZipFile(dest) as new:
        for n in old.namelist():
            if not n.endswith('/data.pkl') and old.read(n) != new.read(n):
                raise ValueError(f'Changed payload in {n}')


def stage(workspace, out, rows):
    out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        source, target = workspace / row['source'], out / row['restore_path']
        if not source.resolve().is_relative_to(workspace) or not target.resolve().is_relative_to(out):
            raise ValueError('Invalid deposit path')
        if digest(source) != row['source_sha256']:
            raise ValueError(f'Unexpected source digest for {source.name}')
        target.parent.mkdir(parents=True, exist_ok=True)
        if row['action'] == 'metadata':
            clean_checkpoint(source, target)
        else:
            shutil.copyfile(source, target)
        if digest(target) != row['sha256'] or target.stat().st_size != int(row['size_bytes']):
            raise ValueError(f'Publication digest mismatch for {target.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('new_directory', type=Path)
    args = parser.parse_args()
    with (ROOT / 'ZENODO_FILES.csv').open(encoding='utf-8', newline='') as f:
        stage(args.workspace.resolve(), args.new_directory.resolve(), csv.DictReader(f))
