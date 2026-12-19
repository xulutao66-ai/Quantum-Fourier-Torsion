"""Read-only integrity checks. Supply --companion after restoring the separate deposit."""
import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def verify(rows, key):
    if not rows:
        raise ValueError('Empty integrity manifest')
    seen = set()
    for row in rows:
        name = row[key]
        path = (ROOT / name).resolve()
        if name in seen or not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f'Missing, duplicate or invalid path {name}')
        with path.open('rb') as f:
            if path.stat().st_size != int(row['size_bytes']) or hashlib.file_digest(f, 'sha256').hexdigest() != row['sha256']:
                raise ValueError(f'Integrity failure for {name}')
        seen.add(name)
    print(f'PASS {len(seen)} file sizes and SHA-256 digests')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--companion', action='store_true')
    args = parser.parse_args()
    verify(read('SHA256_MANIFEST.csv'), 'relative_path')
    rows = read('ZENODO_FILES.csv')
    original = read('CHECKPOINTS_SHA256_MANIFEST.csv')
    lookup = {r['source']: r for r in rows}
    paths = [r['restore_path'] for r in rows]
    if len(rows) != len(lookup) or len(paths) != len(set(paths)) or len(original) != 105:
        raise ValueError('Duplicate registry entry or incorrect PT count')
    for name in [*lookup, *paths]:
        if not name or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe registry path')
    names = {r['relative_path'] for r in original}
    if len(names) != 105 or names != {p for p in lookup if '/04_checkpoints/' in p and p.endswith('.pt')}:
        raise ValueError('Unexpected historical registry')
    for row in original:
        meta = lookup[row['relative_path']]
        if meta['source_sha256'] != row['sha256']:
            raise ValueError(row['relative_path'])
    print('PASS 105 historical PT registry links')
    if args.companion:
        verify(rows, 'restore_path')


if __name__ == '__main__':
    main()
