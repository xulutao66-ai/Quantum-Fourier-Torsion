"""Verify the locked study manifests without SQLite or model dependencies."""
import csv
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / 'splits'


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(name, expected):
    path = BASE / name
    require(sha256(path.read_bytes()).hexdigest() == expected, f'Wrong SHA-256 for {name}')
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def main():
    rows = read('themol_70k_scaffold_splits_v2.csv', '54dbfc619d5133ad110099b5961c1365f83b75bd5da2143efd61dbecf5f2ab25')
    external = read('stratified_test_200_dft3d.csv', '1eb25e9423bf08619c0b1a2b1e7363a25090fb829a2e9d63675ddfed45a843b0')
    summary = json.loads((BASE / 'split_summary_v2.json').read_text())
    for field, n in [('id', 70152), ('uuid', 70152), ('source_index', 70152), ('graph_key', 68770)]:
        require(len({r[field] for r in rows if r[field]}) == n, field)
    require(len(rows) == 70152, 'scan count')
    parts = {}
    for split, n, groups in [('train', 56120, 21290), ('val', 7016, 6147), ('test', 7016, 5990)]:
        part = parts[split] = [r for r in rows if r['split'] == split]
        require(len(part) == n == summary['splits'][split]['records'], split)
        require(len({r['group_key'] for r in part}) == groups == summary['splits'][split]['groups'], split)
        for r in part:
            require(r['group_key'] and (r['is_acyclic'] == '0' or r['group_key'] == r['graph_key']), r['id'])
            require(bool(r['train_subset']) == (split == 'train'), r['id'])
    require(Counter(r['train_subset'] for r in parts['train']) ==
            {'train_2k': 2000, 'train_10k': 8000, 'train_full': 46120}, 'nested training sets')
    for a, b in combinations(parts, 2):
        for key in ('graph_key', 'group_key', 'axis_key'):
            overlap = {r[key] for r in parts[a]} & {r[key] for r in parts[b]}
            require(not overlap, f'{a}/{b} {key} leakage')
    require(len({r['uuid'] for r in external}) == 200, 'external UUIDs')
    require(Counter(r['stratum'] for r in external) ==
            {f'{c}_Q{q}': 25 for c in ('chiral','achiral') for q in range(1,5)}, 'strata')
    for r in external:
        match = rows[int(r['cache_idx'])]
        require(match == parts['test'][int(r['test_pos'])] and match['shard'] == '1'
                and all(match[k] == r[k] for k in ('id','uuid','group_key','has_chiral_tag')), 'external linkage')
    print('PASS SHA-256 x2 | 70152 scans / 68770 graphs | 56120 / 7016 / 7016 | nested 2k / 10k | external 8 x 25')
    print('PASS pairwise graph, scaffold/group and axis overlaps = 0 | test groups = 5990')


if __name__ == '__main__':
    main()
