"""Reconcile all K5 runs, reference means and the archived 128-bin spectrum without training."""
import argparse
import csv
import hashlib
import time
import json
from pathlib import Path
import numpy as np
from verify_codebase_qfh_spectrum import complete_spectrum, DEFAULT_RESULTS_DIR as ROOT


def read(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def records(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def check(actual, expected):
    if actual != expected:
        raise ValueError(f'{actual!r} differs from expected {expected!r}')


def recompute():
    """Rebuild published summary statistics from predictions without entering a training loop."""
    import torch
    import run_k5_audit_all as runner

    start = time.perf_counter()
    torch.set_num_threads(2)
    for record in (ROOT / 'per_seed').glob('*.json'):
        restored = runner.RUNS_DIR / record.name
        if record.read_bytes() != restored.read_bytes():
            raise ValueError(f'Unexpected per-seed input {record.name}')
        if not restored.with_name(restored.stem + '_test_ps.npz').is_file():
            raise FileNotFoundError(f'Missing predictions for {record.name}')
    cache = runner.load_cache(runner.CACHE_FILE)
    test = np.flatnonzero(cache['split_code'].numpy() == 2)
    codes, _ = runner.load_test_group_keys(cache['ids'][test].numpy())
    chiral = cache['meta'][test, 1:2].float()
    mask = chiral.numpy()[:, 0] >= 0.5
    targets = cache['targets_kj'][test].float()
    angles = cache['angles_rad'][test].float()
    span = (targets.amax(-1) - targets.amin(-1)).numpy()
    refs, predictions = runner.load_archived_v1_references(
        targets, angles, np.rad2deg(angles.numpy()), chiral, mask, span >= np.quantile(span, 0.75))
    hashes = {}
    for n, indices in runner.build_nested_fewshot_indices(cache).items():
        ids = ','.join(map(str, cache['ids'][indices].numpy().tolist()))
        hashes[str(n)] = hashlib.sha256(ids.encode()).hexdigest()
    runner.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    frozen = runner.refresh_stage2_outputs(runner.verify_k5_param_alignment(), refs, predictions, codes, start)
    few = runner.refresh_stage1_outputs(hashes, codes, mask, start)
    for name, actual in [('fewshot_k5_summary.json', few), ('frozen_v1_k5_summary.json', frozen)]:
        expected = read(name)
        actual = json.loads(json.dumps(actual))
        for key in ('updated_at', 'elapsed_min'):
            del actual[key], expected[key]
        if actual != expected:
            keys = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
            raise ValueError(f'Recomputed {name} differs in {keys}')
    for name in ('fewshot_k5_results.csv', 'frozen_v1_k5_summary.csv'):
        if (runner.AUDIT_DIR / name).read_bytes() != (ROOT / name).read_bytes():
            raise ValueError(f'Recomputed {name} differs')
    print('PASS recomputed both CSVs and all non-timing summary fields including paired bootstrap results')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute', action='store_true',
                        help='Use restored companion inputs to recompute K5 statistics without training.')
    args = parser.parse_args()
    audit = read('spectrum_verification.json')
    check(complete_spectrum(audit), True)
    for partial in ({}, dict(list(audit['test_b_trained_checkpoints'].items())[:-1])):
        check(complete_spectrum(dict(audit, test_b_trained_checkpoints=partial)), False)
    old = read('../phase2_summary.json')
    few = read('fewshot_k5_summary.json')
    frozen = read('frozen_v1_k5_summary.json')
    seeds = [42, 43, 44, 123, 2026]
    check(few['seeds'], seeds)
    check(old['seeds'], seeds)
    check((few['completed_runs'], frozen['completed_runs']), (25, 12))
    rows = records('fewshot_k5_results.csv')
    check(len(rows), 25)
    for n in (50, 100, 250, 500, 1000):
        subset = [r for r in rows if int(r['N_train']) == n]
        check([int(r['seed']) for r in subset], seeds)
        group = few['by_n_train'][str(n)]
        check(group['completed_seeds'], seeds)
        models = group['models']
        for new, ref in [('FourierMLP_k6_archived','FourierMLPHead'), ('QFH_Global_archived','SymPhysQFHHead'),
                         ('QFH_DynAmp_archived','SymPhysQFHHeadDynAmp')]:
            for key, value in old['by_n_train'][str(n)]['models'][ref].items():
                if key.endswith('_mean'):
                    check(models[new][key], value)
        runs = [read(f'per_seed/stage1_N{n}_FourierMLP_k5_s{s}.json') for s in seeds]
        for r, run in zip(subset, runs):
            check((run['seed'], run['n_train'], run['head_params'], run['num_harmonics']), (int(r['seed']), n, 1147, 5))
            for key in ('curve_MAE','low_mae_1RT','barrier_MAE','chiral_MAE','achiral_MAE','boltzmann_JSD_298K'):
                check(float(r[key]), run['test_metrics'][key])
        arm = models['FourierMLP_k5_h18']
        check(arm['per_seed_curve_MAE'], [run['test_metrics']['curve_MAE'] for run in runs])
        for key in arm:
            if key.endswith('_mean'):
                values = [run['test_metrics'][key[:-5]] for run in runs]
                check(arm[key], round(float(np.mean(values)), 4))
                check(arm[key[:-5]+'_std_pop'], round(float(np.std(values)), 4))
    rows = records('frozen_v1_k5_summary.csv')
    check(len({r['arm'] for r in rows}), 4)
    for r in rows:
        arm = r['arm']
        group = frozen['k5_arms'][arm]
        runs = [read(f'per_seed/stage2_{arm}_s{s}.json') for s in seeds[:3]]
        for s, run in zip(seeds, runs):
            check((run['seed'], run['arm'], run['epochs'], run['params'], run['lr_mode']),
                  (s, arm, group['epochs'], group['params'], group['lr_mode']))
        for key, value in group.items():
            if key.endswith(('_mean','_std')):
                metric, agg = key.rsplit('_', 1)
                values = [run['val_best']['curve_MAE'] if metric == 'val_curve_MAE'
                          else run['test_metrics'][metric] for run in runs]
                check(value, round(float(getattr(np, agg)(values)), 4))
                check(float(r[key]), value)
    print('PASS 12 spectra, incomplete resume rejection, 25 few-shot and 12 frozen K5 runs, Phase 2 reference means')

    if args.recompute:
        recompute()


if __name__ == '__main__':
    main()
