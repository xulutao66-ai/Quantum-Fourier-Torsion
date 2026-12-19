"""Extract portable prediction arrays from a verified companion in a working copy."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from eval_v2_final_blind_test import STEP6_TRACK_A_SPECS, STEP6_TRACK_B_SPECS
from run_phase2_fewshot import build_nested_fewshot_indices
from train_backbone import CACHE_FILE, load_cache

BASE = Path(__file__).resolve().parents[1]
RESULT = BASE / '05_results_and_figures'
OUT = RESULT / 'source_data'


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def main():
    OUT.mkdir(exist_ok=True)
    a = load(RESULT / 'v2_3dlite/v2_test_per_mol_predictions.pt')
    b = load(RESULT / 'v2_3dlite_qfh/v2_qfh_test_per_mol_predictions.pt')
    cache = load_cache(CACHE_FILE)
    for field in ('ids', 'targets_kj', 'cache_indices'):
        assert torch.equal(a[field], b[field])
    assert torch.equal(cache['ids'][a['cache_indices']], a['ids'])
    data = {k: a[k].numpy() for k in ('ids', 'angles_rad', 'targets_kj', 'has_chiral', 'split_valid')}
    for prefix, archive in [('v1', a), ('v2', a), ('v2_qfh', b)]:
        for suffix in ('seed_preds_zg', 'ens_pred_zg'):
            key = prefix + '_' + suffix
            data[key] = archive[key].numpy()
    assert list(a['v1_seeds']) == [42, 43, 44]
    assert list(a['v2_seeds']) == list(b['seeds']) == [42, 123, 2026]
    runs = BASE / '04_checkpoints/Rebuttal_Controls'
    for arm in ('V2_Classical_Cont', 'V2_ClassDyn_Control'):
        data[arm] = np.stack([np.load(runs / f'phase3_runs/exp2b_{arm}_s{s}_test_pred.npy')
                              for s in b['seeds']])
    radar = load(BASE / '01_data_and_cache/cache/v2_3dlite/cache_3dlite_test_7016.pt')
    i, = np.flatnonzero(radar['ids'].numpy() == 78942)
    data['rbf_78942'] = radar['radar_3d'][i, :, 8:16].numpy()
    for key, _, filename, flag in STEP6_TRACK_A_SPECS + STEP6_TRACK_B_SPECS:
        with np.load(RESULT / 'step6_external_benchmarks/cache' / filename) as z:
            data[key] = z['pred_kj']
            data[key + '_ok'] = z[flag]
    np.savez_compressed(OUT / 'profiles.npz', **data)
    with (OUT / 'fewshot_ids.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['n_train', 'id'])
        for n, idx in build_nested_fewshot_indices(cache).items():
            writer.writerows((n, rid) for rid in cache['ids'][idx].tolist())
    with (OUT / 'fewshot_matched.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        metrics = ['curve_MAE', 'chiral_MAE', 'low_mae_1RT', 'barrier_MAE']
        writer.writerow(['n_train', 'seed', 'head', 'best_val_epoch', *metrics])
        for n in (50, 100, 250, 500, 1000):
            for s in (42, 43, 44, 123, 2026):
                for head in ('FourierMLP_k5', 'SymPhysQFHHead', 'SymPhysQFHHeadDynAmp'):
                    path = (RESULT / f'rebuttal_suite/k5_spectrum_audit/per_seed/stage1_N{n}_{head}_s{s}.json'
                            if head == 'FourierMLP_k5' else runs / f'phase2_fewshot_runs/N{n}_{head}_s{s}_summary.json')
                    run = json.loads(path.read_text())
                    assert (run['n_train'], run['seed']) == (n, s)
                    writer.writerow([n, s, head, run['best_val_epoch'], *(run['test_metrics'][m] for m in metrics)])


if __name__ == '__main__':
    main()
