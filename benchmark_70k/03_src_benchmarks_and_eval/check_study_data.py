"""Offline checks for the manuscript comparisons. Run without -O."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from run_phase1_audits import (compute_thermo_metrics_exact as score, top3_prescreening_arrays,
    scaffold_group_paired_bootstrap as bootstrap, chiral_interaction_bootstrap)
from eval_v2_final_blind_test import STEP6_TRACK_A_SPECS, STEP6_TRACK_B_SPECS

BASE = Path(__file__).resolve().parents[1]
SPLIT = BASE / '01_data_and_cache/splits'
RESULT = BASE / '05_results_and_figures'
DATA = RESULT / 'source_data'
SUITE = RESULT / 'rebuttal_suite'
EVIDENCE = BASE.parent / 'figures_pipeline/source/evidence'


def rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    split = rows(SPLIT / 'themol_70k_scaffold_splits_v2.csv')
    train = {r['id'] for r in split if r['train_subset'] == 'train_2k'}
    test = [r for r in split if r['split'] == 'test']
    few = json.loads((SUITE / 'k5_spectrum_audit/fewshot_k5_summary.json').read_text())
    runs = rows(DATA / 'fewshot_matched.csv')
    prev = set()
    assert len(runs) == 75
    for n, group in few['by_n_train'].items():
        ids = [r['id'] for r in rows(DATA / 'fewshot_ids.csv') if r['n_train'] == n]
        assert len(set(ids)) == int(n) and prev < set(ids) <= train
        assert hashlib.sha256(','.join(ids).encode()).hexdigest() == few['subset_scan_id_sha256'][n]
        prev = set(ids)
        for head, ref in [('FourierMLP_k5', 'FourierMLP_k5_h18'), ('SymPhysQFHHead', 'QFH_Global_archived'),
                          ('SymPhysQFHHeadDynAmp', 'QFH_DynAmp_archived')]:
            records = [r for r in runs if r['n_train'] == n and r['head'] == head]
            assert [int(r['seed']) for r in records] == few['seeds']
            for key in ('curve_MAE', 'chiral_MAE', 'low_mae_1RT', 'barrier_MAE'):
                values = [float(r[key]) for r in records]
                assert round(float(np.mean(values)), 4) == group['models'][ref][key + '_mean']
                if key == 'curve_MAE':
                    if head == 'FourierMLP_k5':
                        baseline = np.array(values)
                    else:
                        diff = values - baseline
                        paired = group['paired_seed_diffs'][ref.replace('_archived','_minus_FourierMLP_k5')][key]
                        assert np.allclose(diff, paired['per_seed_diffs'], atol=1e-9, rtol=0)
                        assert round(float(diff.std()), 4) == paired['std_pop']
                        print(n, head, 'mean, SD, wins', round(float(diff.mean()),4), paired['std_pop'], int(sum(diff < 0)))
    with np.load(DATA / 'profiles.npz', allow_pickle=False) as archive:
        d = dict(archive)
    assert np.array_equal(d['ids'], [int(r['id']) for r in test])
    _, g = np.unique([r['group_key'] for r in test], return_inverse=True)
    t, a, c = d['targets_kj'], np.rad2deg(d['angles_rad']), d['has_chiral'].astype(bool)
    assert t.shape == (7016,24) and len(set(g)) == 5990 and sum(d['split_valid']==0) == 21
    p1 = json.loads((SUITE / 'phase1_summary.json').read_text())
    p3 = json.loads((SUITE / 'phase3_summary.json').read_text())['exp2b_v2_fair_continuation']
    preds, errors = {}, {}
    names = ['V1_GrappaGPS', 'V2_Classical', 'V2_QFH_DynAmp', 'V2_Classical_Cont', 'V2_ClassDyn_Control']
    for i, name in enumerate(names):
        if i < 3:
            prefix = ['v1','v2','v2_qfh'][i]
            seeds = d[prefix+'_seed_preds_zg']
            pred = d[prefix+'_ens_pred_zg']
            preds[name+'_Ens'] = pred
            ref = p1['exp4_full_test_7016'][name]
        else:
            seeds = d[name]
            pred = seeds.mean(0)
            pred = pred - pred.min(1, keepdims=True)
            ref = p3['arms'][name]
        avg = seeds.mean(0)
        np.testing.assert_allclose(avg - avg.min(1, keepdims=True), pred, atol=3e-5, rtol=1e-6)
        metrics, errors[i] = score(pred, t, a)
        for key in ('curve_MAE','curve_RMSE','low_mae_1RT','barrier_MAE','boltzmann_JSD_298K'):
            assert metrics[key] == ref['ensemble'][key], (name,key,metrics[key],ref['ensemble'][key])
        assert round(float(np.mean([score(x,t,a)[0]['curve_MAE'] for x in seeds])),4) == ref['mean_std']['curve_MAE']
        print(name, metrics['curve_MAE'], metrics['low_mae_1RT'], metrics['barrier_MAE'])
    for i,j,label in [(1,0,'V2_Classical_Ens_vs_V1_Ens'), (2,0,'V2_QFH_Ens_vs_V1_Ens'),
                      (2,1,'V2_QFH_Ens_vs_V2_Classical_Ens'), (2,3,''), (2,4,'')]:
        ref = (p1['exp4_scaffold_group_bootstrap_7016'][label] if label else
               p3['bootstrap'][f'V2_QFH_DynAmp_vs_{names[j]}_Ensemble'])
        x,y = errors[i], errors[j]
        assert bootstrap(x['scan_mae'], y['scan_mae'], g) == ref['curve_MAE']
        assert bootstrap(x['barrier_err'], y['barrier_err'], g) == ref['barrier_MAE']
        assert bootstrap(x['low_mae_mol'], y['low_mae_mol'], g, a_num=x['low_err_sum'],
                         b_num=y['low_err_sum'], cnt=y['low_cnt']) == ref['MAE_1RT']
        if label:
            assert bootstrap(x['scan_mae'][c], y['scan_mae'][c], g[c]) == ref['chiral_MAE']
            assert chiral_interaction_bootstrap(x['scan_mae'],y['scan_mae'],c,g) == ref['chiral_minus_achiral_DiD']
    ext = rows(SPLIT / 'stratified_test_200_dft3d.csv')
    idx = np.array([int(r['test_pos']) for r in ext])
    assert len(set(g[idx])) == 188
    common = np.ones(200, dtype=bool)
    all200 = {k:v[idx] for k,v in preds.items()}
    oracle = json.loads((RESULT / 'step6_external_benchmarks/external_benchmark_summary.json').read_text())
    for key, display, *_ in STEP6_TRACK_A_SPECS + STEP6_TRACK_B_SPECS:
        p, ok = d[key], d[key+'_ok'].astype(bool)
        result, ps = score(p, t[idx], a[idx], ok_mask=ok)
        if key.endswith('_Drive'):
            all200[key] = p
            clean = ok & (ps['pred_span'] <= 200) & (ps['pred_span'] <= 3*np.maximum(np.ptp(t[idx],axis=1),1e-3))
            common &= clean
            row = p1['exp4_track_a_denominator_audit'][key]
            assert (ok.sum(), clean.sum(), result['curve_MAE']) == (row['n_valid_eval'],row['n_clean_retained'],row['all_curve_MAE'])
            assert score(p,t[idx],a[idx],ok_mask=clean)[0]['curve_MAE'] == row['clean_curve_MAE']
        else:
            row = next(r for r in rows(EVIDENCE/'external.csv') if r['model']==display)
            original = oracle['part6b_primary_dft_single_point']['models'][key]['per_seed']['0']
            assert result['n_valid'] == ok.sum() == original['n_valid']
            assert result['curve_MAE'] == original['curve_MAE'] == float(row['all_curve_mae'])
            print(key, 'valid', result['n_valid'], 'of', result['n_total'])
    assert common.sum() == 138 and len(set(g[idx][common])) == 126
    for key, p in all200.items():
        m = score(p[common],t[idx][common],a[idx][common])[0]
        for metric in ('curve_MAE','low_mae_1RT','boltzmann_JSD_298K'):
            assert m[metric] == p1['exp4_track_a_common_clean']['metrics'][key][metric]
    for r in rows(EVIDENCE/'top3.csv'):
        if r['cohort'] == 'Full_Test_7016':
            x,y = preds[r['model']], t
        elif r['cohort'] == 'Step6_n138_Common_Clean':
            x,y = all200[r['model']][common], t[idx][common]
        else:
            continue
        hit, regret = top3_prescreening_arrays(x,y)
        assert hit.sum() == int(r['hit_1rt_count']) and round(float(regret.mean()),4) == float(r['top3_regret_mean_kj'])
    raw = json.loads((RESULT/'resource_profile/resource_raw_metrics.json').read_text())
    for x,y in zip(raw['summary_table'],rows(EVIDENCE/'resources.csv'),strict=True):
        assert x['method'] == y['model']
        for k,v in [('track_a_p50_ms','pure_24pt_eval_p50_ms'),('track_b_p50_ms','real_2d_e2e_p50_ms'),
                    ('track_b_p95_ms','real_2d_e2e_p95_ms'),('track_b_energy_mj_p50','estimated_energy_mj_p50')]:
            assert x[k] == float(y[v]), (x['method'], k)
    print('PASS matched runs, ensemble metrics, 21 S4 contrasts, external cohorts, Top-3 and resource summaries')


if __name__ == '__main__':
    main()
