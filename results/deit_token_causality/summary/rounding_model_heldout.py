from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / 'extended'
OUT = ROOT / 'summary'
CONDITION = 'cls_minmax_patch_percentile_all'
cache = {}


def folder(model, rounding, seed, percentile):
    if model == 'augreg' and rounding == 'round':
        name = f'augreg_range_heldout_s{seed}_p{percentile}'
    elif model == 'deit3' and rounding == 'round':
        name = f'deit3_small_w6_range_test_s{seed}_p{percentile}'
    else:
        name = f'{"augreg" if model == "augreg" else "deit3"}_w6_rounding_test_{rounding}_s{seed}_p{percentile}'
    return EXT / name


def load(model, rounding, seed, percentile):
    key = (model, rounding, seed, percentile)
    if key not in cache:
        directory = folder(*key)
        metadata = json.loads((directory / 'run.json').read_text(encoding='utf-8'))
        assert (metadata['split'], metadata['images'], metadata['image_offset'], metadata['bit'], metadata['calib_seed'], metadata['rounding']) == ('test', 2000, 7000, 6, seed, rounding)
        assert abs(metadata['percentile'] - float(percentile)) < 1e-8
        with np.load(directory / 'policy_predictions.npz') as data:
            cache[key] = {k: data[k].copy() for k in ('labels', 'fp32', 'uniform', CONDITION)}
    return cache[key]


def accuracy(predictions, labels):
    return 100 * np.mean(predictions == labels)


def compare(a, b, labels, seed):
    hit_a, hit_b = a == labels, b == labels
    values = (hit_a.astype(float) - hit_b.astype(float)) * 100
    rng = np.random.default_rng(seed)
    boot = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(4000)])
    return dict(delta_pp=float(values.mean()), ci_low_pp=float(np.quantile(boot, .025)),
                ci_high_pp=float(np.quantile(boot, .975)),
                a_only_correct=int(np.sum(hit_a & ~hit_b)), b_only_correct=int(np.sum(hit_b & ~hit_a)))


def save(filename, rows):
    assert rows
    with (OUT / filename).open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(filename, len(rows))


def main():
    accuracy_rows = []
    for model in ('augreg', 'deit3'):
        for rounding in ('round', 'floor', 'trunc_zero'):
            for seed in (0, 1):
                percentiles = ('99.8', '99.99') if model == 'deit3' else (
                    ('99.8', '99.99') if rounding == 'round' else
                    ('99.8', '99.9') if rounding == 'floor' else ('99.5', '99.8'))
                for percentile in percentiles:
                    run = load(model, rounding, seed, percentile)
                    labels = run['labels']
                    accuracy_rows.append(dict(model=model, rounding=rounding, seed=seed,
                        images=len(labels), percentile=percentile, fp32_pct=accuracy(run['fp32'], labels),
                        uniform_pct=accuracy(run['uniform'], labels), corrected_pct=accuracy(run[CONDITION], labels)))
    save('rounding_model_heldout_accuracy.csv', accuracy_rows)

    mode_rows = []
    for model in ('augreg', 'deit3'):
        for seed in (0, 1):
            runs = {mode: load(model, mode, seed, '99.8') for mode in ('round', 'floor', 'trunc_zero')}
            labels = runs['round']['labels']
            assert all(np.array_equal(labels, r['labels']) and np.array_equal(runs['round']['fp32'], r['fp32']) for r in runs.values())
            for i, (a, b) in enumerate((('round', 'floor'), ('round', 'trunc_zero'), ('floor', 'trunc_zero'))):
                mode_rows.append(dict(model=model, seed=seed, percentile='99.8', a=a, b=b,
                    a_pct=accuracy(runs[a][CONDITION], labels), b_pct=accuracy(runs[b][CONDITION], labels),
                    **compare(runs[a][CONDITION], runs[b][CONDITION], labels, 20261204 + 20 * len(mode_rows) + i)))
    save('rounding_model_heldout_mode_pairs.csv', mode_rows)

    range_rows = []
    for model in ('augreg', 'deit3'):
        for mode in ('round', 'floor', 'trunc_zero'):
            a_pct, b_pct = (('99.8', '99.99') if model == 'deit3' or mode == 'round' else
                            ('99.9', '99.8') if mode == 'floor' else ('99.5', '99.8'))
            for seed in (0, 1):
                a, b = load(model, mode, seed, a_pct), load(model, mode, seed, b_pct)
                labels = a['labels']
                assert np.array_equal(labels, b['labels']) and np.array_equal(a['fp32'], b['fp32'])
                range_rows.append(dict(model=model, rounding=mode, seed=seed, a_percentile=a_pct,
                    b_percentile=b_pct, a_pct=accuracy(a[CONDITION], labels),
                    b_pct=accuracy(b[CONDITION], labels),
                    **compare(a[CONDITION], b[CONDITION], labels, 20261205 + 31 * len(range_rows))))
    save('rounding_model_heldout_range_pairs.csv', range_rows)

    interaction_rows = []
    for seed in (0, 1):
        for mode in ('floor', 'trunc_zero'):
            runs = {(model, m): load(model, m, seed, '99.8') for model in ('augreg', 'deit3') for m in ('round', mode)}
            labels = runs['augreg', 'round']['labels']
            assert all(np.array_equal(labels, r['labels']) for r in runs.values())
            aug = ((runs['augreg', 'round'][CONDITION] == labels).astype(float) -
                   (runs['augreg', mode][CONDITION] == labels).astype(float)) * 100
            deit = ((runs['deit3', 'round'][CONDITION] == labels).astype(float) -
                    (runs['deit3', mode][CONDITION] == labels).astype(float)) * 100
            delta = aug - deit
            rng = np.random.default_rng(20261206 + 19 * len(interaction_rows))
            boot = np.array([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(4000)])
            interaction_rows.append(dict(seed=seed, percentile='99.8', alternative=mode,
                augreg_round_minus_alternative_pp=float(aug.mean()),
                deit3_round_minus_alternative_pp=float(deit.mean()),
                interaction_pp=float(delta.mean()), ci_low_pp=float(np.quantile(boot, .025)),
                ci_high_pp=float(np.quantile(boot, .975))))
    save('rounding_model_heldout_interaction.csv', interaction_rows)
    floor_trunc_rows = []
    for seed in (0, 1):
        runs = {(model, mode): load(model, mode, seed, '99.8') for model in ('augreg', 'deit3')
                for mode in ('floor', 'trunc_zero')}
        labels = runs['augreg', 'floor']['labels']
        assert all(np.array_equal(labels, run['labels']) for run in runs.values())
        aug = ((runs['augreg', 'floor'][CONDITION] == labels).astype(float) -
               (runs['augreg', 'trunc_zero'][CONDITION] == labels).astype(float)) * 100
        deit = ((runs['deit3', 'floor'][CONDITION] == labels).astype(float) -
                (runs['deit3', 'trunc_zero'][CONDITION] == labels).astype(float)) * 100
        delta = aug - deit
        rng = np.random.default_rng(20261207 + seed)
        boot = np.array([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(4000)])
        floor_trunc_rows.append(dict(seed=seed, percentile='99.8',
            augreg_floor_minus_trunc_pp=float(aug.mean()),
            deit3_floor_minus_trunc_pp=float(deit.mean()),
            model_interaction_pp=float(delta.mean()),
            ci_low_pp=float(np.quantile(boot, .025)), ci_high_pp=float(np.quantile(boot, .975))))
    save('rounding_model_heldout_floor_trunc_interaction.csv', floor_trunc_rows)


if __name__ == '__main__':
    main()
