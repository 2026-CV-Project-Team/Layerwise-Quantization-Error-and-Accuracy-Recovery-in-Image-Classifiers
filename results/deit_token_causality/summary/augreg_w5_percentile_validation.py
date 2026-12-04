from pathlib import Path
import csv
import json
import numpy as np

root = Path(__file__).resolve().parents[1]
extended = root / 'extended'
selection = list(csv.DictReader((extended / 'augreg_w5_range_rank_selection.csv').open(encoding='utf-8')))
chosen = selection[0]['percentile']
assert chosen == '99.8'
rows = []
for seed in (0, 1):
    runs = {}
    for pct in (chosen, '99.99'):
        folder = extended / f'augreg_w5_range_heldout_s{seed}_p{pct}'
        meta = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
        assert (meta['split'], meta['image_offset'], meta['images'], meta['calib_seed']) == ('test', 9000, 1000, seed)
        with np.load(folder / 'policy_predictions.npz') as arrays:
            runs[pct] = {key: arrays[key].copy() for key in arrays.files}
    a, b = runs[chosen], runs['99.99']
    assert np.array_equal(a['labels'], b['labels']) and np.array_equal(a['fp32'], b['fp32'])
    y = a['labels']
    name = 'cls_minmax_patch_percentile_all'
    hit_a, hit_b = a[name] == y, b[name] == y
    delta = (hit_a.astype(float) - hit_b.astype(float)) * 100
    rng = np.random.default_rng(20261203 + seed)
    boot = np.array([delta[rng.integers(0, len(y), len(y))].mean() for _ in range(5000)])
    rows.append(dict(seed=seed, images=len(y), image_offset=9000,
        fp32_pct=100*np.mean(a['fp32']==y), shared_pct=100*np.mean(a['uniform']==y),
        selected_percentile=chosen, selected_pct=100*hit_a.mean(),
        baseline_percentile='99.99', baseline_pct=100*hit_b.mean(),
        gain_pp=delta.mean(), ci_low_pp=np.quantile(boot,.025), ci_high_pp=np.quantile(boot,.975),
        selected_only_correct=int(np.sum(hit_a & ~hit_b)), baseline_only_correct=int(np.sum(hit_b & ~hit_a))))
out = root / 'summary' / 'augreg_w5_percentile_validation.csv'
with out.open('w', newline='', encoding='utf-8') as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(out)
for row in rows:
    print(row)
