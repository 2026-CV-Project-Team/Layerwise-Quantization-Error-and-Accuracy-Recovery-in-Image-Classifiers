from pathlib import Path
import csv,json
import numpy as np
root=Path(__file__).resolve().parents[1]
rows=[]
for seed in (0,1):
    folder=root/'extended'/f'augreg_w6_p99.8_token_groups_test_s{seed}'
    meta=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    assert (meta['split'],meta['image_offset'],meta['images'],meta['calib_seed'])==('test',1000,1000,seed)
    with np.load(folder/'policy_predictions.npz') as d:
        y=d['labels']
        hit={key:(d[key]==y).astype(int) for key in ('fp32','uniform','group_cls_minmax_all','patch_group_percentile_all','cls_minmax_patch_percentile_all')}
    interaction=100*(hit['cls_minmax_patch_percentile_all']-hit['group_cls_minmax_all']-hit['patch_group_percentile_all']+hit['uniform'])
    rng=np.random.default_rng(2600+seed)
    boot=np.array([np.mean(interaction[rng.integers(0,len(y),len(y))]) for _ in range(3000)])
    rows.append(dict(seed=seed,images=len(y),image_offset=1000,
        fp32_pct=100*hit['fp32'].mean(),shared_pct=100*hit['uniform'].mean(),
        cls_only_pct=100*hit['group_cls_minmax_all'].mean(),patch_only_pct=100*hit['patch_group_percentile_all'].mean(),
        combined_pct=100*hit['cls_minmax_patch_percentile_all'].mean(),interaction_pp=interaction.mean(),
        ci_low_pp=np.quantile(boot,.025),ci_high_pp=np.quantile(boot,.975),
        combined_correct_both_singles_wrong=int(np.sum((hit['cls_minmax_patch_percentile_all']==1)&(hit['group_cls_minmax_all']==0)&(hit['patch_group_percentile_all']==0)))))
out=root/'summary'/'augreg_token_group_interaction.csv'
with out.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(out)
for r in rows:print(r)
