from pathlib import Path
import csv
import json
import numpy as np

root=Path(__file__).resolve().parents[1]
base=root/'extended'
rows=[]
for seed in (0,1):
    folder=base/f'augreg_w6_p99.8_leave_one_out_test_s{seed}'
    meta=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    assert (meta['split'],meta['image_offset'],meta['images'],meta['calib_seed'])==('test',1000,1000,seed)
    with np.load(folder/'policy_predictions.npz') as d:
        y=d['labels']
        full=d['cls_minmax_patch_percentile_blocks7_8_9_10_11']==y
        fp32=float(np.mean(d['fp32']==y)*100)
        for omitted in range(7,12):
            blocks=[str(i) for i in range(7,12) if i!=omitted]
            key='cls_minmax_patch_percentile_blocks'+'_'.join(blocks)
            other=d[key]==y
            delta=(full.astype(int)-other.astype(int))*100
            rng=np.random.default_rng(261203+seed*10+omitted)
            boot=np.array([np.mean(delta[rng.integers(0,len(y),len(y))]) for _ in range(3000)])
            rows.append(dict(seed=seed,images=len(y),image_offset=1000,omitted_block=omitted,
                fp32_pct=fp32,full_late5_pct=100*np.mean(full),omitted_pct=100*np.mean(other),
                loss_pp=np.mean(delta),ci_low_pp=np.quantile(boot,.025),ci_high_pp=np.quantile(boot,.975),
                full_only_correct=int(np.sum(full&~other)),omitted_only_correct=int(np.sum(other&~full))))
out=root/'summary'/'augreg_late_block_leave_one_out.csv'
with out.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(out)
for r in rows: print(r['seed'],r['omitted_block'],r['full_late5_pct'],r['omitted_pct'],r['loss_pp'])
