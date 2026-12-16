from pathlib import Path
import json,csv
root=Path(__file__).resolve().parents[1]
rows=[]
for seed in (0,1):
    d=json.loads((root/'extended'/f'augreg_w6_p99.8_token_groups_test_s{seed}'/'run.json').read_text(encoding='utf-8'))
    assert d['percentile']==99.8 and d['calib_seed']==seed
    for i in range(7,12):
        block=f'block{i}'
        cls,patch=d['group_ranges_cls_patch'][block]
        robust=d['patch_percentile_ranges'][block]
        c=cls[1]-cls[0]
        shared=max(cls[1],patch[1])-min(cls[0],patch[0])
        r=robust[1]-robust[0]
        rows.append(dict(seed=seed,block=block,shared_width=shared,cls_width=c,patch_percentile_width=r,
            shared_to_cls_step_ratio=shared/c,shared_to_patch_step_ratio=shared/r))
out=root/'summary'/'augreg_late_range_widths.csv'
with out.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(out)
for x in rows:print(x['seed'],x['block'],round(x['shared_to_cls_step_ratio'],1),round(x['shared_to_patch_step_ratio'],1))
