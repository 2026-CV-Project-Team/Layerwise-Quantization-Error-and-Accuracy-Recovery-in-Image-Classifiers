from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
checks=['99','99.5','99.8','99.9','99.95','99.99','99.999']
fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
for ax,bit in zip(axes,(5,6)):
    for seed in (0,1):
        scores=[]
        for pct in checks:
            prefix='augreg_w5_range_rank' if bit==5 else 'augreg_range_rank'
            path=root/'extended'/f'{prefix}_s{seed}_p{pct}'/'policy_summary.csv'
            rows=list(csv.DictReader(path.open(encoding='utf-8')))
            score=next(float(r['top1_pct']) for r in rows if r['condition']=='cls_minmax_patch_percentile_all')
            scores.append(score)
        ax.plot(checks,scores,marker='o',linewidth=1.8,label=f'calib seed {seed}')
    ax.axhline(77.5,color='gray',linestyle='--',linewidth=1,label='FP32')
    ax.set_title(f'ViT-Tiny AugReg W{bit}A{bit}')
    ax.set_xlabel('Patch calibration percentile')
    ax.grid(alpha=.25)
    ax.tick_params(axis='x',rotation=40)
    ax.set_ylim(0,85)
axes[0].set_ylabel('Top-1 on rank first 1,000 images (%)')
axes[1].legend(frameon=False,loc='upper right')
out=root/'summary'/'fig_augreg_percentile_curve.png'
fig.savefig(out,dpi=170)
print(out)
