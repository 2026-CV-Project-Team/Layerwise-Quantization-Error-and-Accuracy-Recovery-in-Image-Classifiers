from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent
frame = pd.read_csv(root / 'rounding_model_heldout_accuracy.csv')
frame = frame[frame.percentile == 99.8]
models = [('augreg', 'ViT-Tiny AugReg'), ('deit3', 'DeiT-III Small')]
modes = [('round', 'Round'), ('floor', 'Floor'), ('trunc_zero', 'Truncate toward zero')]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True, layout='constrained')
for ax, (model, title) in zip(axes, models):
    part = frame[frame.model == model]
    for seed, color, marker in ((0, '#1565c0', 'o'), (1, '#ef6c00', 's')):
        sub = part[part.seed == seed].set_index('rounding').loc[[m[0] for m in modes]]
        ax.plot(range(3), sub.corrected_pct, marker=marker, linewidth=2, markersize=7,
                color=color, label=f'calibration seed {seed}')
    ax.axhline(part.fp32_pct.iloc[0], color='#666666', linestyle=':', linewidth=1.5,
               label=f'FP32 {part.fp32_pct.iloc[0]:.1f}%')
    ax.set_title(title)
    ax.set_xticks(range(3), [m[1] for m in modes], rotation=10)
    ax.set_ylim(0, 85)
    ax.grid(axis='y', alpha=.25)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
axes[0].set_ylabel('ImageNet test Top-1 accuracy (%)')
fig.suptitle('W6, fixed patch p99.8, CLS min-max + patch range; same 2,000 test images', fontsize=11)
out = root / 'fig_rounding_model_heldout.png'
fig.savefig(out, dpi=180)
plt.close(fig)
print(out)
