"""Confusion matrices of the four seed-123 models (Supplementary Figure S2), at each
model's threshold from TUSZ validation. Rows are normalized by the true class.

Run from the repository root:
    python codes/visualization/plot_confusion.py
Output: paper/figures/fig_confusion.png
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as F  # noqa: E402

plt, A = F.plt, F
MODELS = [('cnn', 'CNN', '#6f6f6f'), ('distance', 'Dist-DCRNN', '#24467a'),
          ('correlation', 'Corr-DCRNN', '#de8a2a'), ('hard', 'Functional', '#2f8f6b')]
SETS = [('test', 'TUSZ test'), ('siena', 'Siena'), ('helsinki', 'Helsinki')]


def main():
    J = F.single_json()
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.6))
    for c, (m, lab, col) in enumerate(MODELS):
        d0 = J[F.SINGLE[m][0]]
        for r, (s, slab) in enumerate(SETS):
            ax = axes[r, c]
            y, p = F.single_pred(m, s)
            yh = p > d0[s]['threshold']
            cm = np.array([[np.sum((y == 0) & ~yh), np.sum((y == 0) & yh)],
                           [np.sum((y == 1) & ~yh), np.sum((y == 1) & yh)]])
            assert abs(cm[1, 1] / cm[1].sum() - d0[s]['sensitivity']) < 1e-9
            assert abs(cm[0, 0] / cm[0].sum() - d0[s]['specificity']) < 1e-9
            frac = cm / cm.sum(1, keepdims=True)
            ax.imshow(frac, cmap=plt.cm.Blues, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    dark = frac[i, j] > .55
                    ax.text(j, i - .1, f'{frac[i, j]:.1%}', ha='center', va='center', fontsize=6.8,
                            color='white' if dark else '#1f1f1f', weight='bold')
                    ax.text(j, i + .2, f'n = {cm[i, j]:,}', ha='center', va='center', fontsize=5.2,
                            color='white' if dark else '#444444')
            fa_h = cm[0, 1] / (cm[0].sum() * F.CLIP_S / 3600)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(['non-seizure', 'seizure'] if r == 2 else ['', ''], fontsize=6)
            ax.set_yticklabels(['non-seizure', 'seizure'] if c == 0 else ['', ''], fontsize=6)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(.4); sp.set_color('#999999')
            if r == 0:
                ax.text(.5, 1.06, lab, transform=ax.transAxes, ha='center', va='bottom',
                        fontsize=7.5, weight='bold', color=col)
            if c == 0:
                ax.set_ylabel(f'{slab}\ntrue class', fontsize=6.8)
            if r == 2:
                ax.set_xlabel('predicted class', fontsize=6.4, labelpad=3)
            print(f'{lab:11s}{slab:10s} TN {cm[0,0]:6d} FP {cm[0,1]:5d} FN {cm[1,0]:5d} TP {cm[1,1]:5d}  FA/h {fa_h:.1f}')
    fig.subplots_adjust(left=.11, right=.99, top=.93, bottom=.07, wspace=.08, hspace=.12)
    F.save(fig, 'fig_confusion')


if __name__ == '__main__':
    main()
