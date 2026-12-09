"""ROC and precision-recall curves of the four seed-123 models on TUSZ test, Siena and
Helsinki (Figure 5).

Run from the repository root:
    python codes/visualization/plot_roc_pr.py
Output: paper/figures/fig_roc_pr.png
"""
import os
import sys

from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as F  # noqa: E402

plt = F.plt
MODELS = [('cnn', 'CNN', '#9a9a9a'), ('distance', 'Dist-DCRNN', '#24467a'),
          ('correlation', 'Corr-DCRNN', '#de8a2a'), ('hard', 'Functional', '#2f8f6b')]
SETS = [('test', 'TUSZ test'), ('siena', 'Siena'), ('helsinki', 'Helsinki')]


def main():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for c, (s, title) in enumerate(SETS):
        for m, _, col in MODELS:
            y, p = F.single_pred(m, s)
            fpr, tpr, _ = roc_curve(y, p)
            pr, rc, _ = precision_recall_curve(y, p)
            axes[0, c].plot(fpr, tpr, color=col, lw=1.1)
            axes[1, c].plot(rc, pr, color=col, lw=1.1)
        prev = y.mean()
        axes[0, c].plot([0, 1], [0, 1], color='#999999', lw=.6, ls=(0, (2, 2)))
        axes[1, c].axhline(prev, color='#999999', lw=.6, ls=(0, (2, 2)))
        axes[1, c].text(.97, .97, f'seizure prevalence {prev:.1%}\n(dashed line)', ha='right', va='top',
                        fontsize=5.6, color='#777777', transform=axes[1, c].transAxes)
        axes[0, c].set_title(title)
        axes[0, c].set_xlabel('False positive rate')
        axes[1, c].set_xlabel('Recall (sensitivity)')
        for r in (0, 1):
            axes[r, c].set_xlim(0, 1); axes[r, c].set_ylim(0, 1.01); axes[r, c].set_aspect('equal')
            axes[r, c].grid(color='#ececec', lw=.5)
    axes[0, 0].set_ylabel('True positive rate')
    axes[1, 0].set_ylabel('Precision')
    F.panel_label(axes[0, 0], 'a', x=-.32); F.panel_label(axes[1, 0], 'b', x=-.32)
    handles = [Line2D([], [], color=col, lw=1.6, label=lab) for _, lab, col in MODELS]
    handles.append(Line2D([], [], color='#999999', lw=.6, ls=(0, (2, 2)), label='chance'))
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(.5, -.01))
    fig.subplots_adjust(left=.09, right=.99, top=.95, bottom=.12, wspace=.35, hspace=.42)
    F.save(fig, 'fig_roc_pr')


if __name__ == '__main__':
    main()
