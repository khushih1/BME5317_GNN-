"""
Training curves (Supplementary Figure S1): training and validation loss, and validation
AUROC, for each epoch. The marked point is the kept checkpoint (best validation AUROC).

Reads the training history of each model:
    CNN          runs/cnn/history.csv
    Dist-DCRNN   runs/dist_dcrnn/history.csv
    Corr-DCRNN   runs/corr_dcrnn/metrics_training.csv
    Functional   runs/functional_gnn/history.csv

Run from the repository root:
    python codes/visualization/plot_training_curves.py
Output: paper/figures/fig_training_curves.png
"""
import os
import sys

import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as F  # noqa: E402

plt = F.plt
R = F.RUNS

# paper palette (CVD-checked): CNN, Dist, Corr, Functional
RUNS = [
    ('CNN', '#8c8c8c', os.path.join(R, 'cnn', 'history.csv'), 'no early stop'),
    ('Dist-DCRNN', '#24467a', os.path.join(R, 'dist_dcrnn', 'history.csv'), 'plateau rule'),
    ('Corr-DCRNN', '#de8a2a', os.path.join(R, 'corr_dcrnn', 'metrics_training.csv'), 'no early stop'),
    ('Functional', '#2f8f6b', os.path.join(R, 'functional_gnn', 'history.csv'), 'plateau rule'),
]


def load(path):
    h = pd.read_csv(path)
    ren = {'train_bce': 'train_loss', 'dev_bce': 'dev_loss', 'epoch_dev_bce': 'dev_loss'}
    return h.rename(columns={k: v for k, v in ren.items() if k in h.columns})


def fig_training_curves_standard():
    """Same data, conventional colouring: training = blue, validation = orange, in every panel."""
    runs = [r for r in RUNS if os.path.exists(r[2])]
    n = len(runs)
    fig, axes = plt.subplots(2, n, figsize=(1.8 * n + .3, 3.3), sharey='row', squeeze=False)
    for c, (lab, _, path, rule) in enumerate(runs):
        h = load(path)
        b = h.dev_auroc.idxmax()
        axes[0, c].plot(h.epoch, h.train_loss, color=TRAIN_C, lw=1.2)
        axes[0, c].plot(h.epoch, h.dev_loss, color=VAL_C, lw=1.0)
        axes[1, c].plot(h.epoch, h.dev_auroc, color=VAL_C, lw=1.2)
        for r in (0, 1):
            axes[r, c].axvline(h.epoch[b], color='#444444', lw=.7, ls=(0, (3, 2)), zorder=1)
            axes[r, c].grid(color='#ececec', lw=.5)
        axes[1, c].scatter(h.epoch[b], h.dev_auroc[b], s=16, color=VAL_C, edgecolor='#222222', lw=.5, zorder=3)
        axes[1, c].annotate(f'epoch {int(h.epoch[b])}: {h.dev_auroc[b]:.3f}', (h.epoch[b], h.dev_auroc[b]),
                            xytext=(4, 6), textcoords='offset points', fontsize=5.6, color='#333333',
                            va='bottom', bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.9))
        axes[0, c].set_title(lab)
        axes[1, c].set_xlabel('Epoch')
        axes[1, c].text(.97, .04, f'{int(h.epoch.max())} epochs run\n{rule}', transform=axes[1, c].transAxes,
                        ha='right', va='bottom', fontsize=5.4, color='#777777', zorder=5,
                        bbox=dict(boxstyle='round,pad=.2', fc='white', ec='none'))
    axes[0, 0].set_ylabel('BCE loss')
    axes[1, 0].set_ylabel('Validation AUROC')
    axes[0, 0].set_ylim(0, .95); axes[1, 0].set_ylim(.74, .915)
    handles = [Line2D([], [], color=TRAIN_C, lw=1.4, label='training'),
               Line2D([], [], color=VAL_C, lw=1.4, label='validation'),
               Line2D([], [], color='#444444', lw=.7, ls=(0, (3, 2)), label='kept checkpoint (best validation AUROC)')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.01), fontsize=6.5)
    fig.subplots_adjust(left=.1, right=.99, top=.92, bottom=.2, wspace=.1, hspace=.3)
    F.save(fig, 'fig_training_curves')


if __name__ == '__main__':
    fig_training_curves_standard()
