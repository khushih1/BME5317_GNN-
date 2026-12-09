"""
Performance figures for the four models. All error bars are 95% patient-bootstrap
confidence intervals.
    Figure 3: AUROC and AUPRC on each test set
    Figure 4: sensitivity and specificity on each test set, at the validation threshold
The model colours were checked for colour-vision deficiency, and each model also has
its own marker.

Run from the repository root, after codes/training/summarize_results.py and
codes/training/sens_spec_ci.py:
    python codes/visualization/plot_performance.py
Output: paper/figures/fig_performance_auroc_auprc.png and fig_performance_sens_spec.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(P, 'paper', 'figures')
D = json.load(open(os.path.join(P, 'runs', 'results', 'paper_single_runs.json')))

MODELS = [  # key, label, colour, marker, hatch
    ('CNN', 'CNN', '#b3b3b3', 'o', ''),
    ('Distance DCRNN', 'Dist-DCRNN', '#24467a', 's', '//'),
    ('Correlation DCRNN', 'Corr-DCRNN', '#de8a2a', '^', '\\\\'),
    ('Functional (hard blocks)', 'Functional', '#2f8f6b', 'D', 'xx'),
]
SETS = [('test', 'TUSZ test'), ('siena', 'Siena'), ('helsinki', 'Helsinki')]
INK, MUTED, GRID = '#222222', '#6b6b6b', '#e6e6e6'

plt.rcParams.update({
    'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5, 'axes.linewidth': .6, 'axes.edgecolor': '#555555', 'axes.labelcolor': INK,
    'xtick.color': '#555555', 'ytick.color': '#555555', 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 300, 'font.family': 'sans-serif'})


def get(m, s, k):
    return D[m][s][k]


def ci(m, s, k):
    lo, hi = D[m][s][k + '_ci']
    v = D[m][s][k]
    return v, v - lo, hi - v


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, lw=.6, zorder=0)
    ax.set_axisbelow(True)


def legend(fig, y=1.0, ncol=4):
    from matplotlib.patches import Patch
    h = [Patch(fc=c, ec='white', hatch=hh, label=lab) for _, lab, c, _, hh in MODELS]
    fig.legend(handles=h, loc='upper center', ncol=ncol, frameon=False, bbox_to_anchor=(.5, y),
               handlelength=1.4, columnspacing=1.2)


def marker_legend(fig, y=1.0):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=mk, ls='', ms=5, mec='white', mew=.6, label=lab)
         for _, lab, c, mk, _ in MODELS]
    fig.legend(handles=h, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(.5, y), columnspacing=1.2)


def panel(ax, s):
    ax.text(-.13, 1.04, s, transform=ax.transAxes, fontsize=8, weight='bold', va='bottom')


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, name + '.png')
    fig.savefig(f, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', f)


def opt_b():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    off = np.linspace(.27, -.27, len(MODELS))
    y = np.arange(len(SETS))[::-1]
    for ax, k, title, lab in ((axes[0], 'auroc', 'AUROC', 'a'), (axes[1], 'auprc', 'AUPRC', 'b')):
        for j, (m, _, c, mk, _) in enumerate(MODELS):
            v = np.array([ci(m, s, k) for s, _ in SETS])
            ax.errorbar(v[:, 0], y + off[j], xerr=v[:, 1:].T, fmt=mk, color=c, ms=4.5, mec='white', mew=.5,
                        elinewidth=1.1, capsize=0, zorder=3)
        for i in range(len(SETS) - 1):
            ax.axhline(i + .5, color=GRID, lw=.6, zorder=0)
        if k == 'auroc':
            ax.axvline(.5, color=MUTED, lw=.6, ls=(0, (2, 2)))
            ax.set_xlim(.45, 1.0)
        else:
            for i, (s, _) in enumerate(SETS):
                p = get('CNN', s, 'prevalence')
                ax.plot([p, p], [y[i] - .42, y[i] + .42], color=INK, lw=.7, ls=(0, (2, 2)))
            ax.set_xlim(0, .75)
            ax.text(get('CNN', 'test', 'prevalence') + .01, y[0] + .44, 'prevalence', fontsize=5.6, color=MUTED, va='bottom')
        ax.set_yticks(y); ax.set_yticklabels([l for _, l in SETS])
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel(f'{title} (95% CI)'); ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True)
        panel(ax, lab)
    marker_legend(fig, 1.05)
    fig.tight_layout(w_pad=2)
    save(fig, 'fig_performance_auroc_auprc')


def opt_f():
    SS = json.load(open(os.path.join(P, 'runs', 'results', 'paper_single_runs_sens_spec_ci.json')))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    off = np.linspace(.27, -.27, len(MODELS))
    y = np.arange(len(SETS))[::-1]
    for ax, k, title, lab, lim in ((axes[0], 'sensitivity', 'Sensitivity', 'a', (0, .7)),
                                   (axes[1], 'specificity', 'Specificity', 'b', (.9, 1.004))):
        for j, (m, _, c, mk, _) in enumerate(MODELS):
            v = np.array([[SS[m][s][k], SS[m][s][k] - SS[m][s][k + '_ci'][0], SS[m][s][k + '_ci'][1] - SS[m][s][k]]
                          for s, _ in SETS])
            ax.errorbar(v[:, 0], y + off[j], xerr=v[:, 1:].T, fmt=mk, color=c, ms=4.5, mec='white', mew=.5,
                        elinewidth=1.1, capsize=0, zorder=3)
        for i in range(len(SETS) - 1):
            ax.axhline(i + .5, color=GRID, lw=.6, zorder=0)
        ax.set_xlim(*lim)
        if k == 'specificity':
            ax.set_xticks(np.arange(.90, 1.001, .02)); ax.spines['bottom'].set_bounds(.9, 1.0)
        ax.set_yticks(y); ax.set_yticklabels([l for _, l in SETS]); ax.tick_params(axis='y', length=0)
        ax.set_xlabel(f'{title} (95% CI)'); ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True)
        panel(ax, lab)
    marker_legend(fig, 1.05)
    fig.tight_layout(w_pad=2)
    save(fig, 'fig_performance_sens_spec')


if __name__ == '__main__':
    opt_b()
    opt_f()
