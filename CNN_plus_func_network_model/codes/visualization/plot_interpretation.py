"""
Interpretation figure (Figure 6): average electrode and edge importance of the Dist-DCRNN
and the functional GNN, on seizure and non-seizure clips of each test set.

Node colour is the electrode's average share of the absolute integrated-gradients
attribution. Edge colour is the average drop in the seizure logit when the edge is
removed, scaled to each model's largest value.

Run from the repository root, after codes/interpretability/interpret.py:
    python codes/visualization/plot_interpretation.py
Output: paper/figures/fig_interpretation.png
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as F  # noqa: E402

plt, A = F.plt, F
MODELS = [('distance', 'Dist-DCRNN'), ('hard', 'Functional')]
SPLITS = ['test', 'siena', 'helsinki']


def main_wide():
    """Same maps laid out horizontally: rows = seizure / non-seizure, columns = Dist-DCRNN on the three
    datasets, then the functional GNN on the three datasets. Writes
    paper/figures/fig_interpretation.png"""
    node, edge, n, R = {}, {}, {}, {}
    for m, _ in MODELS:
        for s in SPLITS:
            r = R[(m, s)] = F.load_interp(F.INTERP_FOLDER[m], s)
            for c in (1, 0):
                k = r['y'] == c
                node[(m, s, c)] = r['share'][k].mean(0)
                edge[(m, s, c)] = r['edge_drop'][k].mean(0)
                n[(m, s, c)] = int(k.sum())
    vmax = max(v.max() for v in node.values())
    evmax = {m: max(np.abs(v).max() for (mm, s, c), v in edge.items() if mm == m) for m, _ in MODELS}

    fig = plt.figure(figsize=(9.6, 4.0))
    gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, .12, 1, 1, 1], left=.045, right=.998, top=.86,
                          bottom=.2, wspace=.02, hspace=.12)
    for mi, (m, mlab) in enumerate(MODELS):
        for ci, s in enumerate(SPLITS):
            col = ci + 4 * mi
            for ri, c in enumerate((1, 0)):
                ax = fig.add_subplot(gs[ri, col])
                F.scalp_values(ax, node[(m, s, c)], vmax, R[(m, s)]['edges'], edge[(m, s, c)], evmax[m])
                ax.text(0, -1.10, f'{n[(m, s, c)]:,} clips', ha='center', va='top', fontsize=5.6, color=A.MUTED)
                if ri == 0:
                    ax.set_title(F.SPLIT_SHORT[s], fontsize=7, weight='bold', pad=2)
                if col == 0:
                    ax.text(-1.30, 0, 'Seizure' if c else 'Non-seizure', rotation=90, ha='center',
                            va='center', fontsize=7.5, weight='bold')
        x0 = .045 + (.998 - .045) * (1.5 + 3.12 * mi) / 6.12
        fig.text(x0, .955, mlab, ha='center', va='center', fontsize=8.5, weight='bold')
        fig.add_artist(plt.Line2D([x0 - .2, x0 + .2], [.925, .925], color='#999999', lw=.6,
                                  transform=fig.transFigure))
    F.node_colorbar(fig, [.12, .075, .3, .022], vmax, 'mean electrode importance (share of |IG|)')
    cb = F.edge_colorbar(fig, [.6, .075, .3, .022], 1.0,
                         "mean link occlusion: drop in seizure logit, scaled to each model's max "
                         f"(Dist {evmax['distance']:.2f}, Functional {evmax['hard']:.2f})")
    cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(['−max', '0', '+max'])
    F.save(fig, 'fig_interpretation')


if __name__ == '__main__':
    main_wide()
