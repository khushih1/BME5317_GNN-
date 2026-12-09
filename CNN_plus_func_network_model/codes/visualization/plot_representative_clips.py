"""Representative seizure and non-seizure clips (Supplementary Figure S3).

For each model and dataset, the seizure clip with the highest predicted probability and
the non-seizure clip with the lowest are shown. Node colour is the electrode's share of
the absolute integrated-gradients attribution. Edge colour is the drop in the seizure
logit when the edge is removed, scaled to each model's largest value.

Run from the repository root, after codes/interpretability/interpret.py:
    python codes/visualization/plot_representative_clips.py
Output: paper/figures/fig_representative_clips.png
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as F  # noqa: E402

plt, A = F.plt, F
MODELS = [('distance', 'Dist-DCRNN'), ('hard', 'Functional')]
SPLITS = ['test', 'siena', 'helsinki']


def main():
    R, pick = {}, {}
    for m, _ in MODELS:
        for s in SPLITS:
            r = R[(m, s)] = F.load_interp(F.INTERP_FOLDER[m], s)
            for c in (1, 0):
                pool = np.flatnonzero(r['y'] == c)
                pick[(m, s, c)] = pool[np.argmax(r['logit'][pool])] if c else pool[np.argmin(r['logit'][pool])]
    vmax = max(R[(m, s)]['share'][k].max() for (m, s, c), k in pick.items())
    evmax = {m: max(np.abs(R[(m, s)]['edge_drop'][k]).max() for (mm, s, c), k in pick.items() if mm == m)
             for m, _ in MODELS}

    fig = plt.figure(figsize=(5.4, 8.2))
    gs = fig.add_gridspec(4, 3, left=.11, right=.995, top=.955, bottom=.1, wspace=.02, hspace=.2)
    row = 0
    for m, mlab in MODELS:
        for c in (1, 0):
            for ci, s in enumerate(SPLITS):
                ax = fig.add_subplot(gs[row, ci])
                k = pick[(m, s, c)]
                r = R[(m, s)]
                F.scalp_values(ax, r['share'][k], vmax, r['edges'], r['edge_drop'][k], evmax[m])
                p = 1 / (1 + np.exp(-r['logit'][k]))
                ax.text(0, -1.10, f'P(seizure) = {p:.2f}', ha='center', va='top', fontsize=6, color=A.MUTED)
                if row == 0:
                    ax.set_title(F.SPLIT_SHORT[s], fontsize=7.5, weight='bold', pad=2)
                if ci == 0:
                    ax.text(-1.42, 0, mlab, rotation=90, ha='center', va='center', fontsize=7.5, weight='bold')
                    ax.text(-1.24, 0, 'seizure' if c else 'non-seizure', rotation=90, ha='center', va='center',
                            fontsize=6.6, color=A.MUTED)
            row += 1
        if m == 'distance':
            fig.add_artist(plt.Line2D([.06, .99], [.528, .528], color='#cccccc', lw=.6, transform=fig.transFigure))
    F.node_colorbar(fig, [.12, .045, .33, .012], vmax, 'electrode importance (share of |IG|)')
    cb = F.edge_colorbar(fig, [.60, .045, .33, .012], 1.0,
                         "link occlusion: drop in seizure logit,\nscaled to each model's max "
                         f"(Dist {evmax['distance']:.2f}, Functional {evmax['hard']:.2f})")
    cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(['−max', '0', '+max'])
    F.save(fig, 'fig_representative_clips')
    for (m, s, c), k in sorted(pick.items()):
        r = R[(m, s)]
        top = np.argsort(r['share'][k])[::-1][:3]
        print(m, s, 'sz' if c else 'non', 'P=%.2f' % (1 / (1 + np.exp(-r['logit'][k]))),
              ' '.join(f'{A.CH[i]} {r["share"][k][i]:.2f}' for i in top), 'max share %.2f' % r['share'][k].max())


if __name__ == '__main__':
    main()
