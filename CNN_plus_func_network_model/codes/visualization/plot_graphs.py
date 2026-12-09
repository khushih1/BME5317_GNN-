"""Graph constructions (Figure 2): the distance graph, the correlation graph of one clip,
and the functional-network graph.

Needs paper/figures/example_clip.npz (one TUSZ validation clip, used for the
correlation graph). It is not included here because TUSZ data cannot be shared.

Run from the repository root:
    python codes/visualization/plot_graphs.py
Output: paper/figures/fig_graphs.png
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as G  # noqa: E402

plt = G.plt


def main():
    clip = dict(np.load(os.path.join(G.P, 'paper', 'figures', 'example_clip.npz'), allow_pickle=True))
    m = pd.read_csv(G.MEMBERSHIP).set_index('electrode').loc[G.CH]
    dom = m['dominant'].tolist()
    ncol = [G.YEO[d] for d in dom]
    panels = [
        ('(a) Distance', G.load_adj('distance'), dict(), '36 undirected edges, all clips'),
        ('(b) Correlation (one clip)', clip['corr'], dict(directed=True), 'top-3 per electrode, directed'),
        ('(c) Functional network', G.load_adj('hard'),
         dict(node_c=ncol, edge_c=lambda i, j: G.YEO[dom[i]] if dom[i] == dom[j] else '#9a9a9a'),
         'same dominant Yeo-7 network, 34 edges'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.25))
    for ax, (t, A, kw, s) in zip(axes, panels):
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.35, 1.3); ax.set_aspect('equal'); ax.axis('off')
        G.scalp_graph(ax, 0, 0, 1, A, labels=True, node_r=.075, label_size=4.8, **kw)
        G.text(ax, 0, 1.27, t, size=8, weight='bold', va='bottom')
        G.text(ax, 0, -1.22, s, size=6.2, color=G.MUTED)
    present = [n for n in G.YEO if n in dom]
    handles = [plt.Line2D([], [], marker='o', ls='', mfc=G.YEO[n], mec='#333', mew=.35, ms=4.5,
                          label=G.YEO_SHORT[n]) for n in present]
    fig.legend(handles=handles, loc='lower center', ncol=len(present), frameon=False, fontsize=6.4,
               bbox_to_anchor=(.5, -.06), handletextpad=.2, columnspacing=1.0,
               title='dominant Yeo-7 network (c)', title_fontsize=6.4)
    fig.subplots_adjust(wspace=.02, left=0, right=1, top=1, bottom=.04)
    G.save(fig, 'fig_graphs')


if __name__ == '__main__':
    main()
