"""
Shared style and drawing tools for the paper figures. The figure scripts import this file.

It holds the font and line settings, the electrode layout on the head, the Yeo-7 colours,
the drawing of a graph or of electrode importance on the head, and the readers for the
saved predictions and integrated-gradients results.
"""
import json
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Wedge  # noqa: E402

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
OUT = os.path.join(P, 'paper', 'figures')
RUNS = os.path.join(P, 'runs')
INTERP = os.path.join(RUNS, 'interpretation')
BN = os.path.join(P, 'codes', 'brain_network')
GRAPHS = {
    'distance': os.path.join(P, 'codes', 'data_loading', 'electrode_graph', 'adj_mx_3d.pkl'),  # Tang et al.
    'hard': os.path.join(BN, 'adj_yeo7_hard.pkl'),                                              # functional
}
MEMBERSHIP = os.path.join(BN, 'yeo7_membership_r15.csv')
CLIP_S = 12  # clip length in seconds

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
    'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.labelsize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.titlesize': 7.5,
    'legend.fontsize': 6.5, 'axes.spines.top': False, 'axes.spines.right': False,
})

INK = '#1f1f1f'
MUTED = '#6b6b6b'
YEO = {  # colours from Yeo et al. (2011)
    'Visual': '#781286', 'Somatomotor': '#4682b4', 'Dorsal Attention': '#00760e',
    'Salience / Ventral Attention': '#c43afa', 'Limbic': '#b5c96f', 'Control': '#e69422',
    'Default': '#cd3e4e',
}
YEO_SHORT = {'Visual': 'Vis', 'Somatomotor': 'SomMot', 'Dorsal Attention': 'DorsAttn',
             'Salience / Ventral Attention': 'VentAttn', 'Limbic': 'Limbic', 'Control': 'Cont',
             'Default': 'Default'}
CH = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
      'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']  # electrode order used by the data loader

# Model: (name in paper_single_runs.json, folder with its predictions)
SINGLE = {
    'cnn': ('CNN', 'runs/cnn'),
    'distance': ('Distance DCRNN', 'runs/dist_dcrnn'),
    'correlation': ('Correlation DCRNN', 'runs/corr_dcrnn/eval'),
    'hard': ('Functional (hard blocks)', 'runs/functional_gnn'),
}
INTERP_FOLDER = {'distance': 'distance', 'hard': 'functional'}  # folders written by interpret.py
SPLIT_SHORT = {'test': 'TUSZ test', 'helsinki': 'Helsinki', 'siena': 'Siena'}


def topo_positions():
    """Flat 10-20 layout of the electrodes, nose up."""
    ring = 0.80
    ang = {'Fp1': 108, 'Fp2': 72, 'F7': 144, 'F8': 36, 'T3': 180, 'T4': 0,
           'T5': 216, 'T6': -36, 'O1': 252, 'O2': -72}
    pos = {k: (ring * np.cos(np.radians(a)), ring * np.sin(np.radians(a))) for k, a in ang.items()}
    pos.update({'Fz': (0, .40), 'Cz': (0, 0), 'Pz': (0, -.40), 'C3': (-.40, 0), 'C4': (.40, 0),
                'F3': (-.35, .43), 'F4': (.35, .43), 'P3': (-.35, -.43), 'P4': (.35, -.43)})
    return np.array([pos[c] for c in CH])


POS = topo_positions()


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f'{name}.png'), bbox_inches='tight', pad_inches=.02, dpi=300)
    plt.close(fig)
    print('wrote', os.path.join(OUT, name + '.png'))


def panel_label(ax, s, x=-.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, weight='bold', va='bottom', ha='left')


def text(ax, x, y, s, size=8, ha='center', va='center', color=INK, **kw):
    ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, zorder=10, **kw)


def head(ax, cx, cy, s, lw=0.6, color='#555555'):
    """Head outline (nose up) centred at (cx, cy) with radius s."""
    ax.add_patch(Circle((cx, cy), s, fc='white', ec=color, lw=lw, zorder=2))
    ax.add_patch(Polygon([(cx - .09 * s, cy + .995 * s), (cx, cy + 1.10 * s), (cx + .09 * s, cy + .995 * s)],
                         closed=False, fill=False, ec=color, lw=lw, zorder=2))
    for sgn in (-1, 1):
        ax.add_patch(Wedge((cx + sgn * s, cy), .08 * s, 90 if sgn > 0 else -90, -90 if sgn > 0 else 90,
                           fc='none', ec=color, lw=lw, zorder=1))


def load_adj(name):
    with open(GRAPHS[name], 'rb') as f:
        return pickle.load(f)[2]


def scalp_graph(ax, cx, cy, s, W, directed=False, node_c=None, edge_c=None, node_r=0.055,
                labels=False, lw_max=1.4, edge_alpha=0.85, label_size=4.5):
    """Draws the 19 x 19 graph W on a head. Edge width follows edge weight."""
    head(ax, cx, cy, s)
    xy = np.c_[cx + POS[:, 0] * s, cy + POS[:, 1] * s]
    A = np.array(W, dtype=float).copy()
    np.fill_diagonal(A, 0)
    wmax = A.max() if A.max() > 0 else 1
    n = len(CH)
    for i in range(n):
        for j in range(n):
            if A[i, j] <= 0 or (not directed and j <= i):
                continue
            col = edge_c(i, j) if edge_c else '#3d6b99'
            if directed:  # the correlation graph keeps the top 3 partners of each electrode, so it is directed
                ax.add_patch(FancyArrowPatch(xy[j], xy[i], arrowstyle='-|>', mutation_scale=3.2,
                                             color=col, lw=0.45, alpha=edge_alpha,
                                             connectionstyle='arc3,rad=0.18', zorder=3,
                                             shrinkA=node_r * 72 * 0.9, shrinkB=node_r * 72 * 0.9))
            else:
                ax.plot(*xy[[i, j]].T, color=col, lw=0.35 + lw_max * A[i, j] / wmax, alpha=edge_alpha,
                        zorder=3, solid_capstyle='round')
    for i in range(n):
        fc = node_c[i] if node_c is not None else '#f2a541'
        ax.add_patch(Circle(xy[i], node_r * s, fc=fc, ec='#333333', lw=0.35, zorder=4))
        if labels:
            text(ax, xy[i, 0], xy[i, 1] - node_r * s - 0.03 * s, CH[i], size=label_size,
                 va='top', color='#333333',
                 bbox=dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=.85))
    return xy


def single_json():
    """Metrics and confidence intervals from codes/training/summarize_results.py."""
    return json.load(open(os.path.join(RUNS, 'results', 'paper_single_runs.json')))


def single_pred(m, split):
    """Labels and predicted probabilities of one model on one split."""
    d = pd.read_csv(os.path.join(P, SINGLE[m][1], f'predictions_{split}.csv'))
    d = d.rename(columns={'label': 'y', 'score': 'prob'}).sort_values('clip')
    return d['y'].values, d['prob'].values


def load_interp(folder, split):
    """Integrated-gradients results of one model on one split. Electrode importance is each
    electrode's share of the total |IG| in the clip."""
    d = dict(np.load(os.path.join(INTERP, folder, f'{split}.npz'), allow_pickle=True))
    out = dict(y=d['y'], logit=d['logit'])
    out['share'] = np.abs(d['ig_elec']) / np.abs(d['ig_elec']).sum(1, keepdims=True)
    if 'edge_drop' in d:
        out['edge_drop'], out['edges'] = d['edge_drop'], d['edges']
    return out


NODE_CMAP = plt.cm.YlOrRd
EDGE_CMAP = plt.cm.RdBu_r


def scalp_values(ax, vals, vmax, edges=None, evals=None, evmax=None, labels=True, s=1.0):
    """Electrode importance as node colour, and edge occlusion as edge colour and width."""
    head(ax, 0, 0, s)
    xy = POS * s
    if edges is not None:
        for k in np.argsort(np.abs(evals)):
            i, j = edges[k]
            v = evals[k] / evmax
            ax.plot(*xy[[i, j]].T, color=EDGE_CMAP(.5 + .5 * np.clip(v, -1, 1)),
                    lw=.4 + 2.4 * min(abs(v), 1), zorder=3, solid_capstyle='round')
    for i in range(19):
        ax.add_patch(Circle(xy[i], .095 * s, fc=NODE_CMAP(min(vals[i] / vmax, 1)), ec='#333333', lw=.35, zorder=4))
        if labels:
            ax.text(*xy[i], CH[i], fontsize=3.6, ha='center', va='center', zorder=5,
                    color='white' if vals[i] / vmax > .62 else '#222222')
    ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.08, 1.20); ax.set_aspect('equal'); ax.axis('off')


def _colorbar(fig, rect, norm, cmap, label):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=fig.add_axes(rect), orientation='horizontal')
    cb.set_label(label, fontsize=6.2, labelpad=2)
    cb.ax.tick_params(labelsize=5.6, length=2)
    cb.outline.set_linewidth(.4)
    return cb


def node_colorbar(fig, rect, vmax, label):
    return _colorbar(fig, rect, Normalize(0, vmax), NODE_CMAP, label)


def edge_colorbar(fig, rect, evmax, label):
    return _colorbar(fig, rect, Normalize(-evmax, evmax), EDGE_CMAP, label)
