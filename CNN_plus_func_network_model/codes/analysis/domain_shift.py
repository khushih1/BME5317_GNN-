"""Compares the model inputs across datasets (Supplementary Figure S4).

For TUSZ train, TUSZ test, Siena and Helsinki, 600 random clips per class are loaded
(seed 123). Every dataset uses the TUSZ training normalization, as the models do.
The script then averages:
  - the spectrum of non-seizure clips,
  - the seizure spectrum minus the non-seizure spectrum, which shows what a seizure
    looks like to the models,
  - the non-seizure amplitude of each electrode.
No trained model is used here.

Run from the repository root:
    python codes/analysis/domain_shift.py
Output: runs/analysis/domain_shift.png and runs/analysis/domain_shift.csv
"""
import os
import sys

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(P, 'codes', 'data_loading'))
from tang_dataloader import INCLUDED_CHANNELS, load_dataset_detection  # noqa: E402

SPLITS = {'train': 'TUSZ train', 'test': 'TUSZ test', 'helsinki': 'Helsinki', 'siena': 'Siena'}
N = 600


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = os.path.join(P, 'runs', 'analysis'); os.makedirs(out, exist_ok=True)
    res, rows = {}, []
    for s in SPLITS:
        _, ds, _ = load_dataset_detection(train_batch_size=40, input_type='fft', splits=(s,), augmentation=False,
                                          graph_type=None, num_workers=0, seed=123)
        ds = ds[s]; y = np.array(ds.targets()); rng = np.random.default_rng(123)
        for c in (0, 1):
            idx = rng.choice(np.flatnonzero(y == c), size=min(N, (y == c).sum()), replace=False)
            x = np.stack([ds[int(i)][0].numpy() for i in idx])          # (n, 12, 19, 100)
            res[(s, c)] = dict(spec=x.mean((0, 1, 2)), elec=x.mean((0, 1, 3)), sd=x.std((1, 2, 3)).mean())
            rows.append(dict(dataset=s, cls=c, n=len(idx), mean_level=float(x.mean()), mean_within_clip_sd=float(res[(s, c)]['sd'])))
    pd.DataFrame(rows).to_csv(os.path.join(out, 'domain_shift.csv'), index=False)
    f = np.arange(100)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    cols = {'train': '#444444', 'test': '#1f6fb4', 'helsinki': '#c0392b', 'siena': '#2a9d5c'}
    for s, lab in SPLITS.items():
        ax[0].plot(f[1:], res[(s, 0)]['spec'][1:], color=cols[s], label=lab)
        ax[1].plot(f[1:], res[(s, 1)]['spec'][1:] - res[(s, 0)]['spec'][1:], color=cols[s], label=lab)
        ax[2].plot(range(19), res[(s, 0)]['elec'], 'o-', color=cols[s], label=lab, ms=3)
    ax[0].set(xlabel='frequency (Hz)', ylabel='mean z-scored log-amplitude', title='Non-seizure spectrum')
    ax[1].axhline(0, color='k', lw=.6)
    ax[1].set(xlabel='frequency (Hz)', ylabel='seizure - non-seizure', title='What changes during a seizure')
    ax[2].set_xticks(range(19)); ax[2].set_xticklabels([c.split(' ')[-1] for c in INCLUDED_CHANNELS], rotation=90, fontsize=7)
    ax[2].set(ylabel='mean z-scored log-amplitude', title='Non-seizure level per electrode')
    for a in ax:
        a.spines[['top', 'right']].set_visible(False); a.grid(alpha=.25)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f'Input distribution shift (TUSZ-train scaler for all datasets; {N} clips per class and dataset)', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'domain_shift.png'), dpi=170)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
