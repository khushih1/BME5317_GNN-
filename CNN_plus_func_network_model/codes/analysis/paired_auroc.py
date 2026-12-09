"""
Paired test of the AUROC difference between two models.

Patients are resampled with replacement 1,000 times (bootstrap seed 1). Both models are
scored on the same resampled clips, so the difference is paired. A difference is
significant when its 95% confidence interval does not include 0 (marked with *).

Run from the repository root:
    python codes/analysis/paired_auroc.py
The table is printed to the screen.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'training'))
from metrics import MODEL_RUNS, read  # noqa: E402

PAIRS = [('Functional', 'Dist-DCRNN'), ('Functional', 'Corr-DCRNN'), ('Functional', 'CNN'),
         ('Dist-DCRNN', 'CNN'), ('Corr-DCRNN', 'CNN')]


def main():
    for split in ['test', 'siena', 'helsinki']:
        P = {m: read(r, split) for m, r in MODEL_RUNS.items()}
        for m in P:
            assert P[m].index.equals(P['CNN'].index), (m, split)  # same clips in the same order
        y, pat = P['CNN'].y.values, P['CNN'].patient.values
        patients = np.unique(pat)
        clips = {q: np.flatnonzero(pat == q) for q in patients}
        rng = np.random.default_rng(1)
        B = []
        for _ in range(1000):
            ix = np.concatenate([clips[q] for q in rng.choice(patients, len(patients))])
            if y[ix].min() == y[ix].max():  # skip samples with only one class
                continue
            B.append({m: roc_auc_score(y[ix], P[m].prob.values[ix]) for m in P})
        B = pd.DataFrame(B)
        for a, b in PAIRS:
            d = B[a] - B[b]
            lo, hi = d.quantile(.025), d.quantile(.975)
            diff = roc_auc_score(y, P[a].prob) - roc_auc_score(y, P[b].prob)
            print(f'{split:9s} {a} - {b}: {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]', '*' if lo > 0 or hi < 0 else '')


if __name__ == '__main__':
    main()
