"""
Shared tools for the result tables and analyses.

Every model folder in runs/ holds one prediction file per dataset,
predictions_{dev,test,siena,helsinki}.csv, with the columns clip, patient, y and prob.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
RUNS = os.path.join(PROJECT, 'runs')
MODEL_RUNS = {  # model: folder with its prediction files
    'CNN': os.path.join(RUNS, 'cnn'),
    'Dist-DCRNN': os.path.join(RUNS, 'dist_dcrnn'),
    'Corr-DCRNN': os.path.join(RUNS, 'corr_dcrnn', 'eval'),
    'Functional': os.path.join(RUNS, 'functional_gnn'),
}
N_BOOT = 1000


def read(run, split):
    """Predictions of one model on one dataset, sorted by clip."""
    d = pd.read_csv(os.path.join(run, f'predictions_{split}.csv'))
    d = d.rename(columns={'label': 'y', 'score': 'prob'})  # the CNN files use label and score
    return d.set_index('clip').sort_index()


def thresh_max_f1(y, p):
    """Threshold that maximizes F1 (as Tang's utils.thresh_max_f1)."""
    pr, rc, th = precision_recall_curve(y, p)
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1])
    ok = ~np.isnan(f1)
    return float(th[ok][np.argmax(f1[ok])])


def at_threshold(y, p, t):
    """Sensitivity, specificity and F1 when clips with probability above t are called seizure."""
    yp = p > t
    tp, fp = int((yp & (y == 1)).sum()), int((yp & (y == 0)).sum())
    fn, tn = int((~yp & (y == 1)).sum()), int((~yp & (y == 0)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return dict(sensitivity=sens, specificity=spec, f1=2 * prec * sens / (prec + sens) if prec + sens else 0.0)


def boot_groups(patients, seed=0):
    """Clip indices of N_BOOT bootstrap samples. Patients are resampled with replacement,
    so all clips of a patient stay together."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(patients == q) for q in np.unique(patients)]
    for _ in range(N_BOOT):
        yield np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])


def ci(vals):
    """95% percentile interval."""
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def auroc_or_nan(y, p):
    """AUROC, or NaN when only one class is present."""
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
