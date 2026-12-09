"""
Adds 95% confidence intervals for sensitivity and specificity (Supplementary Table S2).

Uses the same predictions, thresholds and bootstrap (1,000 patient resamples, bootstrap
seed 1) as summarize_results.py.

Run from the repository root, after summarize_results.py:
    python codes/training/sens_spec_ci.py
Output: runs/results/paper_single_runs_sens_spec_ci.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import boot_groups, ci, read, thresh_max_f1  # noqa: E402
from summarize_results import MODELS, OUT  # noqa: E402


def main():
    res = {}
    for m, run in MODELS.items():
        dev = read(run, 'dev')
        th = thresh_max_f1(dev.y.values, dev.prob.values)
        res[m] = {}
        for s in ('test', 'helsinki', 'siena'):
            d = read(run, s)
            y, yhat, pid = d.y.values, d.prob.values > th, d.patient.values.astype(str)
            sens, spec = [], []
            for i in boot_groups(pid, seed=1):
                if 0 < y[i].sum() < len(i):
                    sens.append(yhat[i][y[i] == 1].mean()); spec.append(1 - yhat[i][y[i] == 0].mean())
            res[m][s] = dict(sensitivity=float(yhat[y == 1].mean()), sensitivity_ci=ci(sens),
                             specificity=float(1 - yhat[y == 0].mean()), specificity_ci=ci(spec), threshold=float(th))
            print(f"{m:26s} {s:9s} sens {res[m][s]['sensitivity']:.3f} {np.round(res[m][s]['sensitivity_ci'], 3)}"
                  f"  spec {res[m][s]['specificity']:.3f} {np.round(res[m][s]['specificity_ci'], 3)}")
    out = os.path.join(OUT, 'paper_single_runs_sens_spec_ci.json')
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
