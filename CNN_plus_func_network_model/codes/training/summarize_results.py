"""
Main results table (Supplementary Table S1): AUROC, AUPRC, sensitivity and specificity of
the four models on TUSZ test, Siena and Helsinki.

Each model's threshold maximizes F1 on TUSZ validation and is used unchanged on every test
set. The 95% confidence intervals come from 1,000 bootstrap samples of patients (bootstrap
seed 1). The AUROC difference from the Dist-DCRNN and from the CNN is computed on the same
bootstrap samples.

Needs predictions_{dev,test,siena,helsinki}.csv in runs/cnn, runs/dist_dcrnn,
runs/corr_dcrnn/eval and runs/functional_gnn.

Run from the repository root:
    python codes/training/summarize_results.py
Output: runs/results/paper_single_runs.json
"""
import json
import os
import sys

from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import MODEL_RUNS, RUNS, at_threshold, boot_groups, ci, read, thresh_max_f1  # noqa: E402

OUT = os.path.join(RUNS, 'results')
MODELS = {  # name in the output file: folder with the predictions
    'CNN': MODEL_RUNS['CNN'],
    'Distance DCRNN': MODEL_RUNS['Dist-DCRNN'],
    'Correlation DCRNN': MODEL_RUNS['Corr-DCRNN'],
    'Functional (hard blocks)': MODEL_RUNS['Functional'],
}
SPLITS = ('dev', 'test', 'helsinki', 'siena')
REF = 'Distance DCRNN'


def main():
    preds = {m: {s: read(r, s) for s in SPLITS} for m, r in MODELS.items()}
    res = {}
    for m, run in MODELS.items():
        th = thresh_max_f1(preds[m]['dev'].y.values, preds[m]['dev'].prob.values)
        res[m] = {'run': os.path.relpath(run, os.path.dirname(RUNS))}
        for s in SPLITS:
            d, d0, dc = preds[m][s], preds[REF][s], preds['CNN'][s]
            for other in (d0, dc):
                assert d.index.equals(other.index) and (d.y.values == other.y.values).all(), (m, s)
            y, p, p0, pid = d.y.values, d.prob.values, d0.prob.values, d.patient.values.astype(str)
            pc = dc.prob.values
            b = [(roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i]),
                  roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], p0[i]),
                  roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], pc[i]))
                 for i in boot_groups(pid, seed=1) if 0 < y[i].sum() < len(i)]
            r = dict(auroc=roc_auc_score(y, p), auroc_ci=ci([x[0] for x in b]),
                     auprc=average_precision_score(y, p), auprc_ci=ci([x[1] for x in b]),
                     prevalence=float(y.mean()), threshold=th, **at_threshold(y, p, th))
            if m != REF:
                r.update(delta_vs_distance=r['auroc'] - roc_auc_score(y, p0), delta_ci=ci([x[2] for x in b]))
            if m != 'CNN':  # graph minus CNN, same bootstrap samples
                r.update(delta_vs_cnn=r['auroc'] - roc_auc_score(y, pc), delta_vs_cnn_ci=ci([x[3] for x in b]))
            res[m][s] = r
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, 'paper_single_runs.json')
    json.dump(res, open(out, 'w'), indent=1)
    for m in MODELS:
        print(m, ' | '.join(f"{s} {res[m][s]['auroc']:.3f} [{res[m][s]['auroc_ci'][0]:.3f}, {res[m][s]['auroc_ci'][1]:.3f}]"
                            f" sens {res[m][s]['sensitivity']:.3f} spec {res[m][s]['specificity']:.3f}"
                            for s in SPLITS[1:]))
    print('wrote', out)


if __name__ == '__main__':
    main()
