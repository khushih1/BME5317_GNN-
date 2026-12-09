"""Evaluates the trained CNN (from train_cnn.py) on the validation and test sets.
Run it once, after all choices have been made on TUSZ validation.

    python codes/training/evaluate_cnn.py --run_dir runs/cnn

For each dataset:
  - AUROC (primary metric) and AUPRC.
  - Sensitivity, specificity, precision and F1 at one threshold. The threshold maximizes
    F1 on TUSZ validation and is then used unchanged on every test set.
  - 95% confidence intervals from 1,000 bootstrap resamples of patients. Clips from the
    same patient are correlated, so resampling clips would make the intervals too narrow.

Output, in the run folder: predictions_<split>.csv (clip, patient, label, score) and
metrics.json.
"""
import argparse
import csv
import json
import os
import sys
from argparse import Namespace

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_cnn import PROJECT_DIR, build_model, get_device, load_loaders, run_epoch_eval  # noqa: E402
from tang_dataloader import patient_id  # noqa: E402


def thresh_max_f1(y_true, y_prob):
    """Tang's utils.thresh_max_f1: threshold on the precision-recall curve maximizing F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1])
    ok = ~np.isnan(f1)
    return float(thresholds[ok][np.argmax(f1[ok])])


def threshold_metrics(y_true, y_prob, thresh):
    y_pred = (y_prob > thresh).astype(int)              # Tang: y_prob > best_thresh
    tp = int(((y_pred == 1) & (y_true == 1)).sum()); fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum()); fn = int(((y_pred == 0) & (y_true == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float('nan')
    spec = tn / (tn + fp) if tn + fp else float('nan')
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return dict(sensitivity=sens, specificity=spec, precision=prec, f1=f1)


def all_metrics(y_true, y_prob, thresh):
    return dict(auroc=roc_auc_score(y_true, y_prob), auprc=average_precision_score(y_true, y_prob),
                **threshold_metrics(y_true, y_prob, thresh))


def patient_bootstrap(y_true, y_prob, patients, thresh, n_boot=1000, seed=0):
    """95% percentile CIs for every metric, resampling patients with replacement."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(patients == p) for p in np.unique(patients)]
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y_true[idx].min() == y_true[idx].max():      # skip resamples with only one class
            continue
        draws.append(all_metrics(y_true[idx], y_prob[idx], thresh))
    cis = {k + '_95ci': [float(np.nanpercentile([d[k] for d in draws], q)) for q in (2.5, 97.5)] for k in draws[0]}
    return cis, len(draws)


def load_run_args(run_dir):
    args = Namespace(**json.load(open(os.path.join(run_dir, 'args.json'))))
    if not hasattr(args, 'graph_kwargs'):               # runs made with an older version of train_cnn.py
        args.graph_kwargs = args.graph if isinstance(args.graph, dict) else dict(graph_type=None)
        args.graph = 'none' if args.graph_kwargs.get('graph_type') is None else args.graph
    return args


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--splits', nargs='+', default=['dev', 'test', 'helsinki', 'siena'])
    p.add_argument('--n_boot', type=int, default=1000)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--max_batches', type=int, default=None, help='quick test only')
    a = p.parse_args()
    run_dir = a.run_dir if os.path.isabs(a.run_dir) else os.path.join(PROJECT_DIR, a.run_dir)
    args = load_run_args(run_dir)
    ckpt = torch.load(os.path.join(run_dir, 'best.pt'), map_location='cpu')

    device = get_device()
    model = build_model(args, device)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    print(f'CNN from {run_dir}/best.pt, epoch {ckpt["epoch"]} '
          f'(dev AUROC {ckpt["dev"]["auroc"]:.4f})')

    splits = ['dev'] + [s for s in a.splits if s != 'dev']   # validation first, because it sets the threshold
    tusz = tuple(s for s in splits if s in ('dev', 'test'))
    ext = tuple(s for s in splits if s in ('helsinki', 'siena'))
    loaders = {}
    if tusz:
        loaders.update(load_loaders(args, tusz, args.test_batch_size, args.test_batch_size, False, a.num_workers))
    if ext:
        loaders.update(load_loaders(args, ext, args.test_batch_size, args.test_batch_size, False, a.num_workers))

    results, thresh = {}, None
    for split in splits:
        _, y_true, y_prob, names = run_epoch_eval(model, loaders[split], nn.BCEWithLogitsLoss(), device, a.max_batches)
        if split == 'dev':
            thresh = thresh_max_f1(y_true, y_prob)
        patients = np.array([patient_id(n) for n in names])
        m = all_metrics(y_true, y_prob, thresh)
        cis, n_ok = patient_bootstrap(y_true, y_prob, patients, thresh, a.n_boot)
        results[split] = dict(role='validation (used for model selection and the threshold)' if split == 'dev'
                              else 'held-out test', n_clips=len(y_true), n_seizure=int(y_true.sum()),
                              n_patients=len(set(patients)), prevalence=float(y_true.mean()),
                              auprc_chance=float(y_true.mean()), threshold_from_dev=thresh,
                              **m, **cis, n_boot_used=n_ok)
        with open(os.path.join(run_dir, f'predictions_{split}.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['clip', 'patient', 'label', 'score'])
            w.writerows(zip(names, patients, y_true.astype(int), y_prob))
        r = results[split]
        print(f'{split:8s} AUROC {r["auroc"]:.3f} [{r["auroc_95ci"][0]:.3f}, {r["auroc_95ci"][1]:.3f}]  '
              f'AUPRC {r["auprc"]:.3f} (chance {r["auprc_chance"]:.3f})  '
              f'sens {r["sensitivity"]:.3f} spec {r["specificity"]:.3f} F1 {r["f1"]:.3f}  '
              f'{r["n_patients"]} patients, {r["n_clips"]} clips')
    json.dump(results, open(os.path.join(run_dir, 'metrics.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
