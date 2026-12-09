"""
Predictions of the trained functional GNN on every dataset, with the kept checkpoint.
Run once, after every choice has been made on TUSZ validation.

Run from the repository root:
    python codes/training/evaluate_functional_gnn.py
Output: runs/functional_gnn/predictions_{dev,test,siena,helsinki}.csv (clip, patient, y, prob)
"""
import argparse
import csv
import json
import os
import sys
from argparse import Namespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CODES = os.path.dirname(HERE)
PROJECT_DIR = os.path.dirname(CODES)
if HERE in sys.path:
    sys.path.remove(HERE)                       # Tang's modules come first, as in train_functional_gnn.py
sys.path.insert(0, os.path.join(CODES, 'third_party', 'eeg-gnn-ssl'))
sys.path.insert(1, os.path.join(CODES, 'data_loading'))


def predict(run_dir, splits, workers, device):
    from model.model import DCRNNModel_classification
    from tang_dataloader import load_dataset_detection, patient_id

    a = Namespace(**json.load(open(os.path.join(run_dir, 'args.json'))))
    todo = [s for s in splits if not os.path.exists(os.path.join(run_dir, f'predictions_{s}.csv'))]
    if not todo:
        print(f'{run_dir}: done already'); return
    _, datasets, _ = load_dataset_detection(
        train_batch_size=a.train_batch_size, test_batch_size=512, input_type='fft', splits=tuple(todo),
        augmentation=False, adj_mat_dir=a.adj_mat, graph_type=a.graph_type,
        top_k=None,
        filter_type=a.filter_type, num_workers=0, seed=123)

    model = DCRNNModel_classification(args=a, num_classes=a.num_classes, device=device)
    ckpt = torch.load(os.path.join(run_dir, 'best.pth.tar'), map_location='cpu')
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()

    for split in todo:
        loader = torch.utils.data.DataLoader(datasets[split], batch_size=512, shuffle=False, num_workers=workers)
        rows = []
        with torch.no_grad():
            for x, y, seq_lengths, supports, _, fn in loader:
                logits = model(x.to(device), seq_lengths.view(-1).to(device), [s.to(device) for s in supports]).view(-1)
                prob = torch.sigmoid(logits).cpu().numpy()
                rows += [(f, patient_id(f), int(t), float(p)) for f, t, p in zip(fn, y.view(-1).numpy(), prob)]
        with open(os.path.join(run_dir, f'predictions_{split}.csv'), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['clip', 'patient', 'y', 'prob']); w.writerows(rows)
        print(f'{run_dir} {split}: {len(rows)} clips', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='*', default=[os.path.join(PROJECT_DIR, 'runs', 'functional_gnn')])
    ap.add_argument('--splits', nargs='+', default=['dev', 'test', 'helsinki', 'siena'])
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    for r in a.runs:
        predict(os.path.abspath(r), a.splits, a.workers, device)


if __name__ == '__main__':
    main()
