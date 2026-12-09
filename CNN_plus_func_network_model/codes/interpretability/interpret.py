"""
Interpretation of the Dist-DCRNN and the functional GNN (Figure 6, Supplementary Figure S3).

For each test set (TUSZ test, Siena, Helsinki), the script explains every seizure clip and
2,000 random non-seizure clips (numpy seed 123, the same clips for both models).
  Integrated gradients (Sundararajan et al., 2017): zero baseline, 32 steps. The attribution
    is summed over time and frequency to give one value per electrode.
  Edge occlusion: each edge is removed from the graph in turn (the scaled Laplacian is
    recomputed), and the drop in the seizure logit is recorded.

Run from the repository root:
    python codes/interpretability/interpret.py
Output: runs/interpretation/<model>/<dataset>.npz with, for each clip, the label (y), the
seizure logit, the attribution per electrode (ig_elec) and the logit drop per edge (edge_drop).
The figures are drawn by codes/visualization/plot_interpretation.py and
codes/visualization/plot_representative_clips.py.
"""
import argparse
import json
import os
import pickle
import sys
import time
from argparse import Namespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CODES = os.path.dirname(HERE)
PROJECT = os.path.dirname(CODES)
sys.path.insert(0, os.path.join(CODES, 'third_party', 'eeg-gnn-ssl'))
sys.path.insert(1, os.path.join(CODES, 'data_loading'))
from tang_dataloader import calculate_scaled_laplacian, load_dataset_detection  # noqa: E402

RUNS = os.path.join(PROJECT, 'runs')
MODELS = {'distance': os.path.join(RUNS, 'dist_dcrnn'),        # model: folder with best.pth.tar and args.json
          'functional': os.path.join(RUNS, 'functional_gnn')}


def load_split(split):
    """Clips of one test set. The loader also builds a correlation graph for each clip, which
    is not used here: both models use their own fixed graph."""
    _, ds, _ = load_dataset_detection(train_batch_size=40, test_batch_size=512, input_type='fft', splits=(split,),
                                      augmentation=False, graph_type='individual', top_k=3,
                                      filter_type='dual_random_walk', num_workers=0, seed=123)
    return ds[split]


def sample(ds, n_nonseizure, seed=123):
    """Every seizure clip and a random set of non-seizure clips."""
    y = np.array(ds.targets())
    rng = np.random.default_rng(seed)
    neg = np.flatnonzero(y == 0)
    return np.concatenate([np.flatnonzero(y == 1),
                           np.sort(rng.choice(neg, size=min(n_nonseizure, len(neg)), replace=False))])


def build(run, device):
    """Tang's DCRNN with its trained weights, and its fixed graph."""
    from model.model import DCRNNModel_classification
    a = Namespace(**json.load(open(os.path.join(run, 'args.json'))))
    model = DCRNNModel_classification(args=a, num_classes=a.num_classes, device=device)
    model.load_state_dict(torch.load(os.path.join(run, 'best.pth.tar'), map_location='cpu')['model_state'])
    assert a.graph_type == 'combined' and a.filter_type == 'laplacian'
    adj = np.asarray(pickle.load(open(a.adj_mat, 'rb'))[-1], dtype=np.float32)
    return model.to(device).eval(), adj


def lap(adj):
    """Scaled Laplacian, with the largest eigenvalue computed from the graph (as in training)."""
    return torch.FloatTensor(calculate_scaled_laplacian(adj, lambda_max=None).toarray())


def run_one(run, ds, idx, device, steps, batch, out_npz):
    model, adj = build(run, device)
    for p in model.parameters():
        p.requires_grad_(False)
    edges = [(i, j) for i in range(19) for j in range(i + 1, 19) if adj[i, j] > 0 or adj[j, i] > 0]
    base_sup = lap(adj)
    edge_sups = []
    for i, j in edges:
        b = adj.copy(); b[i, j] = b[j, i] = 0
        edge_sups.append(lap(b))

    def fwd(x, sup):
        seq = torch.full((x.shape[0],), x.shape[1], dtype=torch.long, device=device)
        return model(x, seq, [sup.unsqueeze(0).expand(x.shape[0], -1, -1).to(device)]).view(-1)

    R = {k: [] for k in ('y', 'logit', 'ig_elec', 'edge_drop')}
    files = []
    for s in range(0, len(idx), batch):
        items = [ds[int(i)] for i in idx[s:s + batch]]
        x = torch.stack([it[0] for it in items]).to(device)        # (batch, 12, 19, 100)
        y = np.array([int(it[1]) for it in items])
        files += [it[5] for it in items]
        with torch.no_grad():
            base = fwd(x, base_sup)
            R['edge_drop'].append(np.stack([(base - fwd(x, e)).cpu().numpy() for e in edge_sups], 1))
        # integrated gradients: average gradient along the straight path from zero to the input
        total = torch.zeros_like(x)
        for k in range(steps):
            xi = (((k + 0.5) / steps) * x).requires_grad_(True)
            g, = torch.autograd.grad(fwd(xi, base_sup).sum(), xi)
            total += g
        ig = (x * total / steps).detach().cpu().numpy()
        R['ig_elec'].append(ig.sum(axis=(1, 3)))                    # one value per electrode
        R['y'].append(y)
        R['logit'].append(base.cpu().numpy())
    out = {k: np.concatenate(v) for k, v in R.items()}
    np.savez_compressed(out_npz, **out, files=np.array(files), edges=np.array(edges), adj=adj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(RUNS, 'interpretation'))
    ap.add_argument('--splits', nargs='+', default=['test', 'helsinki', 'siena'])
    ap.add_argument('--models', nargs='+', default=list(MODELS))
    ap.add_argument('--n-nonseizure', type=int, default=2000)
    ap.add_argument('--ig-steps', type=int, default=32)
    ap.add_argument('--batch', type=int, default=50)
    ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, 'settings.json'), 'w'), indent=2)
    for split in a.splits:
        ds = load_split(split)
        idx = sample(ds, a.n_nonseizure)
        print(f'{split}: {len(idx)} clips', flush=True)
        for name in a.models:
            os.makedirs(os.path.join(a.out, name), exist_ok=True)
            f = os.path.join(a.out, name, f'{split}.npz')
            if os.path.exists(f):
                continue
            t0 = time.time()
            run_one(MODELS[name], ds, idx, a.device, a.ig_steps, a.batch, f)
            print(f'{split:9s} {name:12s} {time.time() - t0:6.0f}s', flush=True)


if __name__ == '__main__':
    main()
