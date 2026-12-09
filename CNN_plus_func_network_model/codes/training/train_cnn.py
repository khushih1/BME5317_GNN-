"""
Trains the CNN baseline, following Tang et al.'s train() in eeg-gnn-ssl.

Settings are Tang's, the same as for the GNNs: binary cross-entropy, Adam (learning rate
1e-4, weight decay 5e-4), cosine learning-rate schedule over 100 epochs, gradient
clipping at 5, batch size 40, no dropout, augmentation on, seed 123. The CNN runs for
all 100 epochs. Validation AUROC is checked after every epoch, and the checkpoint with
the best validation AUROC is kept.

The CNN in the paper, from the repository root:
    python codes/training/train_cnn.py
Output: runs/<run_name>/ (args.json, history.csv, best.pt, log.txt)
Quick test: add --num_epochs 2 --max_batches 30
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

CODES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.dirname(CODES)
sys.path[:0] = [os.path.join(CODES, 'data_loading'), os.path.join(CODES, 'models')]
from tang_dataloader import load_dataset_detection  # noqa: E402


def build_model(args, device):
    from cnn.cnn import CNN
    return CNN(input_dim=100, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout)


def forward(model, x, seq_len, supports):
    """One logit per clip, shape (batch,)."""
    return model(x, seq_len, supports).view(-1)


def seed_worker(worker_id):
    """Augmentation uses np.random inside the data loader workers. Each worker is seeded from
    torch's seed, so runs can be repeated and the workers differ from each other."""
    np.random.seed(torch.initial_seed() % 2 ** 32)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_loaders(args, splits, batch_size, test_batch_size, augmentation, num_workers):
    """Data loaders for the given splits. The CNN uses no graph."""
    return load_dataset_detection(train_batch_size=batch_size, test_batch_size=test_batch_size,
                                  input_type='fft', splits=splits, augmentation=augmentation,
                                  num_workers=num_workers, seed=args.seed, **args.graph_kwargs)[0]


def run_epoch_eval(model, loader, loss_fn, device, max_batches=None):
    """Mean loss, predicted probabilities, AUROC and AUPRC on one split (as Tang's evaluate())."""
    model.eval()
    losses, probs, ys, names = [], [], [], []
    with torch.no_grad():
        for i, (x, y, seq_len, supports, _, fn) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x, y = x.to(device), y.view(-1).to(device)
            supports = [s.to(device) for s in supports]
            logits = forward(model, x, seq_len.view(-1).to(device), supports)
            losses.append(loss_fn(logits, y).item() * len(y))
            probs.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(y.cpu().numpy())
            names += list(fn)
    y_true, y_prob = np.concatenate(ys), np.concatenate(probs)
    return dict(loss=sum(losses) / len(y_true), auroc=roc_auc_score(y_true, y_prob),
                auprc=average_precision_score(y_true, y_prob)), y_true, y_prob, names


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run_name', default='cnn')
    p.add_argument('--num_epochs', type=int, default=100)
    p.add_argument('--lr_init', type=float, default=1e-4)
    p.add_argument('--l2_wd', type=float, default=5e-4)
    p.add_argument('--max_grad_norm', type=float, default=5.0)
    p.add_argument('--train_batch_size', type=int, default=40)
    p.add_argument('--test_batch_size', type=int, default=128)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--hidden_dim', type=int, default=64)
    p.add_argument('--num_layers', type=int, default=2)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--max_batches', type=int, default=None, help='quick test: limit batches per epoch')
    args = p.parse_args()
    args.model = 'cnn'
    args.graph_kwargs = dict(graph_type=None)

    save_dir = os.path.join(PROJECT_DIR, 'runs', args.run_name)
    os.makedirs(save_dir, exist_ok=True)
    log_f = open(os.path.join(save_dir, 'log.txt'), 'a')

    def log(msg):
        print(msg); log_f.write(msg + '\n'); log_f.flush()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    json.dump(vars(args), open(os.path.join(save_dir, 'args.json'), 'w'), indent=2)

    loaders = load_loaders(args, ('train', 'dev'), args.train_batch_size, args.test_batch_size,
                           augmentation=True, num_workers=args.num_workers)
    loaders['train'].worker_init_fn = seed_worker
    model = build_model(args, device).to(device)
    log(f'cnn: {sum(p.numel() for p in model.parameters()):,} parameters, device {device}')

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_init, weight_decay=args.l2_wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    hist_path = os.path.join(save_dir, 'history.csv')
    with open(hist_path, 'w', newline='') as fh:
        csv.writer(fh).writerow(['epoch', 'lr', 'train_loss', 'dev_loss', 'dev_auroc', 'dev_auprc', 'seconds'])

    best_auroc = -1.0
    for epoch in range(1, args.num_epochs + 1):
        t0 = time.time()
        model.train()
        lr = optimizer.param_groups[0]['lr']
        train_loss, n_seen = 0.0, 0
        for i, (x, y, seq_len, supports, _, _) in enumerate(loaders['train']):
            if args.max_batches and i >= args.max_batches:
                break
            x, y = x.to(device), y.view(-1).to(device)
            supports = [s.to(device) for s in supports]
            optimizer.zero_grad()
            loss = loss_fn(forward(model, x, seq_len.view(-1).to(device), supports), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            train_loss += loss.item() * len(y)
            n_seen += len(y)

        dev, _, _, _ = run_epoch_eval(model, loaders['dev'], loss_fn, device, args.max_batches)
        msg = (f'epoch {epoch:3d}  train loss {train_loss / n_seen:.4f}  dev loss {dev["loss"]:.4f}  '
               f'dev AUROC {dev["auroc"]:.4f}  dev AUPRC {dev["auprc"]:.4f}')
        if dev['auroc'] > best_auroc:  # keep the checkpoint with the best validation AUROC
            best_auroc = dev['auroc']
            torch.save(dict(model=model.state_dict(), epoch=epoch, dev=dev), os.path.join(save_dir, 'best.pt'))
            msg += '  * saved best'
        secs = time.time() - t0
        with open(hist_path, 'a', newline='') as fh:
            csv.writer(fh).writerow([epoch, lr, train_loss / n_seen, dev['loss'], dev['auroc'], dev['auprc'],
                                     round(secs)])
        log(msg + f'  ({secs:.0f}s)')
        scheduler.step()

    log(f'best dev AUROC {best_auroc:.4f}; weights in {save_dir}/best.pt')


if __name__ == '__main__':
    main()
