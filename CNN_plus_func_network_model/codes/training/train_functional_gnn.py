"""
Trains the functional GNN: Tang et al.'s DCRNN with the functional-network graph.

Tang's model and training code are imported unchanged from eeg-gnn-ssl (commit 3e60b23),
which must be cloned into codes/third_party/eeg-gnn-ssl (see the README). Only the data
loader is replaced, by codes/data_loading/tang_dataloader.py.

Settings are Tang's: Adam (learning rate 1e-4, weight decay 5e-4), cosine learning-rate
schedule over 100 epochs, batch size 40, gradient clipping at 5, no dropout, 2 DCGRU
layers with 64 units, 2 diffusion steps, scaled-Laplacian filter, augmentation on, seed 123.
The checkpoint with the best validation AUROC is kept. Training stops under the plateau
rule: when the best validation AUROC has improved by less than 0.005 over the last 10 epochs.

Tang's validation loss is a running average over all epochs so far. history.csv keeps
that value and also the loss of each epoch (dev_loss), which is the one plotted.

Run from the repository root:
    python codes/training/train_functional_gnn.py
Output: runs/functional_gnn/ (args.json, best.pth.tar, history.csv, curves.png,
predictions_dev.csv, dev_summary.json)
Quick test: add --name functional_test --max-train-batches 5 --max-dev-batches 5 --epochs 2
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))                 # codes/training
CODES = os.path.dirname(HERE)
PROJECT_DIR = os.path.dirname(CODES)                                # repository root
TANG = os.path.join(CODES, 'third_party', 'eeg-gnn-ssl')
if HERE in sys.path:
    sys.path.remove(HERE)          # Tang's modules are found first
sys.path.insert(0, TANG)
sys.path.insert(1, os.path.join(CODES, 'data_loading'))

GRAPH_NAME = 'functional network graph'
ADJ_MAT = os.path.join(CODES, 'brain_network', 'adj_yeo7_hard.pkl')
TANG_ARGV = ['--graph_type', 'combined', '--max_seq_len', '12', '--do_train', '--num_epochs', '100',
             '--task', 'detection', '--metric_name', 'auroc', '--use_fft', '--lr_init', '1e-4',
             '--num_rnn_layers', '2', '--rnn_units', '64', '--max_diffusion_step', '2',
             '--num_classes', '1', '--data_augment']


class LimitedLoader:
    """Quick tests only: first n batches of a DataLoader (Tang's loop only needs iter + .dataset)."""

    def __init__(self, loader, n):
        self.loader, self.n, self.dataset = loader, n, loader.dataset

    def __iter__(self):
        for i, b in enumerate(self.loader):
            if i >= self.n:
                break
            yield b


class StopTraining(Exception):
    pass


class RecordingWriter:
    """Passed to Tang's train() as its tensorboardX writer: forwards everything and keeps the
    scalars, so per-epoch curves can be written without changing Tang's code. It also applies
    the plateau rule after each validation ('eval/auroc' is the last value Tang logs per epoch,
    after the checkpoint is saved), so Tang's cosine schedule stays unchanged."""

    def __init__(self, tbx, plateau=True, window=10, min_gain=0.005, log=None):
        self.tbx, self.scalars = tbx, defaultdict(list)
        self.plateau, self.window, self.min_gain, self.log = plateau, window, min_gain, log
        self.stop_reason = None

    def add_scalar(self, tag, value, step):
        self.scalars[tag].append((step, float(value)))
        self.tbx.add_scalar(tag, value, step)
        if tag != 'eval/auroc':
            return
        e = len(self.scalars['eval/auroc'])
        if self.plateau and e > self.window:
            au = [v for _, v in self.scalars['eval/auroc']]
            gain = max(au) - max(au[:e - self.window])
            if gain < self.min_gain:
                self.stop_reason = (f'plateau rule at epoch {e}: best dev AUROC gained {gain:.4f} '
                                    f'(< {self.min_gain}) over the last {self.window} epochs')
                raise StopTraining

    def history(self):
        evals = self.scalars['eval/loss']
        train = self.scalars['train/Loss']
        rows, prev_step, prev_i = [], 0, 0
        for e, (step, dev_loss) in enumerate(evals, 1):
            batch = [(s, v) for s, v in train if prev_step < s <= step]
            # weight each batch loss by its batch size (Tang's step counts samples)
            sizes = [s - p for (s, _), p in zip(batch, [prev_step] + [s for s, _ in batch[:-1]])]
            tr = sum(v * n for (_, v), n in zip(batch, sizes)) / max(sum(sizes), 1)
            # Tang's train() never resets nll_meter, so eval/loss is the running mean over all
            # dev evaluations so far (and that is what his early stopping uses). Every epoch
            # evaluates the same full dev set, so this epoch's own loss is exactly
            # e * avg_e - (e - 1) * avg_{e-1}.
            prev_avg = evals[e - 2][1] if e > 1 else 0.0
            row = dict(epoch=e, train_loss=tr, dev_loss=e * dev_loss - (e - 1) * prev_avg,
                       dev_loss_tang_running_mean=dev_loss)
            for k in ('auroc', 'F1', 'acc', 'recall', 'precision'):
                vals = [v for s, v in self.scalars[f'eval/{k}'] if s == step]
                row[f'dev_{k}'] = vals[0] if vals else float('nan')
            lr = [v for s, v in self.scalars['train/LR'] if prev_step < s <= step]
            row['lr'] = lr[0] if lr else float('nan')
            rows.append(row)
            prev_step = step
        return rows


def plot_curves(hist, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ep = [h['epoch'] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, [h['train_loss'] for h in hist], label='train')
    ax[0].plot(ep, [h['dev_loss'] for h in hist], label='TUSZ dev')
    ax[0].set(xlabel='epoch', ylabel='BCE loss', title=f'DCRNN ({GRAPH_NAME}): loss')
    ax[1].plot(ep, [h['dev_auroc'] for h in hist], label='TUSZ dev', color='C1')
    ax[1].set(xlabel='epoch', ylabel='AUROC', title='AUROC (primary metric)')
    for a in ax:
        a.grid(alpha=.3); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='functional_gnn', help='output folder in runs/')
    ap.add_argument('--epochs', type=int, default=100, help="Tang's num_epochs (also the cosine schedule length)")
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--max-train-batches', type=int, default=None, help='quick tests only')
    ap.add_argument('--max-dev-batches', type=int, default=None, help='quick tests only')
    a = ap.parse_args()

    import numpy as np
    import torch
    from tensorboardX import SummaryWriter

    sys.argv = [sys.argv[0]] + TANG_ARGV + ['--top_k', '3']
    from args import get_args
    import train as tang_train
    import utils as tang_utils
    from model.model import DCRNNModel_classification
    from tang_dataloader import load_dataset_detection, patient_id

    args = get_args()
    args.num_epochs = a.epochs
    args.num_workers = a.workers
    args.adj_mat = ADJ_MAT
    args.plateau_rule = 'best dev AUROC gain < 0.005 over 10 epochs'
    args.save_dir = os.path.join(PROJECT_DIR, 'runs', a.name)
    if os.path.exists(os.path.join(args.save_dir, 'best.pth.tar')):
        sys.exit(f'{args.save_dir} already has a trained model: pick another --name')
    os.makedirs(args.save_dir, exist_ok=True)
    torch.set_num_threads(a.threads)

    # Tang's main(), step by step
    args.cuda = torch.cuda.is_available()
    if a.device == 'auto':
        device = 'cuda' if args.cuda else ('mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = a.device
    args.device = device
    tang_utils.seed_torch(seed=args.rand_seed)
    with open(os.path.join(args.save_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=4, sort_keys=True)
    log = tang_utils.get_logger(args.save_dir, 'train')
    tbx = RecordingWriter(SummaryWriter(args.save_dir))
    log.info('Args: {}'.format(json.dumps(vars(args), indent=4, sort_keys=True)))

    dataloaders, datasets, scaler = load_dataset_detection(
        train_batch_size=args.train_batch_size, test_batch_size=args.test_batch_size, input_type='fft',
        splits=('train', 'dev'), augmentation=args.data_augment, adj_mat_dir=args.adj_mat,
        graph_type=args.graph_type, top_k=None, filter_type=args.filter_type,
        num_workers=args.num_workers, seed=123)
    if a.max_train_batches:
        dataloaders['train'] = LimitedLoader(dataloaders['train'], a.max_train_batches)
    if a.max_dev_batches:
        dataloaders['dev'] = LimitedLoader(dataloaders['dev'], a.max_dev_batches)

    model = DCRNNModel_classification(args=args, num_classes=args.num_classes, device=device)
    log.info('Total number of trainable parameters: {}'.format(tang_utils.count_parameters(model)))
    model = model.to(device)

    try:
        tang_train.train(model, dataloaders, args, device, args.save_dir, log, tbx)
    except StopTraining:
        log.info(f'Stopped: {tbx.stop_reason}.')
    finally:  # write the curves even if training is interrupted
        hist = tbx.history()
        if hist:
            with open(os.path.join(args.save_dir, 'history.csv'), 'w', newline='') as fh:
                w = csv.DictWriter(fh, list(hist[0])); w.writeheader(); w.writerows(hist)
            plot_curves(hist, os.path.join(args.save_dir, 'curves.png'))

    model = tang_utils.load_model_checkpoint(os.path.join(args.save_dir, 'best.pth.tar'), model).to(device)
    dev_results = tang_train.evaluate(model, dataloaders['dev'], args, args.save_dir, device,
                                      is_test=True, nll_meter=None, eval_set='dev')
    log.info('DEV set prediction results: ' + ', '.join(f'{k}: {v:.3f}' for k, v in dev_results.items()))

    # Validation predictions of the kept model, for the threshold
    model.eval()
    rows = []
    with torch.no_grad():
        for x, y, seq_lengths, supports, _, fn in dataloaders['dev']:
            logits = model(x.to(device), seq_lengths.view(-1).to(device), [s.to(device) for s in supports]).view(-1)
            prob = torch.sigmoid(logits).cpu().numpy()
            rows += [(f, patient_id(f), int(t), float(p)) for f, t, p in zip(fn, y.view(-1).numpy(), prob)]
    with open(os.path.join(args.save_dir, 'predictions_dev.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['clip', 'patient', 'y', 'prob']); w.writerows(rows)
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.array([r[2] for r in rows]); p = np.array([r[3] for r in rows])
    summ = dict(tang_dev_results={k: float(v) for k, v in dev_results.items()},
                dev_auroc=float(roc_auc_score(y, p)), dev_auprc=float(average_precision_score(y, p)),
                best_epoch=int(max(hist, key=lambda r: r['dev_auroc'])['epoch']) if hist else None,
                epochs_run=len(hist))
    json.dump(summ, open(os.path.join(args.save_dir, 'dev_summary.json'), 'w'), indent=2)
    print('best model on dev:', json.dumps(summ, indent=2))


if __name__ == '__main__':
    main()
