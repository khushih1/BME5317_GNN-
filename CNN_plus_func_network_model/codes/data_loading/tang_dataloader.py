"""Data loading for seizure detection, copied from Tang et al. (2022), eeg-gnn-ssl
(data/dataloader_detection.py, data/data_utils.py and utils.py).

Each item is one 12-s clip:
    x         (12, 19, 100)  log-amplitude FFT of each 1-s step, for 19 electrodes
    y         1 = seizure, 0 = non-seizure
    supports  the graph matrices the GNN uses (an empty list for the CNN)

Same as Tang:
  - Training clips are balanced 1:1 between seizure and non-seizure (seed 123).
  - Training clips are augmented by randomly swapping the left and right electrodes and
    by scaling the amplitude by a random factor between 0.8 and 1.2.
  - All clips are z-scored with the mean and standard deviation of the TUSZ training set.
  - Graphs: 'combined' is the fixed distance graph (the name is Tang's) and 'individual'
    is the correlation graph, rebuilt for every clip from the absolute normalized
    cross-correlation, keeping each electrode's top_k strongest links.
  - filter_type turns the graph into the matrices the GNN uses: 'laplacian' (scaled
    Laplacian, used for the distance and functional graphs) or 'dual_random_walk'
    (forward and reverse random walk, used for the correlation graph).

Different from Tang:
  - Paths point to preprocessed_final/. The splits 'helsinki' and 'siena' are added, and
    they also use the TUSZ training normalization.
  - When a training clip is flipped left to right, the correlation graph is built from
    the flipped clip. Tang builds it from the unflipped clip. Validation and test clips
    are never flipped, so their graphs are the same as Tang's.
  - The distance graph can keep only each electrode's k nearest neighbours (top_k), for
    the sensitivity analysis. top_k=None gives Tang's graph.
  - The cross-correlation is computed in one matrix step instead of a loop (same values).
  - The 'raw' input types are kept but not used. All models in the paper use 'fft'.

Quick check, from the repository root:
    python codes/data_loading/tang_dataloader.py
"""
import csv
import os
import pickle
import sys

import h5py
import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse import linalg
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))  # codes/data_loading/
PROJECT_DIR = os.path.dirname(os.path.dirname(HERE))  # repository root
OUT_DIR = os.path.join(PROJECT_DIR, 'preprocessed_final')
ADJ_MAT_PATH = os.path.join(HERE, 'electrode_graph', 'adj_mx_3d.pkl')

FREQUENCY = 200
CLIP_LEN = 12
TIME_STEP = 1
INCLUDED_CHANNELS = ['EEG FP1', 'EEG FP2', 'EEG F3', 'EEG F4', 'EEG C3', 'EEG C4',
                     'EEG P3', 'EEG P4', 'EEG O1', 'EEG O2', 'EEG F7', 'EEG F8',
                     'EEG T3', 'EEG T4', 'EEG T5', 'EEG T6', 'EEG FZ', 'EEG CZ', 'EEG PZ']
SPLIT_FOLDER = {'train': 'tuh', 'dev': 'tuh', 'test': 'tuh', 'helsinki': 'helsinki', 'siena': 'siena'}
INPUT_TYPES = ('fft', 'raw', 'raw_flat')


def _markers_dir(folder):
    return os.path.join(OUT_DIR, folder, 'file_markers_detection')


# ------------------------------------------------------- Tang's data_utils ---
def get_swap_pairs(channels):
    """Channel index pairs swapped by left/right reflection (data_utils.get_swap_pairs)."""
    pairs = [('EEG FP1', 'EEG FP2'), ('EEG F3', 'EEG F4'), ('EEG F7', 'EEG F8'), ('EEG C3', 'EEG C4'),
             ('EEG T3', 'EEG T4'), ('EEG T5', 'EEG T6'), ('EEG O1', 'EEG O2')]
    return [(channels.index(a), channels.index(b)) for a, b in pairs if a in channels and b in channels]


def correlation_adj(clip_nodes_first):
    """|normalized cross-correlation| between every pair of nodes, diagonal 1.
    Same values as Tang's loop of comp_xcorr(x_i, x_j, mode='valid', normalize=True):
    for equal-length signals 'valid' correlation is the dot product, scaled by
    sqrt(sum x_i^2 * sum x_j^2) when both are non-zero."""
    x = clip_nodes_first.reshape(clip_nodes_first.shape[0], -1).astype(np.float64)
    dot = x @ x.T
    energy = np.einsum('ij,ij->i', x, x)
    scale = np.sqrt(np.outer(energy, energy))
    adj = np.where(scale != 0, dot / np.where(scale == 0, 1, scale), dot)
    np.fill_diagonal(adj, 1.0)
    return np.abs(adj).astype(np.float32)


def keep_topk(adj_mat, top_k=3, directed=True):
    """data_utils.keep_topk: keep each node's top-k neighbours (plus self-loop)."""
    no_self = adj_mat.copy()
    np.fill_diagonal(no_self, 0)
    top_k_idx = (-no_self).argsort(axis=-1)[:, :top_k]
    mask = np.eye(adj_mat.shape[0], dtype=bool)
    for i in range(top_k_idx.shape[0]):
        for j in range(top_k_idx.shape[1]):
            mask[i, top_k_idx[i, j]] = 1
            if not directed:
                mask[top_k_idx[i, j], i] = 1
    return mask * adj_mat


# ------------------------------------------------------------ Tang's utils ---
class StandardScaler:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return data * self.std + self.mean


def calculate_normalized_laplacian(adj):
    adj = sp.coo_matrix(adj)
    d = np.array(adj.sum(1))
    d_inv_sqrt = np.power(d, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return sp.eye(adj.shape[0]) - adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()


def calculate_random_walk_matrix(adj_mx):
    adj_mx = sp.coo_matrix(adj_mx)
    d = np.array(adj_mx.sum(1))
    d_inv = np.power(d, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    return sp.diags(d_inv).dot(adj_mx).tocoo()


def calculate_scaled_laplacian(adj_mx, lambda_max=2, undirected=True):
    if undirected:
        adj_mx = np.maximum.reduce([adj_mx, adj_mx.T])
    L = calculate_normalized_laplacian(adj_mx)
    if lambda_max is None:
        lambda_max, _ = linalg.eigsh(L, 1, which='LM')
        lambda_max = lambda_max[0]
    I = sp.identity(L.shape[0], format='coo', dtype=L.dtype)
    return ((2 / lambda_max * L) - I).tocoo()


# ---------------------------------------------------------------- scalers ---
def load_scaler(input_type):
    """Scalar TUSZ-train mean/std: Tang's FFT pickles, or the raw ones from compute_raw_stats()."""
    kind = 'fft' if input_type == 'fft' else 'raw'
    d = _markers_dir('tuh')
    paths = [os.path.join(d, f'{nm}_seq2seq_{kind}_{CLIP_LEN}s_szdetect_single.pkl') for nm in ('means', 'stds')]
    if not all(os.path.exists(p) for p in paths):
        raise FileNotFoundError(f'{paths[0]} missing: run compute_raw_stats() first'
                                if kind == 'raw' else f'{paths[0]} missing: run tang_preproc_v2.py')
    mean, std = (pickle.load(open(p, 'rb')) for p in paths)
    return StandardScaler(mean=mean, std=std)


def compute_raw_stats(verbose=True):
    """Scalar mean/std of the raw resampled TUSZ-train signal over every full 12-s clip
    (the samples the raw loaders can return). Same form as Tang's FFT pickles."""
    folder = os.path.join(OUT_DIR, 'tuh')
    rows = [r for r in csv.DictReader(open(os.path.join(folder, 'recordings.csv')))
            if r['split'] == 'train' and not r['error'].strip() and int(r['n_clips']) > 0]
    n, s1, s2 = 0, 0.0, 0.0
    L = FREQUENCY * CLIP_LEN
    for k, r in enumerate(rows, 1):
        with h5py.File(os.path.join(folder, 'resampled', r['file'][:-4] + '.h5'), 'r', locking=False) as hf:
            x = hf['resampled_signal'][:, :int(r['n_clips']) * L].astype(np.float64)
        n += x.size; s1 += x.sum(); s2 += np.square(x).sum()
        if verbose and k % 500 == 0:
            print(f'  raw stats: {k}/{len(rows)} recordings')
    mean = np.float64(s1 / n)
    std = np.float64(np.sqrt(s2 / n - mean ** 2))
    for nm, v in [('means', mean), ('stds', std)]:
        with open(os.path.join(_markers_dir('tuh'), f'{nm}_seq2seq_raw_{CLIP_LEN}s_szdetect_single.pkl'), 'wb') as fh:
            pickle.dump(v, fh)
    if verbose:
        print(f'raw train mean {mean:.4f} uV, std {std:.4f} uV over {len(rows)} recordings')
    return mean, std


# ------------------------------------------------------- Tang's dataloader ---
def parseTxtFiles(split_type, seizure_file, nonseizure_file, cv_seed=123, scale_ratio=1):
    """Tang's parseTxtFiles: undersample the train split to scale_ratio seizure:non-seizure."""
    np.random.seed(cv_seed)
    seizure_str = open(seizure_file).readlines()
    nonseizure_str = open(nonseizure_file).readlines()
    if split_type == 'train':
        num_dataPoints = int(scale_ratio * len(seizure_str))
        print('number of seizure files: ', num_dataPoints)
        sz_ndxs_all = list(range(len(seizure_str)))
        np.random.shuffle(sz_ndxs_all)
        seizure_str = [seizure_str[i] for i in sz_ndxs_all[:num_dataPoints]]
        np.random.shuffle(nonseizure_str)
        nonseizure_str = nonseizure_str[:num_dataPoints]
    combined_str = seizure_str + nonseizure_str
    np.random.shuffle(combined_str)
    combined_tuples = []
    for line in combined_str:
        tup = line.strip('\n').split(',')
        tup[1] = int(tup[1])
        combined_tuples.append(tup)
    print(f'Number of clips in {split_type}: {len(combined_tuples)}')
    return combined_tuples


def patient_id(clip_name):
    """'aaaaaaac_s001_t000.edf_3.h5' -> 'aaaaaaac'; 'PN05-2.edf_0.h5' -> 'PN05'; 'eeg4.edf_7.h5' -> 'eeg4'."""
    rec = clip_name.split('.edf')[0]
    return rec.split('_')[0] if '_' in rec else rec.split('-')[0]


class SeizureDataset(Dataset):
    def __init__(self, split='train', input_type='fft', standardize=True, scaler=None,
                 data_augment=False, adj_mat_dir=ADJ_MAT_PATH, graph_type=None, top_k=None,
                 filter_type='laplacian', sampling_ratio=1, seed=123):
        """
        split: 'train', 'dev', 'test' (TUSZ), 'helsinki' or 'siena'
        input_type: 'fft', 'raw' or 'raw_flat' (see module docstring)
        standardize / scaler: z-score with the TUSZ-train scalar mean/std
        data_augment: random reflection + scaling (Tang uses it on train only)
        graph_type: None (no graph, e.g. CNN), 'combined' (distance) or 'individual' (correlation)
        top_k: neighbours kept per node; required for 'individual', optional for 'combined'
        filter_type: 'laplacian' (Tang's choice for distance), 'dual_random_walk'
                     (Tang's choice for correlation) or 'random_walk'
        sampling_ratio, seed: train undersampling, as Tang
        """
        if split not in SPLIT_FOLDER:
            raise ValueError(f'split must be one of {list(SPLIT_FOLDER)}')
        if input_type not in INPUT_TYPES:
            raise ValueError(f'input_type must be one of {INPUT_TYPES}')
        if standardize and scaler is None:
            raise ValueError('To standardize, please provide scaler.')
        if graph_type not in (None, 'combined', 'individual'):
            raise NotImplementedError(graph_type)
        if graph_type == 'individual' and top_k is None:
            raise ValueError('Please specify top_k for individual graph.')
        if graph_type is not None and input_type == 'raw_flat':
            raise ValueError("graphs need the (seq, node, feature) layout: use 'fft' or 'raw'")

        self.split, self.input_type = split, input_type
        self.use_fft = input_type == 'fft'
        self.standardize, self.scaler = standardize, scaler
        self.data_augment = data_augment
        self.graph_type, self.top_k, self.filter_type = graph_type, top_k, filter_type
        self.max_seq_len = CLIP_LEN
        folder = os.path.join(OUT_DIR, SPLIT_FOLDER[split])
        self.resampled_dir = os.path.join(folder, 'resampled')
        self.preproc_dir = os.path.join(folder, f'clipLen{CLIP_LEN}_timeStepSize{TIME_STEP}')

        markers = _markers_dir(SPLIT_FOLDER[split])
        self.file_tuples = parseTxtFiles(
            split,
            os.path.join(markers, f'{split}Set_seq2seq_{CLIP_LEN}s_sz.txt'),
            os.path.join(markers, f'{split}Set_seq2seq_{CLIP_LEN}s_nosz.txt'),
            cv_seed=seed, scale_ratio=sampling_ratio)
        self.size = len(self.file_tuples)
        self.sensor_ids = [x.split(' ')[-1] for x in INCLUDED_CHANNELS]
        self._targets = [int(t[1] != 0) for t in self.file_tuples]

        self.distance_adj = None
        if graph_type == 'combined':
            with open(adj_mat_dir, 'rb') as pf:
                adj = pickle.load(pf)[-1]
            self.distance_adj = keep_topk(adj, top_k=top_k, directed=True) if top_k else adj

    def __len__(self):
        return self.size

    def targets(self):
        return self._targets

    def patient_ids(self):
        return [patient_id(t[0]) for t in self.file_tuples]

    # -- loading ---------------------------------------------------------
    def _load_clip(self, h5_fn):
        """(12, 19, 100) FFT clip or (12, 19, 200) raw clip, as Tang's computeSliceMatrix."""
        if self.use_fft:
            with h5py.File(os.path.join(self.preproc_dir, h5_fn), 'r', locking=False) as hf:
                return hf['clip'][()].astype(np.float64)
        clip_idx = int(h5_fn.split('_')[-1].split('.h5')[0])
        L, step = FREQUENCY * CLIP_LEN, FREQUENCY * TIME_STEP
        path = os.path.join(self.resampled_dir, h5_fn.split('.edf')[0] + '.h5')
        with h5py.File(path, 'r', locking=False) as hf:
            sig = hf['resampled_signal'][:, clip_idx * L:(clip_idx + 1) * L].astype(np.float64)
        assert sig.shape[1] == L, f'{h5_fn}: clip runs past the end of the recording'
        return sig.reshape(sig.shape[0], CLIP_LEN // TIME_STEP, step).transpose(1, 0, 2)

    # -- augmentation (Tang) ---------------------------------------------
    def _random_reflect(self, EEG_seq):
        swap_pairs = get_swap_pairs(INCLUDED_CHANNELS)
        EEG_seq_reflect = EEG_seq.copy()
        if np.random.choice([True, False]):
            for pair in swap_pairs:
                EEG_seq_reflect[:, [pair[0], pair[1]], :] = EEG_seq[:, [pair[1], pair[0]], :]
        else:
            swap_pairs = None
        return EEG_seq_reflect, swap_pairs

    def _random_scale(self, EEG_seq):
        scale_factor = np.random.uniform(0.8, 1.2)
        if self.use_fft:
            EEG_seq += np.log(scale_factor)
        else:
            EEG_seq *= scale_factor
        return EEG_seq

    # -- graphs (Tang) ---------------------------------------------------
    def _get_indiv_graphs(self, eeg_clip):
        adj_mat = correlation_adj(np.transpose(eeg_clip, (1, 0, 2)))
        return keep_topk(adj_mat, top_k=self.top_k, directed=True)

    def _get_combined_graph(self, swap_nodes=None):
        adj_mat = self.distance_adj
        adj_mat_new = adj_mat.copy()
        if swap_nodes is not None:
            for a, b in swap_nodes:
                for i in range(adj_mat.shape[0]):
                    adj_mat_new[a, i] = adj_mat[b, i]
                    adj_mat_new[b, i] = adj_mat[a, i]
                    adj_mat_new[i, a] = adj_mat[i, b]
                    adj_mat_new[i, b] = adj_mat[i, a]
                    adj_mat_new[i, i] = 1
                adj_mat_new[a, b] = adj_mat[b, a]
                adj_mat_new[b, a] = adj_mat[a, b]
        return adj_mat_new

    def _compute_supports(self, adj_mat):
        if self.filter_type == 'laplacian':
            mats = [calculate_scaled_laplacian(adj_mat, lambda_max=None)]
        elif self.filter_type == 'random_walk':
            mats = [calculate_random_walk_matrix(adj_mat).T]
        elif self.filter_type == 'dual_random_walk':
            mats = [calculate_random_walk_matrix(adj_mat).T, calculate_random_walk_matrix(adj_mat.T).T]
        else:
            mats = [calculate_scaled_laplacian(adj_mat)]
        return [torch.FloatTensor(m.toarray()) for m in mats]

    def __getitem__(self, idx):
        """Returns (x, y, seq_len, supports, adj_mat, writeout_fn), as Tang."""
        h5_fn, seizure_label = self.file_tuples[idx]
        eeg_clip = self._load_clip(h5_fn)

        if self.data_augment:
            reflected, swap_nodes = self._random_reflect(eeg_clip)
            graph_clip = reflected.copy()             # graph follows the reflected clip
            curr_feature = self._random_scale(reflected)
        else:
            swap_nodes = None
            graph_clip = eeg_clip
            curr_feature = eeg_clip.copy()

        if self.standardize:
            curr_feature = self.scaler.transform(curr_feature)
        if self.input_type == 'raw_flat':             # densecnn layout (clip_len*freq, num_channels)
            curr_feature = np.transpose(curr_feature, (1, 0, 2)).reshape(len(INCLUDED_CHANNELS), -1).T

        x = torch.FloatTensor(curr_feature)
        y = torch.FloatTensor([seizure_label])
        seq_len = torch.LongTensor([self.max_seq_len])
        writeout_fn = h5_fn.split('.h5')[0]

        if self.graph_type == 'individual':
            adj_mat = self._get_indiv_graphs(graph_clip)
            supports = self._compute_supports(adj_mat)
            if any(torch.isnan(s).any() for s in supports):
                raise ValueError('Nan found in indiv_supports!')
        elif self.graph_type == 'combined':
            adj_mat = self._get_combined_graph(swap_nodes)
            supports = self._compute_supports(adj_mat)
        else:
            supports, adj_mat = [], []
        return (x, y, seq_len, supports, adj_mat, writeout_fn)


def load_dataset_detection(train_batch_size, test_batch_size=None, input_type='fft',
                           splits=('train', 'dev', 'test'), standardize=True, num_workers=8,
                           augmentation=False, adj_mat_dir=ADJ_MAT_PATH, graph_type=None,
                           top_k=None, filter_type='laplacian', sampling_ratio=1, seed=123):
    """Tang's load_dataset_detection. Add 'helsinki' / 'siena' to `splits` for the frozen
    external evaluation; they get the same TUSZ-train scaler and no augmentation.
    Returns (dataloaders, datasets, scaler), keyed by split."""
    scaler = load_scaler(input_type) if standardize else None
    dataloaders, datasets = {}, {}
    for split in splits:
        is_train = split == 'train'
        dataset = SeizureDataset(split=split, input_type=input_type, standardize=standardize,
                                 scaler=scaler, data_augment=augmentation and is_train,
                                 adj_mat_dir=adj_mat_dir, graph_type=graph_type, top_k=top_k,
                                 filter_type=filter_type, sampling_ratio=sampling_ratio, seed=seed)
        dataloaders[split] = DataLoader(dataset, shuffle=is_train,
                                        batch_size=train_batch_size if is_train else (test_batch_size or train_batch_size),
                                        num_workers=num_workers, persistent_workers=num_workers > 0)
        datasets[split] = dataset
    return dataloaders, datasets, scaler


# ------------------------------------------------------------------ check ---
def _tang_xcorr_loop(clip_nodes_first):
    """Tang's original pairwise loop, kept only to check correlation_adj."""
    from scipy.signal import correlate
    x = clip_nodes_first.reshape(clip_nodes_first.shape[0], -1)
    n = x.shape[0]
    adj = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            c = correlate(x[i], x[j], mode='valid')
            cxx, cyy = np.sum(np.abs(x[i]) ** 2), np.sum(np.abs(x[j]) ** 2)
            if cxx != 0 and cyy != 0:
                c = c / (cxx * cyy) ** 0.5
            adj[i, j] = adj[j, i] = c[0]
    return np.abs(adj)


def main():
    if not os.path.exists(os.path.join(_markers_dir('tuh'), f'means_seq2seq_raw_{CLIP_LEN}s_szdetect_single.pkl')):
        print('Computing raw TUSZ-train mean/std (one pass over the train recordings)...')
        compute_raw_stats()

    # FFT, correlation graph, all five splits: one batch each
    loaders, sets, scaler = load_dataset_detection(
        train_batch_size=8, input_type='fft', splits=('train', 'dev', 'test', 'helsinki', 'siena'),
        num_workers=0, augmentation=True, graph_type='individual', top_k=3, filter_type='dual_random_walk')
    for split, dl in loaders.items():
        x, y, seq_len, supports, adj, fn = next(iter(dl))
        ds = sets[split]
        print(f'{split:9s} {len(ds):7d} clips  {sum(ds.targets()):6d} seizure  '
              f'{len(set(ds.patient_ids())):4d} patients  x{tuple(x.shape)}  supports {[tuple(s.shape) for s in supports]}  '
              f'x mean {x.mean():+.2f} std {x.std():.2f}')

    # correlation graph matches Tang's loop
    clip = sets['dev']._load_clip(sets['dev'].file_tuples[0][0])
    for c in (clip, np.random.default_rng(0).normal(size=clip.shape)):
        assert np.allclose(correlation_adj(np.transpose(c, (1, 0, 2))), _tang_xcorr_loop(np.transpose(c, (1, 0, 2))), atol=1e-6)
    print('correlation graph matches Tang loop')

    # raw GNN layout with distance graph, and the CNN layout
    _, sets, _ = load_dataset_detection(8, input_type='raw', splits=('dev',), num_workers=0, graph_type='combined')
    x, y, _, supports, adj, _ = sets['dev'][0]
    print('raw      ', tuple(x.shape), 'distance graph edges', int((adj > 0).sum()), 'laplacian', tuple(supports[0].shape))
    _, sets, _ = load_dataset_detection(8, input_type='raw', splits=('dev',), num_workers=0, graph_type='combined', top_k=3)
    print('distance top_k=3 edges', int((sets['dev'][0][4] > 0).sum()))
    _, sets, _ = load_dataset_detection(8, input_type='raw_flat', splits=('siena',), num_workers=0)
    x = torch.stack([sets['siena'][i][0] for i in range(64)])
    print('raw_flat ', tuple(x.shape[1:]), f'64-clip mean {x.mean():+.3f} std {x.std():.3f}')

    # patient-disjoint TUSZ splits
    pats = {s: set(SeizureDataset(s, standardize=False, sampling_ratio=1).patient_ids()) for s in ('train', 'dev', 'test')}
    print('patient overlap train/dev', len(pats['train'] & pats['dev']), 'train/test', len(pats['train'] & pats['test']),
          'dev/test', len(pats['dev'] & pats['test']))


if __name__ == '__main__':
    sys.exit(main())
