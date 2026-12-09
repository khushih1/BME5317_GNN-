"""Preprocessing for TUSZ v2.0.6, Siena and Helsinki, following Tang et al. (2022).

Same as Tang (eeg-gnn-ssl):
  - The same 19 electrodes of the 10-20 system, in the same order.
  - Signals are resampled to 200 Hz with a Fourier method (scipy.signal.resample).
  - Recordings are cut into non-overlapping 12-s clips.
  - A clip is labelled as a seizure if any seizure overlaps it.
  - For each 1-s step, the FFT is computed and the log of the amplitude of the first
    100 frequency bins is kept. Each clip is (12, 19, 100).
  - The mean and standard deviation of the TUSZ training features are saved.

Changes needed for the newer data:
  - TUSZ v2.0.6 labels come from the .csv_bi files (v1.5.2 used .tse_bi).
  - The TUSZ v2.0.6 train, dev and eval splits are used as train, validation and test.
  - EDF files are read with a small built-in reader, because some Helsinki files have
    headers that pyedflib rejects. It gives the same numbers as pyedflib.
  - Helsinki: a clip is a seizure only when all three expert reviewers agree.
  - Errors in the Siena seizure-list text files are fixed in the code.

Balancing, augmentation and the graphs are done later, in data_loading/.

Run from the repository root (recordings that are already done are skipped):
    python codes/preprocessing/tang_preproc_v2.py
    python codes/preprocessing/tang_preproc_v2.py --only tusz --limit 20    (quick test)
Output: preprocessed_final/<tuh|helsinki|siena>/
"""
import argparse
import csv
import glob
import os
import pickle
import re
import sys
from multiprocessing import Pool

import h5py
import numpy as np
from scipy.fftpack import fft
from scipy.signal import resample

# ---------------------------------------------------------------- settings ---
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root (this script is in codes/preprocessing/)
TUSZ_DIR = os.path.join(HERE, 'v2.0.6', 'edf')
HELSINKI_DIR = os.path.join(HERE, 'helsinki')
SIENA_DIR = os.path.join(HERE, 'siena-scalp-eeg-database-1.0.0')
OUT_DIR = os.path.join(HERE, 'preprocessed_final')
# each dataset's outputs go in OUT_DIR/<folder>/: resampled/, clipLen12_timeStepSize1/,
# file_markers_detection/, recordings.csv
DS_FOLDER = {'tusz': 'tuh', 'helsinki': 'helsinki', 'siena': 'siena'}

FREQUENCY = 200          # Tang constants.FREQUENCY
CLIP_LEN = 12            # seconds
TIME_STEP = 1            # seconds
SAVE_DTYPE = np.float32  # Tang stores float64; float32 halves disk, changes nothing that matters
WRITE_CLIPS = True       # per-clip FFT h5 files for the dataloaders' --preproc_dir
HEL_RULE = 'consensus'   # Helsinki: 'consensus' (3/3 experts), 'majority' (2/3), 'any' (1/3)
HEL_ANNOT_FILES = ['annotations_2017_A_fixed.csv', 'annotations_2017_B.csv', 'annotations_2017_C.csv']

INCLUDED_CHANNELS = ['EEG FP1', 'EEG FP2', 'EEG F3', 'EEG F4', 'EEG C3', 'EEG C4',
                     'EEG P3', 'EEG P4', 'EEG O1', 'EEG O2', 'EEG F7', 'EEG F8',
                     'EEG T3', 'EEG T4', 'EEG T5', 'EEG T6', 'EEG FZ', 'EEG CZ', 'EEG PZ']
# Newer 10-10 names -> the 10-20 names Tang uses (not needed for TUSZ, harmless there)
ALIASES = {'EEG T7': 'EEG T3', 'EEG T8': 'EEG T4', 'EEG P7': 'EEG T5', 'EEG P8': 'EEG T6'}
TUSZ_SPLITS = {'train': 'train', 'dev': 'dev', 'eval': 'test'}

# Typos in the Siena seizure lists, fixed before any results are seen.
# PN00-3: listed end 19.29.29 is after the recording ends (18.57.13) and would make a
# 61-minute seizure; 18.29.29 gives 60 s, in line with this patient's other seizures (54-74 s).
# PN10-7.8.9 (seizure B7 block): 'Registration start time:1 6.49.25' has a stray space;
# read as-is it gives 06.49.25 and puts B7 at 38748 s, past the end of the ~14950-s file.
# The other two blocks for this file give 16.49.25, which puts B7 at 2748-2796 s.
SIENA_FIXES = {('PN00-3.edf', '19.29.29'): '18.29.29',
               ('PN10-7.8.9.edf', '1 6.49.25'): '16.49.25'}
# Lists that name a file that doesn't exist, in folders holding exactly one EDF
# ('PN01.edf' -> PN01-1.edf, 'PN11-.edf' -> PN11-1.edf) are mapped to that EDF.


# ------------------------------------------------------------- EDF reading ---
def read_edf(path, wanted):
    """Physical signals (as pyedflib.readSignal) for `wanted` labels, in that order.
    Returns (signals [len(wanted), n] float64, fs)."""
    with open(path, 'rb') as fh:
        h = fh.read(256)
        hdr_bytes, n_rec, rec_dur, ns = int(h[184:192]), int(h[236:244]), float(h[244:252]), int(h[252:256])
        sh = fh.read(ns * 256)

        def field(offset, width, cast=str):
            base = ns * offset
            return [cast(sh[base + i * width: base + (i + 1) * width].decode('latin1').strip()) for i in range(ns)]

        labels = field(0, 16)
        pmin = np.array(field(16 + 80 + 8, 8, float))
        pmax = np.array(field(16 + 80 + 16, 8, float))
        dmin = np.array(field(16 + 80 + 24, 8, float))
        dmax = np.array(field(16 + 80 + 32, 8, float))
        spr = np.array(field(16 + 80 + 40 + 80, 8, int))

        # Tang: label.split('-')[0] must equal 'EEG FP1' etc. We also upper-case and map aliases
        norm = [ALIASES.get(l.split('-')[0].upper().strip(), l.split('-')[0].upper().strip()) for l in labels]
        idx = []
        for ch in wanted:
            if ch not in norm:
                raise KeyError(f'channel {ch} missing')
            idx.append(norm.index(ch))
        rates = {spr[i] for i in idx}
        if len(rates) != 1:
            raise ValueError(f'channels have different sampling rates {rates}')
        fs = spr[idx[0]] / rec_dur

        fh.seek(hdr_bytes)
        rec_len = int(spr.sum())
        raw = np.frombuffer(fh.read(n_rec * rec_len * 2), dtype='<i2')
    n_rec = raw.size // rec_len
    raw = raw[:n_rec * rec_len].reshape(n_rec, rec_len)
    starts = np.concatenate([[0], np.cumsum(spr)])
    out = np.empty((len(idx), n_rec * spr[idx[0]]), np.float64)
    for k, i in enumerate(idx):
        dig = raw[:, starts[i]:starts[i + 1]].reshape(-1).astype(np.float64)
        bitval = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])        # same formula as EDFlib
        offset = pmax[i] / bitval - dmax[i]
        out[k] = bitval * (offset + dig)
    return out, fs


# ------------------------------------------------------- Tang's processing ---
def tang_resample(sig, fs):
    """resample_signals.py: only if fs != FREQUENCY, num = FREQUENCY * int(n / fs)."""
    if fs == FREQUENCY:
        return sig
    num = int(FREQUENCY * int(sig.shape[1] / fs))
    out = np.empty((sig.shape[0], num), np.float64)
    for c in range(sig.shape[0]):        # per channel: identical result, far less memory
        out[c] = resample(sig[c], num)
    return out


def tang_fft_clips(sig):
    """computeSliceMatrix(is_fft=True) for every full clip -> (n_clips, 12, 19, 100)."""
    L, step = FREQUENCY * CLIP_LEN, FREQUENCY * TIME_STEP
    n_clips = sig.shape[1] // L
    x = sig[:, :n_clips * L].reshape(sig.shape[0], n_clips, CLIP_LEN // TIME_STEP, step)
    f = fft(x, n=step, axis=-1)[..., :int(np.floor(step / 2))]
    amp = np.abs(f)
    amp[amp == 0.0] = 1e-8
    return np.log(amp).transpose(1, 2, 0, 3)            # (clip, time_step, channel, freq)


def tang_labels(n_clips, seizure_times):
    """computeSliceMatrix's inclusive overlap rule, seizure_times in seconds."""
    L = FREQUENCY * CLIP_LEN
    y = np.zeros(n_clips, np.int64)
    for i in range(n_clips):
        start_window, end_window = i * L, i * L + L
        for t0, t1 in seizure_times:
            start_t, end_t = int(t0 * FREQUENCY), int(t1 * FREQUENCY)
            if not ((end_window < start_t) or (start_window > end_t)):
                y[i] = 1
                break
    return y


# ------------------------------------------------------------- seizure times ---
def tusz_seizure_times(edf_path):
    times = []
    with open(edf_path[:-4] + '.csv_bi') as fh:
        for row in csv.reader(l for l in fh if not l.startswith('#')):
            if len(row) >= 4 and row[3].strip() == 'seiz':
                times.append((float(row[1]), float(row[2])))
    return times


def helsinki_seizure_times(subject, annots):
    """Per-second expert labels -> list of (start_s, end_s) runs under HEL_RULE."""
    cols = []
    for a in annots:
        col = [r[subject - 1] if subject - 1 < len(r) else '' for r in a]
        cols.append([float(v) for v in col if v.strip() != ''])
    n = min(len(c) for c in cols)
    votes = np.sum([np.array(c[:n]) for c in cols], axis=0)
    lab = {'consensus': votes == 3, 'majority': votes >= 2, 'any': votes >= 1}[HEL_RULE]
    times, start = [], None
    for s, v in enumerate(lab):
        if v and start is None:
            start = s
        if not v and start is not None:
            times.append((float(start), float(s))); start = None
    if start is not None:
        times.append((float(start), float(n)))
    return times


TIME_RE = re.compile(r'(\d{1,2})[.:](\d{2})[.:](\d{2})')


def _secs(s):
    m = TIME_RE.search(s)
    if not m:
        return None
    h, mi, se = map(int, m.groups())
    return h * 3600 + mi * 60 + se


def siena_seizure_times():
    """{edf_name: [(start_s, end_s), ...]} relative to registration start, plus warnings."""
    events, warnings = {}, []
    for txt in sorted(glob.glob(os.path.join(SIENA_DIR, 'PN*', 'Seizures-list-*.txt'))):
        folder_edfs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(os.path.dirname(txt), '*.edf')))
        cur, reg0, reg1, onset = None, None, None, None
        for line in open(txt, errors='ignore'):
            for (fname, wrong), right in SIENA_FIXES.items():
                if cur == fname and wrong in line:
                    warnings.append(f'{cur}: corrected {wrong} -> {right} in "{line.strip()}"')
                    line = line.replace(wrong, right)
            low = line.lower().strip()
            if low.startswith('file name'):
                name = line.split(':', 1)[1].strip()
                name = re.sub(r'^PNO', 'PN0', name, flags=re.I)        # 'PNO1' typo in the lists
                if name not in folder_edfs and len(folder_edfs) == 1:
                    warnings.append(f'list names {name}; using {folder_edfs[0]}, the only EDF in that folder')
                    name = folder_edfs[0]
                cur = name
                events.setdefault(cur, [])
            elif 'registration start' in low:
                reg0 = _secs(line)
            elif 'registration end' in low:
                reg1 = _secs(line)
            elif 'start time' in low and 'registration' not in low:
                # one entry gives clinical and electric onset: keep the earliest
                onset = min(_secs(t) for t in line.split(':', 1)[1].split(';') if _secs(t) is not None)
            elif 'end time' in low and 'registration' not in low and onset is not None:
                offset = _secs(line)
                a, b = onset - reg0, offset - reg0
                if a < 0:
                    a += 86400; b += 86400
                if b < a:
                    b += 86400
                dur_rec = (reg1 - reg0) % 86400 if reg1 is not None else None
                if dur_rec is not None and b > dur_rec + 60:
                    warnings.append(f'{cur}: seizure ends {b - dur_rec:.0f}s after the recording ends '
                                    f'(start {a:.0f}s, end {b:.0f}s) -- check the seizure list')
                events[cur].append((float(a), float(b)))
                onset = None
    return events, warnings


# ------------------------------------------------------------ per recording ---
def process_one(job):
    dataset, split, edf_path, sz_times = job
    name = os.path.basename(edf_path)
    ds_dir = os.path.join(OUT_DIR, DS_FOLDER[dataset])
    res_path = os.path.join(ds_dir, 'resampled', name[:-4] + '.h5')
    clip_dir = os.path.join(ds_dir, f'clipLen{CLIP_LEN}_timeStepSize{TIME_STEP}')
    try:
        if os.path.exists(res_path):
            with h5py.File(res_path, 'r') as hf:
                sig = hf['resampled_signal'][()]
                fs0 = float(hf.attrs.get('orig_fs', np.nan))
            done = True
        else:
            raw, fs0 = read_edf(edf_path, INCLUDED_CHANNELS)
            sig = tang_resample(raw, fs0).astype(SAVE_DTYPE)
            del raw
            done = False
        feats = tang_fft_clips(sig.astype(np.float64))
        y = tang_labels(len(feats), sz_times)
        if not done:
            os.makedirs(os.path.dirname(res_path), exist_ok=True)
            tmp = res_path + '.tmp'
            with h5py.File(tmp, 'w') as hf:
                hf.create_dataset('resampled_signal', data=sig)
                hf.create_dataset('resample_freq', data=FREQUENCY)
                hf.attrs['orig_fs'] = fs0
            os.replace(tmp, res_path)
        if WRITE_CLIPS:
            os.makedirs(clip_dir, exist_ok=True)
            for i, clip in enumerate(feats):
                cp = os.path.join(clip_dir, f'{name}_{i}.h5')
                if not os.path.exists(cp):
                    with h5py.File(cp, 'w') as hf:
                        hf.create_dataset('clip', data=clip.astype(SAVE_DTYPE))
        stats = (feats.size, float(feats.sum()), float(np.square(feats).sum())) if split == 'train' else None
        return dict(dataset=dataset, split=split, file=name, path=edf_path, orig_fs=fs0,
                    n_clips=len(y), n_sz_clips=int(y.sum()), n_seizures=len(sz_times),
                    labels=y.tolist(), stats=stats, error='')
    except Exception as e:
        return dict(dataset=dataset, split=split, file=name, path=edf_path, orig_fs=np.nan,
                    n_clips=0, n_sz_clips=0, n_seizures=len(sz_times), labels=[], stats=None,
                    error=f'{type(e).__name__}: {e}')


# ------------------------------------------------------------------- jobs ---
def tusz_jobs():
    jobs = []
    for d, split in TUSZ_SPLITS.items():
        for p in sorted(glob.glob(os.path.join(TUSZ_DIR, d, '**', '*.edf'), recursive=True)):
            jobs.append(('tusz', split, p, tusz_seizure_times(p)))
    return jobs


def helsinki_jobs():
    # Expert A: the corrected file from the dataset release, not the original annotations_2017_A.csv
    files = [os.path.join(HELSINKI_DIR, f) for f in HEL_ANNOT_FILES]
    missing = [f for f in files if not os.path.exists(f)]
    assert not missing, f'missing Helsinki annotation files: {missing}'
    annots = [list(csv.reader(open(f)))[1:] for f in files]          # drop header row 1..79
    jobs = []
    for p in sorted(glob.glob(os.path.join(HELSINKI_DIR, 'eeg*.edf'))):
        m = re.fullmatch(r'eeg(\d+)\.edf', os.path.basename(p))
        if not m:                                                    # skip 'eeg65 (1).edf' copies
            continue
        sid = int(m.group(1))
        jobs.append(('helsinki', 'helsinki', p, helsinki_seizure_times(sid, annots)))
    return jobs


def siena_jobs():
    events, warnings = siena_seizure_times()
    for w in warnings:
        print('  SIENA WARNING:', w)
    edfs = sorted(glob.glob(os.path.join(SIENA_DIR, 'PN*', '*.edf')))
    names = {os.path.basename(p) for p in edfs}
    for n in events:
        if n not in names:
            print(f'  SIENA WARNING: seizure list names {n}, which is not an EDF file here')
    return [('siena', 'siena', p, events.get(os.path.basename(p), [])) for p in edfs]


# ------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', choices=['tusz', 'helsinki', 'siena'], action='append')
    ap.add_argument('--limit', type=int, default=None, help='first N recordings per dataset (testing)')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    which = args.only or ['tusz', 'helsinki', 'siena']

    jobs = []
    for ds, fn in [('tusz', tusz_jobs), ('helsinki', helsinki_jobs), ('siena', siena_jobs)]:
        if ds in which:
            j = fn()
            if args.limit:
                j = j[:args.limit]
            print(f'{ds}: {len(j)} recordings')
            jobs += j

    # big files first so the pool finishes evenly
    jobs.sort(key=lambda j: -os.path.getsize(j[2]))
    results = []
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(process_one, jobs), 1):
            results.append(r)
            msg = r['error'] or f"{r['n_clips']} clips, {r['n_sz_clips']} seizure"
            print(f"[{k}/{len(jobs)}] {r['dataset']} {r['file']}: {msg}", flush=True)

    # file markers in the eeg-gnn-ssl format, in each dataset's own folder
    by_split = {}
    for r in sorted(results, key=lambda r: r['file']):
        for i, l in enumerate(r['labels']):
            by_split.setdefault((r['dataset'], r['split']), {0: [], 1: []})[l].append(f"{r['file']}_{i}.h5,{l}")
    for (dataset, split), d in by_split.items():
        mdir = os.path.join(OUT_DIR, DS_FOLDER[dataset], 'file_markers_detection')
        os.makedirs(mdir, exist_ok=True)
        for l, tag in [(1, 'sz'), (0, 'nosz')]:
            with open(os.path.join(mdir, f'{split}Set_seq2seq_{CLIP_LEN}s_{tag}.txt'), 'w') as fh:
                fh.write('\n'.join(d[l]) + ('\n' if d[l] else ''))

    # scalar mean / std over all training FFT features (only when the whole train set ran)
    tr = [r['stats'] for r in results if r['stats']]
    if tr and 'tusz' in which and not args.limit:
        mdir = os.path.join(OUT_DIR, DS_FOLDER['tusz'], 'file_markers_detection')
        n = sum(s[0] for s in tr); s1 = sum(s[1] for s in tr); s2 = sum(s[2] for s in tr)
        mean = np.float64(s1 / n); std = np.float64(np.sqrt(s2 / n - (s1 / n) ** 2))
        for nm, v in [('means', mean), ('stds', std)]:
            with open(os.path.join(mdir, f'{nm}_seq2seq_fft_{CLIP_LEN}s_szdetect_single.pkl'), 'wb') as fh:
                pickle.dump(v, fh)
        print(f'train FFT mean {mean:.4f}, std {std:.4f}')

    # one row per recording, for checking and for the confound/metadata analysis
    cols = ['dataset', 'split', 'file', 'path', 'orig_fs', 'n_clips', 'n_sz_clips', 'n_seizures', 'error']
    for dataset in {r['dataset'] for r in results}:
        mine = [r for r in results if r['dataset'] == dataset]
        rec_path = os.path.join(OUT_DIR, DS_FOLDER[dataset], 'recordings.csv')
        old = []
        if os.path.exists(rec_path):
            done = {r['file'] for r in mine}
            old = [r for r in csv.DictReader(open(rec_path)) if r['file'] not in done]
        with open(rec_path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(old + sorted(mine, key=lambda r: r['file']))

    errs = [r for r in results if r['error']]
    print(f'\nDone: {len(results) - len(errs)} ok, {len(errs)} failed (see each dataset\'s recordings.csv)')
    for r in errs[:20]:
        print('  FAILED', r['dataset'], r['file'], r['error'])


if __name__ == '__main__':
    sys.exit(main())
