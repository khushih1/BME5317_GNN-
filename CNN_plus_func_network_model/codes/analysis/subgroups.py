"""
Dataset shift, subgroup and error analysis for the four models (Table 1, Supplementary
Table S3).

Reads the predictions in runs/cnn, runs/dist_dcrnn, runs/corr_dcrnn/eval and
runs/functional_gnn. Each model uses its own threshold, chosen by maximizing F1 on TUSZ validation, on
every dataset. Nothing here is used to choose or tune a model.

The script computes:
  0. A table of the datasets: patients, recordings, clips, seizure prevalence,
     sampling rate and population.
  1. AUROC for each patient with both seizure and non-seizure clips.
  2. AUROC for subgroups, with 95% patient-bootstrap confidence intervals when the
     subgroup has at least 5 patients: TUSZ sampling rate, Siena seizure localization
     and lateralization, and Helsinki gestational age (before or after 39 weeks).
  3. Errors. A seizure event is a run of consecutive seizure clips in one recording.
     It counts as detected if any of its clips is above the threshold. The script
     reports event sensitivity by event length, and the median predicted probability
     of seizure and non-seizure clips on each dataset.

Run from the repository root:
    python codes/analysis/subgroups.py
Output: runs/analysis/ (summary.md and one csv file per table)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'training'))
from metrics import MODEL_RUNS as MODELS, PROJECT as P, RUNS, auroc_or_nan, boot_groups, ci, read, thresh_max_f1  # noqa: E402

OUT = os.path.join(RUNS, 'analysis')
SPLITS = ('dev', 'test', 'helsinki', 'siena')
NAMES = {'test': 'TUSZ test', 'siena': 'Siena', 'helsinki': 'Helsinki'}


def load(run, split):
    d = read(run, split)
    d['recording'] = [c.rsplit('_', 1)[0] for c in d.index]
    d['clip_idx'] = [int(c.rsplit('_', 1)[1]) for c in d.index]
    d['patient'] = d.patient.astype(str)
    return d


def events(d, thr):
    """Seizure events = runs of consecutive seizure clips per recording."""
    rows = []
    for rec, g in d.sort_values('clip_idx').groupby('recording'):
        y, p, idx = g.y.values, g.prob.values, g.clip_idx.values
        start = None
        for k in range(len(y) + 1):
            on = k < len(y) and y[k] == 1 and (start is None or idx[k] == idx[k - 1] + 1)
            if on and start is None:
                start = k
            elif not on and start is not None:
                seg = slice(start, k)
                hit = np.flatnonzero(p[seg] > thr)
                rows.append(dict(recording=rec, patient=g.patient.iloc[0], length_clips=k - start,
                                 detected=len(hit) > 0, latency_clips=int(hit[0]) if len(hit) else np.nan))
                start = k if (k < len(y) and y[k] == 1) else None
    return pd.DataFrame(rows)


def meta():
    """Patient information: Siena subject table, Helsinki clinical table, and the montage and
    original sampling rate of each TUSZ test recording."""
    s = pd.read_csv(os.path.join(P, 'siena-scalp-eeg-database-1.0.0', 'subject_info.csv'), skipinitialspace=True)
    s.columns = [c.strip() for c in s.columns]
    s = s.rename(columns={'patient_id': 'patient'}).set_index('patient')
    h = pd.read_csv(os.path.join(P, 'helsinki', 'clinical_information.csv'))
    h['patient'] = h['EEG file'].astype(str)
    h = h.set_index('patient')
    t = pd.read_csv(os.path.join(P, 'preprocessed_final', 'tuh', 'recordings.csv'))
    t = t[t.split == 'test'].copy()
    t['recording'] = t.file
    t['montage'] = t.path.str.extract(r'/(0\d_tcp_[a-z_]+)/')[0]
    return s, h, t.set_index('recording')[['montage', 'orig_fs']]


def ga_weeks(col):
    """'37 to 38' -> 37; missing -> NaN."""
    return pd.to_numeric(col.astype(str).str.split(' to ').str[0], errors='coerce')


def boot_auroc(g):
    pats = g.patient.values
    if len(np.unique(pats)) < 5:
        return None
    b = [auroc_or_nan(g.y.values[i], g.prob.values[i]) for i in boot_groups(pats, seed=1)]
    b = [x for x in b if x == x]
    return ci(b) if b else None


def dataset_table(E, siena, hel, tusz):
    recs = {d: pd.read_csv(os.path.join(P, 'preprocessed_final', 'tuh' if d == 'test' else d, 'recordings.csv'))
            for d in NAMES}
    recs['test'] = recs['test'][recs['test'].split == 'test']
    rows = []
    for d, name in NAMES.items():
        v = E['CNN'][d]
        fs = recs[d].orig_fs.value_counts()
        rows.append({'dataset': name, 'patients': v.patient.nunique(),
                     'patients with seizures': v[v.y == 1].patient.nunique(),
                     'recordings': v.recording.nunique(), 'clips': len(v), 'seizure clips': int(v.y.sum()),
                     'prevalence': round(v.y.mean(), 3), 'hours': round(len(v) * 12 / 3600, 1),
                     'sampling rate (Hz)': ', '.join(f'{int(k)} ({n})' for k, n in fs.items())})
    rows[1]['population'] = (f"adults, age {siena.age_years.min()}-{siena.age_years.max()} "
                             f"(median {int(siena.age_years.median())}); "
                             + ', '.join(f'{k} {n}' for k, n in siena.localization.value_counts().items()) + ' localization')
    ga = ga_weeks(hel['GA (weeks)']).dropna()
    rows[2]['population'] = f'neonates, GA {int(ga.min())}-{int(ga.max()) + 1} weeks'
    rows[0]['population'] = 'mixed clinical (adult); montage ' + ', '.join(
        f'{k} ({n})' for k, n in tusz.montage.value_counts().items()) + ' recordings'
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    siena, hel, tusz = meta()
    siena.index = siena.index.astype(str)
    E = {m: {s: load(r, s) for s in SPLITS} for m, r in MODELS.items()}
    idx = E['CNN']['test'].index
    assert all(E[m]['test'].index.equals(idx) for m in E)
    thr = {m: thresh_max_f1(v['dev'].y.values, v['dev'].prob.values) for m, v in E.items()}
    L = ['# Dataset shift, subgroups and errors (seed 123)', '',
         'Thresholds (TUSZ validation max-F1): ' + ', '.join(f'{m} {t:.4f}' for m, t in thr.items()), '']

    # 0. dataset table
    dt = dataset_table(E, siena, hel, tusz)
    dt.to_csv(os.path.join(OUT, 'datasets.csv'), index=False)
    L += ['## Datasets', dt.T.to_string(header=False), '']

    # 1. per-patient AUROC
    pp = []
    for m, v in E.items():
        for s in NAMES:
            for pat, g in v[s].groupby('patient'):
                pp.append(dict(model=m, dataset=s, patient=pat, n_clips=len(g), n_sz=int(g.y.sum()),
                               auroc=auroc_or_nan(g.y.values, g.prob.values),
                               sens=float((g.prob[g.y == 1] > thr[m]).mean()) if g.y.sum() else np.nan))
    pp = pd.DataFrame(pp)
    pp.to_csv(os.path.join(OUT, 'per_patient.csv'), index=False)
    L.append('## Per-patient AUROC, median [IQR] (patients with both classes)')
    q = pp.dropna(subset=['auroc']).groupby(['dataset', 'model']).auroc
    tab = pd.DataFrame({'n': q.size(), 'median': q.median(), 'q25': q.quantile(.25), 'q75': q.quantile(.75),
                        'below 0.5': q.apply(lambda a: int((a < 0.5).sum()))}).round(3)
    L += [tab.to_string(), '']
    ps = pp[pp.dataset == 'siena'].join(siena, on='patient')
    ps.to_csv(os.path.join(OUT, 'per_patient_siena.csv'), index=False)
    L.append('Siena per patient (AUROC by model)')
    L += [ps.pivot_table(index=['patient', 'age_years', 'seizure', 'localization', 'lateralization', 'n_sz'],
                         columns='model', values='auroc').round(3).to_string(), '']

    # 2. subgroups
    sg = []
    for m, v in E.items():
        t = v['test'].join(tusz, on='recording')
        t['orig_fs'] = t.orig_fs.map(lambda f: '256 Hz' if f == 256 else 'other (250/400/512/1000 Hz)')
        s_ = v['siena'].join(siena[['localization', 'lateralization']], on='patient')
        h_ = v['helsinki'].join(hel[['Number of Reviewers Annotating Seizure', 'GA (weeks)']], on='patient')
        ga = ga_weeks(h_['GA (weeks)'])
        h_['GA'] = np.where(ga.isna(), 'unknown', np.where(ga < 39, '< 39 weeks', '>= 39 weeks'))
        for ds, df, var in (('test', t, 'montage'), ('test', t, 'orig_fs'), ('siena', s_, 'localization'),
                            ('siena', s_, 'lateralization'), ('helsinki', h_, 'GA')):
            for level, g in df.groupby(var):
                sg.append(dict(model=m, dataset=ds, variable=var, level=level, n_patients=g.patient.nunique(),
                               n_sz_patients=g[g.y == 1].patient.nunique(), n_sz=int(g.y.sum()),
                               auroc=auroc_or_nan(g.y.values, g.prob.values), ci=boot_auroc(g)))
    sg = pd.DataFrame(sg)
    sg.to_csv(os.path.join(OUT, 'subgroups.csv'), index=False)
    L.append('## Pooled subgroup AUROC [95% patient-bootstrap CI when >= 5 patients]')
    sg['cell'] = [('n/a' if a != a else f'{a:.3f}' + (f' [{c[0]:.2f}, {c[1]:.2f}]' if c else ''))
                  for a, c in zip(sg.auroc, sg.ci)]
    L += [sg.pivot_table(index=['dataset', 'variable', 'level'], columns='model', values='cell', aggfunc='first').to_string(), '']
    L += ['(patients / patients with seizures / seizure clips per level)',
          sg[sg.model == 'CNN'][['dataset', 'variable', 'level', 'n_patients', 'n_sz_patients', 'n_sz']].to_string(index=False), '']

    # 3. errors
    ev, pr = [], []
    for m, v in E.items():
        for s in NAMES:
            e = events(v[s], thr[m]); e['model'] = m; e['dataset'] = s; ev.append(e)
            d = v[s]
            pr.append(dict(model=m, dataset=s, threshold=round(thr[m], 3),
                           median_p_seizure=round(d.prob[d.y == 1].median(), 3),
                           median_p_nonseizure=round(d.prob[d.y == 0].median(), 3),
                           clip_sens=round(float((d.prob[d.y == 1] > thr[m]).mean()), 3),
                           event_sens=round(float(e.detected.mean()), 3), n_events=len(e)))
    ev = pd.concat(ev); pr = pd.DataFrame(pr)
    ev.to_csv(os.path.join(OUT, 'events.csv'), index=False); pr.to_csv(os.path.join(OUT, 'errors.csv'), index=False)
    L += ['## Where the threshold fails: probability medians, clip- and event-level sensitivity', pr.to_string(index=False), '']
    ev['length'] = pd.cut(ev.length_clips, [0, 2, 5, 10, 1e9], labels=['<= 24 s', '36-60 s', '72-120 s', '> 120 s'])
    L += ['Event sensitivity by event length',
          ev.pivot_table(index=['dataset', 'length'], columns='model', values='detected', aggfunc='mean', observed=True).round(2).to_string(),
          '', ev[ev.model == 'CNN'].groupby(['dataset', 'length'], observed=True).size().rename('n_events').to_string()]
    open(os.path.join(OUT, 'summary.md'), 'w').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
