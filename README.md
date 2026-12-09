# BME5317_GNN-
Repository for our Final Project for Machine Learning - BME5317
# Seizure Detection Using Graph Neural Networks

Code for the CNN baseline and the functional GNN in the paper *Seizure Detection Using Graph Neural Networks*, and for the result tables, analyses, interpretation and figures.

The project asks whether representing EEG electrodes as a graph improves seizure detection over a matched CNN, in new patients and in new populations. The functional GNN links electrodes by the functional brain networks beneath them (Yeo et al., 2011). All models are trained on the Temple University Hospital Seizure Corpus (TUSZ) and tested, unchanged, on adults from Siena and neonates from Helsinki.

## Models

| Model | Graph | Training | Evaluation |
|---|---|---|---|
| CNN | none | `codes/training/train_cnn.py` | `codes/training/evaluate_cnn.py` |
| Functional GNN | Yeo-7 functional networks, same for every clip | `codes/training/train_functional_gnn.py` | `codes/training/evaluate_functional_gnn.py` |
| Dist-DCRNN | electrode distance, same for every clip | `run_tang_dcrnn.py` | `evaluate_tang.py` |
| Corr-DCRNN | signal correlation, rebuilt for every clip | `train_corr_dcrnn_tang.py` | `evaluate_corr_dcrnn.py` |

All models get the same input: 12-s clips of 19 electrodes, turned into the log-amplitude FFT of each 1-s step, so each clip is 12 × 19 × 100. All models share the same readout. A fully connected layer scores each electrode, and the maximum over electrodes gives the seizure probability.

The CNN is a matched control designed for this study. It has two 1D convolutions along time (64 filters, kernel size 3) applied to each electrode separately, so electrodes never exchange information.

The functional GNN uses the DCRNN of Tang et al. (2022), with the same scaled-Laplacian graph convolution as the Dist-DCRNN, so the two differ only in their graph. Each electrode's position on the cortex (Scrivener and Reader, 2022) is assigned to the Yeo-7 network that covers most of the cortex within 15 mm. Electrodes in the same network are linked, which gives 34 edges over 5 networks.

Settings, the same for every model (from Tang et al.): binary cross-entropy, Adam (learning rate 1e-4, weight decay 5e-4), cosine learning-rate schedule over 100 epochs, batch size 40, gradient clipping at 5, no dropout, augmentation on, seed 123. The checkpoint with the best TUSZ validation AUROC is kept. The decision threshold maximizes F1 on TUSZ validation and is used unchanged on every test set.

## Folder structure

```
codes/
  preprocessing/     EDF files to 12-s FFT clips, for TUSZ, Siena and Helsinki
  data_loading/      data loader and Tang's distance graph
  models/cnn/        CNN baseline
  brain_network/     functional graph and each electrode's network membership
  training/          training, evaluation and the result tables
  interpretability/  integrated gradients and edge occlusion
  analysis/          paired tests, subgroups, errors and dataset shift
  visualization/     the paper figures
```

Every script starts with a short description of what it does, how to run it and what it writes. Run every script from the repository root.

## Setup

1. Install Python 3.11 or newer, then the packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Clone Tang et al.'s code into `codes/third_party/`. The functional GNN uses their unchanged model and training code (commit `3e60b23`).

   ```bash
   git clone https://github.com/tsy935/eeg-gnn-ssl codes/third_party/eeg-gnn-ssl
   ```

3. Download the data into the repository root. The data are not included, because each dataset has its own terms of use.

   | Folder | Dataset | Source |
   |---|---|---|
   | `v2.0.6/` | TUSZ v2.0.6 (needs a data use agreement) | isip.piconepress.com/projects/nedc/html/tuh_eeg |
   | `siena-scalp-eeg-database-1.0.0/` | Siena Scalp EEG | physionet.org/content/siena-scalp-eeg/1.0.0 |
   | `helsinki/` | Helsinki neonatal EEG | zenodo.org/records/2547147 |
   | `data_cache/yeo_2011/` | Yeo-7 atlas: `Yeo2011_7Networks_N1000.split_components.FSL_MNI152_1mm.nii.gz` and `7Networks_ColorLUT_freeview.txt` | github.com/ThomasYeoLab/CBIG |

## Reproducing the paper

Results are written to `runs/` and figures to `paper/figures/`.

**1. Preprocessing.** Every recording is resampled to 200 Hz, cut into 12-s clips and turned into FFT features. For Helsinki, a clip is a seizure only when all three experts agree.

```bash
python codes/preprocessing/tang_preproc_v2.py
```

**2. Functional graph.** The graph used in the paper, `codes/brain_network/adj_yeo7_hard.pkl`, is already included. This rebuilds it from the atlas.

```bash
python codes/brain_network/build_functional_graph.py
```

**3. Training.** The CNN runs for all 100 epochs. The functional GNN stops when the best validation AUROC has improved by less than 0.005 over 10 epochs.

```bash
python codes/training/train_cnn.py
```

```bash
python codes/training/train_functional_gnn.py
```

**4. Predictions.** Run once, after every choice has been made on TUSZ validation. Each model's folder gets `predictions_{dev,test,siena,helsinki}.csv`.

```bash
python codes/training/evaluate_cnn.py --run_dir runs/cnn
```

```bash
python codes/training/evaluate_functional_gnn.py
```

The tables, analyses and figures compare all four models. They read the Dist-DCRNN predictions from `runs/dist_dcrnn/` and the Corr-DCRNN predictions from `runs/corr_dcrnn/eval/`, in the same format (columns `clip, patient, y, prob`). The training curves read `runs/dist_dcrnn/history.csv` and `runs/corr_dcrnn/metrics_training.csv`.

**5. Results tables** (Supplementary Tables S1 and S2). AUROC, AUPRC, sensitivity and specificity, with 95% confidence intervals from 1,000 bootstrap samples of patients.

```bash
python codes/training/summarize_results.py
```

```bash
python codes/training/sens_spec_ci.py
```

**6. Analyses.** Paired AUROC tests between models, subgroups and errors (Table 1, Supplementary Table S3), and dataset shift in the model input (Supplementary Figure S4).

```bash
python codes/analysis/paired_auroc.py
```

```bash
python codes/analysis/subgroups.py
```

```bash
python codes/analysis/domain_shift.py
```

**7. Interpretation.** Integrated gradients (zero baseline, 32 steps) and edge occlusion for the Dist-DCRNN and the functional GNN, on every seizure clip and 2,000 random non-seizure clips of each test set. Needs `best.pth.tar` and `args.json` in `runs/dist_dcrnn/` and `runs/functional_gnn/`.

```bash
python codes/interpretability/interpret.py
```

**8. Figures.**

| Paper | Script in `codes/visualization/` | Output in `paper/figures/` |
|---|---|---|
| Figure 2 | `plot_graphs.py` | `fig_graphs.png` |
| Figure 3 | `plot_performance.py` | `fig_performance_auroc_auprc.png` |
| Figure 4 | `plot_performance.py` | `fig_performance_sens_spec.png` |
| Figure 5 | `plot_roc_pr.py` | `fig_roc_pr.png` |
| Figure 6 | `plot_interpretation.py` | `fig_interpretation.png` |
| Figure S1 | `plot_training_curves.py` | `fig_training_curves.png` |
| Figure S2 | `plot_confusion.py` | `fig_confusion.png` |
| Figure S3 | `plot_representative_clips.py` | `fig_representative_clips.png` |
| Figure S4 | `codes/analysis/domain_shift.py` | `runs/analysis/domain_shift.png` |

Figure 2 needs one example TUSZ clip (`paper/figures/example_clip.npz`) for the correlation graph. It is not included because TUSZ data cannot be shared.

## Credits

- DCRNN, training loop, preprocessing steps and data loader: Tang et al. (2022), *Self-Supervised Graph Neural Networks for Improved Electroencephalographic Seizure Analysis*, ICLR. github.com/tsy935/eeg-gnn-ssl (MIT License).
- Functional networks: Yeo et al. (2011), *Journal of Neurophysiology* 106(3):1125–1165.
- Electrode positions on the cortex: Scrivener and Reader (2022), *Brain and Behavior* 12(2):e2476.
- Integrated gradients: Sundararajan et al. (2017), ICML.
