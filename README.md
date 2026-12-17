# Leakage-controlled evaluation of ML and 1-D CNN classifiers for ECG classification

Code and results for the manuscript *"Leakage-Controlled Evaluation of Machine-Learning and 1-D CNN
Classifiers for ECG Classification: From Segment-Level Cardiac Condition Recognition to
Inter-Patient Heartbeat Classification"* (D. Amilo, M. N. Aalhasan, A. U. Ibrahim, S. N. Tackie,
M. Hafez; under review at *AppliedMath*).

Two tasks are studied with Decision Tree, Random Forest, Gaussian Naive Bayes, SVM and 1-D CNNs:

1. **Numeric ECG dataset** (Kaggle "ECG of Cardiac Ailments", 1,200 segments, classes NSR / ARR /
   AF / CHF, 54 supplied features): repeated stratified 5-fold cross-validation and hold-out splits.
2. **MIT-BIH Arrhythmia Database**: heartbeat classification into the AAMI classes N, S, V, F under
   the inter-patient protocol of de Chazal et al. (2004) (train DS1, test DS2), with an ablation of
   the wavelet / higher-order-statistics feature pipeline, a comparison with a beat-level
   (intra-patient) split, and an improved model selected by patient-grouped cross-validation on DS1.

Every preprocessing step (imputation, scaling, PCA) is fitted on training data only, and every
reported metric is computed from a saved confusion matrix.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # see the comment in the file for the CPU build of PyTorch
```

Download the data as described in [`data/README.md`](data/README.md).

## Scripts (run from this folder, in this order)

| script | purpose | runtime (CPU) |
|---|---|---|
| `01_kaggle_experiments.py` | numeric dataset: repeated CV, hold-out splits, PCA ablation, CNN | ~10 min |
| `02_mitbih_build_features.py` | MIT-BIH beats, AAMI labels, wavelet denoising, wavelet/HOS/RR features → `results/mitbih_beats.npz` | ~10 min |
| `03_mitbih_experiments.py` | inter- vs intra-patient protocol, ablation A1–A6, three CNNs × three seeds | ~2.5 h |
| `07_mitbih_improved.py` | improved inter-patient model: 32 configurations scored by patient-grouped CV on DS1, one evaluation on DS2 | ~40 min |
| `05_make_tables.py` | all tables as Markdown → `results/TABLES.md` | seconds |
| `08_make_figures.py` | Figures 1–2 (workflow, CNN architectures) → `figures/` | seconds |
| `09_make_cm_figures.py` | Figures 3–4 (confusion matrices) → `figures/` | seconds |
| `10_make_latex_tables.py` | LaTeX tables of the manuscript → `manuscript/revised/tables/` | seconds |

Audit of the originally submitted analysis (documents the errors corrected in the revision):

| script | purpose |
|---|---|
| `00_audit_reported_numbers.py` | checks the accuracies and confusion matrices reported in the original submission |
| `04_trace_original_labels.py` | shows how the original MIT-BIH "NSR/ARR/AF/CHF" groups were formed (needs the original feature file) |
| `06_reproduce_submitted_numeric.py` | reproduces the original numeric pipeline with and without the identifier column `RECORD` |

Shared code: `common.py` (paths, metrics, confusion matrices), `cnn_torch.py` (1-D CNNs in PyTorch).

## Results included

`results/` contains every result file used in the paper (CSV/JSON summaries, logs) and
`results/cm_kaggle/`, `results/cm_mitbih/` every confusion matrix as CSV and PNG. The large beat
array `results/mitbih_beats.npz` (~180 MB) is not included; `02_mitbih_build_features.py`
regenerates it. `figures/` contains Figures 1–4 as PNG and PDF.

Random seed 42 throughout (CNNs: seeds 42, 43, 44). Results were produced with the versions in
`requirements.txt` under Windows 11; other platforms or library versions may give slightly
different numbers for the CNNs.
