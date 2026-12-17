"""Shared helpers for the revision experiments.

Every metric reported in the revised manuscript is derived from a confusion
matrix that is saved alongside it, so tables, figures and text cannot drift
apart again (Reviewer 1, point 1; Reviewer 3, points 1-2).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Input data (see data/README.md). Default: ./data next to the code; override with ECG_DATA_DIR.
DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", ROOT / "data"))
KAGGLE_CSV = DATA_DIR / "ECGCvdata.csv"                              # numeric dataset (Kaggle)
MITDB_DIR = DATA_DIR / "mitdb"                                       # MIT-BIH Arrhythmia Database
ORIGINAL_DATASET_CSV = DATA_DIR / "original_submission" / "DataSet.csv"  # only for 04 (audit)

SEED = 42


def metrics_from_cm(cm: np.ndarray, class_names: list[str]) -> dict:
    """All headline metrics computed from one confusion matrix (rows = true)."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        fp = predicted - tp
        tn = cm.sum() - support - fp
        specificity = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
    present = support > 0
    out = {
        "n_test": int(cm.sum()),
        "n_correct": int(tp.sum()),
        "accuracy": tp.sum() / cm.sum(),
        "balanced_accuracy": float(np.nanmean(recall[present])),
        "macro_precision": float(np.mean(precision[present])),
        "macro_recall": float(np.mean(recall[present])),
        "macro_f1": float(np.mean(f1[present])),
    }
    for i, c in enumerate(class_names):
        out[f"{c}_support"] = int(support[i])
        out[f"{c}_recall(Se)"] = float(recall[i]) if present[i] else np.nan
        out[f"{c}_precision(+P)"] = float(precision[i])
        out[f"{c}_specificity"] = float(specificity[i])
        out[f"{c}_f1"] = float(f1[i])
    return out


def evaluate(y_true, y_pred, y_prob, class_names: list[str]) -> tuple[dict, np.ndarray]:
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    m = metrics_from_cm(cm, class_names)
    if y_prob is not None:
        present = np.unique(y_true)
        try:
            if len(present) == len(labels):
                m["macro_auc_ovr"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels)
            else:
                m["macro_auc_ovr"] = np.nan
        except ValueError:
            m["macro_auc_ovr"] = np.nan
    return m, cm


def save_cm(cm: np.ndarray, class_names: list[str], path: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(path.with_suffix(".csv"))
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f"{title}\n{np.trace(cm)}/{cm.sum()} correct = {100 * acc:.2f}%", fontsize=9)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def set_seeds(seed: int = SEED) -> None:
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float))
