"""Confusion-matrix figures for the revised manuscript (Reviewer 3.7).

Figure 3: numeric dataset, 70:30 hold-out, PCA(10) features (counts as in Table 4).
Figure 4: MIT-BIH, the same RF with A4 features under the intra-patient and inter-patient
          protocols, and the main inter-patient models of Tables 6-7.
Cells show counts and the row percentage (= per-class sensitivity on the diagonal).
Rows = true class, columns = predicted class.
Run after scripts 01, 03 and 07: .venv\\Scripts\\python.exe 09_make_cm_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "svg.fonttype": "none"})
CMAP = plt.get_cmap("Blues")


def load(path):
    df = pd.read_csv(path, index_col=0)
    return df.values.astype(int), list(df.index)


def panel(ax, cm, labels, title, show_y=True):
    pct = 100 * cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            dark = pct[i, j] > 55
            ax.text(j, i, f"{cm[i, j]:,}\n{pct[i, j]:.1f}%", ha="center", va="center", size=5.6,
                    color="white" if dark else "#1f2933", linespacing=1.1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels if show_y else [""] * len(labels))
    ax.tick_params(length=0, labelsize=6.5)
    ax.set_xlabel("predicted", size=6.5)
    if show_y:
        ax.set_ylabel("true", size=6.5)
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f"{title}\nacc. {100 * acc:.2f}% (n = {cm.sum():,})", size=6.8, pad=4)
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def figure3():
    fig, axes = plt.subplots(1, 5, figsize=(7.4, 1.95))
    for k, (ax, m) in enumerate(zip(axes, ["DT", "RF", "NB", "SVM", "CNN"])):
        cm, lab = load(RESULTS / "cm_kaggle" / f"holdout_70-30_{m}.csv")
        lab = ["AF" if x == "AFF" else x for x in lab]
        panel(ax, cm, lab, f"({'abcde'[k]}) {m}", show_y=(k == 0))
    fig.tight_layout(w_pad=0.6)
    save(fig, "Figure3_cm_numeric")


def figure4():
    d = RESULTS / "cm_mitbih"
    items = [
        ("P0_A4___RF.csv", "(a) RF, A4 features\nintra-patient split"),
        ("P1_A4___cumulants___bicoherence___RF.csv", "(b) RF, A4 features\ninter-patient (DS2)"),
        ("P1_A6_A4___RR_intervals___RF.csv", "(c) RF, A4 + RR\ninter-patient (DS2)"),
        ("P1_inter_patient_DS1__DS2_CNN_raw___RR.csv", "(d) CNN-raw + RR (seed 42)\ninter-patient (DS2)"),
        ("P1_improved_class-weighted.csv", "(e) improved SVM, class-weighted\ninter-patient (DS2)"),
        ("P1_improved_unweighted.csv", "(f) improved SVM, unweighted\ninter-patient (DS2)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.2))
    for k, (ax, (f, title)) in enumerate(zip(axes.ravel(), items)):
        cm, lab = load(d / f)
        panel(ax, cm, lab, title, show_y=(k % 3 == 0))
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    save(fig, "Figure4_cm_mitbih")


if __name__ == "__main__":
    figure3()
    figure4()
    print("saved to", OUT)
