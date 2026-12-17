"""Figures 1 and 2 of the revised manuscript (Reviewer 3.8: Figure 2 must show a 1-D network).

Figure 1: study workflow (two tasks, leakage control).
Figure 2: the 1-D CNNs used in the revision, with the exact tensor sizes of cnn_torch.py.
Writes figures/Figure1_workflow.{png,pdf,svg} and figures/Figure2_cnn.{png,pdf,svg}.
Run: .venv\\Scripts\\python.exe 08_make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common import RESULTS

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "svg.fonttype": "none"})

INK = "#1f2933"
MUTED = "#52606d"
BLUE_F, BLUE_E = "#e3edf7", "#2f6690"      # numeric dataset branch
ORNG_F, ORNG_E = "#fbeee0", "#b8641b"      # MIT-BIH branch
GREY_F, GREY_E = "#eef0f2", "#7b8794"      # shared / leakage control
GREEN_F, GREEN_E = "#e6f4ea", "#2e7d4f"    # output / evaluation


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                 color=color, lw=0.9, zorder=1, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- Figure 1
def box(ax, xc, ytop, w, text, fc, ec, bold_first=False, ls="-"):
    lines = text.split("\n")
    h = 2.3 * len(lines) + 2.0
    ax.add_patch(FancyBboxPatch((xc - w / 2, ytop - h), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.0, ls=ls, zorder=2))
    for i, ln in enumerate(lines):
        ax.text(xc, ytop - 2.15 - 2.3 * i, ln, ha="center", va="center", color=INK, size=7.5,
                weight="bold" if (bold_first and i == 0) else "normal", zorder=3)
    return ytop - h


def figure1():
    TOP = 116
    fig = plt.figure(figsize=(7.4, 8.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.axis("off")
    gap, W, xl, xr = 3.2, 46, 25, 75

    ax.text(xl, 113.5, "(a) Segment-level classification of cardiac condition", ha="center",
            weight="bold", size=8.5, color=BLUE_E)
    ax.text(xr, 113.5, "(b) Inter-patient heartbeat classification", ha="center",
            weight="bold", size=8.5, color=ORNG_E)

    left = [
        ("Numeric dataset (ECG of Cardiac Ailments)\n1,200 ECG segments: NSR, ARR, AF, CHF\n"
         "(300 per class; source databases incl. BIDMC CHF)\n54 MODWPT-based features supplied with the data",
         BLUE_F, BLUE_E, True),
        ("Column RECORD removed\n(row counter whose ranges coincide with the classes)", GREY_F, GREY_E, False),
        ("Repeated stratified 5-fold CV (5 × 5 = 25 folds)\nplus single hold-out splits 60:40, 70:30, 80:20",
         BLUE_F, BLUE_E, False),
        ("Pipeline fitted on the training folds only\nKNN imputation (k = 3) → standardisation\n"
         "→ [PCA, 10 components]", GREY_F, GREY_E, False),
        ("Classifiers\nDT · RF · NB · SVM · CNN-feat (1-D CNN, Fig. 2b)", BLUE_F, BLUE_E, True),
        ("Evaluation (Tables 3, 4)\naccuracy, macro P / R / F1, macro AUC,\n"
         "per-class sensitivity; mean ± SD over 25 folds", GREEN_F, GREEN_E, True),
    ]
    right = [
        ("MIT-BIH Arrhythmia Database\n48 records, 360 Hz, 2 leads\n"
         "paced records 102, 104, 107, 217 excluded → 44 records", ORNG_F, ORNG_E, True),
        ("Beat segmentation at reference R-peaks\nwindow R ± 96 samples (192 × 2 leads)\n"
         "AAMI classes N, S, V, F (100,630 beats)", ORNG_F, ORNG_E, False),
        ("Denoising: 4-level db6 DWT, D1 and D2 set to zero", ORNG_F, ORNG_E, False),
        ("Features per beat\nwavelet statistics of D3, D4 · cumulants C2, C3 ·\nmax. bicoherence · RR intervals ·\n"
         "patient-normalised RR · morphology", ORNG_F, ORNG_E, True),
        ("Inter-patient split (de Chazal et al.)\nDS1: 22 records → training  |  DS2: 22 records → test\n"
         "no patient contributes beats to both sets", GREY_F, GREY_E, True),
        ("Models fitted on DS1 only\nimputation → scaling → [PCA] → classifier\nablation A1–A6: DT, RF, NB, SVM\n"
         "CNN-feat, CNN-raw, CNN-raw + RR (Fig. 2a)\nimproved model: selected by patient-grouped\n"
         "5-fold CV within DS1", ORNG_F, ORNG_E, True),
        ("Single evaluation on DS2 (Tables 5–7)\nmacro-F1, balanced accuracy, Se and +P of N, S, V, F",
         GREEN_F, GREEN_E, True),
    ]

    def column(xc, items):
        spans, y, prev = [], 110.5, None
        for t, fc, ec, b in items:
            yb = box(ax, xc, y, W, t, fc, ec, bold_first=b)
            if prev is not None:
                arrow(ax, xc, prev, xc, y)
            spans.append((y, yb))
            prev, y = yb, yb - gap
        return spans

    lb, rb = column(xl, left), column(xr, right)

    # intra-patient comparison, fed from the split box through the gap between the columns
    note_top = lb[-1][1] - 4.0
    yb = box(ax, xl, note_top, W, "For comparison only (Table 5)\nintra-patient random 80:20 split of the "
             "same beats:\nquantifies the inflation caused by beat-level splitting", "white", ORNG_E,
             bold_first=True, ls="--")
    y_split, y_note, xg = rb[4][1] + 1.5, (note_top + yb) / 2, 50
    ax.plot([xr - W / 2, xg, xg], [y_split, y_split, y_note], color=ORNG_E, lw=0.9, ls="--", zorder=1)
    arrow(ax, xg, y_note, xl + W / 2, y_note, color=ORNG_E)

    bottom = box(ax, 50, min(rb[-1][1], yb) - 4.0, 96,
                 "In both tasks, all metrics are computed by one function from the saved confusion matrices,\n"
                 "and no preprocessing step is ever fitted on test data.", GREY_F, GREY_E)
    ymin = bottom - 1.0
    ax.set_ylim(ymin, TOP)
    fig.set_size_inches(7.4, 8.6 * (TOP - ymin) / 116)
    save(fig, "Figure1_workflow")


# ---------------------------------------------------------------- Figure 2
def example_beat():
    z = np.load(RESULTS / "mitbih_beats.npz")
    idx = np.flatnonzero((z["record"] == 100) & (z["y"] == 0))[200]
    return z["den"][idx]


class Row:
    """Draws a left-to-right chain: items (tensors / vectors) joined by labelled arrows.
    All operation labels sit on one common row above the chain."""

    def __init__(self, ax, x0, label_y, gap):
        self.ax, self.x, self.label_y, self.gap = ax, x0, label_y, gap
        self.centres = {}

    def step(self, label):
        x1 = self.x + self.gap
        arrow(self.ax, self.x + 0.4, 0, x1 - 0.4, 0)
        self.ax.text((self.x + x1) / 2, self.label_y, label, ha="center", va="bottom", size=6.3,
                     color=MUTED, linespacing=1.2)
        self.x = x1

    def item(self, w, h, below, fc, ec, rounded=False, key=None):
        if rounded:
            p = FancyBboxPatch((self.x, -h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.4", fc=fc, ec=ec, lw=0.9)
        else:
            p = Rectangle((self.x, -h / 2), w, h, fc=fc, ec=ec, lw=0.9)
        p.set_zorder(2)
        self.ax.add_patch(p)
        if below:
            self.ax.text(self.x + w / 2, -h / 2 - 1.0, below, ha="center", va="top", size=6.8, color=INK)
        if key:
            self.centres[key] = (self.x + w / 2, -h / 2)
        self.x += w
        return self.x


def tw(ch):
    return 1.0 + 0.6 * np.log2(ch)


def figure2():
    fig = plt.figure(figsize=(7.4, 5.0))
    # ---- (a) CNN-raw (+RR)
    ax = fig.add_axes([0.0, 0.46, 1.0, 0.54])
    ax.set_xlim(0, 100)
    ax.set_ylim(-19, 14)
    ax.axis("off")
    ax.text(0.5, 13.0, "(a) CNN-raw and CNN-raw + RR (MIT-BIH; one heartbeat per input)", weight="bold",
            size=8.5, color=ORNG_E)
    beat = example_beat()
    t = np.linspace(2.5, 10.5, beat.shape[1])
    for k, (off, name) in enumerate(((3.2, "MLII"), (-3.2, "V5"))):
        s = beat[k] - np.median(beat[k])
        ax.plot(t, s / (np.abs(s).max() + 1e-9) * 2.8 + off, color=INK, lw=0.8)
        ax.text(2.2, off, name, ha="right", va="center", size=6.3, color=MUTED)
    ax.text(6.5, -7.2, "input beat\n192 × 2", ha="center", va="top", size=6.8, color=INK)

    H = 15.0 / 96   # height per time step (96 steps -> 15 units)
    r = Row(ax, 10.5, 8.2, 9.3)
    r.step("Conv block 1\n32 filters, k = 7")
    r.item(tw(32), 96 * H, "96 × 32", ORNG_F, ORNG_E)
    r.step("Conv block 2\n64 filters, k = 5")
    r.item(tw(64), 48 * H, "48 × 64", ORNG_F, ORNG_E)
    r.step("Conv block 3\n128 filters, k = 3")
    r.item(tw(128), 24 * H, "24 × 128", ORNG_F, ORNG_E)
    r.step("global\naverage pool")
    r.item(1.3, 11.0, "128", ORNG_F, ORNG_E, rounded=True)
    r.step("concatenate\n(+RR variant)")
    r.item(1.3, 11.4, "", GREY_F, GREY_E, rounded=True, key="cat")
    ax.text(r.x + 0.5, -5.2, "132", ha="left", va="center", size=6.8, color=INK)
    r.step("Dropout 0.5\nDense, ReLU")
    r.item(1.3, 6.0, "64", ORNG_F, ORNG_E, rounded=True)
    r.step("Dense\nsoftmax")
    r.item(1.5, 6.0, "", GREEN_F, GREEN_E, rounded=True)
    for j, c in enumerate("NSVF"):
        ax.text(r.x + 0.7, 2.25 - 1.5 * j, c, ha="left", va="center", size=6.8, weight="bold", color=GREEN_E)

    # RR input below the concatenation
    cx, cy = r.centres["cat"]
    rr_y = -13.5
    ax.add_patch(FancyBboxPatch((cx - 0.65, rr_y), 1.3, 2.6, boxstyle="round,pad=0,rounding_size=0.4",
                                fc=GREY_F, ec=GREY_E, lw=0.9, zorder=2))
    arrow(ax, cx, rr_y + 2.6, cx, cy, color=GREY_E)
    ax.text(cx + 1.4, rr_y + 1.3, "4 RR features\n(CNN-raw + RR only)", ha="left", va="center", size=6.3, color=INK)
    ax.text(0.5, -17.0, "Conv block = Conv1D ('same' padding, stride 1, no bias) → BatchNorm → ReLU → MaxPool(2). "
            "All convolutions run along time.\nBox height ∝ number of time steps; box width ∝ log2(channels).",
            size=6.3, color=MUTED, va="top", linespacing=1.3)

    # ---- (b) CNN-feat
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.42])
    ax.set_xlim(0, 100)
    ax.set_ylim(-15, 11)
    ax.axis("off")
    ax.text(0.5, 10.0, "(b) CNN-feat (architecture of the original submission, applied to a feature vector)",
            weight="bold", size=8.5, color=BLUE_E)
    L = 9.0
    r = Row(ax, 1.5, 5.6, 11.2)
    r.item(tw(1), L, "p × 1", BLUE_F, BLUE_E)
    r.step("Conv1D 64, k = 3\nReLU")
    r.item(tw(64), L, "p × 64", BLUE_F, BLUE_E)
    r.step("Conv1D 128, k = 3\nReLU")
    r.item(tw(128), L, "p × 128", BLUE_F, BLUE_E)
    r.step("Conv1D 256, k = 3\nReLU")
    r.item(tw(256), L, "p × 256", BLUE_F, BLUE_E)
    r.step("flatten")
    r.item(1.3, 9.0, "256·p", BLUE_F, BLUE_E, rounded=True)
    r.step("Dense 128, ReLU\nDropout 0.5")
    r.item(1.3, 6.0, "128", BLUE_F, BLUE_E, rounded=True)
    r.step("Dense\nsoftmax")
    r.item(1.5, 3.0, "4 classes", GREEN_F, GREEN_E, rounded=True)
    ax.text(r.x + 1.0, 0, "NSR, ARR, AF, CHF\nor N, S, V, F", ha="left", va="center", size=6.3, color=INK)
    ax.text(0.5, -9.5, "p = 54 (all features) or 10 (PCA) on the numeric dataset; on MIT-BIH, p = number of PCA "
            "components (95 % variance)\nof the A4 features. 'same' padding, stride 1, no pooling.",
            size=6.3, color=MUTED, va="top", linespacing=1.3)
    save(fig, "Figure2_cnn")


if __name__ == "__main__":
    figure1()
    figure2()
    print("saved to", OUT)
