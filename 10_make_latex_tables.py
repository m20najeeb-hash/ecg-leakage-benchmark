"""Write the LaTeX tables of the revised manuscript directly from the result files.

No number in these tables is typed by hand. Output: manuscript/revised/tables/*.tex
Run after scripts 01, 03, 06 and 07: .venv\\Scripts\\python.exe 10_make_latex_tables.py
"""
import json
from pathlib import Path

import pandas as pd

from common import RESULTS

OUT = Path(__file__).parent / "manuscript" / "revised" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def pm(s):
    return str(s).replace("±", r"$\pm$")


def write(name, caption, label, colspec, header, rows, wide=False, note=None, groups=None):
    body = []
    for i, r in enumerate(rows):
        if groups and i in groups and i > 0:
            body.append(r"\midrule")
        body.append(" & ".join(r) + r" \\")
    # every column starts with \revcolor (blue in the highlighted version, nothing in the clean one):
    # colour does not carry across table cells, so it is set per column
    colspec = "".join(r">{\revcolor}" + c for c in colspec)
    tab = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\ \midrule",
           *body, r"\bottomrule", r"\end{tabular}"]
    if wide:
        tab = [r"\resizebox{\textwidth}{!}{%", *tab, "}"]
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small", rf"\caption{{{caption}}}\label{{{label}}}",
             *tab]
    if note:
        lines.append(r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize " + note + r"\end{minipage}")
    lines.append(r"\end{table}")
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def f2(v):
    return f"{v:.2f}"


def f1(v):
    return f"{v:.1f}"


# ---------------- Table 3: numeric dataset, repeated CV
cv = pd.read_csv(RESULTS / "kaggle_repeated_cv.csv", encoding="utf-8")
cv = cv[~cv.config.str.startswith("LEAKY")]
rows, groups = [], []
for cfg, sub in cv.groupby("config", sort=False):
    groups.append(len(rows))
    for k, (_, r) in enumerate(sub.iterrows()):
        rows.append([cfg if k == 0 else "", r.model, pm(r.accuracy), pm(r.macro_f1), pm(r.macro_auc_ovr),
                     pm(r["AFF_recall(Se)"]), pm(r["CHF_recall(Se)"])])
write("tab3_cv", r"Numeric dataset: repeated stratified 5-fold cross-validation (5 repeats, 25 folds), "
      r"mean $\pm$ SD (\%). Preprocessing is fitted on the training folds only. Classes are balanced, so "
      r"balanced accuracy equals accuracy.", "tab:cv", "llccccc",
      ["Features", "Model", "Accuracy", "Macro-F1", "Macro AUC", "AF Se", "CHF Se"], rows, wide=True, groups=groups)

# ---------------- Table 4: numeric dataset, hold-out splits
ho = pd.read_csv(RESULTS / "kaggle_holdout_summary.csv")
rows, groups = [], []
for split, sub in ho.groupby("split", sort=False):
    groups.append(len(rows))
    for k, (_, r) in enumerate(sub.iterrows()):
        rows.append([split if k == 0 else "", r.model, f"{r.n_correct}/{r.n_test}", f2(r.accuracy),
                     f2(r.macro_precision), f2(r.macro_recall), f2(r.macro_f1), f2(r.macro_auc_ovr)])
write("tab4_holdout", r"Numeric dataset: single stratified hold-out splits with PCA(10) features (\%). "
      r"Correct/$n$ is the number of correctly classified test segments; all metrics are computed from the "
      r"confusion matrices (Figure~\ref{fig:cmnum} for 70:30).", "tab:holdout", "llcccccc",
      ["Split", "Model", "Correct/$n$", "Accuracy", "Macro-P", "Macro-R", "Macro-F1", "Macro AUC"], rows,
      groups=groups)

# ---------------- MIT-BIH tables
mb = pd.read_csv(RESULTS / "mitbih_results_summary.csv")


def sd(r, k):
    v = r.get(k + "_sd")
    return f"{r[k]:.2f} $\\pm$ {v:.2f}" if pd.notna(v) else f2(r[k])


def mitrow(r, first):
    return [first, r.model, sd(r, "accuracy"), f2(r.balanced_accuracy), sd(r, "macro_f1"), f1(r["N_recall(Se)"]),
            f"{f1(r['S_recall(Se)'])} / {f1(r['S_precision(+P)'])}",
            f"{f1(r['V_recall(Se)'])} / {f1(r['V_precision(+P)'])}",
            f"{f1(r['F_recall(Se)'])} / {f1(r['F_precision(+P)'])}"]


MITHEAD = ["Features", "Model", "Accuracy", "Bal.\\ acc.", "Macro-F1", "N Se", "S Se / +P", "V Se / +P",
           "F Se / +P"]
p1 = mb[mb.protocol.str.startswith("P1")]
names = {"A1 raw samples": "A1 raw beat samples", "A2 DWT stats (no denoise)": "A2 DWT statistics, no denoising",
         "A3 DWT stats + denoise": "A3 DWT statistics + denoising",
         "A4 + cumulants + bicoherence": "A4 A3 + cumulants + bicoherence",
         "A5 A4 + PCA(95%)": "A5 A4 + PCA (95\\,\\%)", "A6 A4 + RR intervals": "A6 A4 + RR intervals",
         "CNN-feat (submitted CNN on A5)": "CNN-feat (on A5)", "CNN-raw (denoised beats)": "CNN-raw",
         "CNN-raw + RR": "CNN-raw + RR"}
rows, groups = [], []
for fs, sub in p1.groupby("features", sort=False):
    groups.append(len(rows))
    for k, (_, r) in enumerate(sub.iterrows()):
        rows.append(mitrow(r, names.get(fs, fs) if k == 0 else ""))
write("tab6_ablation", r"MIT-BIH, inter-patient protocol (train DS1, test DS2): ablation of the feature pipeline, "
      r"AAMI classes N/S/V/F (\%). Se = sensitivity, +P = positive predictivity. CNN rows: mean $\pm$ SD over "
      r"three seeds. A classifier that labels every beat N obtains 89.04\,\% accuracy on DS2.",
      "tab:ablation", "llccccccc", MITHEAD, rows, wide=True, groups=groups)

sel = []
for proto, label in (("P0", "Intra-patient (beat split)"), ("P1", "Inter-patient (DS1$\\to$DS2)")):
    sub = mb[mb.protocol.str.startswith(proto) & (mb.features.str.startswith("A4 +") | mb.model.eq("CNN"))]
    for k, (_, r) in enumerate(sub.iterrows()):
        model = r.model if r.model != "CNN" else names[r.features]
        sel.append([label if k == 0 else "", model, sd(r, "accuracy"), f2(r.balanced_accuracy), sd(r, "macro_f1"),
                    f1(r["S_recall(Se)"]), f1(r["V_recall(Se)"]), f1(r["F_recall(Se)"])])
write("tab5_protocol", r"MIT-BIH: the same A4 features, classifiers and CNNs evaluated with a beat-level random "
      r"80:20 split (intra-patient, the protocol of the original submission) and with the inter-patient split (\%).",
      "tab:protocol", "llcccccc", ["Protocol", "Model", "Accuracy", "Bal.\\ acc.", "Macro-F1", "S Se", "V Se", "F Se"],
      sel, wide=True, groups=[0, 7])

j = json.loads((RESULTS / "improved_final.json").read_text(encoding="utf-8"))
rows = []
for tag, m in j["ds2"].items():
    rows.append([f"SVM, {tag}", f"{100 * m['accuracy']:.2f}", f"{100 * m['balanced_accuracy']:.2f}",
                 f"{100 * m['macro_f1']:.2f}", f"{100 * m['N_recall(Se)']:.1f}",
                 *[f"{100 * m[f'{c}_recall(Se)']:.1f} / {100 * m[f'{c}_precision(+P)']:.1f}" for c in "SVF"]])
w = "/".join(f"{v:g}" for v in j["class_weights"])
write("tab7_improved", r"MIT-BIH, improved inter-patient model (RR + patient-normalised RR + morphology, RBF-SVM "
      r"$C=10$, $\gamma$ = scale), selected by patient-grouped 5-fold cross-validation within DS1 and evaluated "
      rf"once on DS2 (\%). DS1 cross-validated macro-F1: {100 * j['ds1_cv_macro_f1']:.2f}\,\% without and "
      rf"{100 * j['ds1_cv_macro_f1_weighted']:.2f}\,\% with the class weights N/S/V/F = {w} selected on DS1.",
      "tab:improved", "lcccccccc",
      ["Model", "Accuracy", "Bal.\\ acc.", "Macro-F1", "N Se", "S Se / +P", "V Se / +P", "F Se / +P"], rows, wide=True)

# ---------------- supplementary
s1 = pd.read_csv(RESULTS / "reproduce_submitted_numeric.csv")
rows, groups = [], []
for p, sub in s1.groupby("pipeline", sort=False):
    groups.append(len(rows))
    for k, (_, r) in enumerate(sub.iterrows()):
        rows.append([p if k == 0 else "", r.model, f"{r['acc_mean_%']:.2f} $\\pm$ {r['acc_sd_%']:.2f}"])
write("tabS1_submitted", r"Reproduction of the originally submitted numeric-dataset pipeline (mean imputation, PCA on "
      r"unscaled data of all samples fitted before splitting) over 20 random 70:30 splits, with and without the "
      r"\texttt{RECORD} column (accuracy, mean $\pm$ SD, \%).", "tab:S1", "llc",
      ["Pipeline", "Model", "Accuracy"], rows, groups=groups)

s2 = pd.read_csv(RESULTS / "improved_ds1_cv.csv")
rows = [[r.features.replace("RRnorm", "normalised RR").replace("(= A6)", "(= A6)"), r.model.replace("gamma", "$\\gamma$"),
         f"{100 * r.cv_macro_f1:.2f}"] for _, r in s2.iterrows()]
write("tabS2_ds1cv", r"Patient-grouped 5-fold cross-validation within DS1 of all 32 candidate configurations of the "
      r"improved model (macro-F1 of pooled out-of-fold predictions, \%), sorted by score. DS2 was not used.",
      "tab:S2", "llc", ["Feature set", "Model", "Macro-F1"], rows)
print("written:", sorted(p.name for p in OUT.glob("*.tex")))
