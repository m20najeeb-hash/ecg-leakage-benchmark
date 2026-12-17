"""Audit of the numbers printed in the submitted manuscript.

1. Recomputes accuracy from every confusion matrix shown in Figures 4 and 6.
2. Checks whether each accuracy in Tables 3 and 4 is achievable at all with the
   stated test-set size (an accuracy is only achievable if accuracy * n_test is
   an integer, within rounding).
Run:  .venv\\Scripts\\python.exe 00_audit_reported_numbers.py
"""
import numpy as np
import pandas as pd

from common import RESULTS, metrics_from_cm

CLS = ["0", "1", "2", "3"]

# Confusion matrices transcribed from the submitted manuscript (rows = actual).
paper_cms = {
    "Fig4a RF (numeric)": [[99, 1, 1, 0], [0, 93, 0, 0], [1, 0, 90, 0], [0, 0, 1, 74]],
    "Fig4b DT (numeric)": [[99, 3, 0, 0], [0, 87, 0, 0], [1, 0, 85, 0], [0, 0, 0, 88]],
    "Fig4c SVM (numeric)": [[101, 0, 0, 0], [0, 92, 1, 0], [0, 0, 90, 1], [0, 0, 0, 75]],
    "Fig4d NB (numeric)": [[91, 0, 0, 0], [1, 87, 0, 0], [3, 0, 89, 0], [0, 0, 0, 89]],
    "Fig4e CNN (numeric)": [[101, 0, 0, 0], [0, 92, 1, 0], [0, 0, 90, 1], [0, 0, 0, 75]],
    "Fig6a CNN MIT-BIH 60:40": [[399, 0, 0, 0], [0, 287, 0, 0], [0, 0, 1, 1], [0, 2, 0, 388]],
    "Fig6b CNN MIT-BIH 70:30": [[297, 0, 0, 0], [0, 220, 0, 0], [0, 0, 1, 0], [0, 2, 0, 288]],
    "Fig6c CNN MIT-BIH 80:20": [[204, 0, 0, 0], [0, 146, 0, 1], [0, 0, 1, 0], [0, 1, 0, 186]],
}
rows = []
for name, cm in paper_cms.items():
    m = metrics_from_cm(np.array(cm), CLS)
    rows.append({"figure": name, "row_totals": np.array(cm).sum(1).tolist(), **{k: m[k] for k in
                 ["n_test", "n_correct", "accuracy", "macro_precision", "macro_recall", "macro_f1"]}})
cm_df = pd.DataFrame(rows)
for c in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
    cm_df[c] = (100 * cm_df[c]).round(2)

# Table accuracies versus achievable values.
table_acc = {
    ("Table3 numeric", "60:40", 480): {"DT": 97.29, "RF": 98.95, "SVM": 99.16, "NB": 98.54, "CNN": 99.63},
    ("Table3 numeric", "70:30", 360): {"DT": 98.88, "RF": 98.88, "SVM": 99.72, "NB": 98.88, "CNN": 99.75},
    ("Table3 numeric", "80:20", 240): {"DT": 97.08, "RF": 99.58, "SVM": 99.58, "NB": 99.16, "CNN": 99.81},
    ("Table4 MIT-BIH", "60:40", 1078): {"CNN": 99.63},
    ("Table4 MIT-BIH", "70:30", 808): {"CNN": 99.75},
    ("Table4 MIT-BIH", "80:20", 539): {"CNN": 99.81},
}
rows = []
for (table, split, n), accs in table_acc.items():
    for model, acc in accs.items():
        k = round(acc / 100 * n)
        nearest = 100 * k / n
        rows.append({"table": table, "split": split, "n_test": n, "model": model, "reported_acc": acc,
                     "nearest_achievable": round(nearest, 2),
                     "achievable(+-0.01)": abs(nearest - acc) <= 0.011})
ach_df = pd.DataFrame(rows)

with pd.option_context("display.width", 200, "display.max_columns", 20):
    print("=== Metrics recomputed from the manuscript's confusion matrices ===")
    print(cm_df.to_string(index=False))
    print("\n=== Are the table accuracies achievable with the stated test size? ===")
    print(ach_df.to_string(index=False))
cm_df.to_csv(RESULTS / "audit_confusion_matrices.csv", index=False)
ach_df.to_csv(RESULTS / "audit_table_accuracies.csv", index=False)
