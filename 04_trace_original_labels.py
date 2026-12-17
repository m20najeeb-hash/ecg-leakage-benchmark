"""Trace how the submitted MIT-BIH 'NSR/ARR/AF/CHF' classes were formed.

Re-applies the grouping of FeatureExtraction.ipynb (first 10 records, codes per class)
to the annotation files and counts beats per group, to compare with the label counts of
the DataSet.csv that was actually used (982 / 722 / 7 / 982).
"""
import importlib

import numpy as np
import pandas as pd

fb = importlib.import_module("02_mitbih_build_features")

records = [100, 101, 102, 103, 104, 105, 106, 107, 108, 112]
groups = {"N-group {1,28,2,3,7}": {1, 28, 2, 3, 7}, "V-group {33,31,32,5}": {33, 31, 32, 5},
          "U-group {12,13,14,16}": {12, 13, 14, 16}, "F-group {38}": {38}}
rows = []
for r in records:
    _, codes, _ = fb.read_atr(fb._find(f"{r}.atr", "atr"))
    codes = codes[2:-1]  # the notebook loops i = 2 .. len-2
    row = {"record": r}
    for g, s in groups.items():
        row[g] = int(np.isin(codes, list(s)).sum())
    rows.append(row)
df = pd.DataFrame(rows).set_index("record")
df.loc["total"] = df.sum()
print(df.to_string())
from common import ORIGINAL_DATASET_CSV  # noqa: E402  (feature file of the original submission)

used = pd.read_csv(ORIGINAL_DATASET_CSV, header=None)
print("\nDataSet.csv label counts:", used.iloc[:, -1].value_counts().sort_index().to_dict())
