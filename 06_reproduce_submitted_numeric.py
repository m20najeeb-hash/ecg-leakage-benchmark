"""Reproduce the SUBMITTED numeric-dataset pipeline (new/new/DT.ipynb etc.) to locate the leak.

Submitted pipeline: mean-impute on all data -> X = all columns except label (RECORD included)
-> PCA(10) fitted on ALL data, on UNSCALED features -> random split -> StandardScaler -> classifier.
Because PCA is unscaled, the first component is dominated by RECORD (variance ~1.2e5), which
encodes the class. We run it with and without RECORD over 20 random 70:30 splits.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import KAGGLE_CSV, RESULTS

df = pd.read_csv(KAGGLE_CSV).replace("?", np.nan)
y = df["ECG_signal"].astype("category").cat.codes.to_numpy()
feats = df.drop(columns=["ECG_signal"]).apply(pd.to_numeric, errors="coerce")
feats = feats.fillna(feats.mean())

pca_all = PCA(10).fit(feats)
load = pd.Series(np.abs(pca_all.components_[0]), index=feats.columns).sort_values(ascending=False)
print("PC1 explained variance ratio (unscaled, with RECORD): %.3f" % pca_all.explained_variance_ratio_[0])
print("Top |loadings| on PC1:\n", load.head(3).round(3).to_string())
print("corr(PC1, RECORD) = %.3f" % np.corrcoef(pca_all.transform(feats)[:, 0], feats["RECORD"])[0, 1])

models = {"DT": lambda s: DecisionTreeClassifier(random_state=42), "RF": lambda s: RandomForestClassifier(random_state=s),
          "NB": lambda s: GaussianNB(), "SVM": lambda s: SVC()}
rows = []
for variant, X in [("submitted (RECORD kept)", feats.to_numpy()), ("RECORD removed", feats.drop(columns="RECORD").to_numpy())]:
    Z = PCA(10).fit_transform(X)                      # unscaled PCA on all data, as submitted
    for name, mk in models.items():
        accs = []
        for s in range(20):
            Xtr, Xte, ytr, yte = train_test_split(Z, y, test_size=0.3, random_state=s)
            sc = StandardScaler().fit(Xtr)
            m = mk(s).fit(sc.transform(Xtr), ytr)
            accs.append((m.predict(sc.transform(Xte)) == yte).mean())
        rows.append({"pipeline": variant, "model": name, "acc_mean_%": round(100 * np.mean(accs), 2),
                     "acc_sd_%": round(100 * np.std(accs), 2)})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv(RESULTS / "reproduce_submitted_numeric.csv", index=False)
