"""Numeric ECG dataset (Kaggle 'ECG of Cardiac Ailments', ECGCvdata.csv).

Findings that motivated this script (see DIAGNOSIS.md):
  * Column RECORD is a running row number whose ranges coincide with the class
    (ARR 1-300, AFF 301-600, CHF 601-900, NSR 901-1200). The submitted notebooks
    used X = data.iloc[:, :-1], i.e. RECORD was a feature: label leakage.
  * The dataset ships no patient/subject identifier, so a patient-level split
    is NOT possible on this dataset. Results here are segment-level and must be
    read as optimistic; the patient-independent evidence comes from the
    MIT-BIH inter-patient experiment (03_mitbih_experiments.py).

Protocol:
  * 54 MODWPT/fiducial features supplied with the dataset (RECORD removed).
  * Pipeline fitted on training folds only: KNNImputer(k=3) -> StandardScaler
    -> [PCA(10)] -> classifier.
  * Main estimate: repeated stratified 5-fold CV (5 repeats, 25 fits), mean +/- SD.
  * Hold-out 60:40, 70:30, 80:20 (stratified, seed 42) kept for continuity with
    the manuscript; every reported number is computed from the saved confusion matrix.
  * Ablation: with vs without PCA; with RECORD (leaky, for illustration only).

Run: .venv\\Scripts\\python.exe 01_kaggle_experiments.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import KAGGLE_CSV, RESULTS, SEED, evaluate, save_cm, set_seeds

CSV = KAGGLE_CSV
CLASSES = ["NSR", "ARR", "AFF", "CHF"]


def models(seed=SEED):
    return {
        "DT": DecisionTreeClassifier(criterion="gini", min_samples_leaf=1, random_state=seed),
        "RF": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "NB": GaussianNB(),
        "SVM": SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=seed),
        "CNN": "cnn",
    }


def cnn_fit_predict(Xtr, ytr, Xte, seed):
    """1-D CNN of the submitted manuscript: 3 x Conv1D(64/128/256, k=3, ReLU, 'same'),
    Flatten, Dense(128, ReLU), Dropout(0.5), Dense(4, softmax); Adam lr=1e-3,
    batch 128, <= 100 epochs, early stopping (patience 10) on a 10 % stratified
    validation split taken from the TRAINING fold only."""
    import torch

    from cnn_torch import CNNFeat, fit, predict_proba

    torch.manual_seed(seed)
    m = fit(CNNFeat(Xtr.shape[1], 4), Xtr.astype(np.float32), ytr, seed=seed, epochs=100, patience=10,
            balanced=False)
    prob = predict_proba(m, Xte.astype(np.float32))
    return prob.argmax(1), prob


def run(model, Xtr, ytr, Xte, use_pca, seed=SEED):
    steps = [KNNImputer(n_neighbors=3), StandardScaler()]
    if use_pca:
        steps.append(PCA(n_components=10, random_state=seed))
    pre = make_pipeline(*steps).fit(Xtr)  # fitted on training data only
    Ztr, Zte = pre.transform(Xtr), pre.transform(Xte)
    if isinstance(model, str):
        return cnn_fit_predict(Ztr, ytr, Zte, seed)
    model.fit(Ztr, ytr)
    return model.predict(Zte), model.predict_proba(Zte)


def main():
    set_seeds()
    df = pd.read_csv(CSV)
    df = df.replace("?", np.nan)
    y = df["ECG_signal"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    feat = df.drop(columns=["ECG_signal", "RECORD"]).apply(pd.to_numeric, errors="coerce")
    X = feat.to_numpy(float)
    X_leaky = np.c_[df["RECORD"].to_numpy(float), X]
    print("samples:", len(y), "features:", X.shape[1], "missing values:", int(np.isnan(X).sum()))
    print("class counts:", dict(zip(CLASSES, np.bincount(y))))

    # --- leakage illustration: RECORD alone
    from sklearn.model_selection import cross_val_score
    acc_rec = cross_val_score(DecisionTreeClassifier(random_state=SEED), df[["RECORD"]], y, cv=5).mean()
    print(f"DT on RECORD column ONLY, 5-fold CV accuracy: {acc_rec:.4f}")

    # --- repeated CV (main estimate) + ablation
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    cv_rows = []
    configs = [("54 features, no PCA", X, False), ("54 features + PCA(10)", X, True),
               ("LEAKY: + RECORD, PCA(10)", X_leaky, True)]
    for cfg, XX, use_pca in configs:
        for name in models():
            if cfg.startswith("LEAKY") and name == "CNN":
                continue
            fold = []
            for k, (tr, te) in enumerate(rskf.split(XX, y)):
                mdl = models(SEED + k)[name]
                pred, prob = run(mdl, XX[tr], y[tr], XX[te], use_pca, SEED + k)
                fold.append(evaluate(y[te], pred, prob, CLASSES)[0])
            f = pd.DataFrame(fold)
            row = {"config": cfg, "model": name}
            for m in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
                      "macro_auc_ovr", "AFF_recall(Se)", "CHF_recall(Se)"]:
                row[m] = f"{100 * f[m].mean():.2f} ± {100 * f[m].std():.2f}"
            cv_rows.append(row)
            print(f"[CV] {cfg:28s} {name:4s} acc {row['accuracy']}  macroF1 {row['macro_f1']}")
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(RESULTS / "kaggle_repeated_cv.csv", index=False)

    # --- hold-out splits (continuity with the manuscript tables)
    ho_rows = []
    cm_dir = RESULTS / "cm_kaggle"
    cm_dir.mkdir(exist_ok=True)
    for split, ts in [("60:40", 0.4), ("70:30", 0.3), ("80:20", 0.2)]:
        tr, te = train_test_split(np.arange(len(y)), test_size=ts, stratify=y, random_state=SEED)
        for name, mdl in models().items():
            pred, prob = run(mdl, X[tr], y[tr], X[te], True)
            met, cm = evaluate(y[te], pred, prob, CLASSES)
            ho_rows.append({"split": split, "model": name, **met})
            save_cm(cm, CLASSES, cm_dir / f"holdout_{split.replace(':', '-')}_{name}", f"{name}, {split} hold-out")
            print(f"[HO] {split} {name:4s} {met['n_correct']}/{met['n_test']} acc {met['accuracy']:.4f}")
    ho = pd.DataFrame(ho_rows)
    ho.to_csv(RESULTS / "kaggle_holdout_full.csv", index=False)
    cols = ["split", "model", "n_test", "n_correct", "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "macro_auc_ovr"]
    hs = ho[cols].copy()
    for c in cols[4:]:
        hs[c] = (100 * hs[c]).round(2)
    hs.to_csv(RESULTS / "kaggle_holdout_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(cv.to_string(index=False))
        print(hs.to_string(index=False))


if __name__ == "__main__":
    main()
