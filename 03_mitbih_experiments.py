"""MIT-BIH experiments for the revision.

Protocol P1 (main result): INTER-PATIENT split of de Chazal et al. (2004),
  train on DS1 records, test on DS2 records; no record contributes beats to
  both sets. AAMI classes N, S, V, F (Q has too few beats in non-paced records
  and is excluded, as is customary).
Protocol P0 (for comparison only): INTRA-PATIENT random 80:20 split of beats,
  i.e. the protocol of the submitted manuscript. Shown to quantify how much the
  random beat split inflates performance (Reviewers 1.3, 3.3).

All preprocessing (imputation, scaling, PCA) lives inside a sklearn Pipeline
that is fitted on the training partition only.

Ablation (Reviewers 1.6, 2.3): same DS1 -> DS2 split for every row.
  A1 raw beat samples (no wavelet stage)       A2 DWT stats, no denoising
  A3 DWT stats + db6 denoising                 A4 A3 + cumulants + bicoherence (proposed)
  A5 A4 + PCA (95 % variance)                  A6 A4 + RR intervals (extension)
  CNN-raw: 1-D CNN on denoised two-lead beats;  CNN-feat: the submitted 1-D CNN on A5;
  CNN-raw+RR: 1-D CNN with RR intervals concatenated before the dense layer.

Run: .venv\\Scripts\\python.exe 03_mitbih_experiments.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import RESULTS, SEED, evaluate, save_cm, set_seeds

CLASSES = ["N", "S", "V", "F"]
SVM_N_CAP = 12000  # SVM training: Normal beats randomly capped (RBF SVM is O(n^2))
CNN_SEEDS = [42, 43, 44]


def load():
    z = np.load(RESULTS / "mitbih_beats.npz", allow_pickle=False)
    keep = z["y"] < 4  # drop Q
    d = {k: z[k][keep] for k in ["raw", "den", "feat_den", "feat_raw", "rr", "y", "record"]}
    d["DS1"], d["DS2"] = z["DS1"], z["DS2"]
    return d


def classical_models(seed=SEED):
    return {
        "DT": DecisionTreeClassifier(criterion="gini", min_samples_leaf=5, class_weight="balanced", random_state=seed),
        "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=seed),
        "NB": GaussianNB(),
        "SVM": SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced", probability=True, random_state=seed),
    }


def feature_sets(d):
    ds = d["raw"][:, :, ::4].reshape(len(d["y"]), -1)  # 2 leads x 48 samples
    return {
        "A1 raw samples": (ds, False),
        "A2 DWT stats (no denoise)": (d["feat_raw"][:, [*range(10), *range(13, 23)]], False),
        "A3 DWT stats + denoise": (d["feat_den"][:, [*range(10), *range(13, 23)]], False),
        "A4 + cumulants + bicoherence": (d["feat_den"], False),
        "A5 A4 + PCA(95%)": (d["feat_den"], True),
        "A6 A4 + RR intervals": (np.c_[d["feat_den"], d["rr"]], False),
    }


def fit_predict(model, Xtr, ytr, Xte, use_pca, name, seed=SEED):
    steps = [SimpleImputer(strategy="median"), StandardScaler()]
    if use_pca:
        steps.append(PCA(n_components=0.95, svd_solver="full", random_state=seed))
    pipe = make_pipeline(*steps, model)
    if name == "SVM":
        rng = np.random.default_rng(seed)
        n_idx = np.flatnonzero(ytr == 0)
        drop = rng.choice(n_idx, max(0, len(n_idx) - SVM_N_CAP), replace=False)
        m = np.ones(len(ytr), bool)
        m[drop] = False
        Xtr, ytr = Xtr[m], ytr[m]
    pipe.fit(Xtr, ytr)
    return pipe.predict(Xte), pipe.predict_proba(Xte)


# ---------------------------------------------------------------- CNN
def run_cnns(d, tr, te, tag, results, cms):
    import torch

    from cnn_torch import CNNFeat, CNNRaw, fit, predict_proba

    beats = d["den"].transpose(0, 2, 1)  # (n, 192, 2)
    sd = beats[tr].std(axis=(0, 1))
    B = ((beats - beats.mean(axis=1, keepdims=True)) / sd).astype(np.float32)  # per-beat baseline, train scale
    RR = StandardScaler().fit(d["rr"][tr]).transform(d["rr"]).astype(np.float32)
    feat_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              PCA(n_components=0.95, svd_solver="full")).fit(d["feat_den"][tr])
    F = feat_pipe.transform(d["feat_den"]).astype(np.float32)
    variants = {
        "CNN-feat (submitted CNN on A5)": (lambda: CNNFeat(F.shape[1], 4), F),
        "CNN-raw (denoised beats)": (lambda: CNNRaw(0, 4), B),
        "CNN-raw + RR": (lambda: CNNRaw(RR.shape[1], 4), [B, RR]),
    }
    pick = lambda X, i: [x[i] for x in X] if isinstance(X, list) else X[i]
    for name, (builder, X) in variants.items():
        runs = []
        for s in CNN_SEEDS:
            t0 = time.time()
            torch.manual_seed(s)
            m = fit(builder(), pick(X, tr), d["y"][tr], seed=s, epochs=40, patience=6, balanced=True)
            prob = predict_proba(m, pick(X, te))
            met, cm = evaluate(d["y"][te], prob.argmax(1), prob, CLASSES)
            runs.append(met)
            print(f"  [{tag}] {name} seed {s}: acc {met['accuracy']:.4f} macroF1 {met['macro_f1']:.4f} "
                  f"({time.time() - t0:.0f}s)")
            if s == CNN_SEEDS[0]:
                cms[(tag, name)] = cm
        df = pd.DataFrame(runs)
        row = {"protocol": tag, "features": name, "model": "CNN", **df.mean(numeric_only=True).to_dict()}
        for k in ["accuracy", "macro_f1", "balanced_accuracy"]:
            row[k + "_sd"] = df[k].std()
        results.append(row)


def main():
    set_seeds()
    d = load()
    y, rec = d["y"], d["record"]
    tr = np.isin(rec, d["DS1"])
    te = np.isin(rec, d["DS2"])
    assert not set(rec[tr]) & set(rec[te]), "record overlap between train and test"
    print("DS1 train records:", sorted(set(rec[tr])))
    print("DS2 test  records:", sorted(set(rec[te])))
    print("train beats per class:", dict(zip(CLASSES, np.bincount(y[tr], minlength=4))))
    print("test  beats per class:", dict(zip(CLASSES, np.bincount(y[te], minlength=4))))
    results, cms = [], {}

    # P1 inter-patient + ablation
    for fs_name, (X, use_pca) in feature_sets(d).items():
        for name, model in classical_models().items():
            t0 = time.time()
            pred, prob = fit_predict(model, X[tr], y[tr], X[te], use_pca, name)
            met, cm = evaluate(y[te], pred, prob, CLASSES)
            results.append({"protocol": "P1 inter-patient DS1->DS2", "features": fs_name, "model": name, **met})
            cms[("P1", f"{fs_name} | {name}")] = cm
            print(f"[P1] {fs_name:32s} {name:4s} acc {met['accuracy']:.4f} macroF1 {met['macro_f1']:.4f} "
                  f"S-Se {met['S_recall(Se)']:.3f} V-Se {met['V_recall(Se)']:.3f} ({time.time() - t0:.0f}s)")
    run_cnns(d, np.flatnonzero(tr), np.flatnonzero(te), "P1 inter-patient DS1->DS2", results, cms)

    # P0 intra-patient (submitted protocol), same records, random 80:20 beat split
    all_idx = np.flatnonzero(tr | te)
    p0_tr, p0_te = train_test_split(all_idx, test_size=0.2, stratify=y[all_idx], random_state=SEED)
    X = d["feat_den"]
    for name, model in classical_models().items():
        pred, prob = fit_predict(model, X[p0_tr], y[p0_tr], X[p0_te], False, name)
        met, cm = evaluate(y[p0_te], pred, prob, CLASSES)
        results.append({"protocol": "P0 intra-patient random 80:20", "features": "A4 + cumulants + bicoherence",
                        "model": name, **met})
        cms[("P0", f"A4 | {name}")] = cm
        print(f"[P0] A4 {name:4s} acc {met['accuracy']:.4f} macroF1 {met['macro_f1']:.4f}")
    run_cnns(d, p0_tr, p0_te, "P0 intra-patient random 80:20", results, cms)

    res = pd.DataFrame(results)
    res.to_csv(RESULTS / "mitbih_results_full.csv", index=False)
    cols = ["protocol", "features", "model", "n_test", "accuracy", "balanced_accuracy", "macro_f1",
            "N_recall(Se)", "S_recall(Se)", "S_precision(+P)", "V_recall(Se)", "V_precision(+P)",
            "F_recall(Se)", "F_precision(+P)", "macro_auc_ovr", "accuracy_sd", "macro_f1_sd"]
    summary = res[[c for c in cols if c in res]].copy()
    for c in summary.columns[4:]:
        summary[c] = (100 * summary[c]).round(2)
    summary.to_csv(RESULTS / "mitbih_results_summary.csv", index=False)
    cm_dir = RESULTS / "cm_mitbih"
    cm_dir.mkdir(exist_ok=True)
    for (tag, name), cm in cms.items():
        safe = "".join(ch if ch.isalnum() else "_" for ch in f"{tag}_{name}")[:90]
        save_cm(cm, CLASSES, cm_dir / safe, f"{tag}: {name}")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
