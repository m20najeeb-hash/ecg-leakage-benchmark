"""Improved inter-patient MIT-BIH model (revision, optional extension).

Rule: DS2 is never used for any decision. Feature set, model, hyper-parameters
and class-probability weights are all selected by patient-grouped cross-validation
inside DS1 (StratifiedGroupKFold, groups = record, 5 folds, pooled out-of-fold
macro-F1). The selected configuration is then refitted on all of DS1 and
evaluated ONCE on DS2.

New features (all computed without labels):
  RRn   patient-normalised RR: RR_pre, RR_post, RR_local divided by the mean RR of
        the same record; RR_pre / RR_post; (RR_post - RR_pre) / record mean RR.
  MORPH per lead from the denoised beat (baseline = beat median):
        R, Q, S amplitudes; QRS width; P-wave window max / mean / position;
        T-wave window max / min; R amplitude relative to the record median;
        correlation and normalised RMS difference with the record's median beat
        (whole beat and P-wave window).
Candidate sets: C1 = A4 + RR (= A6, previous best), C2 = C1 + RRn,
  C3 = RR + RRn + MORPH (no wavelet/HOS), C4 = C2 + MORPH.

Run: .venv\\Scripts\\python.exe 07_mitbih_improved.py
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import RESULTS, SEED, evaluate, save_cm, set_seeds, write_json

CLASSES = ["N", "S", "V", "F"]
FS = 360
C = 96  # R-peak index inside the 192-sample beat
SVM_N_CAP = 12000


def load():
    z = np.load(RESULTS / "mitbih_beats.npz", allow_pickle=False)
    keep = z["y"] < 4
    d = {k: z[k][keep] for k in ["den", "feat_den", "rr", "y", "record"]}
    d["DS1"], d["DS2"] = z["DS1"], z["DS2"]
    return d


def per_record(values, rec, fn):
    out = np.empty(len(values), dtype=float) if values.ndim == 1 else np.empty_like(values, dtype=float)
    for r in np.unique(rec):
        m = rec == r
        out[m] = fn(values[m])
    return out


def rr_normalised(rr, rec):
    pre, post, local = rr[:, 0], rr[:, 1], rr[:, 2]
    mean_rr = per_record(pre, rec, lambda v: np.full(len(v), v.mean()))
    return np.stack([pre / mean_rr, post / mean_rr, local / mean_rr, pre / post, (post - pre) / mean_rr], axis=1)


def morphology(den, rec):
    feats = []
    for lead in (0, 1):
        x = den[:, lead, :].astype(float)
        b = x - np.median(x, axis=1, keepdims=True)
        R = b[:, C - 6:C + 7].max(axis=1)
        Rabs = np.abs(b[:, C - 6:C + 7]).max(axis=1) + 1e-6
        Q = b[:, C - 18:C].min(axis=1)
        S = b[:, C:C + 20].min(axis=1)
        dx = np.abs(np.diff(b[:, C - 22:C + 26], axis=1))
        width = (dx > 0.15 * dx.max(axis=1, keepdims=True)).sum(axis=1) / FS
        P = b[:, 6:C - 25]
        p_max, p_mean, p_pos = P.max(axis=1), P.mean(axis=1), P.argmax(axis=1) / FS
        T = b[:, C + 36:]
        t_max, t_min = T.max(axis=1), T.min(axis=1)
        r_rel = Rabs / per_record(Rabs, rec, lambda v: np.full(len(v), np.median(v)))
        corr_all, rms_all, corr_p = np.empty(len(b)), np.empty(len(b)), np.empty(len(b))
        for r in np.unique(rec):
            m = np.flatnonzero(rec == r)
            tpl = np.median(b[m], axis=0)
            for seg, out_c, out_r in ((slice(None), corr_all, rms_all), (slice(6, C - 25), corr_p, None)):
                xs = b[m][:, seg]
                ts = tpl[seg]
                xc = xs - xs.mean(axis=1, keepdims=True)
                tc = ts - ts.mean()
                out_c[m] = (xc @ tc) / (np.linalg.norm(xc, axis=1) * np.linalg.norm(tc) + 1e-9)
                if out_r is not None:
                    out_r[m] = np.sqrt(((xs - ts) ** 2).mean(axis=1)) / (ts.std() + 1e-9)
        feats.append(np.stack([R, Q, S, width, p_max, p_mean, p_pos, t_max, t_min, r_rel,
                               corr_all, rms_all, corr_p], axis=1))
    return np.concatenate(feats, axis=1)


def candidate_sets(d):
    rrn = rr_normalised(d["rr"], d["record"])
    mor = morphology(d["den"], d["record"])
    a4, rr = d["feat_den"], d["rr"]
    return {
        "C1 A4 + RR (= A6)": np.c_[a4, rr],
        "C2 A4 + RR + RRnorm": np.c_[a4, rr, rrn],
        "C3 RR + RRnorm + morphology": np.c_[rr, rrn, mor],
        "C4 A4 + RR + RRnorm + morphology": np.c_[a4, rr, rrn, mor],
    }


def model_grid(seed=SEED):
    g = {}
    for leaf in (2, 10):
        g[f"RF leaf={leaf}"] = lambda leaf=leaf: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=leaf, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    for lr, depth in ((0.05, None), (0.1, 6)):
        g[f"HGB lr={lr} depth={depth}"] = lambda lr=lr, depth=depth: HistGradientBoostingClassifier(
            learning_rate=lr, max_depth=depth, max_iter=300, class_weight="balanced", random_state=seed)
    for Cc, gamma in ((1, "scale"), (10, "scale"), (1, 0.01), (10, 0.01)):
        g[f"SVM C={Cc} gamma={gamma}"] = lambda Cc=Cc, gamma=gamma: SVC(
            kernel="rbf", C=Cc, gamma=gamma, class_weight="balanced", probability=True, random_state=seed)
    return g


def fit_predict_proba(make_model, name, Xtr, ytr, Xte, seed=SEED):
    if name.startswith("SVM"):
        rng = np.random.default_rng(seed)
        n_idx = np.flatnonzero(ytr == 0)
        drop = rng.choice(n_idx, max(0, len(n_idx) - SVM_N_CAP), replace=False)
        m = np.ones(len(ytr), bool)
        m[drop] = False
        Xtr, ytr = Xtr[m], ytr[m]
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), make_model())
    pipe.fit(Xtr, ytr)
    p = np.zeros((len(Xte), 4))
    p[:, pipe.classes_] = pipe.predict_proba(Xte)
    return p


def oof_proba(make_model, name, X, y, groups, folds):
    p = np.zeros((len(y), 4))
    for tr, va in folds:
        p[va] = fit_predict_proba(make_model, name, X[tr], y[tr], X[va])
    return p


def tune_weights(p, y):
    grid = (0.5, 1, 2, 4, 8)
    best = (f1_score(y, p.argmax(1), average="macro"), (1, 1, 1, 1))
    for ws, wv, wf in itertools.product(grid, grid, grid):
        w = np.array([1, ws, wv, wf])
        s = f1_score(y, (p * w).argmax(1), average="macro")
        if s > best[0]:
            best = (s, tuple(w))
    return best


def main():
    set_seeds()
    d = load()
    y, rec = d["y"], d["record"]
    tr = np.flatnonzero(np.isin(rec, d["DS1"]))
    te = np.flatnonzero(np.isin(rec, d["DS2"]))
    assert not set(rec[tr]) & set(rec[te])
    t0 = time.time()
    sets = candidate_sets(d)
    print(f"features built ({time.time() - t0:.0f}s):", {k: v.shape[1] for k, v in sets.items()})

    ytr, gtr = y[tr], rec[tr]
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(tr, ytr, gtr))
    for i, (a, b) in enumerate(folds):
        print(f"fold {i}: val records {sorted(set(gtr[b]))} classes {np.bincount(ytr[b], minlength=4)}")

    rows, oofs = [], {}
    for (fs, X), (mname, make) in itertools.product(sets.items(), model_grid().items()):
        t1 = time.time()
        p = oof_proba(make, mname, X[tr], ytr, gtr, folds)
        f1 = f1_score(ytr, p.argmax(1), average="macro")
        rows.append({"features": fs, "model": mname, "cv_macro_f1": f1})
        oofs[(fs, mname)] = p
        print(f"[DS1-CV] {fs:34s} {mname:22s} macro-F1 {f1:.4f} ({time.time() - t1:.0f}s)", flush=True)
    cv = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    cv.to_csv(RESULTS / "improved_ds1_cv.csv", index=False)

    best_fs, best_m = cv.iloc[0]["features"], cv.iloc[0]["model"]
    cv_f1_w, w = tune_weights(oofs[(best_fs, best_m)], ytr)
    print(f"selected: {best_fs} | {best_m}; DS1-CV macro-F1 {cv.iloc[0]['cv_macro_f1']:.4f}; "
          f"with class weights {w}: {cv_f1_w:.4f}")

    # ---- single evaluation on DS2
    X = sets[best_fs]
    p = fit_predict_proba(model_grid()[best_m], best_m, X[tr], ytr, X[te])
    out = {}
    for tag, prob in (("unweighted", p), ("class-weighted", p * np.array(w))):
        met, cm = evaluate(y[te], prob.argmax(1), prob, CLASSES)
        out[tag] = met
        save_cm(cm, CLASSES, RESULTS / "cm_mitbih" / f"P1_improved_{tag}", f"Improved ({tag}): {best_fs} | {best_m}")
        print(f"[DS2] {tag}: acc {met['accuracy']:.4f} macroF1 {met['macro_f1']:.4f} "
              f"S-Se {met['S_recall(Se)']:.3f} S+P {met['S_precision(+P)']:.3f} "
              f"V-Se {met['V_recall(Se)']:.3f} V+P {met['V_precision(+P)']:.3f} F-Se {met['F_recall(Se)']:.3f}")
    write_json({
        "selected_features": best_fs, "selected_model": best_m,
        "ds1_cv_macro_f1": float(cv.iloc[0]["cv_macro_f1"]), "class_weights": [float(v) for v in w],
        "ds1_cv_macro_f1_weighted": float(cv_f1_w), "ds2": out,
        "folds": [sorted(map(int, set(gtr[b]))) for _, b in folds]}, RESULTS / "improved_final.json")


if __name__ == "__main__":
    main()
