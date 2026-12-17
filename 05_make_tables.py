"""Turn result CSVs into Markdown tables for the manuscript (no hand-copying of numbers).

Run after 01_ and 03_. Writes results/TABLES.md
"""
import numpy as np
import pandas as pd

from common import RESULTS

out = []


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(lines)


# ---------------- numeric dataset
cv = RESULTS / "kaggle_repeated_cv.csv"
if cv.exists():
    df = pd.read_csv(cv)
    out.append("## Table 3. Numeric dataset, repeated stratified 5-fold CV (5 × 5 = 25 folds), mean ± SD (%)\n")
    out.append(md(df.rename(columns={"AFF_recall(Se)": "AF Se", "CHF_recall(Se)": "CHF Se",
                                     "macro_auc_ovr": "macro AUC"})))
ho = RESULTS / "kaggle_holdout_summary.csv"
if ho.exists():
    df = pd.read_csv(ho)
    df["correct/n"] = df["n_correct"].astype(str) + "/" + df["n_test"].astype(str)
    df = df[["split", "model", "correct/n", "accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc_ovr"]]
    out.append("\n\n## Table 4. Numeric dataset, single stratified hold-out splits, 54 features + PCA(10) (%)\n")
    out.append(md(df))

# ---------------- MIT-BIH
mb = RESULTS / "mitbih_results_summary.csv"
if mb.exists():
    df = pd.read_csv(mb)

    def fmt(r, k):
        v = r[k]
        sd = r.get(k + "_sd", np.nan)
        return f"{v:.2f} ± {sd:.2f}" if not np.isnan(sd) else f"{v:.2f}"

    def table(sub):
        rows = []
        for _, r in sub.iterrows():
            rows.append({"features": r["features"], "model": r["model"], "Acc": fmt(r, "accuracy"),
                         "Bal. acc": fmt(r, "balanced_accuracy"), "Macro-F1": fmt(r, "macro_f1"),
                         "N Se": f"{r['N_recall(Se)']:.1f}",
                         "S Se / +P": f"{r['S_recall(Se)']:.1f} / {r['S_precision(+P)']:.1f}",
                         "V Se / +P": f"{r['V_recall(Se)']:.1f} / {r['V_precision(+P)']:.1f}",
                         "F Se / +P": f"{r['F_recall(Se)']:.1f} / {r['F_precision(+P)']:.1f}"})
        return md(pd.DataFrame(rows))

    p1 = df[df.protocol.str.startswith("P1")]
    p0 = df[df.protocol.str.startswith("P0")]
    out.append("\n\n## Table 6. MIT-BIH inter-patient (DS1 → DS2) ablation, AAMI classes N/S/V/F (%)\n")
    out.append(table(p1))
    out.append("\n\n## Table 5. Effect of the evaluation protocol: proposed features (A4) and CNNs (%)\n")
    best = p1[p1.features.str.startswith("A4 +") | p1.model.eq("CNN")].copy()
    best["features"] = "inter-patient — " + best["features"]
    p0b = p0.copy()
    p0b["features"] = "intra-patient (beat split) — " + p0b["features"]
    out.append(table(pd.concat([p0b, best])))
    full = pd.read_csv(RESULTS / "mitbih_results_full.csv")
    n = full[full.protocol.str.startswith("P1")].iloc[0]
    out.append(f"\n\nDS2 test beats: N {int(n['N_support'])}, S {int(n['S_support'])}, "
               f"V {int(n['V_support'])}, F {int(n['F_support'])}.")

imp = RESULTS / "improved_final.json"
if imp.exists():
    import json

    j = json.loads(imp.read_text(encoding="utf-8"))
    rows = []
    for tag, m in j["ds2"].items():
        rows.append({"features": j["selected_features"], "model": f"{j['selected_model']} ({tag})",
                     "Acc": f"{100 * m['accuracy']:.2f}", "Bal. acc": f"{100 * m['balanced_accuracy']:.2f}",
                     "Macro-F1": f"{100 * m['macro_f1']:.2f}", "N Se": f"{100 * m['N_recall(Se)']:.1f}",
                     **{f"{c} Se / +P": f"{100 * m[f'{c}_recall(Se)']:.1f} / {100 * m[f'{c}_precision(+P)']:.1f}"
                        for c in "SVF"}})
    cvt = pd.read_csv(RESULTS / "improved_ds1_cv.csv")
    cvt["cv_macro_f1"] = (100 * cvt["cv_macro_f1"]).round(2)
    out.append("\n\n## Table 7. Improved model: selected by patient-grouped 5-fold CV on DS1 only, "
               "tested once on DS2 (%)\n")
    out.append(md(pd.DataFrame(rows)))
    out.append(f"\n\nDS1-CV macro-F1 of the selected configuration: {100 * j['ds1_cv_macro_f1']:.2f} % "
               f"(with class weights N/S/V/F = {j['class_weights']}: {100 * j['ds1_cv_macro_f1_weighted']:.2f} %).")
    out.append("\n\n## Table S2. DS1 patient-grouped CV of all candidate configurations (macro-F1, %)\n")
    out.append(md(cvt))

(RESULTS / "TABLES.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
