## Table 3. Numeric dataset, repeated stratified 5-fold CV (5 × 5 = 25 folds), mean ± SD (%)

| config | model | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | macro AUC | AF Se | CHF Se |
|---|---|---|---|---|---|---|---|---|---|
| 54 features, no PCA | DT | 96.67 ± 0.77 | 96.67 ± 0.77 | 96.70 ± 0.77 | 96.67 ± 0.77 | 96.66 ± 0.77 | 97.78 ± 0.51 | 93.13 ± 2.32 | 93.87 ± 2.53 |
| 54 features, no PCA | RF | 98.92 ± 0.64 | 98.92 ± 0.64 | 98.94 ± 0.62 | 98.92 ± 0.64 | 98.92 ± 0.64 | 99.96 ± 0.03 | 97.27 ± 2.03 | 98.40 ± 1.40 |
| 54 features, no PCA | NB | 88.90 ± 2.20 | 88.90 ± 2.20 | 89.98 ± 1.94 | 88.90 ± 2.20 | 89.08 ± 2.15 | 97.71 ± 0.72 | 88.93 ± 4.11 | 80.13 ± 6.01 |
| 54 features, no PCA | SVM | 98.40 ± 0.73 | 98.40 ± 0.73 | 98.44 ± 0.72 | 98.40 ± 0.73 | 98.40 ± 0.73 | 99.90 ± 0.08 | 95.40 ± 2.32 | 98.80 ± 1.56 |
| 54 features, no PCA | CNN | 98.17 ± 1.01 | 98.17 ± 1.01 | 98.21 ± 0.99 | 98.17 ± 1.01 | 98.17 ± 1.01 | 99.85 ± 0.12 | 95.80 ± 2.73 | 97.27 ± 3.08 |
| 54 features + PCA(10) | DT | 91.97 ± 1.55 | 91.97 ± 1.55 | 92.17 ± 1.47 | 91.97 ± 1.55 | 91.99 ± 1.51 | 94.64 ± 1.03 | 86.87 ± 4.37 | 87.47 ± 4.59 |
| 54 features + PCA(10) | RF | 96.87 ± 0.91 | 96.87 ± 0.91 | 96.93 ± 0.88 | 96.87 ± 0.91 | 96.87 ± 0.91 | 99.65 ± 0.19 | 95.13 ± 2.92 | 93.87 ± 2.75 |
| 54 features + PCA(10) | NB | 86.57 ± 2.51 | 86.57 ± 2.51 | 87.03 ± 2.30 | 86.57 ± 2.51 | 86.61 ± 2.49 | 96.28 ± 1.07 | 87.27 ± 4.76 | 77.27 ± 6.12 |
| 54 features + PCA(10) | SVM | 97.45 ± 0.94 | 97.45 ± 0.94 | 97.51 ± 0.91 | 97.45 ± 0.94 | 97.45 ± 0.95 | 99.70 ± 0.16 | 93.33 ± 3.47 | 97.00 ± 2.20 |
| 54 features + PCA(10) | CNN | 96.95 ± 1.35 | 96.95 ± 1.35 | 97.03 ± 1.32 | 96.95 ± 1.35 | 96.95 ± 1.36 | 99.64 ± 0.29 | 93.73 ± 3.74 | 94.87 ± 4.02 |
| LEAKY: + RECORD, PCA(10) | DT | 91.78 ± 1.94 | 91.78 ± 1.94 | 91.94 ± 1.89 | 91.78 ± 1.94 | 91.77 ± 1.96 | 94.52 ± 1.29 | 86.67 ± 6.25 | 86.33 ± 4.54 |
| LEAKY: + RECORD, PCA(10) | RF | 96.20 ± 1.29 | 96.20 ± 1.29 | 96.30 ± 1.22 | 96.20 ± 1.29 | 96.21 ± 1.28 | 99.63 ± 0.19 | 94.60 ± 3.83 | 92.73 ± 3.11 |
| LEAKY: + RECORD, PCA(10) | NB | 85.88 ± 2.45 | 85.88 ± 2.45 | 86.28 ± 2.39 | 85.88 ± 2.45 | 85.86 ± 2.47 | 96.60 ± 1.07 | 85.93 ± 5.05 | 79.93 ± 5.72 |
| LEAKY: + RECORD, PCA(10) | SVM | 95.85 ± 1.13 | 95.85 ± 1.13 | 95.89 ± 1.12 | 95.85 ± 1.13 | 95.84 ± 1.13 | 99.47 ± 0.25 | 91.40 ± 3.59 | 92.33 ± 2.68 |


## Table 4. Numeric dataset, single stratified hold-out splits, 54 features + PCA(10) (%)

| split | model | correct/n | accuracy | macro_precision | macro_recall | macro_f1 | macro_auc_ovr |
|---|---|---|---|---|---|---|---|
| 60:40 | DT | 419/480 | 87.29 | 87.49 | 87.29 | 87.37 | 91.53 |
| 60:40 | RF | 462/480 | 96.25 | 96.24 | 96.25 | 96.25 | 99.55 |
| 60:40 | NB | 416/480 | 86.67 | 86.69 | 86.67 | 86.62 | 95.8 |
| 60:40 | SVM | 464/480 | 96.67 | 96.66 | 96.67 | 96.66 | 99.55 |
| 60:40 | CNN | 464/480 | 96.67 | 96.7 | 96.67 | 96.66 | 99.34 |
| 70:30 | DT | 312/360 | 86.67 | 87.23 | 86.67 | 86.83 | 91.11 |
| 70:30 | RF | 347/360 | 96.39 | 96.41 | 96.39 | 96.39 | 99.55 |
| 70:30 | NB | 308/360 | 85.56 | 85.77 | 85.56 | 85.6 | 96.46 |
| 70:30 | SVM | 349/360 | 96.94 | 96.97 | 96.94 | 96.94 | 99.58 |
| 70:30 | CNN | 335/360 | 93.06 | 93.13 | 93.06 | 93.06 | 98.61 |
| 80:20 | DT | 217/240 | 90.42 | 90.58 | 90.42 | 90.46 | 93.61 |
| 80:20 | RF | 230/240 | 95.83 | 95.9 | 95.83 | 95.8 | 99.71 |
| 80:20 | NB | 210/240 | 87.5 | 87.72 | 87.5 | 87.5 | 97.34 |
| 80:20 | SVM | 234/240 | 97.5 | 97.53 | 97.5 | 97.5 | 99.74 |
| 80:20 | CNN | 235/240 | 97.92 | 97.92 | 97.92 | 97.92 | 99.73 |


## Table 6. MIT-BIH inter-patient (DS1 → DS2) ablation, AAMI classes N/S/V/F (%)

| features | model | Acc | Bal. acc | Macro-F1 | N Se | S Se / +P | V Se / +P | F Se / +P |
|---|---|---|---|---|---|---|---|---|
| A1 raw samples | DT | 76.99 | 46.91 | 38.59 | 80.3 | 13.0 / 5.7 | 75.3 / 36.9 | 19.1 / 7.2 |
| A1 raw samples | RF | 92.29 | 44.86 | 43.31 | 97.8 | 0.0 / 0.0 | 80.9 / 71.6 | 0.8 / 9.7 |
| A1 raw samples | NB | 21.82 | 34.50 | 23.32 | 18.1 | 48.6 / 7.1 | 58.4 / 43.5 | 12.9 / 0.2 |
| A1 raw samples | SVM | 63.68 | 42.35 | 36.56 | 65.0 | 16.5 / 5.9 | 79.7 / 48.2 | 8.2 / 0.4 |
| A2 DWT stats (no denoise) | DT | 67.64 | 42.11 | 33.12 | 69.8 | 25.4 / 9.8 | 70.2 / 25.6 | 3.1 / 0.4 |
| A2 DWT stats (no denoise) | RF | 92.07 | 42.61 | 42.17 | 98.1 | 0.1 / 25.0 | 72.2 / 73.5 | 0.0 / 0.0 |
| A2 DWT stats (no denoise) | NB | 52.70 | 35.10 | 23.30 | 52.9 | 1.0 / 0.5 | 85.7 / 14.0 | 0.8 / 0.2 |
| A2 DWT stats (no denoise) | SVM | 59.36 | 41.54 | 32.59 | 59.8 | 23.4 / 5.4 | 81.5 / 34.1 | 1.6 / 0.1 |
| A3 DWT stats + denoise | DT | 69.64 | 34.49 | 30.69 | 73.8 | 4.4 / 2.8 | 57.2 / 27.4 | 2.6 / 0.2 |
| A3 DWT stats + denoise | RF | 91.82 | 42.80 | 41.84 | 97.8 | 0.1 / 40.0 | 73.3 / 69.9 | 0.0 / 0.0 |
| A3 DWT stats + denoise | NB | 54.26 | 35.30 | 23.90 | 54.7 | 1.0 / 0.5 | 84.7 / 14.7 | 0.8 / 0.2 |
| A3 DWT stats + denoise | SVM | 54.61 | 39.74 | 31.33 | 54.5 | 20.4 / 4.7 | 82.3 / 34.8 | 1.8 / 0.1 |
| A4 + cumulants + bicoherence | DT | 68.74 | 36.10 | 30.46 | 72.4 | 6.4 / 2.9 | 61.7 / 25.1 | 3.9 / 0.5 |
| A4 + cumulants + bicoherence | RF | 89.87 | 41.40 | 39.63 | 95.9 | 0.2 / 100.0 | 69.3 / 58.4 | 0.3 / 0.3 |
| A4 + cumulants + bicoherence | NB | 57.16 | 36.75 | 25.64 | 57.8 | 1.6 / 0.6 | 86.9 / 17.8 | 0.8 / 0.1 |
| A4 + cumulants + bicoherence | SVM | 53.37 | 39.76 | 29.67 | 53.2 | 26.8 / 7.3 | 77.0 / 26.6 | 2.1 / 0.1 |
| A5 A4 + PCA(95%) | DT | 65.08 | 30.53 | 26.82 | 69.5 | 6.9 / 2.3 | 44.7 / 16.5 | 1.0 / 0.2 |
| A5 A4 + PCA(95%) | RF | 87.56 | 36.19 | 34.45 | 94.7 | 0.1 / 100.0 | 50.0 / 40.0 | 0.0 / 0.0 |
| A5 A4 + PCA(95%) | NB | 87.30 | 31.71 | 32.62 | 95.8 | 0.0 / 0.0 | 31.0 / 45.8 | 0.0 / 0.0 |
| A5 A4 + PCA(95%) | SVM | 55.28 | 35.33 | 27.78 | 56.5 | 15.8 / 5.4 | 67.1 / 21.9 | 1.8 / 0.1 |
| A6 A4 + RR intervals | DT | 70.21 | 56.63 | 39.49 | 72.2 | 27.0 / 17.8 | 69.1 / 37.5 | 58.2 / 3.0 |
| A6 A4 + RR intervals | RF | 92.71 | 47.68 | 47.52 | 97.5 | 0.6 / 5.6 | 89.8 / 92.4 | 2.8 / 1.4 |
| A6 A4 + RR intervals | NB | 70.11 | 44.11 | 33.89 | 71.7 | 16.8 / 11.8 | 87.0 / 25.3 | 1.0 / 0.1 |
| A6 A4 + RR intervals | SVM | 76.47 | 52.26 | 44.21 | 77.7 | 42.4 / 28.0 | 87.9 / 41.7 | 1.0 / 0.1 |
| CNN-feat (submitted CNN on A5) | CNN | 51.75 ± 2.59 | 40.36 | 27.12 ± 1.42 | 52.1 | 22.7 / 4.2 | 67.0 / 20.5 | 19.7 / 1.8 |
| CNN-raw (denoised beats) | CNN | 71.32 ± 5.91 | 51.33 | 42.25 ± 2.48 | 72.8 | 10.7 / 4.8 | 91.2 / 67.6 | 30.8 / 1.6 |
| CNN-raw + RR | CNN | 76.01 ± 2.60 | 51.92 | 47.08 ± 1.28 | 77.8 | 20.8 / 15.8 | 89.5 / 81.1 | 19.6 / 1.0 |


## Table 5. Effect of the evaluation protocol: proposed features (A4) and CNNs (%)

| features | model | Acc | Bal. acc | Macro-F1 | N Se | S Se / +P | V Se / +P | F Se / +P |
|---|---|---|---|---|---|---|---|---|
| intra-patient (beat split) — A4 + cumulants + bicoherence | DT | 94.65 | 84.30 | 76.53 | 95.8 | 68.2 / 44.9 | 91.3 / 83.3 | 81.9 / 57.7 |
| intra-patient (beat split) — A4 + cumulants + bicoherence | RF | 97.83 | 83.01 | 87.23 | 99.4 | 59.0 / 83.7 | 94.9 / 96.7 | 78.8 / 92.7 |
| intra-patient (beat split) — A4 + cumulants + bicoherence | NB | 50.19 | 58.14 | 34.95 | 47.9 | 71.8 / 5.1 | 71.6 / 46.5 | 41.2 / 5.6 |
| intra-patient (beat split) — A4 + cumulants + bicoherence | SVM | 91.96 | 90.06 | 76.68 | 91.9 | 86.9 / 28.2 | 95.2 / 85.3 | 86.2 / 72.2 |
| intra-patient (beat split) — CNN-feat (submitted CNN on A5) | CNN | 88.20 ± 2.93 | 88.04 | 67.83 ± 4.20 | 87.9 | 83.8 / 23.5 | 93.3 / 72.5 | 87.1 / 46.1 |
| intra-patient (beat split) — CNN-raw (denoised beats) | CNN | 93.97 ± 1.36 | 93.07 | 79.44 ± 2.10 | 93.8 | 90.2 / 36.5 | 97.4 / 88.3 | 90.8 / 66.9 |
| intra-patient (beat split) — CNN-raw + RR | CNN | 96.35 ± 1.76 | 95.03 | 82.53 ± 5.41 | 96.5 | 94.6 / 54.5 | 95.9 / 95.0 | 93.1 / 54.7 |
| inter-patient — A4 + cumulants + bicoherence | DT | 68.74 | 36.10 | 30.46 | 72.4 | 6.4 / 2.9 | 61.7 / 25.1 | 3.9 / 0.5 |
| inter-patient — A4 + cumulants + bicoherence | RF | 89.87 | 41.40 | 39.63 | 95.9 | 0.2 / 100.0 | 69.3 / 58.4 | 0.3 / 0.3 |
| inter-patient — A4 + cumulants + bicoherence | NB | 57.16 | 36.75 | 25.64 | 57.8 | 1.6 / 0.6 | 86.9 / 17.8 | 0.8 / 0.1 |
| inter-patient — A4 + cumulants + bicoherence | SVM | 53.37 | 39.76 | 29.67 | 53.2 | 26.8 / 7.3 | 77.0 / 26.6 | 2.1 / 0.1 |
| inter-patient — CNN-feat (submitted CNN on A5) | CNN | 51.75 ± 2.59 | 40.36 | 27.12 ± 1.42 | 52.1 | 22.7 / 4.2 | 67.0 / 20.5 | 19.7 / 1.8 |
| inter-patient — CNN-raw (denoised beats) | CNN | 71.32 ± 5.91 | 51.33 | 42.25 ± 2.48 | 72.8 | 10.7 / 4.8 | 91.2 / 67.6 | 30.8 / 1.6 |
| inter-patient — CNN-raw + RR | CNN | 76.01 ± 2.60 | 51.92 | 47.08 ± 1.28 | 77.8 | 20.8 / 15.8 | 89.5 / 81.1 | 19.6 / 1.0 |


DS2 test beats: N 44218, S 1836, V 3219, F 388.


## Table 7. Improved model: selected by patient-grouped 5-fold CV on DS1 only, tested once on DS2 (%)

| features | model | Acc | Bal. acc | Macro-F1 | N Se | S Se / +P | V Se / +P | F Se / +P |
|---|---|---|---|---|---|---|---|---|
| C3 RR + RRnorm + morphology | SVM C=10 gamma=scale (unweighted) | 93.01 | 53.72 | 52.24 | 96.6 | 22.9 / 36.1 | 95.4 / 75.8 | 0.0 / 0.0 |
| C3 RR + RRnorm + morphology | SVM C=10 gamma=scale (class-weighted) | 89.91 | 54.97 | 51.75 | 92.9 | 34.0 / 23.7 | 92.0 / 76.7 | 1.0 / 0.6 |


DS1-CV macro-F1 of the selected configuration: 55.11 % (with class weights N/S/V/F = [1.0, 8.0, 1.0, 4.0]: 57.79 %).


## Table S2. DS1 patient-grouped CV of all candidate configurations (macro-F1, %)

| features | model | cv_macro_f1 |
|---|---|---|
| C3 RR + RRnorm + morphology | SVM C=10 gamma=scale | 55.11 |
| C3 RR + RRnorm + morphology | SVM C=10 gamma=0.01 | 54.9 |
| C4 A4 + RR + RRnorm + morphology | HGB lr=0.1 depth=6 | 54.18 |
| C3 RR + RRnorm + morphology | SVM C=1 gamma=scale | 53.44 |
| C3 RR + RRnorm + morphology | HGB lr=0.1 depth=6 | 53.23 |
| C4 A4 + RR + RRnorm + morphology | HGB lr=0.05 depth=None | 52.66 |
| C4 A4 + RR + RRnorm + morphology | SVM C=10 gamma=0.01 | 52.58 |
| C3 RR + RRnorm + morphology | SVM C=1 gamma=0.01 | 52.08 |
| C3 RR + RRnorm + morphology | HGB lr=0.05 depth=None | 51.68 |
| C4 A4 + RR + RRnorm + morphology | SVM C=1 gamma=0.01 | 50.72 |
| C4 A4 + RR + RRnorm + morphology | SVM C=10 gamma=scale | 50.02 |
| C3 RR + RRnorm + morphology | RF leaf=10 | 49.88 |
| C4 A4 + RR + RRnorm + morphology | SVM C=1 gamma=scale | 49.83 |
| C4 A4 + RR + RRnorm + morphology | RF leaf=10 | 49.69 |
| C3 RR + RRnorm + morphology | RF leaf=2 | 47.17 |
| C2 A4 + RR + RRnorm | RF leaf=10 | 46.69 |
| C4 A4 + RR + RRnorm + morphology | RF leaf=2 | 45.91 |
| C2 A4 + RR + RRnorm | HGB lr=0.05 depth=None | 45.88 |
| C2 A4 + RR + RRnorm | HGB lr=0.1 depth=6 | 44.21 |
| C1 A4 + RR (= A6) | HGB lr=0.1 depth=6 | 42.92 |
| C1 A4 + RR (= A6) | RF leaf=10 | 42.48 |
| C1 A4 + RR (= A6) | RF leaf=2 | 42.08 |
| C2 A4 + RR + RRnorm | SVM C=1 gamma=0.01 | 42.02 |
| C1 A4 + RR (= A6) | SVM C=1 gamma=0.01 | 41.74 |
| C1 A4 + RR (= A6) | HGB lr=0.05 depth=None | 41.23 |
| C2 A4 + RR + RRnorm | RF leaf=2 | 41.13 |
| C2 A4 + RR + RRnorm | SVM C=1 gamma=scale | 41.03 |
| C2 A4 + RR + RRnorm | SVM C=10 gamma=0.01 | 40.66 |
| C1 A4 + RR (= A6) | SVM C=10 gamma=0.01 | 39.31 |
| C1 A4 + RR (= A6) | SVM C=1 gamma=scale | 39.23 |
| C2 A4 + RR + RRnorm | SVM C=10 gamma=scale | 38.45 |
| C1 A4 + RR (= A6) | SVM C=10 gamma=scale | 37.6 |