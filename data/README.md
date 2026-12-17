# Input data (not included, download from the original sources)

Place the data in this folder, or point the environment variable `ECG_DATA_DIR` to another folder
with the same layout:

```
data/
  ECGCvdata.csv            numeric dataset ("ECG of Cardiac Ailments"), Kaggle:
                           https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset
  mitdb/                   MIT-BIH Arrhythmia Database v1.0.0, PhysioNet:
                           https://physionet.org/content/mitdb/1.0.0/
                           <record>.dat, <record>.hea, <record>.atr for all 48 records
                           (flat, as downloaded; sub-folders data/ and atr/ also work, and
                           <record>m.mat exports from PhysioNet are read if present)
  original_submission/
    DataSet.csv            only needed for 04_trace_original_labels.py (feature file of the
                           originally submitted manuscript); all other scripts run without it
```

Download MIT-BIH, for example, with
`wget -r -N -c -np https://physionet.org/files/mitdb/1.0.0/` or the "Download the ZIP file"
link on the PhysioNet page, and copy the record files into `data/mitdb/`.
