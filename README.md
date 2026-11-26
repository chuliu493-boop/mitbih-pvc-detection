# MIT-BIH Normal Beat vs PVC Detection

This project asks: **Can MLII ECG morphology and RR intervals distinguish premature ventricular contractions (PVCs) from normal beats in unseen MIT-BIH subjects?** It downloads the public MIT-BIH Arrhythmia Database, filters ECG, detects R peaks, matches them to reference annotations, extracts beat-level features, and evaluates a logistic-regression classifier on a held-out subject split.

## Reproduce

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.mitbih_pipeline --download
python scripts/build_dashboard.py
python scripts/build_reports.py --course "YOUR COURSE NAME" --name "YOUR NAME" --student-id "YOUR STUDENT ID" --repo-url "YOUR PUBLIC REPOSITORY URL"
```

The first analysis run downloads the 44 selected records to `data/mitdb/` (about 82 MB). Later runs can omit `--download`. Downloaded recordings are excluded from Git; PhysioNet remains the authoritative source. The pipeline writes `output/results.json`, `output/confusion_matrix.png`, and `output/precision_recall.png`. The dashboard builder writes a standalone, offline `output/dashboard.html` and opens it in the default browser. Use `python scripts/build_dashboard.py --no-open` to generate it without opening a browser. The report builder writes two English PDFs under `output/pdf/`.

## Methods

- **Data:** MIT-BIH Arrhythmia Database version 1.0.0, 48 two-lead recordings sampled at 360 Hz. Records 102, 104, 107, and 217 are excluded because they contain paced beats. The MLII channel is used, wherever it appears in the remaining records.
- **Preprocessing:** Fourth-order zero-phase Butterworth band-pass, 0.5-40 Hz. WFDB XQRS detects candidate R peaks. A detected peak is matched one-to-one to a reference beat within 150 ms. Reference annotations provide training/evaluation labels; they are not classifier inputs.
- **Target:** `N` is normal, and `V` is PVC. Other beat types are excluded from the classification task but included in overall R-peak detection coverage.
- **Features:** A 0.25 s pre-R and 0.45 s post-R ECG window, baseline-centered and amplitude-normalized into 64 shape samples; preceding and following RR intervals; and four amplitude statistics. The following RR makes this an offline retrospective classifier.
- **Split:** GroupShuffleSplit with seed 42 partitions recordings by subject into train, validation, and test. Records 201 and 202 share a subject and always stay together. The test set is not used for model fitting or threshold selection.
- **Model:** StandardScaler plus class-weighted logistic regression. The classification threshold maximizes PVC F1 on the validation set. Test reporting includes PVC precision, recall, F1, average precision, ROC AUC, balanced accuracy, specificity, and a confusion matrix. Detection precision and recall are reported separately.

## Interpretation and limitations

The test metrics are conditional on successfully detected, matched beats with complete windows. Detection coverage is reported separately to expose this limitation. This is a single-lead, binary, offline proof of concept; it is not a clinical diagnostic device. A model trained on MIT-BIH may not generalize to different devices, hospitals, or populations.

## Data and references

1. Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*. 2001;20(3):45-50. DOI: 10.1109/51.932724.
2. Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*. 2000;101(23):e215-e220. DOI: 10.1161/01.CIR.101.23.e215.
3. PhysioNet: https://physionet.org/content/mitdb/1.0.0/
4. WFDB Python: https://wfdb.readthedocs.io/

## License

Code in this repository is released under the MIT License. Full MIT-BIH recordings are obtained directly from PhysioNet and are not included here. The dashboard includes four short, filtered ECG excerpts derived from the [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/), made available under the [ODC Attribution License v1.0](https://physionet.org/content/mitdb/view-license/1.0.0/).
