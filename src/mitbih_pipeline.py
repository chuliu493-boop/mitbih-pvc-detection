"""Reproducible, offline normal-versus-PVC beat classification on MIT-BIH."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from wfdb import processing

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "mitdb"
OUT_DIR = ROOT / "output"
EXCLUDED_PACED = {"102", "104", "107", "217"}
RECORDS = """100 101 103 105 106 108 109 111 112 113 114 115 116 117 118 119
121 122 123 124 200 201 202 203 205 207 208 209 210 212 213 214
215 219 220 221 222 223 228 230 231 232 233 234""".split()
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
TARGET_SYMBOLS = {"N": 0, "V": 1}
SEED = 42


def record_ids() -> list[str]:
    return RECORDS.copy()


def download_records(records: list[str], data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [r for r in records if not all((data_dir / f"{r}.{ext}").exists() for ext in ("hea", "dat", "atr"))]
    if missing:
        wfdb.dl_database("mitdb", str(data_dir), records=missing, annotators=["atr"])


def bandpass(signal: np.ndarray, fs: float) -> np.ndarray:
    sos = butter(4, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def match_peaks(detected: np.ndarray, annotated: np.ndarray, tolerance: int) -> list[tuple[int, int]]:
    """One-to-one nearest-neighbor matching, indexed into sorted input arrays."""
    matches: list[tuple[int, int]] = []
    used: set[int] = set()
    for di, peak in enumerate(detected):
        center = int(np.searchsorted(annotated, peak))
        candidates = [i for i in (center - 1, center) if 0 <= i < len(annotated) and i not in used]
        if candidates:
            ai = min(candidates, key=lambda i: abs(int(annotated[i]) - int(peak)))
            if abs(int(annotated[ai]) - int(peak)) <= tolerance:
                matches.append((di, ai))
                used.add(ai)
    return matches


def make_features(signal: np.ndarray, peaks: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Return waveform and rhythm features for peaks with complete windows."""
    before, after = round(0.25 * fs), round(0.45 * fs)
    rows, kept = [], []
    for i, peak in enumerate(peaks):
        if peak < before or peak + after >= len(signal):
            continue
        segment = signal[peak - before : peak + after + 1]
        baseline = np.median(segment[: max(1, round(0.08 * fs))])
        centered = segment - baseline
        scale = max(np.percentile(np.abs(centered), 95), 0.05)
        shape = np.interp(np.linspace(0, len(centered) - 1, 64), np.arange(len(centered)), centered / scale)
        prev_rr = (peak - peaks[i - 1]) / fs if i else np.nan
        next_rr = (peaks[i + 1] - peak) / fs if i + 1 < len(peaks) else np.nan
        rhythm = np.array([prev_rr, next_rr], dtype=float)
        rhythm[~np.isfinite(rhythm)] = 1.0
        rhythm = np.clip(rhythm, 0, 3)
        summary = [np.max(centered), np.min(centered), np.ptp(centered), np.std(centered)]
        rows.append(np.r_[shape, rhythm, summary])
        kept.append(i)
    return np.asarray(rows, dtype=np.float32), np.asarray(kept, dtype=int)


def load_record(record_id: str, data_dir: Path) -> dict:
    rec = wfdb.rdrecord(str(data_dir / record_id))
    ann = wfdb.rdann(str(data_dir / record_id), "atr")
    if rec.fs != 360:
        raise ValueError(f"Unexpected sample rate for {record_id}: {rec.fs}")
    if "MLII" not in rec.sig_name:
        raise ValueError(f"MLII lead unavailable for {record_id}: {rec.sig_name}")
    lead = rec.sig_name.index("MLII")
    signal = bandpass(rec.p_signal[:, lead], rec.fs)
    peaks = processing.xqrs_detect(sig=signal, fs=rec.fs, verbose=False)
    ann_idx = np.array([i for i, symbol in enumerate(ann.symbol) if symbol in BEAT_SYMBOLS], dtype=int)
    beat_samples = ann.sample[ann_idx]
    matches = match_peaks(peaks, beat_samples, round(0.15 * rec.fs))
    features, kept = make_features(signal, peaks, rec.fs)
    kept_map = {int(peak_i): row_i for row_i, peak_i in enumerate(kept)}
    rows, labels = [], []
    target_total, target_matched = 0, 0
    for symbol in TARGET_SYMBOLS:
        target_total += sum(ann.symbol[i] == symbol for i in ann_idx)
    for peak_i, beat_i in matches:
        symbol = ann.symbol[ann_idx[beat_i]]
        if symbol in TARGET_SYMBOLS:
            target_matched += 1
            if peak_i in kept_map:
                rows.append(kept_map[peak_i])
                labels.append(TARGET_SYMBOLS[symbol])
    return {
        "X": features[rows],
        "y": np.asarray(labels, dtype=np.int8),
        "stats": {
            "record": record_id,
            "lead": "MLII",
            "annotated_beats": len(beat_samples),
            "detected_peaks": len(peaks),
            "matched_beats": len(matches),
            "target_beats": target_total,
            "target_matched": target_matched,
            "classified_beats": len(labels),
            "normal": int(np.sum(np.asarray(labels) == 0)),
            "pvc": int(np.sum(np.asarray(labels) == 1)),
        },
    }


def split_records(records: list[str]) -> dict[str, list[str]]:
    # MIT-BIH records 201 and 202 belong to the same person.
    groups = np.array(["201-202" if r in {"201", "202"} else r for r in records])
    indices = np.arange(len(records))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_val, test = next(splitter.split(indices, groups=groups))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED + 1)
    train_rel, val_rel = next(splitter.split(train_val, groups=groups[train_val]))
    return {
        "train": [records[i] for i in train_val[train_rel]],
        "validation": [records[i] for i in train_val[val_rel]],
        "test": [records[i] for i in test],
    }


def metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predicted = (probabilities >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "n": len(y_true),
        "normal": int(np.sum(y_true == 0)),
        "pvc": int(np.sum(y_true == 1)),
        "precision_pvc": float(precision),
        "recall_pvc": float(recall),
        "f1_pvc": float(f1),
        "specificity_normal": float(tn / (tn + fp)) if tn + fp else None,
        "balanced_accuracy": float((recall + tn / (tn + fp)) / 2) if tn + fp else None,
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def choose_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def plot_results(results: dict, test_y: np.ndarray, test_probs: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = np.array(results["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, f"{value:,}", ha="center", va="center", color="white" if value > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "PVC"], yticklabels=["Normal", "PVC"], xlabel="Predicted", ylabel="Reference", title="Held-out test confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(test_y, test_probs)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, color="#006f76", lw=2)
    ax.axhline(test_y.mean(), color="gray", ls="--", label="PVC prevalence")
    ax.set(xlabel="PVC recall", ylabel="PVC precision", title="Held-out test precision-recall curve", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "precision_recall.png", dpi=180)
    plt.close(fig)


def run(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR, download: bool = False) -> dict:
    records = record_ids()
    if download:
        download_records(records, data_dir)
    absent = [r for r in records if not (data_dir / f"{r}.dat").exists()]
    if absent:
        raise FileNotFoundError(f"Missing {len(absent)} records. Rerun with --download.")
    splits = split_records(records)
    record_data = {}
    for index, record_id in enumerate(records, 1):
        print(f"Processing {record_id} ({index}/{len(records)})", flush=True)
        record_data[record_id] = load_record(record_id, data_dir)

    def stack(split: str) -> tuple[np.ndarray, np.ndarray]:
        ids = splits[split]
        return np.concatenate([record_data[r]["X"] for r in ids]), np.concatenate([record_data[r]["y"] for r in ids])

    train_x, train_y = stack("train")
    val_x, val_y = stack("validation")
    test_x, test_y = stack("test")
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED))
    model.fit(train_x, train_y)
    val_probs = model.predict_proba(val_x)[:, 1]
    threshold = choose_threshold(val_y, val_probs)
    test_probs = model.predict_proba(test_x)[:, 1]
    all_stats = [record_data[r]["stats"] for r in records]
    test_stats = [record_data[r]["stats"] for r in splits["test"]]
    results = {
        "research_question": "Can MLII ECG morphology and RR intervals distinguish PVC beats from normal beats?",
        "source": "MIT-BIH Arrhythmia Database, PhysioNet 1.0.0",
        "dataset_records": len(records),
        "excluded_paced_records": sorted(EXCLUDED_PACED),
        "split_records": splits,
        "seed": SEED,
        "threshold_selected_on_validation": threshold,
        "detection": {
            "all_beat_precision": sum(s["matched_beats"] for s in all_stats) / sum(s["detected_peaks"] for s in all_stats),
            "all_beat_recall": sum(s["matched_beats"] for s in all_stats) / sum(s["annotated_beats"] for s in all_stats),
            "target_beat_coverage": sum(s["target_matched"] for s in all_stats) / sum(s["target_beats"] for s in all_stats),
            "test_target_beat_coverage": sum(s["target_matched"] for s in test_stats) / sum(s["target_beats"] for s in test_stats),
        },
        "validation": metrics(val_y, val_probs, threshold),
        "test": metrics(test_y, test_probs, threshold),
        "record_statistics": all_stats,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_results(results, test_y, test_probs, out_dir)
    print(json.dumps({"detection": results["detection"], "validation": results["validation"], "test": results["test"]}, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download MIT-BIH records from PhysioNet")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    run(args.data_dir, args.out_dir, args.download)
