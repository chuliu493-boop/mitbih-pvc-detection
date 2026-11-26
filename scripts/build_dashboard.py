"""Build a self-contained HTML dashboard from measured MIT-BIH results."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import webbrowser
from html import escape
from pathlib import Path

import numpy as np
import wfdb
from wfdb import processing

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mitbih_pipeline import bandpass  # noqa: E402

DEFAULT_RECORDS = ("106", "208", "223", "228")
EXCERPT_SECONDS = 120
PLOT_HZ = 180


def image_data_uri(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def excerpt(record_id: str, data_dir: Path, statistics: dict) -> dict:
    record = wfdb.rdrecord(str(data_dir / record_id))
    annotations = wfdb.rdann(str(data_dir / record_id), "atr")
    if "MLII" not in record.sig_name:
        raise ValueError(f"MLII lead missing from record {record_id}")
    fs = int(record.fs)
    if fs != 360 or fs % PLOT_HZ:
        raise ValueError(f"Unexpected sample rate for record {record_id}: {fs}")
    signal = bandpass(record.p_signal[:, record.sig_name.index("MLII")], fs)
    pvc_samples = np.asarray(
        [sample for sample, symbol in zip(annotations.sample, annotations.symbol) if symbol == "V"],
        dtype=int,
    )
    if not len(pvc_samples):
        raise ValueError(f"Record {record_id} has no PVC annotation for the explorer")

    first_pvc = int(pvc_samples[0])
    width = min(len(signal), EXCERPT_SECONDS * fs)
    start = max(0, min(first_pvc - 20 * fs, len(signal) - width))
    end = start + width
    detected = processing.xqrs_detect(sig=signal, fs=fs, verbose=False)
    sample_step = fs // PLOT_HZ

    references = [
        [round(int(sample) / fs, 3), symbol]
        for sample, symbol in zip(annotations.sample, annotations.symbol)
        if start <= sample < end and symbol in {"N", "V"}
    ]
    peaks = [
        [round(int(sample) / fs, 3), round(float(signal[sample]), 4)]
        for sample in detected
        if start <= sample < end
    ]
    return {
        "id": record_id,
        "split": "test",
        "t0": round(start / fs, 3),
        "t1": round(end / fs, 3),
        "first_pvc": round(first_pvc / fs, 3),
        "plot_hz": PLOT_HZ,
        "signal": np.round(signal[start:end:sample_step], 4).tolist(),
        "references": references,
        "peaks": peaks,
        "normal": statistics["normal"],
        "pvc": statistics["pvc"],
    }


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light">
  <title>MIT-BIH ECG | Signal and evaluation</title>
  <style>
    :root {
      font-family: "Segoe UI", Arial, sans-serif;
      color: #1d292d;
      background: #f6f8f7;
      font-size: 15px;
    }
    * { box-sizing: border-box; }
    body { margin: 0; }
    button, select, input { font: inherit; }
    button, select { min-height: 38px; }
    button { cursor: pointer; }
    a { color: #265f66; }
    .shell { width: min(1260px, calc(100% - 48px)); margin: 0 auto; }
    .topbar { background: #1d292d; color: #edf2f0; border-bottom: 4px solid #a25348; }
    .topbar .shell { min-height: 86px; display: flex; align-items: center; justify-content: space-between; gap: 24px; }
    .eyebrow { margin: 0 0 6px; font-size: 11px; font-weight: 700; text-transform: uppercase; color: #a7c9bd; }
    h1 { margin: 0; font-size: 25px; line-height: 1.15; font-weight: 700; }
    .topmeta { display: flex; gap: 22px; align-items: center; color: #c7d4d2; font-size: 13px; }
    .topmeta strong { display: block; color: #fff; font-size: 14px; font-weight: 650; margin-top: 2px; }
    .metric-strip { background: #fff; border-bottom: 1px solid #d7dfdc; }
    .metric-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); }
    .metric { padding: 23px 18px 21px 0; border-right: 1px solid #e0e5e2; margin-right: 18px; }
    .metric:last-child { margin-right: 0; border-right: 0; }
    .metric .label { color: #58666a; font-size: 12px; display: block; }
    .metric .value { display: block; margin-top: 5px; font-size: 26px; line-height: 1.1; font-weight: 700; font-variant-numeric: tabular-nums; }
    .metric:nth-child(1) .value { color: #315f68; }
    .metric:nth-child(2) .value { color: #a25348; }
    .metric:nth-child(3) .value { color: #386e5c; }
    .metric:nth-child(4) .value { color: #85672d; }
    .metric:nth-child(5) .value { color: #415c7c; }
    main { padding: 32px 0 62px; }
    section + section { margin-top: 44px; }
    .section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 16px; margin-bottom: 15px; border-bottom: 1px solid #cfd8d4; padding-bottom: 12px; }
    h2 { font-size: 19px; line-height: 1.2; margin: 0; }
    .section-head p { margin: 0; color: #647175; font-size: 12px; }
    .signal-tool { background: #fff; border: 1px solid #cbd6d2; border-radius: 6px; overflow: hidden; }
    .toolbar { display: flex; flex-wrap: wrap; gap: 12px 18px; align-items: end; padding: 17px 19px; border-bottom: 1px solid #d9e0de; }
    .field { display: flex; flex-direction: column; gap: 6px; color: #536165; font-size: 12px; font-weight: 650; }
    select { border: 1px solid #bbc8c4; color: #1d292d; background: #fff; border-radius: 4px; padding: 6px 31px 6px 10px; }
    .field select { min-width: 128px; }
    .nav-buttons { display: flex; gap: 7px; margin-left: auto; }
    .nav-buttons button { color: #2f5555; background: #f8faf9; border: 1px solid #bccbc7; border-radius: 4px; padding: 6px 11px; }
    .nav-buttons button:hover, .nav-buttons button:focus-visible { background: #e6f0ec; }
    .timeline-row { display: flex; align-items: center; gap: 15px; padding: 16px 19px 0; }
    .timeline-row input { flex: 1; min-width: 0; accent-color: #a25348; }
    .time-value { min-width: 112px; text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; color: #27444d; }
    .canvas-wrap { padding: 7px 14px 0; }
    canvas { display: block; width: 100%; height: 380px; }
    .signal-footer { display: flex; flex-wrap: wrap; gap: 12px 24px; justify-content: space-between; align-items: center; padding: 8px 19px 16px; color: #556267; font-size: 12px; }
    .legend { display: flex; flex-wrap: wrap; gap: 8px 17px; }
    .legend span { display: inline-flex; align-items: center; gap: 6px; }
    .swatch { width: 11px; height: 11px; display: inline-block; border-radius: 50%; }
    .swatch.wave { width: 17px; height: 3px; border-radius: 0; background: #314f60; }
    .swatch.detect { background: #b17c31; }
    .swatch.normal { background: #368174; }
    .swatch.pvc { background: #ba5b4e; transform: rotate(45deg); border-radius: 1px; }
    .record-summary { padding: 0 19px 15px; color: #667477; font-size: 12px; }
    .switches { display: flex; flex-wrap: wrap; gap: 14px; }
    .switches label { display: inline-flex; gap: 6px; align-items: center; cursor: pointer; }
    .switches input { accent-color: #315f68; }
    .performance-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; }
    figure { margin: 0; min-width: 0; }
    figure img { display: block; width: 100%; max-height: 440px; object-fit: contain; background: #fff; border: 1px solid #d4ddda; border-radius: 5px; }
    figcaption { margin-top: 9px; color: #5f6d70; font-size: 12px; }
    .interpretation { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; margin-top: 21px; border-top: 1px solid #d0d9d5; padding-top: 18px; }
    .interpretation h3 { margin: 0 0 7px; font-size: 13px; }
    .interpretation p { margin: 0; color: #526267; line-height: 1.5; font-size: 13px; }
    .data-note { font-size: 12px; line-height: 1.5; color: #677579; border-top: 1px solid #d0d9d5; padding-top: 15px; }
    @media (max-width: 860px) {
      .metric-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .metric:nth-child(3) { border-right: 0; }
      .metric:nth-child(n+4) { border-top: 1px solid #e0e5e2; }
      .performance-grid, .interpretation { grid-template-columns: 1fr; }
    }
    @media (max-width: 600px) {
      .shell { width: min(100% - 28px, 1260px); }
      .topbar .shell { padding: 17px 0; align-items: start; flex-direction: column; gap: 13px; }
      h1 { font-size: 22px; }
      .topmeta { gap: 16px; }
      .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .metric { margin-right: 8px; padding: 17px 8px 15px 0; }
      .metric:nth-child(3) { border-right: 1px solid #e0e5e2; border-top: 1px solid #e0e5e2; }
      .metric:nth-child(2n) { border-right: 0; }
      .metric:nth-child(5) { border-top: 1px solid #e0e5e2; }
      .metric .value { font-size: 23px; }
      main { padding-top: 23px; }
      .section-head { align-items: start; flex-direction: column; gap: 5px; }
      .toolbar { padding: 14px; }
      .nav-buttons { width: 100%; margin-left: 0; }
      .nav-buttons button { flex: 1; }
      .timeline-row { padding: 14px 14px 0; }
      .time-value { min-width: 87px; font-size: 12px; }
      .canvas-wrap { padding: 5px 3px 0; }
      canvas { height: 320px; }
      .signal-footer { padding: 7px 14px 15px; }
      .record-summary { padding: 0 14px 15px; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="shell">
      <div><p class="eyebrow">Biomedical Signal Processing / MIT-BIH</p><h1>ECG beat analysis</h1></div>
      <div class="topmeta"><div>Evaluation<strong>Held-out subjects</strong></div><div>Decision threshold<strong>__THRESHOLD__</strong></div></div>
    </div>
  </header>
  <div class="metric-strip"><div class="shell metric-grid">
    <div class="metric"><span class="label">Test beats</span><strong class="value">__TEST_BEATS__</strong></div>
    <div class="metric"><span class="label">PVC precision</span><strong class="value">__PRECISION__</strong></div>
    <div class="metric"><span class="label">PVC recall</span><strong class="value">__RECALL__</strong></div>
    <div class="metric"><span class="label">PVC F1</span><strong class="value">__F1__</strong></div>
    <div class="metric"><span class="label">Test N/V peak coverage</span><strong class="value">__COVERAGE__</strong></div>
  </div></div>
  <main class="shell">
    <section aria-labelledby="signal-title">
      <div class="section-head"><h2 id="signal-title">Signal explorer</h2><p>Filtered MLII lead / test records / 360 Hz acquisition</p></div>
      <div class="signal-tool">
        <div class="toolbar">
          <label class="field">Record<select id="record"></select></label>
          <label class="field">Window<select id="window"><option value="5">5 seconds</option><option value="10" selected>10 seconds</option><option value="20">20 seconds</option></select></label>
          <div class="switches"><label><input id="showPeaks" type="checkbox" checked> Detected R peaks</label><label><input id="showLabels" type="checkbox" checked> Reference labels</label></div>
          <div class="nav-buttons"><button id="prevPVC" type="button">Previous PVC</button><button id="nextPVC" type="button">Next PVC</button></div>
        </div>
        <div class="timeline-row"><input id="timeline" type="range" step="0.5" aria-label="ECG window start time"><output class="time-value" id="timeValue"></output></div>
        <div class="canvas-wrap"><canvas id="ecg" role="img" aria-label="Filtered ECG trace with detected R peaks and reference labels"></canvas></div>
        <div class="signal-footer"><div class="legend"><span><i class="swatch wave"></i> Filtered ECG</span><span><i class="swatch detect"></i> XQRS peak</span><span><i class="swatch normal"></i> Reference N</span><span><i class="swatch pvc"></i> Reference V (PVC)</span></div><span id="hoverValue">Move over trace for time and voltage</span></div>
        <div class="record-summary" id="recordSummary"></div>
      </div>
      <p class="data-note">Waveforms are real filtered MLII excerpts, plotted at 180 samples/s after 360 Hz acquisition. N/V markers are expert reference annotations; XQRS markers are detected peaks. They are not classifier predictions. Only a 120-second excerpt around the first PVC is embedded for each record. Source: <a href="https://physionet.org/content/mitdb/1.0.0/">MIT-BIH Arrhythmia Database v1.0.0</a>, Moody and Mark, PhysioNet; data available under the <a href="https://physionet.org/content/mitdb/view-license/1.0.0/">ODC Attribution License v1.0</a>.</p>
    </section>
    <section aria-labelledby="performance-title">
      <div class="section-head"><h2 id="performance-title">Held-out performance</h2><p>Positive class: PVC (V) / negative class: normal (N)</p></div>
      <div class="performance-grid">
        <figure><img src="__CONFUSION_IMAGE__" alt="Test confusion matrix: true normal, false PVC, missed PVC, and true PVC"><figcaption>Test confusion matrix / __TN__ true normal, __FP__ false PVC, __FN__ missed PVC, __TP__ true PVC.</figcaption></figure>
        <figure><img src="__PR_IMAGE__" alt="Test precision-recall curve with PVC prevalence baseline"><figcaption>Precision-recall curve / average precision __AP__ / ROC AUC __AUC__.</figcaption></figure>
      </div>
      <div class="interpretation">
        <div><h3>Validation to test</h3><p>Validation PVC F1: __VALIDATION_F1__. Test PVC F1: __F1__. The fixed validation-selected threshold yields high precision but misses __FN__ of __PVC_COUNT__ matched test PVC beats.</p></div>
        <div><h3>Scope of scores</h3><p>Classification metrics include detected, annotation-matched N/V beats with complete windows. Test target-beat detection coverage is __COVERAGE__. The waveform above shows detector and reference positions, not model predictions.</p></div>
      </div>
    </section>
  </main>
  <script>
    const DATA = __PAYLOAD__;
    const recordSelect = document.getElementById('record');
    const windowSelect = document.getElementById('window');
    const timeline = document.getElementById('timeline');
    const canvas = document.getElementById('ecg');
    const ctx = canvas.getContext('2d');
    const timeValue = document.getElementById('timeValue');
    const hoverValue = document.getElementById('hoverValue');
    const recordSummary = document.getElementById('recordSummary');
    const peakToggle = document.getElementById('showPeaks');
    const labelToggle = document.getElementById('showLabels');
    let current = DATA.excerpts[0];
    let windowSeconds = 10;
    let hoverX = null;

    function fmtTime(seconds) {
      const minutes = Math.floor(seconds / 60);
      const sec = Math.floor(seconds % 60);
      return String(minutes).padStart(2, '0') + ':' + String(sec).padStart(2, '0');
    }
    function clampStart(value) {
      return Math.max(Number(timeline.min), Math.min(Number(timeline.max), value));
    }
    function configureTimeline(preferred) {
      timeline.min = current.t0;
      timeline.max = Math.max(current.t0, current.t1 - windowSeconds);
      timeline.value = clampStart(preferred);
      draw();
    }
    function chooseRecord(id) {
      current = DATA.excerpts.find(rec => rec.id === id);
      recordSummary.textContent = `Record ${current.id} / held-out test / whole-record counts: ${current.normal.toLocaleString()} analyzed N beats, ${current.pvc.toLocaleString()} analyzed PVC beats`;
      configureTimeline(current.first_pvc - windowSeconds / 2);
    }
    function drawDiamond(x, y, color) {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.moveTo(x, y - 6); ctx.lineTo(x + 6, y); ctx.lineTo(x, y + 6); ctx.lineTo(x - 6, y); ctx.closePath(); ctx.fill();
    }
    function draw() {
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = rect.width, height = rect.height;
      if (!width || !height) return;
      canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      const left = width < 480 ? 48 : 65, right = 18, top = 44, bottom = height - 42;
      const tStart = Number(timeline.value), tEnd = tStart + windowSeconds;
      const first = Math.max(0, Math.floor((tStart - current.t0) * current.plot_hz));
      const last = Math.min(current.signal.length - 1, Math.ceil((tEnd - current.t0) * current.plot_hz));
      if (last <= first) return;
      const visible = current.signal.slice(first, last + 1);
      let yMin = Math.min(...visible), yMax = Math.max(...visible);
      const padding = Math.max(0.12, (yMax - yMin) * 0.12);
      yMin -= padding; yMax += padding;
      const toX = t => left + (t - tStart) * (width - left - right) / windowSeconds;
      const toY = value => bottom - (value - yMin) * (bottom - top) / (yMax - yMin);
      ctx.font = '11px Segoe UI, Arial, sans-serif';
      ctx.lineWidth = 1; ctx.strokeStyle = '#dce4e1'; ctx.fillStyle = '#647378';
      for (let i = 0; i <= 4; i++) {
        const y = top + i * (bottom - top) / 4;
        ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
        ctx.textAlign = 'right'; ctx.fillText((yMax - i * (yMax - yMin) / 4).toFixed(1), left - 8, y + 4);
      }
      const tickCount = width < 480 ? 4 : 5;
      for (let i = 0; i <= tickCount; i++) {
        const x = left + i * (width - left - right) / tickCount;
        ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
        ctx.textAlign = i === 0 ? 'left' : i === tickCount ? 'right' : 'center';
        ctx.fillText(fmtTime(tStart + i * windowSeconds / tickCount), x, bottom + 18);
      }
      ctx.save(); ctx.translate(15, (top + bottom) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText('mV', 0, 0); ctx.restore();
      ctx.textAlign = 'left'; ctx.fillStyle = '#718083'; ctx.fillText('REFERENCE BEATS', left, 16);
      ctx.strokeStyle = '#315669'; ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = first; i <= last; i++) {
        const x = toX(current.t0 + i / current.plot_hz), y = toY(current.signal[i]);
        if (i === first) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      if (peakToggle.checked) {
        for (const [time, value] of current.peaks) {
          if (time < tStart || time > tEnd) continue;
          ctx.fillStyle = '#b17c31'; ctx.beginPath(); ctx.arc(toX(time), toY(value), 3.2, 0, 2 * Math.PI); ctx.fill();
        }
      }
      if (labelToggle.checked) {
        for (const [time, kind] of current.references) {
          if (time < tStart || time > tEnd) continue;
          const x = toX(time);
          if (kind === 'V') drawDiamond(x, 29, '#ba5b4e');
          else { ctx.fillStyle = '#368174'; ctx.beginPath(); ctx.arc(x, 29, 4, 0, 2 * Math.PI); ctx.fill(); }
        }
      }
      if (hoverX !== null && hoverX >= left && hoverX <= width - right) {
        ctx.strokeStyle = '#8d9b9d'; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(hoverX, top); ctx.lineTo(hoverX, bottom); ctx.stroke(); ctx.setLineDash([]);
      }
      timeValue.textContent = `${fmtTime(tStart)} - ${fmtTime(tEnd)}`;
    }
    function jumpPVC(direction) {
      const start = Number(timeline.value);
      const candidates = current.references.filter(item => item[1] === 'V').map(item => item[0]);
      const target = direction > 0 ? candidates.find(t => t > start + windowSeconds / 2 + 0.25) : candidates.filter(t => t < start + windowSeconds / 2 - 0.25).at(-1);
      if (target !== undefined) { timeline.value = clampStart(target - windowSeconds / 2); draw(); }
    }
    for (const record of DATA.excerpts) {
      const option = document.createElement('option'); option.value = record.id; option.textContent = `Record ${record.id}`; recordSelect.appendChild(option);
    }
    recordSelect.addEventListener('change', () => chooseRecord(recordSelect.value));
    windowSelect.addEventListener('change', () => { windowSeconds = Number(windowSelect.value); configureTimeline(Number(timeline.value)); });
    timeline.addEventListener('input', draw);
    peakToggle.addEventListener('change', draw);
    labelToggle.addEventListener('change', draw);
    document.getElementById('prevPVC').addEventListener('click', () => jumpPVC(-1));
    document.getElementById('nextPVC').addEventListener('click', () => jumpPVC(1));
    canvas.addEventListener('mousemove', event => {
      const rect = canvas.getBoundingClientRect();
      hoverX = event.clientX - rect.left;
      const left = rect.width < 480 ? 48 : 65, right = 18;
      const time = Number(timeline.value) + Math.max(0, Math.min(1, (hoverX - left) / (rect.width - left - right))) * windowSeconds;
      const index = Math.max(0, Math.min(current.signal.length - 1, Math.round((time - current.t0) * current.plot_hz)));
      hoverValue.textContent = `${fmtTime(time)} / ${current.signal[index].toFixed(2)} mV`;
      draw();
    });
    canvas.addEventListener('mouseleave', () => { hoverX = null; hoverValue.textContent = 'Move over trace for time and voltage'; draw(); });
    new ResizeObserver(draw).observe(canvas);
    chooseRecord(DATA.excerpts[0].id);
  </script>
</body>
</html>
"""


def render(results: dict, excerpts: list[dict], confusion_uri: str, pr_uri: str) -> str:
    test = results["test"]
    tn, fp = test["confusion_matrix"][0]
    fn, tp = test["confusion_matrix"][1]
    payload = json.dumps({"excerpts": excerpts}, separators=(",", ":")).replace("<", "\\u003c")
    values = {
        "__THRESHOLD__": f"{results['threshold_selected_on_validation']:.4f}",
        "__TEST_BEATS__": f"{test['n']:,}",
        "__PRECISION__": f"{test['precision_pvc']:.2%}",
        "__RECALL__": f"{test['recall_pvc']:.2%}",
        "__F1__": f"{test['f1_pvc']:.2%}",
        "__COVERAGE__": f"{results['detection']['test_target_beat_coverage']:.2%}",
        "__VALIDATION_F1__": f"{results['validation']['f1_pvc']:.2%}",
        "__AP__": f"{test['average_precision']:.3f}",
        "__AUC__": f"{test['roc_auc']:.3f}",
        "__TN__": f"{tn:,}", "__FP__": f"{fp:,}", "__FN__": f"{fn:,}", "__TP__": f"{tp:,}",
        "__PVC_COUNT__": f"{test['pvc']:,}",
        "__CONFUSION_IMAGE__": confusion_uri,
        "__PR_IMAGE__": pr_uri,
        "__PAYLOAD__": payload,
    }
    html = HTML
    for key, value in values.items():
        html = html.replace(key, escape(value, quote=True) if key.endswith("IMAGE__") else value)
    return html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "mitdb")
    parser.add_argument("--results", type=Path, default=ROOT / "output" / "results.json")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "dashboard.html")
    parser.add_argument("--records", nargs="+", default=list(DEFAULT_RECORDS))
    parser.add_argument("--no-open", action="store_true", help="Do not open the generated dashboard in a browser")
    args = parser.parse_args()

    results = json.loads(args.results.read_text(encoding="utf-8"))
    test_ids = set(results["split_records"]["test"])
    selected = list(dict.fromkeys(args.records))
    if not set(selected) <= test_ids:
        raise ValueError(f"Explorer records must be held-out test records: {sorted(test_ids)}")
    statistics = {item["record"]: item for item in results["record_statistics"]}
    excerpts = [excerpt(record_id, args.data_dir, statistics[record_id]) for record_id in selected]
    confusion_uri = image_data_uri(args.results.parent / "confusion_matrix.png")
    pr_uri = image_data_uri(args.results.parent / "precision_recall.png")
    html = render(results, excerpts, confusion_uri, pr_uri)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024 / 1024:.1f} MiB)")
    if not args.no_open:
        url = args.out.resolve().as_uri()
        try:
            if not webbrowser.open(url):
                print(f"Could not open the browser automatically. Open {args.out.resolve()} manually.", file=sys.stderr)
        except (OSError, webbrowser.Error) as error:
            print(f"Could not open the browser automatically: {error}. Open {args.out.resolve()} manually.", file=sys.stderr)


if __name__ == "__main__":
    main()
