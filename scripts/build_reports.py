"""Generate the two English course-project PDFs from measured pipeline results."""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "output" / "pdf"
INK = colors.HexColor("#172530")
ACCENTS = [
    colors.HexColor("#2e6860"),
    colors.HexColor("#955449"),
    colors.HexColor("#44647e"),
    colors.HexColor("#8b702f"),
]
RULE = colors.HexColor("#b7c0c2")


def styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle(name="CoverTitleCustom", fontName="Helvetica-Bold", fontSize=22, leading=28, textColor=INK, spaceAfter=20))
    for i, accent in enumerate(ACCENTS):
        s.add(ParagraphStyle(name=f"SectionCustom{i}", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=accent, spaceBefore=14, spaceAfter=8))
    s.add(ParagraphStyle(name="BodyCustom", fontName="Helvetica", fontSize=9.5, leading=14, textColor=INK, spaceAfter=8))
    s.add(ParagraphStyle(name="SmallCustom", fontName="Helvetica", fontSize=8, leading=11, textColor=INK, spaceAfter=6))
    s.add(ParagraphStyle(name="TableHeaderCustom", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=colors.black))
    s.add(ParagraphStyle(name="LabelCustom", fontName="Helvetica-Bold", fontSize=9.5, leading=14, textColor=INK, spaceAfter=4))
    return s


def p(text: str, style) -> Paragraph:
    return Paragraph(text, style)


def footer(canvas, doc):
    canvas.saveState()
    w, _ = A4
    canvas.setStrokeColor(RULE)
    canvas.line(20 * mm, 18 * mm, w - 20 * mm, 18 * mm)
    for i, accent in enumerate(ACCENTS):
        canvas.setStrokeColor(accent)
        canvas.setLineWidth(1.5)
        x = (20 + i * 11) * mm
        canvas.line(x, 18 * mm, x + 9 * mm, 18 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#596a70"))
    canvas.drawString(20 * mm, 13 * mm, "MIT-BIH ECG | Normal vs PVC")
    canvas.drawRightString(w - 20 * mm, 13 * mm, str(doc.page))
    canvas.restoreState()


def document(path: Path, story: list, title: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=20 * mm, leftMargin=20 * mm, topMargin=19 * mm, bottomMargin=24 * mm, title=title)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def heading(text: str, s) -> Paragraph:
    match = re.match(r"(\d+)\.", text)
    index = (int(match.group(1)) - 1) % len(ACCENTS) if match else (1 if text == "Abstract" else 2)
    return p(escape(text), s[f"SectionCustom{index}"])


def table(rows: list[list[str]], widths: list[int], s) -> Table:
    content = [
        [p(escape(str(cell)), s["TableHeaderCustom"] if i == 0 else s["SmallCustom"]) for cell in row]
        for i, row in enumerate(rows)
    ]
    t = Table(content, colWidths=widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.75, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 1.3, colors.black),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def cover(title: str, course: str, name: str, student_id: str, repo_url: str, s) -> list:
    story = [Spacer(1, 37 * mm), p("BIOMEDICAL SIGNAL PROCESSING", s["LabelCustom"]), Spacer(1, 7 * mm), p(escape(title), s["CoverTitleCustom"]), Spacer(1, 17 * mm)]
    for label, value in [
        ("Course", course), ("Student", name), ("Student ID", student_id),
        ("Date", date.today().strftime("%B %d, %Y")), ("Public GitHub repository", repo_url),
    ]:
        story.append(p(f"<b>{escape(label)}:</b> {escape(value)}", s["BodyCustom"]))
    story.extend([Spacer(1, 52 * mm), p("MIT-BIH Arrhythmia Database | PhysioNet version 1.0.0", s["SmallCustom"]), PageBreak()])
    return story


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def build_report(results: dict, course: str, name: str, student_id: str, repo_url: str, out: Path) -> None:
    s = styles()
    story = cover("Normal Beat and Premature Ventricular Contraction Classification from ECG", course, name, student_id, repo_url, s)
    test, val, det = results["test"], results["validation"], results["detection"]
    story += [
        heading("Abstract", s),
        p("This study tests whether a single-lead ECG signal can distinguish normal (N) beats from premature ventricular contractions (V) in unseen subjects. We analyze 44 non-paced records from the MIT-BIH Arrhythmia Database. Following band-pass filtering and automated R-peak detection, we extract waveform shape and RR-interval features. A class-weighted logistic regression model is trained on one group of subjects; a separate validation group selects the decision threshold; a held-out subject group provides the final estimate. The test set contains " + f"{test['n']:,} matched beats, including {test['pvc']:,} PVCs. PVC F1 is {pct(test['f1_pvc'])}, with precision {pct(test['precision_pvc'])} and recall {pct(test['recall_pvc'])}. These classification results are conditional on successful beat detection.", s["BodyCustom"]),
        heading("1. Research question and motivation", s),
        p("Research question: Can MLII ECG morphology and surrounding RR intervals distinguish PVC beats from normal beats in held-out MIT-BIH subjects? PVCs represent early ventricular activation and can differ from normal beats in QRS shape and timing. We use a narrow binary question so the label definition and evaluation remain explicit. This work is an offline signal-processing demonstration, not a clinical diagnostic system.", s["BodyCustom"]),
        heading("2. Dataset and acquisition", s),
        p("The public MIT-BIH Arrhythmia Database contains 48 approximately half-hour, two-lead ambulatory ECG recordings sampled at 360 Hz, with expert beat annotations [1, 2]. We exclude records 102, 104, 107, and 217 because paced beats are outside this binary study. The remaining 44 records are downloaded from PhysioNet through WFDB [3]. We use the MLII channel, including its non-first-channel position when applicable. Reference annotation symbols N and V define the two classes; other beat types are not used to train the binary classifier.", s["BodyCustom"]),
        p("To reduce subject leakage, records 201 and 202 are grouped because they come from the same individual. Group-based random splitting assigns entire subjects to train, validation, or test. The exact record lists and random seed are stored in results.json.", s["BodyCustom"]),
        PageBreak(),
        heading("3. Signal processing and classification", s),
        table([
            ["Stage", "Procedure and purpose"],
            ["Preprocessing", "Fourth-order zero-phase Butterworth band-pass, 0.5-40 Hz, suppresses baseline drift and high-frequency noise."],
            ["R-peak detection", "WFDB XQRS detects candidate peaks. Peaks are matched one-to-one to expert beat positions within 150 ms. Unmatched detections and references remain visible in detector metrics."],
            ["Segmentation", "Each detected peak receives a 0.25 s pre-R and 0.45 s post-R window. Windows crossing record edges are excluded."],
            ["Feature extraction", "Baseline-centered, amplitude-normalized shape resampled to 64 points; preceding and following RR intervals; peak, trough, range, and standard deviation in the unscaled window."],
            ["Learning", "StandardScaler and class-weighted logistic regression. Validation-set PVC F1 selects a fixed probability threshold for test evaluation."],
        ], [34 * mm, 136 * mm], s),
        Spacer(1, 7 * mm),
        p("The reference positions and labels are used only for matching and supervised evaluation. They are never model features. The next-RR feature uses a future beat, so the task is retrospective rather than real-time detection. The model is fitted only on training subjects. No PVC resampling is applied; inverse-frequency class weighting addresses imbalance.", s["BodyCustom"]),
        heading("4. Evaluation protocol", s),
        p("The primary measure is PVC F1, which combines PVC precision and recall. We also report average precision, ROC AUC, specificity, balanced accuracy, and a confusion matrix. Peak detection precision and recall are calculated against all annotated beat types. PVC/normal target-beat coverage is calculated separately, including on the held-out records. Classification metrics include only detected, matched, in-window N/V beats; they must therefore be read alongside detection coverage.", s["BodyCustom"]),
        PageBreak(),
        heading("5. Results", s),
        p(f"The selected validation threshold was {results['threshold_selected_on_validation']:.4f}. The validation set contained {val['n']:,} classified beats ({val['pvc']:,} PVCs), and its PVC F1 was {pct(val['f1_pvc'])}. The held-out test set contained {test['n']:,} classified beats ({test['pvc']:,} PVCs).", s["BodyCustom"]),
        table([
            ["Held-out test measure", "Result"],
            ["PVC precision", pct(test["precision_pvc"])],
            ["PVC recall", pct(test["recall_pvc"])],
            ["PVC F1", pct(test["f1_pvc"])],
            ["Average precision (PR AUC)", f"{test['average_precision']:.3f}"],
            ["ROC AUC", f"{test['roc_auc']:.3f}"],
            ["Balanced accuracy", pct(test["balanced_accuracy"])],
            ["Normal specificity", pct(test["specificity_normal"])],
            ["Test N/V detection coverage", pct(det["test_target_beat_coverage"])],
        ], [86 * mm, 84 * mm], s),
        Spacer(1, 6 * mm),
        p(f"Across all selected records, R-peak precision was {pct(det['all_beat_precision'])} and recall was {pct(det['all_beat_recall'])} against all reference beat positions. N/V target-beat matching coverage was {pct(det['target_beat_coverage'])}. These detector values are descriptive and were not used to choose the model threshold.", s["BodyCustom"]),
        Image(str(ROOT / "output" / "confusion_matrix.png"), width=78 * mm, height=62 * mm),
        p("Figure 1. Held-out test confusion matrix. Rows are reference classes; columns are predicted classes.", s["SmallCustom"]),
        PageBreak(),
        heading("6. Discussion and limitations", s),
        p(f"The subject-level test split asks whether a pattern learned from some recordings transfers to different people. Validation PVC prevalence was {pct(val['pvc'] / val['n'])}, while test prevalence was {pct(test['pvc'] / test['n'])}. The validation-selected threshold of {results['threshold_selected_on_validation']:.4f} gave high test precision but only {pct(test['recall_pvc'])} recall, with {test['confusion_matrix'][1][0]:,} missed PVCs. The gap between validation F1 ({pct(val['f1_pvc'])}) and test F1 ({pct(test['f1_pvc'])}) indicates that threshold selection on this small validation group did not transfer well. The strong test average precision shows useful ranking ability, but it does not erase the missed beats at the fixed operating threshold. The precision-recall curve displays the trade-off without relying on accuracy alone.", s["BodyCustom"]),
        Image(str(ROOT / "output" / "precision_recall.png"), width=90 * mm, height=72 * mm),
        p("Figure 2. Precision-recall curve on held-out test beats; the dashed line is PVC prevalence.", s["SmallCustom"]),
        p("Several limitations remain. First, detector misses are excluded from conditional classification scores; test target-beat detection coverage should therefore be considered alongside F1. Second, annotations are used to attach labels to detected peaks, which is appropriate for evaluation but unavailable in deployment. Third, the system uses only MLII and only N versus V labels. Finally, MIT-BIH recordings are historical, so performance on modern hardware, other institutions, or clinical populations is unknown. A future study should compare an entirely external dataset and report end-to-end PVC sensitivity including missed peaks.", s["BodyCustom"]),
        heading("7. Conclusion", s),
        p(f"A reproducible ECG pipeline achieved {pct(test['f1_pvc'])} PVC F1 on detected, matched beats from held-out subjects. The explicit subject split and separate peak-detection coverage make the result interpretable, while the single-dataset and offline design limit clinical generalization.", s["BodyCustom"]),
        heading("References", s),
        p("[1] Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol Mag. 2001;20(3):45-50. doi:10.1109/51.932724.", s["SmallCustom"]),
        p("[2] Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation. 2000;101(23):e215-e220. doi:10.1161/01.CIR.101.23.e215.", s["SmallCustom"]),
        p("[3] PhysioNet, MIT-BIH Arrhythmia Database v1.0.0. https://physionet.org/content/mitdb/1.0.0/", s["SmallCustom"]),
    ]
    document(out, story, "Course Design Report - MIT-BIH PVC Detection")


def build_code_docs(course: str, name: str, student_id: str, repo_url: str, out: Path) -> None:
    s = styles()
    story = cover("Code Documentation and Reproducibility Guide", course, name, student_id, repo_url, s)
    story += [
        heading("1. Repository contents", s),
        table([
            ["Path", "Purpose"],
            ["src/mitbih_pipeline.py", "Downloads data and performs filtering, detection, feature extraction, splitting, fitting, evaluation, and figure generation."],
            ["scripts/build_dashboard.py", "Creates an offline browser dashboard from measured results and ECG examples."],
            ["scripts/build_reports.py", "Builds this guide and the course report from measured results."],
            ["tests/test_pipeline.py", "Checks one-to-one peak matching and subject isolation for records 201/202."],
            ["output/results.json", "Machine-readable metrics, split identities, and per-record counts."],
            ["output/*.png", "Confusion matrix and precision-recall curve from the held-out test set."],
            ["output/dashboard.html", "Interactive ECG and evaluation dashboard; open directly in a browser."],
        ], [58 * mm, 112 * mm], s),
        heading("2. Requirements and data", s),
        p("Python 3.11 or newer is required. Install the packages in requirements.txt. The first execution downloads 44 MIT-BIH records from PhysioNet into data/mitdb/. Full recordings are deliberately omitted from the repository; the dashboard includes four short filtered excerpts. Keep an internet connection available for the first run. Source: https://physionet.org/content/mitdb/1.0.0/ (ODC Attribution License v1.0).", s["BodyCustom"]),
        heading("3. Run the analysis", s),
        p("From the repository root, run the following commands in a terminal. On Windows, use .venv\\Scripts\\Activate.ps1; on macOS or Linux, use source .venv/bin/activate.", s["BodyCustom"]),
        p("<font name='Courier'>python -m venv .venv<br/>python -m pip install -r requirements.txt<br/>python -m src.mitbih_pipeline --download<br/>python scripts/build_dashboard.py<br/>python -m pytest -q</font>", s["BodyCustom"]),
        p("Later analysis runs may omit --download. The pipeline uses seed 42 and writes output/results.json and two PNG figures. The dashboard command generates output/dashboard.html and opens it in the default browser without a server; use --no-open to skip browser launch. Any error about missing recordings indicates that the download did not complete.", s["BodyCustom"]),
        PageBreak(),
        heading("4. Rebuild the PDFs", s),
        p("Use the command below, replacing the four quoted values with the actual course, student details, and public repository URL. The generated PDFs are output/pdf/course_design_report.pdf and output/pdf/code_documentation.pdf.", s["BodyCustom"]),
        p("<font name='Courier'>python scripts/build_reports.py --course \"COURSE NAME\" --name \"STUDENT NAME\" --student-id \"STUDENT ID\" --repo-url \"PUBLIC GITHUB URL\"</font>", s["BodyCustom"]),
        heading("5. Output definitions", s),
        p("The positive class is PVC (annotation V); the negative class is normal (annotation N). The threshold is chosen on the validation set for PVC F1. The confusion matrix order is [[true normal, false PVC], [missed PVC, true PVC]]. Precision and recall refer to PVC unless stated otherwise. Average precision summarizes the precision-recall curve; ROC AUC summarizes class ranking. Detection coverage describes the fraction of reference beats matched to detected peaks. Classification metrics are conditional on matched, in-window N/V beats.", s["BodyCustom"]),
        heading("6. Reproducibility and troubleshooting", s),
        p("The random seed, exclusion list, exact record IDs in every split, threshold, and per-record counts are stored in results.json. Full PhysioNet recordings are not needed in the Git repository. After an interrupted download, delete any incomplete files for the affected record and rerun with --download. If the PDF builder reports missing results.json, run the analysis first. If a future package version changes the detector output, record the installed versions and regenerate all metrics and reports together.", s["BodyCustom"]),
        heading("7. Ethical use and scope", s),
        p("This exercise is for research and teaching. It must not be used for patient care. MIT-BIH annotations are reference labels for benchmarking, and the classifier has not been externally validated.", s["BodyCustom"]),
    ]
    document(out, story, "Code Documentation - MIT-BIH PVC Detection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", default="[COURSE NAME]")
    parser.add_argument("--name", default="[STUDENT NAME]")
    parser.add_argument("--student-id", default="[STUDENT ID]")
    parser.add_argument("--repo-url", default="[PUBLIC GITHUB URL]")
    parser.add_argument("--results", type=Path, default=ROOT / "output" / "results.json")
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    build_report(results, args.course, args.name, args.student_id, args.repo_url, PDF_DIR / "course_design_report.pdf")
    build_code_docs(args.course, args.name, args.student_id, args.repo_url, PDF_DIR / "code_documentation.pdf")
    print(f"Wrote PDFs to {PDF_DIR}")
