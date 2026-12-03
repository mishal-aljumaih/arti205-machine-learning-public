"""Write the final paper using the IEEE US Letter Word template."""

import json
from copy import deepcopy
from decimal import ROUND_HALF_UP, Decimal
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
TITLE = "Automated Physical Therapy Posture Classification Using Wearable Sensor Data"
TEAM = "Mishal Al-jumaih, Alwaleed Alzahrani, and Abdullah Saad"
REFERENCES = [
    'World Health Organization, “Rehabilitation.” [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/rehabilitation',
    'D. Kobsar et al., “Wearable inertial sensors for gait analysis in adults with osteoarthritis—A scoping review,” Sensors, vol. 20, no. 24, Art. no. 7143, 2020, doi: 10.3390/s20247143.',
    'M. A. O’Reilly, D. F. Whelan, T. E. Ward, E. Delahunt, and B. M. Caulfield, “Classification of deadlift biomechanics with wearable inertial measurement units,” J. Biomech., vol. 58, pp. 155–161, 2017, doi: 10.1016/j.jbiomech.2017.04.028.',
    'D. M. Burns et al., “Shoulder physiotherapy exercise recognition: Machine learning the inertial signals from a smartwatch,” Physiol. Meas., vol. 39, no. 7, Art. no. 075007, 2018, doi: 10.1088/1361-6579/aacfd9.',
    'E. Halilaj et al., “Machine learning in human movement biomechanics: Best practices, common pitfalls, and new opportunities,” J. Biomech., vol. 81, pp. 1–11, 2018, doi: 10.1016/j.jbiomech.2018.09.009.',
    'S. Saeb, L. Lonini, A. Jayaraman, D. C. Mohr, and K. P. Kording, “The need to approximate the use-case in clinical machine learning,” GigaScience, vol. 6, no. 5, Art. no. gix019, 2017, doi: 10.1093/gigascience/gix019.',
    'C. Cortes and V. Vapnik, “Support-vector networks,” Mach. Learn., vol. 20, pp. 273–297, 1995, doi: 10.1007/BF00994018.',
    'L. Breiman, “Random forests,” Mach. Learn., vol. 45, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.',
    'T. Hastie, R. Tibshirani, and J. Friedman, The Elements of Statistical Learning: Data Mining, Inference, and Prediction, 2nd ed. New York, NY, USA: Springer, 2009, doi: 10.1007/978-0-387-84858-7.',
    'F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011. [Online]. Available: https://jmlr.org/papers/v12/pedregosa11a.html',
    'N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: Synthetic minority over-sampling technique,” J. Artif. Intell. Res., vol. 16, pp. 321–357, 2002, doi: 10.1613/jair.953.',
    'zara2099, “Rehabilitation motion & posture monitoring dataset,” Kaggle. [Online]. Available: https://www.kaggle.com/datasets/zara2099/rehabilitation-motion-and-posture-monitoring-dataset',
    'A. Alfakir et al., “Detection of low back physiotherapy exercises with inertial sensors and machine learning: Algorithm development and validation,” JMIR Rehabil. Assist. Technol., vol. 9, no. 3, Art. no. e38689, 2022, doi: 10.2196/38689.',
]


def percent(value):
    return f"{(Decimal(str(value)) * 100).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def template_document():
    # The IEEE file uses Strict OOXML. python-docx expects transitional namespace names.
    source = ROOT / "references" / "IEEE_Template_US_Letter.docx"
    output = BytesIO()
    namespaces = {
        b"http://purl.oclc.org/ooxml/wordprocessingml/": b"http://schemas.openxmlformats.org/wordprocessingml/2006/",
        b"http://purl.oclc.org/ooxml/officeDocument/": b"http://schemas.openxmlformats.org/officeDocument/2006/",
        b"http://purl.oclc.org/ooxml/drawingml/": b"http://schemas.openxmlformats.org/drawingml/2006/",
    }
    with ZipFile(source) as original, ZipFile(output, "w") as converted:
        for name in original.namelist():
            data = original.read(name)
            if name.endswith((".xml", ".rels")):
                for old, new in namespaces.items():
                    data = data.replace(old, new)
            converted.writestr(name, data)

    output.seek(0)
    document = Document(output)
    front = deepcopy(document.sections[0]._sectPr)
    body = deepcopy(next(section._sectPr for section in document.sections
                         if section._sectPr.find(qn("w:cols")).get(qn("w:num")) == "2"))
    document._body.clear_content()
    document._element.body.replace(document._element.body.sectPr, body)
    for relation in document.part.rels.values():
        if relation.reltype.endswith("/footer") and not relation.is_external:
            footer = relation.target_part.element
            for child in list(footer):
                footer.remove(child)
            footer.append(OxmlElement("w:p"))
    document.core_properties.title = TITLE
    document.core_properties.author = TEAM
    document.core_properties.subject = "ARTI 308 Machine Learning Final Project"
    document.core_properties.keywords = "wearable sensors, posture classification, rehabilitation, cross-validation"
    document.core_properties.comments = ""
    return document, front


def para(document, text, style="BodyText", *, numbered=True):
    selected = next(item for item in document.styles if item.style_id == style and item.type == WD_STYLE_TYPE.PARAGRAPH)
    paragraph = document.add_paragraph(text, style=selected)
    if not numbered:
        # Disable inherited numbering when the citation number is explicit.
        paragraph._p.get_or_add_pPr().get_or_add_numPr().get_or_add_numId().val = 0
    return paragraph


def section(document, title):
    para(document, title, "Heading1")


def exhibit(document, heading, headers, rows, widths):
    caption = para(document, heading, "tablehead")
    caption.paragraph_format.keep_with_next = True
    table = document.add_table(rows=0, cols=len(headers))
    table.autofit = False
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "insideH"):
        line = OxmlElement(f"w:{edge}")
        line.set(qn("w:val"), "single")
        line.set(qn("w:sz"), "4")
        borders.append(line)
    table._tbl.tblPr.append(borders)
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    for index, values in enumerate([headers, *rows]):
        row = table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if index == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for column, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Inches(width)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(2)
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.paragraph_format.keep_with_next = index < len(rows)
            if column:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = paragraph.add_run(str(value))
            run.font.name = "Times New Roman"
            run.font.size = Pt(8)
            run.bold = index == 0


def main():
    matched = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "results/accuracy_check.json").read_text(encoding="utf-8"))
    repeated = audit["repeated_cv"]
    replay = audit["historical_split_replay"]
    models = matched["models"]
    forest = models["Random Forest"]
    forest_repeat = repeated["Random Forest"]
    ensemble = repeated["Soft-voting ensemble"]
    majority = percent(matched["majority"]["accuracy"])
    fixed_rf = percent(forest["fixed"]["accuracy"])
    tuned_rf = percent(forest["tuned"]["accuracy"])
    repeat_rf = percent(forest_repeat["mean_accuracy"])
    repeat_ensemble = percent(ensemble["mean_accuracy"])
    replay_rf = percent(replay["Random Forest"]["accuracy"])

    document, front = template_document()
    para(document, TITLE, "papertitle")
    para(document, f"{TEAM}\nDepartment of Computer Science, Imam Abdulrahman Bin Faisal University\nARTI 308 Machine Learning", "Author")
    boundary = document.add_paragraph()
    boundary.paragraph_format.space_after = Pt(0)
    boundary._p.get_or_add_pPr().append(front)
    para(document,
         "Abstract—We evaluate three-class physical therapy posture classification using 500 wearable-sensor "
         "snapshots labeled Optimal, Slight Deviation, or Deviation. The original project presentation reported 43.0% test accuracy for random forest, followed by 41.0% for the RBF SVM. We compare five classical classifiers on "
         f"identical test folds with training-only preprocessing and nested tuning. The fixed random forest reached {fixed_rf} "
         f"accuracy on five stratified folds and {repeat_rf} over 25 folds. A soft-voting ensemble reached {repeat_ensemble} "
         f"over the same 25 folds, compared with a {majority} majority-class baseline. Replaying the original 80/20 split "
         f"gave the forest {replay_rf}. The difference between the single split and the repeated evaluation indicates that "
         "the single-split result should not be treated as the expected performance on new observations.", "Abstract")
    para(document, "Keywords—wearable inertial sensors, physical rehabilitation, posture classification, random forest, cross-validation", "Keywords")

    section(document, "Introduction")
    para(document, "Rehabilitation aims to improve functioning for people with health conditions [1]. Wearable inertial "
         "measurement units (IMUs) provide a way to characterize movement through acceleration and angular velocity. "
         "Prior work has examined IMUs for gait analysis [2], deadlift technique classification [3], and smartwatch-based "
         "recognition of shoulder rehabilitation exercises [4]. These studies motivate the use of IMUs, while their metrics "
         "reflect different tasks, sampling protocols, and test populations.")
    para(document, "This study asks whether individual sensor snapshots can distinguish three levels of posture performance. "
         "The analysis tests the original model settings, checks whether tuning improves accuracy on the same held-out rows, "
         "and measures how accuracy changes across partitions. Random forest is the primary model in the course project.")

    section(document, "Related Work")
    para(document, "Halilaj et al. discuss validation and modeling choices in movement biomechanics [5]. Saeb et al. "
         "emphasize matching the evaluation to the intended prediction setting [6]. We use support vector machines (SVMs) [7], "
         "random forests [8], and three classical comparators described in the statistical learning literature [9]. "
         "All experiments use scikit-learn [10]. The midterm literature review discussed SMOTE [11]. We omitted oversampling "
         "from the final three-class experiment because the smallest class comprises 30.8% of the observations.")

    section(document, "Dataset and Preprocessing")
    para(document, "The midterm cites the Rehabilitation Motion & Posture Monitoring dataset [12]. We analyzed the supplied "
         "500 × 33 CSV. It includes 181 Optimal, 154 Slight Deviation, and 165 Deviation observations. Each participant "
         "identifier occurs once. The data are treated as a synthetic coursework dataset because the files do not establish "
         "clinical collection or independent annotation, and timestamps advance in uniform 0.016-s increments across identifiers.")
    para(document, "Predictors cover sensor placement, accelerometer and gyroscope axes, orientation, gait measurements and "
         "participant attributes. Feature engineering adds acceleration and gyroscope magnitudes, gait speed, motion descriptors, "
         "and Euler angles. We excluded identifiers, timestamps, the target and its encoding, and assessment outputs such as "
         "feedback action, feedback error, and deviation level. Numeric scaling and one-hot encoding are fitted within each "
         "training split. The source study on low-back physiotherapy [13] illustrates the distinction between sensor time-series "
         "classification and the snapshot problem evaluated here.")

    section(document, "Experimental Design")
    para(document, "We first replayed the archived 80/20 split with stratification and random seed 42. The replay used the "
         "submission pipeline and its current dependency versions. It retained the original five model families and nominal settings, "
         "including the 200-tree random forest. We report both the archived and replayed values for that split.")
    para(document, "The matched tuning experiment used five stratified outer folds. Within each outer training partition, four "
         "stratified inner folds selected hyperparameters and one of three feature sets by accuracy. The sets used all predictors, "
         "omitted engineered motion features, or omitted participant demographics and the weight-based energy proxy. Fixed and tuned "
         "models shared the same outer test folds. We report accuracy, support-weighted F1, and mean recall across the two deviation labels.")
    para(document, "A follow-up experiment repeated stratified five-fold validation five times for all fixed-model pipelines. "
         "Two additional configurations tested a sensor-focused random forest and a soft-voting ensemble that averaged class "
         "probabilities from the random forest, radial basis function (RBF) SVM, and logistic regression. Their scores describe "
         "exploratory comparisons on the same records. Repeated folds reuse observations and do not constitute independent external tests.")

    section(document, "Results")
    historical = ["43.0%", "41.0%", "37.0%", "34.0%", "31.0%"]
    compact = ["Random forest", "SVM (RBF)", "k-NN", "Logistic reg.", "Decision tree"]
    exhibit(document, "Accuracy by Evaluation Protocol",
            ["Model", "Prior", "Replay", "5-fold", "Tuned", "25-fold"], [
                [label, historical[index], percent(replay[name]["accuracy"]), percent(result["fixed"]["accuracy"]),
                 percent(result["tuned"]["accuracy"]), percent(repeated[name]["mean_accuracy"])]
                for index, (label, (name, result)) in enumerate(zip(compact, models.items()))
            ], [0.83, 0.51, 0.50, 0.51, 0.51, 0.52])
    para(document, f"Table I separates the archived and replayed 80/20 split from the two cross-validation protocols. The "
         f"archived forest classified 43 of 100 test rows correctly, and the replay classified {int(replay['Random Forest']['accuracy'] * 100)}. "
         f"Over the five matched folds, the fixed forest reached {fixed_rf} accuracy, "
         f"{percent(forest['fixed']['weighted_f1'])} weighted F1, and {percent(forest['fixed']['deviation_recall'])} deviation recall. "
         f"Tuning lowered its accuracy to {tuned_rf}. k-NN gained 0.6 percentage points in accuracy while its deviation recall fell.")
    para(document, f"Across 25 folds, the forest averaged {repeat_rf} and the sensor-focused forest averaged "
         f"{percent(repeated['Sensor-focused Random Forest']['mean_accuracy'])}. The ensemble had the highest repeated mean "
         f"({repeat_ensemble}), a {(ensemble['mean_accuracy'] - forest_repeat['mean_accuracy']) * 100:.1f}-point gain over the fixed forest. "
         f"The majority prediction achieved {majority}. The ensemble did not meet the 50% target.")
    chart = document.add_paragraph()
    chart.alignment = WD_ALIGN_PARAGRAPH.CENTER
    chart.paragraph_format.keep_with_next = True
    chart.add_run().add_picture(str(ROOT / "figures/model_comparison.png"), width=Inches(3.35))
    para(document, "Accuracy from matched outer-fold predictions for the fixed and tuned models.", "figurecaption")

    section(document, "Discussion")
    para(document, "Additional experiments compared the original and feature-engineered CSVs on identical participant partitions. Two repetitions of stratified five-fold validation provided ten test folds. Three inner folds selected model settings and feature selection within each outer training partition. Both CSVs contain the same participants. Improvements therefore reflect changes in representation and fitting on this dataset.")
    experiment = json.loads((ROOT / "results/boost_posture_metrics.json").read_text())
    retry = json.loads((ROOT / "results/retry_posture_metrics.json").read_text())
    rows = [[name, percent(run["nested"]["accuracy"]), percent(group["datasets"]["engineered"]["models"][name]["nested"]["accuracy"])] for group in (retry, experiment) for name, run in group["datasets"]["raw"]["models"].items()]
    exhibit(document, "Repeated Cross-Validation by Input Dataset", ["Model", "Raw", "Engineered"], rows, [1.85, .73, .8])
    para(document, "AdaBoost reached 37.4% on engineered features. Histogram gradient boosting reached 46.0% on the previously used 100-row holdout but averaged 36.4% across the ten folds. Engineered logistic regression led this comparison at 38.3%. The project retains the original forest as its primary model and reports these comparisons as follow-up experiments.")
    para(document, "The archived and replayed splits both favor the forest relative to its repeated mean. A single 100-row test "
         "set represents one draw of a small dataset, so the study reports repeated results to show sensitivity to the split. "
         "The three-point replay difference applies to one partition under the current implementation. The exact cause of the "
         "archived-to-replay difference has not been isolated.")
    para(document, "The limited improvement is consistent with overlap among classes in the initial exploratory analysis. "
         "The available rows do not establish whether the labels correspond to clinician-observed technique, and a single reading "
         "per identifier cannot describe the trajectory of a repetition. A useful follow-up would collect full exercise sequences "
         "with therapist-assigned labels, train with participant groups, and evaluate on a locked set of unseen participants.")

    section(document, "Conclusion")
    para(document, f"The primary random forest achieved {repeat_rf} mean accuracy across the repeated validation, and the exploratory "
         f"ensemble achieved {repeat_ensemble}. These results establish a baseline on the supplied data. Stronger estimates require "
         "more representative measurements and an independent test cohort.")
    para(document, "References", "Heading5", numbered=False).paragraph_format.page_break_before = True
    for index, citation in enumerate(REFERENCES, start=1):
        entry = para(document, f"[{index}]\t{citation}", "references", numbered=False)
        entry.alignment = WD_ALIGN_PARAGRAPH.LEFT
        entry.paragraph_format.left_indent = Inches(0.24)
        entry.paragraph_format.first_line_indent = Inches(-0.24)
        entry.paragraph_format.tab_stops.add_tab_stop(Inches(0.24))

    document.save(ROOT / "reports/Final_Report.docx")


if __name__ == "__main__":
    main()
