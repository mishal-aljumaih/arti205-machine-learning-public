"""Build the illustrated course report from the archived and follow-up experiments."""

import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from PIL import Image
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import ROOT, TEAM, TITLE, REFERENCES, percent


def main():
    def read(path):
        return json.loads((ROOT / path).read_text())

    original = read("references/historical_metrics.json")
    matched = read("results/metrics.json")
    repeat = read("results/accuracy_check.json")
    retry = read("results/retry_posture_metrics.json")["datasets"]
    boost = read("results/boost_posture_metrics.json")["datasets"]
    doc = Document()
    doc.core_properties.title = TITLE
    doc.core_properties.author = TEAM
    section = doc.sections[0]
    section.left_margin = section.right_margin = Inches(.88)
    section.page_height = Inches(11.69)
    section.page_width = Inches(8.27)
    section.top_margin = section.bottom_margin = Inches(.7)
    for style in ("Normal", "Caption", "Heading 1", "Heading 2"):
        layout = doc.styles[style].paragraph_format
        layout.space_before = Pt(4)
        layout.space_after = Pt(3)
        layout.line_spacing = 1.02
    for name, size, color in [("Normal", 11, "243444"), ("Title", 32, "15334A"), ("Heading 1", 24, "15334A"), ("Heading 2", 15, "116D73")]:
        font = doc.styles[name].font
        font.name, font.size, font.color.rgb = "Calibri", Pt(size), RGBColor.from_string(color)
    section.header.paragraphs[0].text = "ARTI 308     /     MACHINE LEARNING"
    footer = section.footer.paragraphs[0]
    footer.text = "Imam Abdulrahman Bin Faisal University                                      "
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)

    def page(title):
        doc.add_page_break()
        doc.add_heading(title, 1)

    def topic(title, body):
        doc.add_heading(title, 2)
        doc.add_paragraph(body)

    def figure(name, caption, width=5.7):
        paragraph = doc.add_paragraph()
        paragraph.alignment = 1
        image_path = ROOT / "figures" / name
        with Image.open(image_path) as image:
            width = min(width, 1.95 * image.width / image.height)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.add_run().add_picture(str(image_path), width=Inches(width))
        doc.add_paragraph(caption, "Caption")

    def supplied(number, caption):
        path = next((ROOT / "figures/figures").glob(f"fig{number}_*.png"))
        figure(path.relative_to(ROOT / "figures"), caption, 6.7)

    def table(headers, rows):
        grid = doc.add_table(rows=0, cols=len(headers))
        grid.style = "Light Shading Accent 1"
        for values in [headers, *rows]:
            for cell, value in zip(grid.add_row().cells, values):
                cell.text = str(value)

    doc.add_paragraph("FINAL PROJECT REPORT")
    doc.add_heading(TITLE, 0)
    doc.add_paragraph(TEAM)
    doc.add_paragraph("Department of Computer Science\nImam Abdulrahman Bin Faisal University")
    topic("Project result", "Random Forest correctly classified 43 of 100 observations on the original test split. The RBF support vector machine followed at 41%. This report preserves those presentation results and examines how well they hold across other partitions.")
    topic("Research question", "Can wearable movement measurements distinguish optimal posture, slight deviation, and deviation during rehabilitation? We compare five classical classifiers, then test whether feature selection, tuning, and boosting improve prediction on held-out observations.")

    supplied(1, "Target and feedback distributions. Performance label defines the prediction task. The feedback fields describe the assessment and are excluded from training.")
    page("The rehabilitation task")
    topic("From movement to a label", "A sensor can register a change in limb angle or speed. Interpreting that change requires knowing which exercise the person intended and how the motion was judged. Here the recorded performance label supplies the outcome for each observation.")
    table(["Prior work", "Measurement or task", "Connection to this study"], [
        ["Kobsar et al. [2]", "Inertial sensing in gait analysis", "Supports studying angles and acceleration."],
        ["O’Reilly et al. [3]", "Deadlift technique", "Technique quality can be defined for a particular exercise."],
        ["Burns et al. [4]", "Shoulder exercise recognition", "Exercise identity and execution quality answer different questions."],
        ["Alfakir et al. [13]", "Low-back exercises and sitting posture", "Sensor placement and movement context matter."]])
    topic("Scope of the evidence", "The project uses the supplied coursework dataset [12]. The published studies use their own participants, exercises, sensors, and labels. Their reported performance provides context for model choice. The project evaluates accuracy directly on its own observations.")

    doc.add_paragraph("The midterm review compares marker-based capture, camera tracking, and wearable sensors (pp. 4–6). Optical capture requires a calibrated space and visible markers. An inertial sensor can record a limb through camera occlusion, although its placement and orientation affect how its axes should be interpreted.")
    supplied(9, "Model families discussed in the midterm review. Study tasks and evaluation protocols vary across the literature.")
    topic("Model comparison", "Random Forest combines decisions across randomized trees [8]. The RBF SVM learns nonlinear boundaries [7]. Logistic regression supplies a linear comparison, k-NN predicts from nearby samples, and a single decision tree learns successive feature thresholds [9].")
    page("What the sensors captured")
    doc.add_paragraph("The raw file contains 500 rows and 33 columns. Each participant identifier appears once. The three labels are relatively evenly represented. Always predicting Optimal would classify 181 of the 500 observations correctly.")
    figure("class_distribution.png", "Figure 1. Counts for the three performance labels.")
    topic("Measurements", "The inputs include limb or back sensor placement, three-axis acceleration and angular velocity, quaternion orientation, joint angle, step length, and stride time. The file also includes participant characteristics and rehabilitation week.")
    topic("Unit of observation", "Each row is a snapshot. The timestamps increase across participant identifiers. Combining adjacent rows into a movement sequence would combine different participants.")

    supplied(2, "Participant characteristics describe the sample used for evaluation. They do not establish whether the model generalizes to another population.")
    supplied(4, "Sensor and body-segment coverage. A reading from the upper arm describes a different movement context from one taken at the shank.")
    page("From raw readings to model inputs")
    table(["Stage", "Implementation", "Reason"], [
        ["Clean", "Standardize field names and check complete values and valid stride times.", "Make units and calculations explicit."],
        ["Engineer", "Calculate acceleration and gyro magnitudes, gait speed, motion descriptors, and Euler angles.", "Represent motion in terms usable by classical models."],
        ["Exclude", "Remove IDs, timestamp, feedback action, feedback error, deviation level, and target encodings from inputs.", "Prevent identifiers and assessment outputs from supplying the answer."],
        ["Fit", "Learn numerical scaling and categorical encodings on training partitions.", "Keep test rows out of preprocessing decisions."]])
    topic("Metrics", "Accuracy counts exact three-class matches. Weighted F1 averages class F1 scores by their sample counts. Deviation recall averages recall for Slight Deviation and Deviation, giving both categories equal influence.")

    supplied(7, "Data-quality diagnostics. Strongly related predictors can share information, which complicates interpretation of individual feature importance.")
    supplied(8, "Engineered motion features. Combining three sensor axes into a magnitude summarizes movement intensity while discarding direction.")
    page("Original presentation results")
    doc.add_paragraph("The original project presentation identifies Random Forest as the primary model. The values below use its original stratified 80/20 evaluation and the associated archived metrics. Each percentage point of accuracy represents one of the 100 test observations.")
    table(["Model", "Accuracy", "Weighted F1", "Deviation recall"], [
        [name, percent(row["Test_Accuracy"]), percent(row["Weighted_F1"]), percent(row["Deviation_Clinical_Recall"])]
        for name, row in original.items() if "Test_Accuracy" in row])
    topic("Interpreting the lead", "Random Forest classified two more observations correctly than the SVM. The forest’s 42.8% weighted F1 and 39.3% deviation recall show that recognizing the two deviation categories remained difficult.")
    topic("Earlier binary experiment", "The historical SMOTE and threshold experiment reported 90.6% recall for any deviation. It combined slight and larger deviations and explored thresholds on the test split. That number measures sensitivity for a binary decision and cannot serve as three-class accuracy.")

    supplied(10, "Historical model comparison and feature importance. Importance summarizes how the fitted forest used a predictor on this dataset.")
    supplied(11, "Historical threshold and confusion analysis. Lowering the threshold can flag more deviations while also flagging more optimal observations.")
    page("How stable was the ranking?")
    doc.add_paragraph("Five stratified outer folds gave every observation one held-out prediction. Four inner folds selected settings and feature sets for the tuned variants. Fixed and tuned models predicted the same outer rows.")
    figure("model_comparison.png", "Figure 2. Accuracy on identical outer folds before and after tuning.")
    topic("Repeated validation", f"Across five repetitions of five-fold validation, the fixed forest averaged {percent(repeat['repeated_cv']['Random Forest']['mean_accuracy'])}. Averaging probabilities from the forest, SVM, and logistic regression reached {percent(repeat['repeated_cv']['Soft-voting ensemble']['mean_accuracy'])}. The current replay of the historical split reached 46.0% for the forest. The archived score remains 43.0%.")
    doc.add_paragraph("The same records recur across repetitions. These estimates show sensitivity to the partition and do not constitute evaluation on an independent clinical cohort.")

    doc.add_paragraph("The midterm review (pp. 6–9) identifies participant overlap as a validation risk [5, 6]. If future recordings contain several repetitions from one person, all of that person’s repetitions should stay together when constructing test folds.")
    supplied(6, "Correlation among measurements helps explain why adding derived variables may provide little independent information.")
    page("Raw features, engineered features, and boosting")
    doc.add_paragraph("We aligned both CSVs by participant ID and used the same ten outer folds for each model. Within each training partition, three inner folds selected settings. The outcome remained the original three-class performance label.")
    table(["Model", "Raw CV", "Engineered CV", "Engineered 80/20"], [
        [name, percent(row["nested"]["accuracy"]), percent(group["engineered"]["models"][name]["nested"]["accuracy"]), percent(group["engineered"]["models"][name]["holdout"]["accuracy"])]
        for group in (retry, boost) for name, row in group["raw"]["models"].items()])
    topic("What boosting changed", "AdaBoost reweights hard examples, while gradient boosting adds trees that correct earlier predictions. Histogram gradient boosting uses binned features. Engineered AdaBoost led the boosting runs at 37.4% across folds. Histogram gradient boosting reached 46.0% on the reused holdout and 36.4% across folds.")
    doc.add_paragraph("Engineered logistic regression led this matched experiment at 38.3%, 2.1 percentage points above the majority baseline.")

    supplied(3, "Distributions of the original kinematic measurements. The range of each input affects how distance-based models compare observations.")
    page("Errors and conclusions")
    figure("random_forest_confusion_matrix.png", "Figure 3. Tuned Random Forest, five outer folds. Rows give actual labels.", 4.25)
    doc.add_paragraph("The tuned forest correctly identified 40 of 154 Slight Deviation observations. It assigned 66 to Optimal and 48 to Deviation. The middle category was difficult to distinguish in either direction.")
    topic("Why performance stayed low", "Mean joint angle was 30.02° for Optimal, 29.72° for Slight Deviation, and 29.67° for Deviation. Within each class, the standard deviation was about 3°. This overlap helps explain why a single angle is a weak indicator of the assigned label.")
    doc.add_paragraph("The original 43.0% accuracy remains the project benchmark. Stronger evidence would require independently annotated exercise repetitions, information about the intended movement, and evaluation on previously unseen participants.")
    supplied(5, "Measurements grouped by performance label. Overlap in joint angle and other individual features makes a single cutoff difficult to justify.")
    doc.add_paragraph("The literature review (p. 9) emphasizes the cost of missed deviations. A follow-up study could record therapist assessments for whole repetitions, select a threshold on training participants, and measure both missed deviations and false alarms on unseen participants.")
    page("References")
    for number, reference in enumerate(REFERENCES, 1):
        paragraph = doc.add_paragraph(f"[{number}]  {reference}")
        paragraph.paragraph_format.space_after = Pt(4)
        paragraph.runs[0].font.size = Pt(9)
    doc.save(ROOT / "reports/Final_Project_Report_Illustrated.docx")


if __name__ == "__main__":
    main()
