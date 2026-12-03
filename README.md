# Automated Physical Therapy Posture Classification Using Wearable Sensor Data

**Course:** ARTI 308 – Machine Learning  
**Institution:** Department of Computer Science, Imam Abdulrahman Bin Faisal University  
**Authors:** Mishal Al-jumaih, Alwaleed Alzahrani, and Abdullah Saad

---

## 1. Project Explanation

Wearable inertial measurement units (IMUs) capture acceleration, angular velocity, orientation, and gait metrics during physical rehabilitation. This project investigates whether single-snapshot wearable sensor readings can classify physical therapy posture quality into three categories:

| Class Code | Label | Count (out of 500) |
| :---: | --- | :---: |
| `0` | **Optimal** | 181 (36.2%) |
| `1` | **Slight Deviation** | 154 (30.8%) |
| `2` | **Deviation** | 165 (33.0%) |

### Key Design Principles
- **Leakage Prevention:** Identifiers (`Participant_ID`, `Timestamp (s)`) and post-assessment fields (`Feedback_Action`, `Feedback_Error (%)`, `Deviation_Level`, `Performance_Label`) are excluded from all model inputs.
- **Training-Only Preprocessing:** Numeric scaling (`StandardScaler`) and categorical encoding (`OneHotEncoder`) are fit strictly inside each training fold via scikit-learn `Pipeline` and `ColumnTransformer`.
- **Feature Engineering:** `code/prepare_data.py` derives acceleration and gyroscope magnitudes, gait speed (`step_length_cm / stride_time_s`), posture stability index, normalized jerk, kinetic energy proxy, and Euler angles (roll, pitch, yaw) from quaternions.
- **Honest Validation:** Rather than relying on a single 80/20 train/test split, the project evaluates five classical classifiers (**Random Forest**, **SVM (RBF)**, **k-NN**, **Logistic Regression**, and **Decision Tree**), a **Soft-Voting Ensemble**, and boosting models (**AdaBoost**, **Gradient Boosting**, **Histogram Gradient Boosting**) across nested and repeated stratified cross-validation.

---

## 2. Results Summary

| Experiment | Model | Accuracy | Notes |
| --- | --- | :---: | --- |
| Majority-class baseline | Dummy (`Optimal`) | **36.2%** | Always predicts most frequent class (181/500) |
| Archived 80/20 split | Random Forest (primary) | **43.0%** | SVM (RBF) followed at 41.0% |
| 80/20 split replay (`scikit-learn==1.8.0`) | Random Forest | **46.0%** | Saved in `results/accuracy_check.json` |
| Matched 5-fold outer CV | Fixed Random Forest | **36.6%** | Tuned Random Forest: 35.6% (`results/metrics.json`) |
| 25-fold repeated CV (5×5, `scikit-learn==1.8.0`) | Fixed Random Forest | **37.2%** | Soft-voting ensemble: **38.4%** |
| 10-fold nested CV (raw vs. engineered) | Engineered Logistic Regression | **38.3%** | Engineered AdaBoost: 37.4%; HistGradientBoosting: 36.4% (46.0% on reused holdout) |

> **Takeaway:** Performance on single 80/20 splits (43.0%–46.0%) is higher than repeated cross-validation (36.6%–38.4%), demonstrating split sensitivity on a 500-row dataset and strong feature overlap across the three posture classes.

---

## 3. Project Tree

```text
arti205-machine-learning/
├── .gitignore                                      # Ignores archive/, .venv/, __pycache__/, and Office lock files
├── README.md                                       # Project overview, methodology, tree, and usage guidelines
├── code/
│   ├── requirements.txt                            # Pinned Python dependencies (scikit-learn==1.8.0, etc.)
│   ├── prepare_data.py                             # Cleans raw CSV and computes engineered biomechanical features
│   ├── evaluate_models.py                          # 5-fold outer / 4-fold inner nested CV + generates core figures
│   ├── check_accuracy.py                           # Replays 80/20 split and runs 5x5 (25-fold) repeated CV
│   ├── retry_posture_models.py                     # 10-fold nested CV comparing raw vs. engineered & boosted models
│   ├── build_project_report.py                     # Generates the illustrated full report (.docx)
│   └── build_report.py                             # Generates the IEEE-formatted report from template (.docx)
├── data/
│   ├── About Dataset.md                            # Dataset description and column definitions
│   ├── Rehab_Sensor_Data.csv                       # Original raw dataset (500 rows × 33 columns)
│   ├── Rehab_Sensor_Data_Cleaned.csv               # Standardized column names and validated types
│   └── Rehab_Sensor_Data_Features_Engineered.csv   # Cleaned data + 9 engineered motion/orientation features
├── figures/
│   ├── class_distribution.png                      # Target class counts bar chart
│   ├── model_comparison.png                        # Fixed vs. tuned 5-fold outer CV accuracy comparison
│   ├── random_forest_confusion_matrix.png          # Tuned Random Forest confusion matrix (5 outer folds)
│   └── figures/
│       ├── fig1_target_and_feedback_distribution.png
│       ├── fig2_demographics_and_anthropometrics.png
│       ├── fig3_biomechanical_kinematics_distributions.png
│       ├── fig4_sensor_and_body_segment_coverage.png
│       ├── fig5_bivariate_biomechanics_by_performance.png
│       ├── fig6_correlation_heatmap.png
│       ├── fig7_multicollinearity_and_data_issues.png
│       ├── fig8_feature_engineering_and_engineered_distributions.png
│       ├── fig9_literature_review_models.png
│       ├── fig10_methodology_and_proposed_model.png
│       └── fig11_smote_recall_and_confusion_matrix.png
├── references/
│   ├── IEEE_Template_US_Letter.docx                # Official IEEE US Letter Word template
│   ├── Literature_Review_Benchmark_Table.csv       # Benchmark summary from literature review
│   └── historical_metrics.json                     # Archived metrics from the initial 80/20 split
├── reports/
│   ├── Automated Physical Therapy Posture Classification Using Wearable Sensor Data.docx   # Final IEEE paper
│   ├── Group1_Final_Report.docx                    # Final illustrated project report
│   └── Literature Review.docx                      # Course literature review
└── results/
    ├── metrics.json                                # 5-fold nested CV results (fixed vs. tuned)
    ├── accuracy_check.json                         # 80/20 replay and 25-fold repeated CV results
    ├── out_of_fold_predictions.csv                 # Out-of-fold predictions per participant
    ├── retry_posture_metrics.json                  # Raw vs. engineered classical model comparison
    └── boost_posture_metrics.json                  # Raw vs. engineered boosting model comparison
```

---

## 4. Step-by-Step Guideline

### Prerequisites
- **Python 3.12+**
- Recommended: a virtual environment with `scikit-learn==1.8.0` (pinned in `code/requirements.txt`) to reproduce the exact metrics reported in the final paper.

### Step 1: Set Up the Environment
Run from the repository root (`arti205-machine-learning/`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code/requirements.txt
```

### Step 2: Prepare the Dataset
Clean the raw CSV and generate the engineered feature dataset in `data/`:

```powershell
.\.venv\Scripts\python.exe code/prepare_data.py
```

### Step 3: Run Model Evaluations
Run the evaluation scripts in order:

```powershell
# 1. Nested 5-fold CV (fixed vs. tuned) -> results/metrics.json, out_of_fold_predictions.csv, and figures/
.\.venv\Scripts\python.exe code/evaluate_models.py

# 2. Historical 80/20 split replay + 25-fold repeated CV -> results/accuracy_check.json
.\.venv\Scripts\python.exe code/check_accuracy.py

# 3. Raw vs. engineered 10-fold nested CV (classical + boosting) -> results/retry_posture_metrics.json & boost_posture_metrics.json
.\.venv\Scripts\python.exe code/retry_posture_models.py --raw data/Rehab_Sensor_Data.csv
.\.venv\Scripts\python.exe code/retry_posture_models.py --raw data/Rehab_Sensor_Data.csv --boost
```

### Step 4: Rebuild Reports (Optional)
If you want to regenerate the `.docx` deliverables from the JSON results and figures:

```powershell
.\.venv\Scripts\python.exe code/build_project_report.py
.\.venv\Scripts\python.exe code/build_report.py
```

### Step 5: Reading the Outputs
- `results/metrics.json`: Accuracy, weighted F1, deviation recall, and per-class recall for all five models (fixed and tuned).
- `results/out_of_fold_predictions.csv`: Per-participant outer-fold predictions (`0 = Optimal`, `1 = Slight Deviation`, `2 = Deviation`).
- `results/accuracy_check.json`: 80/20 split replay and 25-fold repeated CV averages, including the soft-voting ensemble.
