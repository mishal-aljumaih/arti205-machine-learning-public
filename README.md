# Automated Physical Therapy Posture Classification Using Wearable Sensor Data

**Course:** ARTI 308 – Machine Learning  
**Institution:** Department of Computer Science, Imam Abdulrahman Bin Faisal University  
**Authors:** Mishal Al-jumaih, Alwaleed Alzahrani, and Abdullah Saad

## Overview

This project evaluates whether wearable inertial sensor snapshots can distinguish three physical therapy posture classes: **Optimal** (181), **Slight Deviation** (154), and **Deviation** (165) across 500 observations. We compare five classical classifiers (**Random Forest**, **SVM (RBF)**, **k-NN**, **Logistic Regression**, and **Decision Tree**), along with boosting models and a soft-voting ensemble, using training-only preprocessing, nested cross-validation, and repeated stratified validation.

## Repository Structure

| Folder | Contents |
| --- | --- |
| `reports/` | Final deliverables: `Automated Physical Therapy Posture Classification Using Wearable Sensor Data.docx` (IEEE paper), `Group1_Final_Report.docx` (illustrated full report), and `Literature Review.docx` |
| `code/` | Data preparation, nested/repeated model evaluation, follow-up experiments, and report generation scripts |
| `data/` | Raw (`Rehab_Sensor_Data.csv`), cleaned (`Rehab_Sensor_Data_Cleaned.csv`), and feature-engineered (`Rehab_Sensor_Data_Features_Engineered.csv`) datasets, plus `About Dataset.md` |
| `figures/` | Evaluation plots (`class_distribution.png`, `model_comparison.png`, `random_forest_confusion_matrix.png`) and exploratory/methodology figures in `figures/figures/` |
| `results/` | Saved evaluation outputs (`metrics.json`, `accuracy_check.json`, `out_of_fold_predictions.csv`, `retry_posture_metrics.json`, `boost_posture_metrics.json`) |
| `references/` | IEEE US Letter template (`IEEE_Template_US_Letter.docx`), benchmark table (`Literature_Review_Benchmark_Table.csv`), and `historical_metrics.json` |

## Key Results

All evaluations use the three-class `performance_label` target (`0 = Optimal`, `1 = Slight Deviation`, `2 = Deviation`) with identifier and assessment-leakage columns excluded.

| Experiment | Model | Accuracy | Notes |
| --- | --- | --- | --- |
| Majority-class baseline | Dummy (always `Optimal`) | **36.2%** | 181 / 500 observations |
| Archived 80/20 split | Random Forest (primary) | **43.0%** | SVM (RBF) followed at 41.0% |
| 80/20 split replay (`scikit-learn==1.8.0`) | Random Forest | **46.0%** | Stored in `results/accuracy_check.json` |
| Matched 5-fold outer CV | Fixed Random Forest | **36.6%** | Tuned Random Forest: 35.6% (`results/metrics.json`) |
| 25-fold repeated CV (5×5, `scikit-learn==1.8.0`) | Fixed Random Forest | **37.2%** | Soft-voting ensemble: **38.4%** |
| 10-fold nested CV (raw vs. engineered) | Engineered Logistic Regression | **38.3%** | Engineered AdaBoost: 37.4%; HistGradientBoosting: 36.4% (`46.0%` on reused holdout) |

> **Note:** The single 80/20 split scores higher than repeated cross-validation, showing sensitivity to the partition on a 500-row dataset and highlighting class overlap in single-snapshot measurements.

## Reproducing the Pipeline

Run from the repository root with Python 3.12+ (pinning `scikit-learn==1.8.0` via `code/requirements.txt` reproduces the exact metrics reported in the final paper):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code/requirements.txt

# 1. Clean and engineer features
.\.venv\Scripts\python.exe code/prepare_data.py

# 2. Run 5-fold nested evaluation and generate core figures + results/metrics.json
.\.venv\Scripts\python.exe code/evaluate_models.py

# 3. Replay 80/20 split and run 5x5 repeated stratified CV -> results/accuracy_check.json
.\.venv\Scripts\python.exe code/check_accuracy.py

# 4. Run raw vs. engineered classical and boosting comparisons
.\.venv\Scripts\python.exe code/retry_posture_models.py --raw data/Rehab_Sensor_Data.csv
.\.venv\Scripts\python.exe code/retry_posture_models.py --raw data/Rehab_Sensor_Data.csv --boost

# 5. Rebuild report documents
.\.venv\Scripts\python.exe code/build_project_report.py
.\.venv\Scripts\python.exe code/build_report.py
```
