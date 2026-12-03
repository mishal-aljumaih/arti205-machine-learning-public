"""Test classical or boosted classifiers on raw and engineered posture features."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, ParameterSampler, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
RAW_CSV = PROJECT / "data" / "Rehab_Sensor_Data.csv"
ENGINEERED_CSV = PROJECT / "data" / "Rehab_Sensor_Data_Features_Engineered.csv"
LABELS = ["Optimal", "Slight Deviation", "Deviation"]
SEED = 42
RAW_EXCLUSIONS = {"Timestamp (s)", "Participant_ID", "Performance_Label", "Deviation_Level", "Feedback_Action", "Feedback_Error (%)"}
ENGINEERED_EXCLUSIONS = {
    "timestamp_s", "participant_id", "performance_label", "performance_label_encoded",
    "deviation_level", "feedback_action", "feedback_error_pct", "gender_binary", "obesity_class_ord",
}


def load_inputs(raw_path, engineered_path):
    raw = pd.read_csv(raw_path).set_index("Participant_ID", drop=False)
    engineered = pd.read_csv(engineered_path).set_index("participant_id", drop=False)
    unique_ids = raw.index.is_unique and engineered.index.is_unique
    if not unique_ids or raw.index.hasnans or engineered.index.hasnans or set(raw.index) != set(engineered.index):
        raise ValueError("Expected the same unique participant identifiers in both CSVs.")
    # Align by ID so both inputs use exactly the same partitions and labels.
    engineered = engineered.reindex(raw.index)
    labels = raw["Performance_Label"]
    if not labels.eq(engineered["performance_label"]).all() or set(labels) != set(LABELS):
        raise ValueError("The two datasets must agree on all three posture labels.")
    return {
        "raw": raw.drop(columns=sorted(RAW_EXCLUSIONS)),
        "engineered": engineered.drop(columns=sorted(ENGINEERED_EXCLUSIONS)),
    }, labels.map({label: index for index, label in enumerate(LABELS)}).to_numpy(), raw.index


def configured_models():
    return {
        "Random Forest": (RandomForestClassifier(n_estimators=120, random_state=SEED), {
            "max_depth": [None, 4, 8, 12], "min_samples_leaf": [1, 4, 12],
            "max_features": ["sqrt", 0.7], "max_samples": [None, 0.7],
            "class_weight": [None, "balanced_subsample"], "criterion": ["gini", "entropy"],
        }),
        "SVM (RBF)": (SVC(kernel="rbf"), {
            "C": [0.05, 0.3, 1, 3, 15], "gamma": ["scale", 0.003, 0.03, 0.15],
            "class_weight": [None, "balanced"],
        }),
        "k-NN": (KNeighborsClassifier(), {
            "n_neighbors": [3, 7, 13, 25, 45, 75], "weights": ["uniform", "distance"], "p": [1, 2],
        }),
        "Logistic Regression": (LogisticRegression(max_iter=1500), {
            "C": [0.001, 0.01, 0.05, 0.25, 1, 5], "class_weight": [None, "balanced"],
        }),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {
            "max_depth": [1, 2, 3, 5, 8, None], "min_samples_leaf": [4, 10, 20, 35],
            "criterion": ["gini", "entropy"], "class_weight": [None, "balanced"],
        }),
    }


def boosted_models():
    return {
        "AdaBoost": (AdaBoostClassifier(random_state=SEED), {
            "estimator": [DecisionTreeClassifier(max_depth=depth, min_samples_leaf=8, random_state=SEED)
                          for depth in (1, 2, 3)],
            "n_estimators": [25, 60, 120], "learning_rate": [0.05, 0.2, 0.6, 1.0],
        }),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED), {
            "n_estimators": [35, 75, 125], "learning_rate": [0.03, 0.1, 0.25],
            "max_depth": [1, 2, 3], "min_samples_leaf": [8, 20], "subsample": [0.7, 1.0],
        }),
        "Histogram Gradient Boosting": (HistGradientBoostingClassifier(early_stopping=False, random_state=SEED), {
            "max_iter": [35, 75, 125], "learning_rate": [0.03, 0.1, 0.25],
            "max_leaf_nodes": [3, 7, 15], "min_samples_leaf": [10, 25, 45],
            "l2_regularization": [0.0, 0.5, 3.0],
        }),
    }


def make_search(name, estimator, parameters, folds, jobs):
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    preprocess = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include="number")),
        ("cat", categorical, make_column_selector(dtype_exclude="number")),
    ])
    pipeline = Pipeline([("preprocess", preprocess), ("select", "passthrough"), ("model", estimator)])
    space = {f"model__{parameter}": values for parameter, values in parameters.items()}
    space["select"] = ["passthrough", SelectPercentile(f_classif, percentile=35), SelectPercentile(f_classif, percentile=65)]
    if name in {"SVM (RBF)", "k-NN", "Logistic Regression"}:
        space["preprocess__num__scale"] = [StandardScaler(), RobustScaler(),
                                           QuantileTransformer(n_quantiles=50, random_state=SEED)]
    # Use one fixed candidate sample across datasets and keep the default model in the search.
    sampled = list(ParameterSampler(space, n_iter=20, random_state=SEED))
    grid = [{}] + [{parameter: [value] for parameter, value in candidate.items()} for candidate in sampled]
    return GridSearchCV(pipeline, grid, scoring="accuracy", cv=folds, n_jobs=jobs, error_score="raise")


def evaluate(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "weighted_f1": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
        "deviation_recall": float(recall_score(actual, predicted, labels=[1, 2], average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1, 2]).tolist(),
    }


def params_as_json(params):
    return {name: value if isinstance(value, (str, bool, int, float, type(None))) else str(value)
            for name, value in params.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_CSV)
    parser.add_argument("--engineered", type=Path, default=ENGINEERED_CSV)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--boost", action="store_true", help="Evaluate three boosting models instead.")
    args = parser.parse_args()
    models = boosted_models() if args.boost else configured_models()
    output_name = "boost_posture_metrics.json" if args.boost else "retry_posture_metrics.json"
    inputs, target, ids = load_inputs(args.raw, args.engineered)
    indexes = np.arange(len(target))
    outer = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(indexes, target))
    holdout_train, holdout_test = train_test_split(indexes, test_size=0.2, random_state=SEED, stratify=target)
    dummy_truth = np.concatenate([target[test] for _, test in outer])
    dummy_predictions = np.concatenate([np.full(len(test), np.bincount(target[train]).argmax()) for train, test in outer])
    output = {"sklearn_version": sklearn_version, "seed": SEED, "labels": LABELS, "n_rows": len(ids),
              "class_counts": np.bincount(target).tolist(), "majority_nested": evaluate(dummy_truth, dummy_predictions),
              "nested_protocol": "Two repeats of stratified five-fold CV with stratified three-fold tuning per outer fold",
              "holdout_protocol": "Historical 80/20 partition, with independent train-only tuning. Exploratory; reused across project iterations.",
              "inputs": {}, "datasets": {}}
    for name, path in (("raw", args.raw), ("engineered", args.engineered)):
        output["inputs"][name] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    for dataset, features in inputs.items():
        output["datasets"][dataset] = {"predictors": features.columns.tolist(), "models": {}}
        for model, (estimator, parameters) in models.items():
            fold_results = []
            nested_predictions = []
            for fold, (train, test) in enumerate(outer, 1):
                # Neither feature selection nor search sees the outer test labels.
                inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + fold)
                search = make_search(model, estimator, parameters, inner, args.jobs)
                search.fit(features.iloc[train], target[train])
                predictions = search.predict(features.iloc[test])
                nested_predictions.append(predictions)
                fold_results.append({"fold": fold, "accuracy": float(accuracy_score(target[test], predictions)),
                                     "settings": params_as_json(search.best_params_)})

            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 100)
            search = make_search(model, estimator, parameters, inner, args.jobs)
            search.fit(features.iloc[holdout_train], target[holdout_train])
            holdout = evaluate(target[holdout_test], search.predict(features.iloc[holdout_test]))
            holdout["settings"] = params_as_json(search.best_params_)
            nested = evaluate(dummy_truth, np.concatenate(nested_predictions))
            output["datasets"][dataset]["models"][model] = {"nested": nested, "holdout": holdout, "folds": fold_results}
            print(f"{dataset:10} {model:20}  nested {nested['accuracy']:.1%}  80/20 {holdout['accuracy']:.1%}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / output_name).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
