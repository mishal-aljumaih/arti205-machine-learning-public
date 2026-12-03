"""Compare fixed and tuned posture classifiers on identical outer folds."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LABELS = ["Optimal", "Slight Deviation", "Deviation"]
EXCLUDED = {
    "timestamp_s", "participant_id", "deviation_level", "feedback_action",
    "feedback_error_pct", "performance_label", "performance_label_encoded",
    "gender", "obesity_class",
}
ENGINEERED = {
    "accel_magnitude_m_s2", "gyro_magnitude_deg_s", "gait_speed_cm_s",
    "posture_stability_index", "normalized_jerk", "kinetic_energy_proxy",
    "euler_roll_deg", "euler_pitch_deg", "euler_yaw_deg",
}
DEMOGRAPHICS = {
    "age_yrs", "height_cm", "weight_kg", "bmi", "body_fat_pct",
    "waist_circ_cm", "obesity_class_ord", "gender_binary",
}


def load_dataset():
    frame = pd.read_csv(ROOT / "data/Rehab_Sensor_Data_Features_Engineered.csv")
    target = frame["performance_label"].map(dict(zip(LABELS, range(len(LABELS)))))
    if target.isna().any() or set(target) != set(range(len(LABELS))):
        raise ValueError("Expected all three supported posture labels.")
    if frame["participant_id"].isna().any() or not frame["participant_id"].is_unique:
        raise ValueError("Expected one row per participant. Use grouped CV for repeated measurements.")
    features = frame.drop(columns=sorted(EXCLUDED))
    numeric = features.select_dtypes(include="number")
    if features.isna().any().any() or not np.isfinite(numeric).all().all():
        raise ValueError("Features must be complete and finite.")
    return features, target.to_numpy(), frame["participant_id"]


def feature_sets(features):
    groups = {
        "all": features.columns,
        "original": features.columns.drop(list(ENGINEERED)),
        "sensor-focused": features.columns.drop(list(DEMOGRAPHICS | {"kinetic_energy_proxy"})),
    }
    return {
        name: ColumnTransformer([
            ("numeric", StandardScaler(), features[columns].select_dtypes(include="number").columns.tolist()),
            ("categorical", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
             features[columns].select_dtypes(exclude="number").columns.tolist()),
        ])
        for name, columns in groups.items()
    }


def model_choices():
    return {
        "Random Forest": (RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=3,
            class_weight="balanced", random_state=SEED,
        ), {"max_depth": [3, 6, 8, None], "min_samples_leaf": [1, 3, 10],
            "max_features": ["sqrt", 0.5]}),
        "SVM (RBF)": (SVC(C=1.5, class_weight="balanced"),
                      {"C": [0.1, 0.5, 1.5, 5, 20], "gamma": ["scale", 0.005, 0.05]}),
        "k-NN": (KNeighborsClassifier(n_neighbors=7, weights="distance"),
                 {"n_neighbors": [5, 7, 15, 31, 61], "weights": ["uniform", "distance"], "p": [1, 2]}),
        "Logistic Regression": (LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced"),
                                {"C": [0.001, 0.01, 0.1, 0.5, 2], "class_weight": [None, "balanced"]}),
        "Decision Tree": (DecisionTreeClassifier(max_depth=5, min_samples_leaf=5,
                          class_weight="balanced", random_state=SEED),
                          {"max_depth": [2, 3, 5, 8], "min_samples_leaf": [5, 10, 20],
                           "class_weight": [None, "balanced"]}),
    }


def scores(actual, predicted):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "weighted_f1": f1_score(actual, predicted, average="weighted"),
        "deviation_recall": recall_score(actual, predicted, labels=[1, 2], average="macro"),
        "class_recall": recall_score(actual, predicted, labels=[0, 1, 2], average=None).tolist(),
    }


def compare_model(estimator, parameters, preprocessors, features, target, splits):
    pipeline = Pipeline([("features", preprocessors["all"]), ("model", estimator)])
    fixed = cross_val_predict(pipeline, features, target, cv=splits)
    tuned = np.empty_like(target)
    settings = []
    # Each outer test fold is used only after the inner search has picked settings.
    grid = {f"model__{name}": values for name, values in parameters.items()}
    grid["features"] = list(preprocessors.values())
    for fold, (train, test) in enumerate(splits, 1):
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED + fold)
        search = GridSearchCV(pipeline, grid, cv=inner, scoring="accuracy", n_jobs=2, error_score="raise")
        search.fit(features.iloc[train], target[train])
        tuned[test] = search.predict(features.iloc[test])
        best = {name.removeprefix("model__"): value for name, value in search.best_params_.items()
                if name != "features"}
        best["feature_set"] = next(name for name, value in preprocessors.items()
                                   if value is search.best_params_["features"])
        settings.append({"fold": fold, "settings": best,
                         "inner_accuracy": search.best_score_,
                         "fixed_accuracy": accuracy_score(target[test], fixed[test]),
                         "tuned_accuracy": accuracy_score(target[test], tuned[test])})
    return fixed, tuned, settings


def save_figures(models, majority_accuracy, matrix, target):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    names = list(models)
    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.barh(positions - 0.18, [models[name]["fixed"]["accuracy"] * 100 for name in names],
              0.35, label="Fixed", color="#a0b9ce")
    axis.barh(positions + 0.18, [models[name]["tuned"]["accuracy"] * 100 for name in names],
              0.35, label="Tuned", color="#126b74")
    axis.axvline(majority_accuracy * 100, color="#263544", linestyle="--", label="Majority baseline")
    axis.set(yticks=positions, yticklabels=names, xlabel="Out-of-fold accuracy (%)", xlim=(0, 55))
    axis.invert_yaxis()
    axis.legend(loc="upper right")
    figure.savefig(folder / "model_comparison.png", dpi=240)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title("Tuned Random Forest across five outer test folds")
    figure.savefig(folder / "random_forest_confusion_matrix.png", dpi=240)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 3.4), layout="constrained")
    counts = axis.bar(LABELS, np.bincount(target), color="#126b74")
    axis.bar_label(counts, padding=3)
    axis.set(ylabel="Observations", ylim=(0, 210))
    figure.savefig(folder / "class_distribution.png", dpi=240)
    plt.close(figure)


def main():
    features, target, participants = load_dataset()
    preprocessors = feature_sets(features)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(outer.split(features, target))
    majority = cross_val_predict(DummyClassifier(strategy="most_frequent"), features, target, cv=splits)
    metrics = {"samples": len(target), "class_labels": LABELS, "class_counts": np.bincount(target).tolist(),
               "sklearn_version": sklearn_version, "seed": SEED,
               "majority": scores(target, majority), "models": {}}
    predictions = pd.DataFrame({"participant_id": participants, "actual": target, "majority": majority})
    for fold, (_, test) in enumerate(splits, 1):
        predictions.loc[test, "outer_fold"] = fold
    predictions["outer_fold"] = predictions["outer_fold"].astype(int)

    for name, (estimator, parameters) in model_choices().items():
        fixed, tuned, settings = compare_model(estimator, parameters, preprocessors, features, target, splits)
        metrics["models"][name] = {"fixed": scores(target, fixed), "tuned": scores(target, tuned),
                                  "folds": settings}
        predictions[f"{name} fixed"] = fixed
        predictions[f"{name} tuned"] = tuned
        print(f"{name}: {accuracy_score(target, fixed):.1%} fixed, {accuracy_score(target, tuned):.1%} tuned", flush=True)

    matrix = confusion_matrix(target, predictions["Random Forest tuned"], labels=[0, 1, 2])
    metrics["random_forest_tuned_confusion_matrix"] = matrix.tolist()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    predictions.to_csv(results / "out_of_fold_predictions.csv", index=False)
    save_figures(metrics["models"], metrics["majority"]["accuracy"], matrix, target)


if __name__ == "__main__":
    main()
