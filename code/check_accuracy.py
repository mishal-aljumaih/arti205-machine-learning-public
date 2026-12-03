"""Replay the historical split and assess fixed model variants across 25 folds."""

import json

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from evaluate_models import ROOT, SEED, feature_sets, load_dataset, model_choices, scores


def main():
    features, target, _ = load_dataset()
    preprocessors = feature_sets(features)
    fixed = {name: estimator for name, (estimator, _) in model_choices().items()}
    train, test = train_test_split(np.arange(len(target)), test_size=0.2, stratify=target, random_state=SEED)

    # The original report used a single stratified split with seed 42.
    historical = {}
    for name, estimator in fixed.items():
        pipeline = Pipeline([("features", clone(preprocessors["all"])), ("model", clone(estimator))])
        pipeline.fit(features.iloc[train], target[train])
        historical[name] = scores(target[test], pipeline.predict(features.iloc[test]))

    forest = fixed["Random Forest"]
    ensemble = VotingClassifier(estimators=[
        ("rf", clone(forest)), ("svm", clone(fixed["SVM (RBF)"]).set_params(probability=True, random_state=SEED)),
        ("lr", clone(fixed["Logistic Regression"])),
    ], voting="soft")
    models = {name: (estimator, "all") for name, estimator in fixed.items()}
    models["Sensor-focused Random Forest"] = (forest, "sensor-focused")
    models["Soft-voting ensemble"] = (ensemble, "all")
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(features, target))
    repeat_results = {}
    for name, (estimator, feature_set) in models.items():
        fold_scores = []
        matrix = np.zeros((3, 3), dtype=int)
        for train, test in splits:
            pipeline = Pipeline([("features", clone(preprocessors[feature_set])), ("model", clone(estimator))])
            pipeline.fit(features.iloc[train], target[train])
            predicted = pipeline.predict(features.iloc[test])
            fold_scores.append(accuracy_score(target[test], predicted))
            matrix += confusion_matrix(target[test], predicted, labels=[0, 1, 2])
        repeat_results[name] = {
            "mean_accuracy": float(np.mean(fold_scores)),
            "fold_accuracy": fold_scores,
            "repeat_accuracy": np.mean(np.array(fold_scores).reshape(5, 5), axis=1).tolist(),
            "confusion_matrix": matrix.tolist(),
        }
        print(f"{name}: {repeat_results[name]['mean_accuracy']:.1%}", flush=True)

    output = {"seed": SEED, "historical_split_replay": historical, "repeated_cv": repeat_results}
    (ROOT / "results/accuracy_check.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
