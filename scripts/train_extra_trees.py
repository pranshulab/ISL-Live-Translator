
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "baseline_28"
METADATA_PATH = DATA_DIR / "metadata.csv"

SPLIT_PATH = ROOT / "models" / "baseline_28" / "data_split.csv"

OUTPUT_DIR = ROOT / "models" / "extra_trees_28"
REPORT_DIR = ROOT / "dataset" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
EXPECTED_SHAPE = (32, 225)
NUM_SEGMENTS = 8


def resolve_landmark_path(value):
    path = Path(str(value))

    if path.is_absolute() and path.exists():
        return path

    candidates = [
        ROOT / path,
        ROOT / "dataset" / "processed" / "landmarks" / path.name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Landmark file not found: {value}")


def extract_temporal_features(array):

    if array.shape != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected shape: {array.shape}")

    if not np.isfinite(array).all():
        raise ValueError("Invalid values found")

    segments = np.split(array, NUM_SEGMENTS, axis=0)

    all_features = []

    for segment in segments:
        mean = np.mean(segment, axis=0)
        std = np.std(segment, axis=0)
        minimum = np.min(segment, axis=0)
        maximum = np.max(segment, axis=0)

        movement = np.diff(segment, axis=0)
        mean_movement = np.mean(np.abs(movement), axis=0)

        all_features.extend(
            np.concatenate([
                mean,
                std,
                minimum,
                maximum,
                mean_movement,
            ])
        )

    return np.asarray(all_features, dtype=np.float32)


def main():

    print("Loading metadata...")

    df = pd.read_csv(METADATA_PATH)
    original_split = pd.read_csv(SPLIT_PATH)

    if len(df) != len(original_split):
        raise ValueError("Metadata and split sizes do not match")

    if not original_split["word"].equals(df["word"]):
        raise ValueError("Metadata ordering does not match saved split")

    print("Extracting temporal features...")

    features = []

    for i, row in df.iterrows():

        path = resolve_landmark_path(row["landmark_path"])
        array = np.load(path)

        features.append(extract_temporal_features(array))

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(df)}")

    X = np.asarray(features, dtype=np.float32)
    y = df["word"].to_numpy()

    train_mask = (
        original_split["split"].to_numpy() == "train"
    )

    test_mask = (
        original_split["split"].to_numpy() == "test"
    )

    X_train = X[train_mask]
    X_test = X[test_mask]

    y_train = y[train_mask]
    y_test = y[test_mask]

    print("\nDataset summary:")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Features:", X.shape[1])
    print("Classes:", len(np.unique(y)))

    # Extra Trees model
    model = ExtraTreesClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # Cross-validation on training samples only
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    print("\nRunning 3-fold stratified cross-validation...")

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )

    print("\n========== CROSS-VALIDATION RESULTS ==========")

    cv_summary = {}

    for metric in scoring:
        scores = cv_results[f"test_{metric}"]

        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))

        cv_summary[metric] = {
            "fold_scores": scores.tolist(),
            "mean": mean_score,
            "std": std_score,
        }

        print(
            f"{metric}: {mean_score:.4f} "
            f"+/- {std_score:.4f}"
        )

    # Fit on the complete training set
    print("\nTraining final Extra Trees model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {macro_f1:.4f}")

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )

    print("\nClassification Report:")
    print(report)

    # Save model
    model_path = OUTPUT_DIR / "extra_trees_temporal.joblib"
    joblib.dump(model, model_path)

    # Save cross-validation and test metrics
    metrics = {
        "model": "Temporal Extra Trees",
        "samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "features": int(X.shape[1]),
        "segments": NUM_SEGMENTS,
        "cross_validation": cv_summary,
        "test_metrics": {
            "accuracy": float(accuracy),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(macro_f1),
        },
        "evaluation": "3-fold stratified CV on training data; final test evaluated separately",
    }

    with open(
        REPORT_DIR / "extra_trees_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metrics, f, indent=4)

    with open(
        REPORT_DIR / "extra_trees_classification_report.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(report)

    # Confusion matrix
    class_names = sorted(np.unique(y))

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=class_names,
    )

    fig, ax = plt.subplots(figsize=(16, 14))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )

    display.plot(
        ax=ax,
        xticks_rotation=90,
        cmap="Blues",
        colorbar=False,
    )

    plt.title("ISL Temporal Extra Trees Confusion Matrix")
    plt.tight_layout()

    confusion_path = REPORT_DIR / "extra_trees_confusion_matrix.png"

    plt.savefig(confusion_path, dpi=200)
    plt.close()

    print("\n========== SAVED FILES ==========")
    print("Model:", model_path)
    print("Metrics:", REPORT_DIR / "extra_trees_metrics.json")
    print("Report:", REPORT_DIR / "extra_trees_classification_report.txt")
    print("Confusion matrix:", confusion_path)


if __name__ == "__main__":
    main()
