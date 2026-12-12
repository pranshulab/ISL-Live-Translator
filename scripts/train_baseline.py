
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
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

OUTPUT_DIR = ROOT / "models" / "baseline_28"
REPORT_DIR = ROOT / "dataset" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
EXPECTED_SHAPE = (32, 225)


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

    raise FileNotFoundError(
        f"Landmark file not found: {value}"
    )


def extract_features(array):
    """
    Input: 32 frames x 225 landmark features.

    Output:
    - Mean position
    - Standard deviation
    - Minimum and maximum
    - Mean absolute frame-to-frame movement
    """

    if array.shape != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected array shape: {array.shape}")

    if not np.isfinite(array).all():
        raise ValueError("Array contains NaN or infinity")

    mean = np.mean(array, axis=0)
    std = np.std(array, axis=0)
    minimum = np.min(array, axis=0)
    maximum = np.max(array, axis=0)

    movement = np.diff(array, axis=0)
    mean_movement = np.mean(np.abs(movement), axis=0)

    return np.concatenate([
        mean,
        std,
        minimum,
        maximum,
        mean_movement,
    ])


def main():
    df = pd.read_csv(METADATA_PATH)

    print("Loading landmark data...")

    features = []
    labels = []

    for _, row in df.iterrows():
        landmark_path = resolve_landmark_path(
            row["landmark_path"]
        )

        array = np.load(landmark_path)

        feature_vector = extract_features(array)

        features.append(feature_vector)
        labels.append(row["word"])

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)

    print("\nDataset loaded:")
    print("Samples:", len(X))
    print("Features per sample:", X.shape[1])
    print("Classes:", len(np.unique(y)))

    # Stratified sample-level split
    indices = np.arange(len(y))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    print("\nTrain samples:", len(X_train))
    print("Test samples:", len(X_test))

    # Random Forest baseline
    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    print("\n========== BASELINE RESULTS ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {macro_f1:.4f}")

    print("\nClassification Report:")
    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )
    print(report)

    # Save model
    model_path = OUTPUT_DIR / "random_forest_baseline.joblib"
    joblib.dump(model, model_path)

    # Save split assignments
    split_df = df.copy()
    split_df["split"] = "train"
    split_df.loc[test_indices, "split"] = "test"
    split_df.to_csv(OUTPUT_DIR / "data_split.csv", index=False)

    # Save classification report
    with open(
        REPORT_DIR / "baseline_classification_report.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report)

    # Save metrics
    metrics = {
        "samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "classes": int(len(np.unique(y))),
        "features_per_sample": int(X.shape[1]),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "split_type": "stratified sample-level split",
        "model": "RandomForestClassifier",
    }

    with open(
        REPORT_DIR / "baseline_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    # Save confusion matrix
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

    plt.title("ISL 28-Class Random Forest Confusion Matrix")
    plt.tight_layout()

    confusion_path = REPORT_DIR / "baseline_confusion_matrix.png"
    plt.savefig(confusion_path, dpi=200)
    plt.close()

    print("\n========== SAVED FILES ==========")
    print("Model:", model_path)
    print("Split:", OUTPUT_DIR / "data_split.csv")
    print("Metrics:", REPORT_DIR / "baseline_metrics.json")
    print("Report:", REPORT_DIR / "baseline_classification_report.txt")
    print("Confusion matrix:", confusion_path)


if __name__ == "__main__":
    main()
