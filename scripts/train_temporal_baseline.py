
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

BASELINE_DIR = ROOT / "models" / "baseline_28"
OUTPUT_DIR = ROOT / "models" / "temporal_baseline_28"
REPORT_DIR = ROOT / "dataset" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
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
    """
    Divide 32 frames into 8 consecutive segments.
    Each segment contains 4 frames.

    Extract 5 statistics per feature per segment:
    mean, std, min, max, mean absolute movement.

    Output: 8 * 5 * 225 = 9000 features.
    """

    if array.shape != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected shape: {array.shape}")

    if not np.isfinite(array).all():
        raise ValueError("NaN or infinity found")

    segments = np.split(array, NUM_SEGMENTS, axis=0)

    all_features = []

    for segment in segments:
        mean = np.mean(segment, axis=0)
        std = np.std(segment, axis=0)
        minimum = np.min(segment, axis=0)
        maximum = np.max(segment, axis=0)

        movement = np.diff(segment, axis=0)
        mean_movement = np.mean(np.abs(movement), axis=0)

        segment_features = np.concatenate([
            mean,
            std,
            minimum,
            maximum,
            mean_movement,
        ])

        all_features.extend(segment_features)

    return np.asarray(all_features, dtype=np.float32)


def main():

    print("Loading metadata...")
    df = pd.read_csv(METADATA_PATH)

    features = []
    labels = []

    print("Extracting temporal features...")

    for index, row in df.iterrows():

        landmark_path = resolve_landmark_path(
            row["landmark_path"]
        )

        array = np.load(landmark_path)

        feature_vector = extract_temporal_features(array)

        features.append(feature_vector)
        labels.append(row["word"])

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(df)}")

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)

    print("\nDataset summary:")
    print("Samples:", len(X))
    print("Features:", X.shape[1])
    print("Classes:", len(np.unique(y)))

    # Reuse exactly the same sample-level split as Baseline 1.
    # This makes the comparison fair.
    split_path = BASELINE_DIR / "data_split.csv"

    if not split_path.exists():
        raise FileNotFoundError(
            "Baseline 1 data_split.csv not found. "
            "Run train_baseline.py first."
        )

    original_split = pd.read_csv(split_path)

    if len(original_split) != len(df):
        raise ValueError("Baseline split and metadata row counts differ")

    if not original_split["word"].equals(df["word"]):
        raise ValueError("Baseline split class ordering differs")

    train_indices = np.flatnonzero(
        original_split["split"].to_numpy() == "train"
    )

    test_indices = np.flatnonzero(
        original_split["split"].to_numpy() == "test"
    )

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    print("\nUsing the same split as Baseline 1:")
    print("Train:", len(train_indices))
    print("Test:", len(test_indices))

    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("\nTraining temporal Random Forest...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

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

    print("\n========== TEMPORAL BASELINE RESULTS ==========")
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
    model_path = OUTPUT_DIR / "temporal_random_forest.joblib"
    joblib.dump(model, model_path)

    # Save metrics
    metrics = {
        "model": "Temporal Random Forest",
        "samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "classes": int(len(np.unique(y))),
        "features_per_sample": int(X.shape[1]),
        "segments": NUM_SEGMENTS,
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "split": "same stratified sample-level split as Baseline 1",
    }

    with open(
        REPORT_DIR / "temporal_baseline_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metrics, f, indent=4)

    with open(
        REPORT_DIR / "temporal_baseline_classification_report.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(report)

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

    plt.title("ISL Temporal Random Forest Confusion Matrix")
    plt.tight_layout()

    confusion_path = REPORT_DIR / "temporal_baseline_confusion_matrix.png"

    plt.savefig(confusion_path, dpi=200)
    plt.close()

    print("\n========== SAVED FILES ==========")
    print("Model:", model_path)
    print("Metrics:", REPORT_DIR / "temporal_baseline_metrics.json")
    print("Report:", REPORT_DIR / "temporal_baseline_classification_report.txt")
    print("Confusion matrix:", confusion_path)


if __name__ == "__main__":
    main()
