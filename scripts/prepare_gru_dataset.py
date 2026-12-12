
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "baseline_28"

METADATA_PATH = DATA_DIR / "metadata.csv"
SPLIT_PATH = ROOT / "models" / "baseline_28" / "data_split.csv"

OUTPUT_PATH = DATA_DIR / "gru_dataset.npz"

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

    raise FileNotFoundError(f"File not found: {value}")


def main():
    metadata = pd.read_csv(METADATA_PATH)
    split = pd.read_csv(SPLIT_PATH)

    if len(metadata) != len(split):
        raise ValueError("Metadata and split lengths differ")

    if not metadata["word"].equals(split["word"]):
        raise ValueError("Metadata and split order do not match")

    sequences = []

    print("Loading landmark sequences...")

    for i, row in metadata.iterrows():
        path = resolve_landmark_path(row["landmark_path"])

        array = np.load(path).astype(np.float32)

        if array.shape != EXPECTED_SHAPE:
            raise ValueError(
                f"Invalid shape in {path}: {array.shape}"
            )

        if not np.isfinite(array).all():
            raise ValueError(f"Invalid values in {path}")

        sequences.append(array)

        if (i + 1) % 100 == 0:
            print(f"Loaded {i + 1}/{len(metadata)}")

    X = np.stack(sequences)

    y = metadata["word"].to_numpy(dtype=str)

    split_labels = split["split"].to_numpy(dtype=str)

    classes = sorted(np.unique(y))

    label_map = {
        word: index for index, word in enumerate(classes)
    }

    y_encoded = np.array(
        [label_map[word] for word in y],
        dtype=np.int64,
    )

    np.savez_compressed(
        OUTPUT_PATH,
        X=X,
        y=y_encoded,
        words=y,
        split=split_labels,
    )

    print("\n========== GRU DATASET ==========")
    print("X shape:", X.shape)
    print("y shape:", y_encoded.shape)
    print("Classes:", len(classes))
    print("Train samples:", np.sum(split_labels == "train"))
    print("Test samples:", np.sum(split_labels == "test"))
    print("Saved:", OUTPUT_PATH)

    print("\nLabel mapping:")
    for word, label in label_map.items():
        print(f"{label}: {word}")


if __name__ == "__main__":
    main()
