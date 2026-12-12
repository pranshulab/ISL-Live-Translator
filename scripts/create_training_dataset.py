
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    ROOT / "dataset" / "processed" / "landmarks" / "processed_metadata.csv"
)

OUTPUT_DIR = ROOT / "dataset" / "processed" / "baseline_28"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_SAMPLES_PER_CLASS = 16
EXPECTED_SHAPE = (32, 225)

df = pd.read_csv(METADATA_PATH)

required_columns = ["word", "source", "landmark_path"]
missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Select words with at least 16 samples
class_counts = df["word"].value_counts()
eligible_words = sorted(
    class_counts[class_counts >= MIN_SAMPLES_PER_CLASS].index
)

selected = df[df["word"].isin(eligible_words)].copy()

valid_rows = []
invalid_rows = []

for _, row in selected.iterrows():
    path = Path(str(row["landmark_path"]))

    if not path.is_absolute():
        path = ROOT / path

    try:
        array = np.load(path)

        if array.shape != EXPECTED_SHAPE:
            raise ValueError(f"Unexpected shape: {array.shape}")

        if not np.isfinite(array).all():
            raise ValueError("Array contains NaN or infinity")

        valid_rows.append(row)

    except Exception as exc:
        invalid_rows.append({
            "word": row["word"],
            "path": str(path),
            "error": str(exc)
        })

valid_df = pd.DataFrame(valid_rows).reset_index(drop=True)

# Stable alphabetical label mapping
labels = sorted(valid_df["word"].unique())

label_map = {
    word: index for index, word in enumerate(labels)
}

valid_df["label"] = valid_df["word"].map(label_map)

# Save metadata and label mapping
valid_df.to_csv(
    OUTPUT_DIR / "metadata.csv",
    index=False
)

with open(OUTPUT_DIR / "label_map.json", "w", encoding="utf-8") as f:
    json.dump(label_map, f, indent=4, ensure_ascii=False)

pd.DataFrame(invalid_rows).to_csv(
    OUTPUT_DIR / "invalid_samples.csv",
    index=False
)

print("\n========== TRAINING DATASET SUMMARY ==========")
print("Eligible classes:", len(eligible_words))
print("Valid samples:", len(valid_df))
print("Invalid samples:", len(invalid_rows))

print("\nClass distribution:")
print(valid_df["word"].value_counts().sort_index())

print("\nSource distribution:")
print(valid_df["source"].value_counts())

print("\nSaved files:")
print(OUTPUT_DIR / "metadata.csv")
print(OUTPUT_DIR / "label_map.json")
print(OUTPUT_DIR / "invalid_samples.csv")
