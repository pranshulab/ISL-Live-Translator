
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "landmarks"
CSV_PATH = DATA_DIR / "processed_metadata.csv"

df = pd.read_csv(CSV_PATH)

print("\n========== PROCESSED DATA CHECK ==========")

print("\nTotal processed samples:", len(df))
print("Unique words:", df["word"].nunique())

print("\nWord distribution:")
print(df["word"].value_counts().sort_index())

print("\nChecking landmark arrays...")

valid = 0
invalid = []

for _, row in df.iterrows():
    path = ROOT / row["landmark_path"]

    try:
        data = np.load(path)

        if data.shape != (32, 225):
            invalid.append((str(path), f"Wrong shape: {data.shape}"))
            continue

        if not np.isfinite(data).all():
            invalid.append((str(path), "NaN or infinite values"))
            continue

        valid += 1

    except Exception as error:
        invalid.append((str(path), str(error)))

print("\nValid arrays:", valid)
print("Invalid arrays:", len(invalid))

print("\nDetection coverage:")

columns = [
    "pose_detected_frames",
    "left_hand_detected_frames",
    "right_hand_detected_frames",
]

print(df[columns].describe())

print("\n========== CHECK COMPLETE ==========")

if invalid:
    print("\nInvalid files:")
    for item in invalid[:10]:
        print(item)
