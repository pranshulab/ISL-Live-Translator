
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

LANDMARK_DIR = ROOT / "dataset" / "processed" / "landmarks"
REPORT_DIR = ROOT / "dataset" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

manifest_path = LANDMARK_DIR / "processed_metadata.csv"

if not manifest_path.exists():
    raise FileNotFoundError("Processed metadata file is missing.")

df = pd.read_csv(manifest_path)

print("Processed samples:", len(df))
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
            invalid.append(str(path))
            continue

        if not np.isfinite(data).all():
            invalid.append(str(path))
            continue

        valid += 1

    except Exception:
        invalid.append(str(path))

print("\nVALID ARRAYS:", valid)
print("INVALID ARRAYS:", len(invalid))

pd.DataFrame({
    "invalid_file": invalid
}).to_csv(
    REPORT_DIR / "invalid_landmarks.csv",
    index=False
)

print("\nFinal report saved.")
