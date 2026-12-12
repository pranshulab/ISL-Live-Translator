
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "dataset" / "external" / "isl-isolated-40words"
CSV_PATH = DATASET_DIR / "metadata.csv"

if not CSV_PATH.exists():
    raise FileNotFoundError(f"Metadata not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMNS")
print(df.columns.tolist())

print("\nWORD COUNTS")
print(df["word"].value_counts().sort_index())

print("\nSOURCE COUNTS")
print(df["dataset"].value_counts())

print("\nREVIEW STATUS")
if "review_status" in df.columns:
    print(df["review_status"].value_counts(dropna=False))

print("\nLICENSE INFORMATION")
if "license" in df.columns:
    print(df["license"].value_counts(dropna=False))

print("\nTOTAL VIDEO FILES REFERENCED")
print(df["video_path"].notna().sum())

print("\nFIRST FIVE RECORDS")
print(df[["word", "dataset", "signer", "video_path"]].head())
