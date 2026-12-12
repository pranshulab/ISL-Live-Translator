
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT
    / "dataset"
    / "processed"
    / "landmarks"
    / "processed_metadata.csv"
)

df = pd.read_csv(CSV_PATH)

# Select words having at least 16 samples
counts = df["word"].value_counts()
selected_words = counts[counts >= 16].index.tolist()

df = df[df["word"].isin(selected_words)].copy()

print("\n========== DATASET SPLIT FEASIBILITY ==========")

print("\nTotal samples:", len(df))
print("Number of eligible classes:", df["word"].nunique())
print("Total unique signer IDs:", df["signer"].nunique())

print("\nSamples per class:")
print(df["word"].value_counts().sort_values())

print("\nUnique signer IDs per class:")
signer_counts = (
    df.groupby("word")["signer"]
    .nunique()
    .sort_values()
)

print(signer_counts)

print("\nClasses with fewer than 3 signer IDs:")
print(signer_counts[signer_counts < 3])

print("\nSource distribution:")
print(df["source"].value_counts())

print("\nSource distribution by class:")
print(pd.crosstab(df["word"], df["source"]))

print("\n========== REPORT COMPLETE ==========")
