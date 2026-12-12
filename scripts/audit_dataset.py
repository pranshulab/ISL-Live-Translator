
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

print("\n========== DATASET AUDIT ==========")

print("\n1. TOTAL SAMPLES")
print(len(df))

print("\n2. UNIQUE WORDS")
print(df["word"].nunique())

print("\n3. SOURCE DISTRIBUTION")
print(df["source"].value_counts(dropna=False))

print("\n4. UNIQUE SIGNERS")
print(df["signer"].nunique(dropna=False))

print("\n5. SAMPLES PER SIGNER")
print(df["signer"].value_counts(dropna=False))

print("\n6. SIGNERS PER WORD")
print(
    df.groupby("word")["signer"]
    .nunique()
    .sort_values()
)

print("\n7. CLASSES WITH AT LEAST 16 SAMPLES")
counts = df["word"].value_counts()
eligible = counts[counts >= 16]

print(eligible)
print("Eligible classes:", len(eligible))

print("\n========== AUDIT COMPLETE ==========")
