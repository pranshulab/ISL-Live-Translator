
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT / "dataset" / "processed" /
    "landmarks" / "processed_metadata.csv"
)

df = pd.read_csv(CSV_PATH)

print("\n========== SIGNER METADATA INVESTIGATION ==========")

print("\nSource distribution:")
print(df["source"].value_counts())

print("\nUnique signer values by source:")
print(
    df.groupby("source")["signer"]
    .nunique()
)

print("\nMost common signer values:")
print(df["signer"].value_counts().head(30))

print("\nSource and signer combinations:")
print(
    df.groupby(["source", "signer"])
    .size()
    .reset_index(name="samples")
    .sort_values(["source", "samples"], ascending=[True, False])
    .to_string(index=False)
)

print("\nExamples from each source:")
for source in df["source"].dropna().unique():
    print(f"\n--- {source} ---")
    print(
        df[df["source"] == source][
            ["word", "signer", "video_path"]
        ].head(8).to_string(index=False)
    )

print("\n========== INVESTIGATION COMPLETE ==========")
