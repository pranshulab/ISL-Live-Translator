
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "processed" / "landmarks"
CSV_PATH = DATA_DIR / "processed_metadata.csv"

df = pd.read_csv(CSV_PATH)

print("CSV columns:", df.columns.tolist())

# Find available NumPy files
npy_files = sorted(DATA_DIR.glob("*.npy"))

print("\nTotal NumPy files:", len(npy_files))
print("\nInspecting first 10 arrays:")

for file_path in npy_files[:10]:
    data = np.load(file_path)

    print(f"\nFile: {file_path.name}")
    print("Shape:", data.shape)

    if data.shape != (32, 225):
        print("Unexpected shape. Skipping.")
        continue

    pose = data[:, 0:99].reshape(32, 33, 3)
    left = data[:, 99:162].reshape(32, 21, 3)
    right = data[:, 162:225].reshape(32, 21, 3)

    pose_frames = np.count_nonzero(
        np.any(pose != 0, axis=(1, 2))
    )

    left_frames = np.count_nonzero(
        np.any(left != 0, axis=(1, 2))
    )

    right_frames = np.count_nonzero(
        np.any(right != 0, axis=(1, 2))
    )

    print("Pose detected:", pose_frames, "/32")
    print("Left hand detected:", left_frames, "/32")
    print("Right hand detected:", right_frames, "/32")

print("\nInspection complete.")
