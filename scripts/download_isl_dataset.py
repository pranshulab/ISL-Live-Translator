
from pathlib import Path
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "external"
    / "isl-isolated-40words"
)

DATASET_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading ISL 40-word dataset...")

downloaded_path = snapshot_download(
    repo_id="vidit031/isl-isolated-40words",
    repo_type="dataset",
    local_dir=str(DATASET_DIR),
    allow_patterns=[
        "README.md",
        "metadata.csv",
        "**/*.mp4",
        "**/sources.txt",
    ],
)

print("\nDownload completed!")
print("Dataset location:", downloaded_path)
print("Metadata:", DATASET_DIR / "metadata.csv")
