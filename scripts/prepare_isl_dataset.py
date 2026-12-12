
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import mediapipe as mp
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "dataset" / "external" / "isl-isolated-40words"
OUTPUT_DIR = ROOT / "dataset" / "processed" / "landmarks"
MODEL_PATH = ROOT / "backend" / "models" / "holistic_landmarker.task"

CSV_PATH = DATASET_DIR / "metadata.csv"

NUM_FRAMES = 32

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"MediaPipe model missing: {MODEL_PATH}")

df = pd.read_csv(CSV_PATH)

# Only process accepted records when review_status is available.
if "review_status" in df.columns:
    df = df[
        df["review_status"].astype(str).str.lower() == "accepted"
    ].copy()

# Exclude known duplicate records, if the field is present.
if "duplicate_status" in df.columns:
    df = df[
        df["duplicate_status"].astype(str).str.lower() == "unique"
    ].copy()

landmark_groups = [
    ("pose_landmarks", 33),
    ("left_hand_landmarks", 21),
    ("right_hand_landmarks", 21),
]


def extract_group(result, field_name, expected_points):
    points = getattr(result, field_name, None)

    output = np.zeros((expected_points, 3), dtype=np.float32)

    if points is None or len(points) == 0:
        return output, False

    # Handle a possible one-person outer collection.
    if len(points) == 1 and isinstance(points[0], (list, tuple)):
        points = points[0]

    count = min(len(points), expected_points)

    for i in range(count):
        point = points[i]
        output[i] = [
            float(point.x),
            float(point.y),
            float(point.z),
        ]

    return output, True


def video_to_landmarks(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Video contains no readable frames")

    # Select evenly distributed frame positions.
    frame_indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)

    sequence = []
    pose_detected = 0
    left_detected = 0
    right_detected = 0

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()

        if not success:
            sequence.append(np.zeros(225, dtype=np.float32))
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = landmarker.detect(mp_image)

        frame_features = []

        for group_index, (field_name, expected_points) in enumerate(
            landmark_groups
        ):
            group, detected = extract_group(
                result,
                field_name,
                expected_points
            )

            if detected:
                if group_index == 0:
                    pose_detected += 1
                elif group_index == 1:
                    left_detected += 1
                else:
                    right_detected += 1

            frame_features.extend(group.flatten().tolist())

        sequence.append(
            np.asarray(frame_features, dtype=np.float32)
        )

    cap.release()

    return (
        np.stack(sequence),
        pose_detected,
        left_detected,
        right_detected,
    )


options = mp.tasks.vision.HolisticLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
)

records = []
errors = []

with mp.tasks.vision.HolisticLandmarker.create_from_options(
    options
) as landmarker:

    for index, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Extracting landmarks"
    ):
        relative_path = str(row["video_path"]).replace("\\", "/")
        video_path = DATASET_DIR.joinpath(*relative_path.split("/"))

        if not video_path.exists():
            errors.append({
                "video_path": relative_path,
                "error": "Video file not found"
            })
            continue

        try:
            features, pose_count, left_count, right_count = (
                video_to_landmarks(video_path)
            )

            word = str(row["word"])
            source = str(row.get("dataset", "unknown"))
            signer = str(row.get("signer", "unknown"))

            output_name = f"{index:05d}_{word.replace(' ', '_')}.npy"
            output_path = OUTPUT_DIR / output_name

            np.save(output_path, features)

            records.append({
                "word": word,
                "source": source,
                "signer": signer,
                "video_path": relative_path,
                "landmark_path": str(output_path.relative_to(ROOT)),
                "num_frames": features.shape[0],
                "feature_dimensions": features.shape[1],
                "pose_detected_frames": pose_count,
                "left_hand_detected_frames": left_count,
                "right_hand_detected_frames": right_count,
            })

        except Exception as error:
            errors.append({
                "video_path": relative_path,
                "error": str(error)
            })


manifest_path = OUTPUT_DIR / "processed_metadata.csv"
pd.DataFrame(records).to_csv(manifest_path, index=False)

error_path = ROOT / "dataset" / "reports" / "preprocessing_errors.csv"
pd.DataFrame(errors).to_csv(error_path, index=False)

print("\nPREPROCESSING COMPLETE")
print("Successfully processed:", len(records))
print("Failed:", len(errors))
print("Manifest:", manifest_path)
print("Errors:", error_path)

if records:
    print("Feature shape:", np.load(
        ROOT / records[0]["landmark_path"]
    ).shape)
