
from pathlib import Path
import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "dataset/processed/landmarks/processed_metadata.csv"

import pandas as pd

df = pd.read_csv(CSV_PATH)

# Select the teacher sample
row = df[df["word"] == "teacher"].iloc[0]

video_path = ROOT / "dataset/external/isl-isolated-40words" / row["video_path"]

print("Video:", video_path)
print("Exists:", video_path.exists())

if not video_path.exists():
    raise FileNotFoundError(video_path)

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = mp.tasks.vision.HolisticLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(ROOT / "backend/models/holistic_landmarker.task")
    ),
    running_mode=VisionRunningMode.IMAGE
)
with mp.tasks.vision.HolisticLandmarker.create_from_options(options) as detector:

    cap = cv2.VideoCapture(str(video_path))

    total = 0
    left_count = 0
    right_count = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        total += 1

        # Resize for consistent inference
        # frame = cv2.resize(frame, (640, 480))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(mp_image)

        left = len(result.left_hand_landmarks) > 0
        right = len(result.right_hand_landmarks) > 0

        left_count += int(left)
        right_count += int(right)

        if total % 10 == 0:
            print(
                f"Frame {total}: "
                f"Left={left}, Right={right}"
            )

    cap.release()

print("\n========== RESULTS ==========")
print("Total frames:", total)
print("Left detections:", left_count)
print("Right detections:", right_count)
print("Left percentage:", round(left_count / max(total, 1) * 100, 2))
print("Right percentage:", round(right_count / max(total, 1) * 100, 2))
