
from pathlib import Path
import cv2
import mediapipe as mp
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "dataset/processed/landmarks/processed_metadata.csv"
MODEL_PATH = ROOT / "backend/models/holistic_landmarker.task"

df = pd.read_csv(CSV_PATH)
row = df[df["word"] == "teacher"].iloc[0]

VIDEO_PATH = ROOT / "dataset/external/isl-isolated-40words" / row["video_path"]

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = mp.tasks.vision.HolisticLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=VisionRunningMode.VIDEO
)

cap = cv2.VideoCapture(str(VIDEO_PATH))

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 30.0

total = 0
left_count = 0
right_count = 0
both_count = 0

with mp.tasks.vision.HolisticLandmarker.create_from_options(options) as detector:

    while True:
        success, frame = cap.read()

        if not success:
            break

        timestamp_ms = int(total * 1000 / fps)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        left = len(result.left_hand_landmarks) > 0
        right = len(result.right_hand_landmarks) > 0

        left_count += int(left)
        right_count += int(right)
        both_count += int(left and right)

        total += 1

cap.release()

print("\n========== VIDEO MODE RESULTS ==========")
print("Total frames:", total)
print("Left detections:", left_count)
print("Right detections:", right_count)
print("Both hands detected:", both_count)

print("Left percentage:", round(left_count / max(total, 1) * 100, 2))
print("Right percentage:", round(right_count / max(total, 1) * 100, 2))

print("\nComparison baseline (IMAGE mode):")
print("Left: 36.59%")
print("Right: 29.27%")
