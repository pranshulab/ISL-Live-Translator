
from pathlib import Path
import cv2
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "dataset/processed/landmarks/processed_metadata.csv"
VIDEO_DIR = ROOT / "dataset/external/isl-isolated-40words"
OUTPUT_DIR = ROOT / "dataset/reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Group A: no left hand, but right hand detected
group_a = df[
    (df["left_hand_detected_frames"] == 0) &
    (df["right_hand_detected_frames"] > 0)
].head(3)

# Group B: both hands detected
group_b = df[
    (df["left_hand_detected_frames"] >= 10) &
    (df["right_hand_detected_frames"] >= 10)
].head(3)

selected = pd.concat([group_a, group_b])

tiles = []
tile_width = 220
tile_height = 165

for _, row in selected.iterrows():

    relative_path = Path(row["video_path"])
    video_path = VIDEO_DIR / relative_path

    if not video_path.exists():
        matches = list(VIDEO_DIR.rglob(relative_path.name))
        if matches:
            video_path = matches[0]
        else:
            print("Video not found:", row["video_path"])
            continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Cannot open:", video_path)
        continue

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        continue

    frames = np.linspace(
        0, total_frames - 1, 8, dtype=int
    )

    video_tiles = []

    for frame_no in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
        success, frame = cap.read()

        if not success:
            continue

        frame = cv2.resize(frame, (tile_width, 125))

        cv2.putText(
            frame,
            f"Frame {frame_no}",
            (5, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

        video_tiles.append(frame)

    cap.release()

    if not video_tiles:
        continue

    while len(video_tiles) < 8:
        video_tiles.append(
            np.zeros((125, tile_width, 3), dtype=np.uint8)
        )

    strip = np.hstack(video_tiles)

    title = (
        f"{row['word']} | "
        f"L:{row['left_hand_detected_frames']} "
        f"R:{row['right_hand_detected_frames']}"
    )

    header = np.zeros((40, strip.shape[1], 3), dtype=np.uint8)

    cv2.putText(
        header, title, (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
        (255, 255, 255), 1
    )

    tiles.append(np.vstack([header, strip]))

if tiles:
    sheet = np.vstack(tiles)

    output_path = OUTPUT_DIR / "hand_detection_review.jpg"

    cv2.imwrite(str(output_path), sheet)

    print("\nReview image saved:")
    print(output_path)
else:
    print("No videos could be loaded. Check VIDEO_DIR.")
