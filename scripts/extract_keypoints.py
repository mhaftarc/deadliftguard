import csv
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# robi keypoints.npy + meta.json dla kazdego filmu z data/recordings.csv
# uzycie: python scripts/extract_keypoints.py            (wszystkie)
#         python scripts/extract_keypoints.py p1_s01_set01  (tylko jeden)

model_path = "models/pose_landmarker_full.task"
raw_dir = "data/raw"
out_dir = "data/processed"


def extract(stem, video, person, side="left"):
    path = os.path.join(raw_dir, video)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print("nie da sie otworzyc:", path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    # nowy landmarker na kazdy film, bo timestampy musza rosnac od zera
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    frames = []
    w = h = 0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(image, int(i * 1000 / fps))

        # jak nikogo nie ma to cala klatka NaN
        kp = np.full((33, 4), np.nan, dtype=np.float32)
        if result.pose_landmarks:
            for j, lm in enumerate(result.pose_landmarks[0]):
                kp[j] = [lm.x, lm.y, lm.z, lm.visibility]
        frames.append(kp)
        i += 1

    cap.release()
    landmarker.close()

    keypoints = np.stack(frames)
    np.save(os.path.join(out_dir, f"{stem}.keypoints.npy"), keypoints)

    # n_frames = ile klatek naprawde przeczytalismy, nie to co mowi naglowek
    meta = {
        "video": video,
        "width": w,
        "height": h,
        "rotation": -90,
        "fps": round(fps, 3),
        "n_frames": len(frames),
        "person": person,
        "side": side,
    }
    with open(os.path.join(out_dir, f"{stem}.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    missing = int(np.isnan(keypoints[:, 0, 0]).sum())
    print(f"{stem}: {len(frames)} klatek, bez osoby: {missing}")


os.makedirs(out_dir, exist_ok=True)
only = sys.argv[1] if len(sys.argv) > 1 else None

with open("data/recordings.csv") as f:
    for row in csv.DictReader(f):
        if only and row["stem"] != only:
            continue
        extract(row["stem"], row["video"], row["person"])
