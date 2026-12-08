# deadliftguard

A real-time deadlift form checker built with computer vision and machine learning. Point a camera at the side of the lifter and the app tells you what to fix, based on body position and how the bar moves.

This is our project for the AI and Computer Vision course

## The idea

Bad deadlift form is easy to miss when you're the one lifting. We want an app that watches the lift and gives feedback on the spot: rounded back, hips shooting up too early, bar drifting away from the body, no full lockout, and so on.

## How it works

```mermaid
flowchart TD
    A["Video input<br/>(webcam or video file, OpenCV)"]
    B["Pose estimation<br/>(ready-made software, e.g. MediaPipe)"]
    C["Barbell detection and tracking<br/>(computer vision + our own model)"]
    D["Keypoint processing<br/>(scale to pixels, smoothing)"]
    E["Feature extraction<br/>(joint angles, bar path, bar speed)"]
    F["Rep segmentation<br/>(state machine)"]
    G["Form classifier<br/>(our own trained ML model)"]
    H["Live feedback<br/>(overlay and messages on the video)"]

    A --> B
    A --> C
    B --> D
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H

    subgraph TRAINING["Training (offline)"]
        direction TD
        R["Recorded reps<br/>(good and bad form)"]
        L["Labeling<br/>(error type or good form)"]
        DS["Dataset<br/>(features + labels)"]
        T["Training and evaluation<br/>(scikit-learn / PyTorch)"]
        M["Trained model"]
        R --> L --> DS --> T --> M
    end

    M -.-> G
```

## Pipeline step by step

1. **Video input** - frames from a webcam or a recorded file (OpenCV). Recordings are also how we test things and build the dataset.
2. **Pose estimation** - body keypoints (hips, knees, ankles, shoulders...) from an existing pose estimation tool. We're not training this part.
3. **Barbell detection and tracking** - our own computer vision part: find the bar (or the plate) in the image and follow it frame by frame to get the bar path.
4. **Keypoint processing** - convert normalized coordinates to pixels, smooth the noise, deal with missing points.
5. **Feature extraction** - knee, hip and trunk angles, distance of the bar from the body, horizontal drift of the bar, speed in each phase.
6. **Rep segmentation** - split the movement into phases (setup, pull, lockout, lowering) and into single reps.
7. **Form classifier** - a model we train ourselves on our own recordings. It says whether a rep looks good and which mistake it contains.
8. **Live feedback** - draw the skeleton, bar path and short messages straight on the video.

## Tech

- Python, OpenCV, NumPy, SciPy, Matplotlib
- Pose estimation: MediaPipe Pose Landmarker (ready-made, 33 body points)
- Model training: scikit-learn
- Tests: pytest

## Setup

```
pip install -r requirements.txt
mkdir -p models
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

Videos are not in git (too big), they are on our shared drive. Put them in `data/raw/`.
`data/`, `models/` and `out/` are in `.gitignore`.

All scripts are run from the main repo folder, e.g. `python scripts/make_reps.py`.

## How to run it (current workflow)

Offline part, in this order. Every step reads the files from the step before, so if you change something in the middle you only need to run from that step down.

```
data/raw/*.MOV
   | python scripts/extract_keypoints.py
   v
data/processed/<stem>.keypoints.npy + <stem>.meta.json
   | python scripts/make_reps.py
   v
data/reps.csv  (+ plots in out/reps/)
   | python scripts/build_features.py
   v
data/features.csv
   | python scripts/plot_features.py   -> out/features_hist.png
```

1. **extract_keypoints.py** - runs MediaPipe on every video from `data/recordings.csv` and saves the keypoints `(frames, 33, 4)` and a small meta file (size, fps, person). Slow, only needed when there are new videos.
2. **make_reps.py** - splits every set into single reps using the wrist height (wrists high = lockout, low = bar on the floor). Saves `data/reps.csv` with frame ranges and a plot for each video so you can check the cuts.
3. **build_features.py** - for every rep finds the start and lockout frame and calculates the features (knee/hip/trunk angle at the start, hip angle at the top). One row per rep in `data/features.csv`.
4. **plot_features.py** - histograms of each feature for good reps vs each mistake, to see which features actually help.

Live demo (camera or video file):

```
python scripts/live_demo.py                                       # webcam
python scripts/live_demo.py --src data/raw/Poprawne_michal_1.MOV  # video
python scripts/live_demo.py --src ... --save out/demo.mp4         # save result
```

Draws the skeleton, shows knee/hip/trunk angles and counts reps. No form check yet, that comes with the model.

## Repo structure

```
scripts/
  extract_keypoints.py   video -> keypoints
  make_reps.py           keypoints -> reps.csv
  build_features.py      reps -> features.csv
  plot_features.py       feature histograms
  live_demo.py           live skeleton + angles + rep counter
src/analysis/
  landmarks.py           mediapipe point numbers (L_KNEE = 25 etc.)
  pixels.py              loading keypoints, converting to pixels
  angles.py              joint angle, trunk angle
  segment.py             splitting a set into reps
  features.py            features of one rep (used for training and later in the app)
tests/                   unit tests
docs/contracts.md        data formats and labels we agreed on
data/                    (not in git) videos, keypoints, csv files
out/                     (not in git) plots and demo videos
```

## Status

Done:
- 10 recordings (2 people), keypoints extracted, 94 reps cut automatically
- features at the start of the rep, knee angle and trunk angle clearly separate good reps from the bad ones
- live demo with angles and rep counter

Next:
- labels for every rep (`labels.csv`)
- first model (random forest, train on one person, test on the other)
- features for the back and the bar
- barbell detection (Hough circles around the hands)
- form check in the live app

Known problems:
- MediaPipe puts the knee in the wrong place when the plate covers it or with baggy pants
- rounded back is hard to see with one 2D camera
- no recordings of `no_lockout` yet
