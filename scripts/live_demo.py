import argparse
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

sys.path.insert(0, ".")
from src.analysis.angles import angle, trunk_angle

# demo na zywo: szkielet + katy + licznik powtorzen
# kamerka:  python scripts/live_demo.py
# plik:     python scripts/live_demo.py --src data/raw/Poprawne_michal_1.MOV
# zapis:    python scripts/live_demo.py --src ... --save out/demo.mp4

parser = argparse.ArgumentParser()
parser.add_argument("--src", default="0", help="0 = kamerka, albo sciezka do filmu")
parser.add_argument("--side", default="left", help="strona ciala do kamery")
parser.add_argument("--save", default=None, help="zapis wyniku do .mp4")
parser.add_argument("--no-window", action="store_true", help="bez okna (tylko zapis)")
args = parser.parse_args()

# indeksy mediapipe dla wybranej strony
if args.side == "left":
    SH, HIP, KNEE, ANKLE, WRIST = 11, 23, 25, 27, 15
else:
    SH, HIP, KNEE, ANKLE, WRIST = 12, 24, 26, 28, 16
EAR = 7 if args.side == "left" else 8

options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/pose_landmarker_full.task"),
    running_mode=vision.RunningMode.VIDEO,
)
landmarker = vision.PoseLandmarker.create_from_options(options)

src = int(args.src) if args.src.isdigit() else args.src
cap = cv2.VideoCapture(src)
if not cap.isOpened():
    print("nie da sie otworzyc:", args.src)
    sys.exit(1)

is_file = not isinstance(src, int)
fps_src = cap.get(cv2.CAP_PROP_FPS) or 30

writer = None
smooth = {}       # wygladzone katy, zeby liczby nie skakaly
reps = 0
state = "floor"   # floor / top
frame_i = 0
t_start = time.time()
t_prev = time.time()
fps_show = 0.0


def ema(name, value, a=0.3):
    # prosty filtr: nowa wartosc = troche nowej + reszta starej
    if np.isnan(value):
        return smooth.get(name, np.nan)
    old = smooth.get(name, value)
    smooth[name] = a * value + (1 - a) * old
    return smooth[name]


while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]

    # timestamp: z numeru klatki dla pliku, z zegara dla kamerki
    if is_file:
        ts = int(frame_i * 1000 / fps_src)
    else:
        ts = int((time.time() - t_start) * 1000)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

    if result.pose_landmarks:
        lm = result.pose_landmarks[0]
        p = {i: np.array([lm[i].x * w, lm[i].y * h]) for i in [SH, HIP, KNEE, ANKLE, WRIST, EAR]}

        knee = ema("knee", angle(p[HIP], p[KNEE], p[ANKLE]))
        hip = ema("hip", angle(p[SH], p[HIP], p[KNEE]))
        trunk = ema("trunk", trunk_angle(p[HIP], p[SH]))

        # szkielet strony od kamery
        chain = [EAR, SH, HIP, KNEE, ANKLE]
        for a, b in zip(chain[:-1], chain[1:]):
            cv2.line(frame, tuple(p[a].astype(int)), tuple(p[b].astype(int)), (255, 255, 255), 3)
        cv2.line(frame, tuple(p[SH].astype(int)), tuple(p[WRIST].astype(int)), (200, 200, 200), 2)
        for i in chain + [WRIST]:
            cv2.circle(frame, tuple(p[i].astype(int)), 7, (0, 200, 255), -1)

        # katy przy stawach
        cv2.putText(frame, f"{knee:.0f}", tuple((p[KNEE] + [15, 0]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(frame, f"{hip:.0f}", tuple((p[HIP] + [15, 0]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # licznik powtorzen: jak wysoko sa nadgarstki nad kostka, w dlugosciach tulowia
        trunk_len = np.linalg.norm(p[SH] - p[HIP])
        lift = ema("lift", (p[ANKLE][1] - p[WRIST][1]) / trunk_len if trunk_len > 0 else np.nan)
        # dwa progi (histereza) zeby drgania przy jednym progu nie nabijaly licznika
        # progi dobrane na naszych nagraniach (porownane z reps.csv)
        if state == "floor" and lift > 1.0:
            state = "top"
        elif state == "top" and lift < 0.5:
            state = "floor"
            reps += 1

        info = [f"knee {knee:5.0f}", f"hip  {hip:5.0f}", f"trunk {trunk:4.0f}", f"reps {reps}"]
    else:
        info = ["nie widze osoby"]

    # fps przetwarzania
    now = time.time()
    fps_show = 0.9 * fps_show + 0.1 / max(now - t_prev, 1e-6)
    t_prev = now
    info.append(f"fps {fps_show:4.1f}")

    # panel z liczbami w rogu
    cv2.rectangle(frame, (10, 10), (230, 20 + 32 * len(info)), (0, 0, 0), -1)
    for i, line in enumerate(info):
        cv2.putText(frame, line, (20, 42 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    if args.save:
        if writer is None:
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))
        writer.write(frame)

    if not args.no_window:
        cv2.imshow("deadliftguard", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):  # esc albo q = wyjscie
            break

    frame_i += 1

cap.release()
landmarker.close()
if writer:
    writer.release()
cv2.destroyAllWindows()
print("powtorzenia:", reps)
