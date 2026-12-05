import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
from src.analysis.segment import find_reps

# tnie kazda serie na powtorzenia -> data/reps.csv
# + wykres dla kazdego filmu w out/reps/ zeby sprawdzic na oko czy ciecia sa ok

proc = "data/processed"
plot_dir = "out/reps"
os.makedirs(plot_dir, exist_ok=True)

rows = []
with open("data/recordings.csv") as f:
    recordings = list(csv.DictReader(f))

for rec in recordings:
    stem = rec["stem"]
    kp_path = os.path.join(proc, f"{stem}.keypoints.npy")
    if not os.path.exists(kp_path):
        print("brak keypointow:", stem)
        continue

    keypoints = np.load(kp_path)
    with open(os.path.join(proc, f"{stem}.meta.json")) as f:
        meta = json.load(f)

    reps, y, tops = find_reps(keypoints, meta)
    print(f"{stem} ({rec['video']}): {len(reps)} powtorzen")

    for n, (a, b) in enumerate(reps, start=1):
        rows.append([f"{stem}_r{n:02d}", stem, a, b])

    # wykres: wysokosc nadgarstkow + zaznaczone ciecia
    t = np.arange(len(y)) / meta["fps"]
    plt.figure(figsize=(12, 3.5))
    plt.plot(t, y, lw=1)
    plt.plot(t[tops], y[tops], "r^")
    for a, b in reps:
        plt.axvspan(t[a], t[b], color="orange", alpha=0.15)
    for n, (a, b) in enumerate(reps, start=1):
        plt.text(t[(a + b) // 2], np.nanmin(y), f"r{n}", ha="center")
    plt.gca().invert_yaxis()  # zeby "w gore" na wykresie = w gore w realu
    plt.xlabel("czas [s]")
    plt.ylabel("y nadgarstkow [px]")
    plt.title(f"{stem}  ({rec['video']}) - {len(reps)} reps")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{stem}.png"), dpi=90)
    plt.close()

with open("data/reps.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rep_id", "stem", "start_frame", "end_frame"])
    w.writerows(rows)

print("razem:", len(rows), "powtorzen -> data/reps.csv")
