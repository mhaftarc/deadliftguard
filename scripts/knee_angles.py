import csv
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0,".")  # importuje folder nizej
from src.analysis.pixels import load_keypoints, keypoints_to_pixels
from src.analysis.landmarks import L_WRIST, L_HIP, L_KNEE, L_ANKLE
from src.analysis.angles import angle


# z ktorej serii jest powtorzenie (good, stiff_legs, ...)
intended = {}
with open("data/recordings.csv") as f:
    for r in csv.DictReader(f):
        intended[r["stem"]] = r["intended"]

good = []
stiff = []

with open("data/reps.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        keypoints, meta = load_keypoints("data/processed/" + row["stem"])
        start = int(row["start_frame"])
        end = int(row["end_frame"])
        rep = keypoints[start:end]

        #nadgarstek
        rep_px = keypoints_to_pixels(rep,meta["width"], meta["height"])
        wrist_y = rep_px[:, L_WRIST, 1]
        top = np.argmin(wrist_y)       # najpierw znajduje gore, czyli minimalne y, bo y rosnie w dol, i dopiero potem od poczatku do topa szuka max y czyli minimalnej wysokosci
        starting_position = np.argmax(wrist_y[:top])

        #kat kolana
        hip = rep_px[starting_position, L_HIP, :2]
        knee = rep_px[starting_position, L_KNEE, :2]
        ankle = rep_px[starting_position, L_ANKLE, :2]
        knee_angle = angle(hip, knee, ankle)

        # do odpowiedniej grupy, reszte pomijamy
        if intended[row["stem"]] == "good":
            good.append(knee_angle)
        elif intended[row["stem"]] == "stiff_legs":
            stiff.append(knee_angle)
            # podejrzane: seria "proste nogi" a kolano mocno ugiete
            if knee_angle < 130:
                frame = start + starting_position   # klatka w calym filmie
                sec = frame / meta["fps"]           # ta sama chwila w sekundach
                print("sprawdz:", row["rep_id"], meta["video"], round(sec, 1), "s", round(knee_angle))

print("good: ", len(good), np.mean(good))
print("stiff:", len(stiff), np.mean(stiff))



plt.hist(good, bins=15, alpha=0.6, label="good")
plt.hist(stiff, bins=15, alpha=0.6, label="stiff_legs")
plt.xlabel("kat kolana na starcie [deg]")
plt.ylabel("liczba powtorzen")
plt.legend()
plt.savefig("out/knee_start_hist.png", dpi=150)
plt.show()