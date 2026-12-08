import csv
import sys

sys.path.insert(0, ".")  # zeby python widzial folder src
from src.analysis.pixels import load_keypoints, keypoints_to_pixels
from src.analysis.features import rep_features, FEATURE_NAMES

# liczy featury dla kazdego powtorzenia -> data/features.csv
# jeden wiersz = jedno powtorzenie, potem na tym trenujemy model

# z ktorej serii jest powtorzenie (good, stiff_legs, ...)
intended = {}
with open("data/recordings.csv") as f:
    for r in csv.DictReader(f):
        intended[r["stem"]] = r["intended"]

rows = []

with open("data/reps.csv") as f:
    for row in csv.DictReader(f):
        keypoints, meta = load_keypoints("data/processed/" + row["stem"])
        start = int(row["start_frame"])
        end = int(row["end_frame"])
        rep_px = keypoints_to_pixels(keypoints[start:end], meta["width"], meta["height"])

        feats = rep_features(rep_px)

        rows.append([row["rep_id"], meta["person"]]
                    + [round(feats[name], 1) for name in FEATURE_NAMES]
                    + [intended[row["stem"]]])

with open("data/features.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rep_id", "person"] + FEATURE_NAMES + ["intended"])
    w.writerows(rows)

print("powtorzen:", len(rows), "-> data/features.csv")
