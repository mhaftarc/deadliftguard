import csv
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from src.analysis.features import FEATURE_NAMES

# histogramy kazdego featura z podzialem na grupy
# nic nie liczy, tylko czyta data/features.csv (najpierw odpal build_features.py)

groups = ["good", "stiff_legs", "rounded_back"]  # mixed pomijamy, tam jest wszystko naraz

with open("data/features.csv") as f:
    rows = list(csv.DictReader(f))

os.makedirs("out", exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(11, 7))

for ax, name in zip(axes.flat, FEATURE_NAMES):
    for g in groups:
        values = [float(r[name]) for r in rows if r["intended"] == g]
        ax.hist(values, bins=15, alpha=0.5, label=f"{g} ({len(values)})")
    ax.set_title(name)
    ax.set_xlabel("[deg]")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("out/features_hist.png", dpi=120)
print("zapisano out/features_hist.png")
plt.show()
