import csv
import os
import sys
sys.path.insert(0, ".")

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from src.analysis.features import FEATURE_NAMES

# pierwszy model: random forest na featurach z data/features.csv
# trening na jednej osobie, test na drugiej (i odwrotnie)

CLASSES = ["good", "stiff_legs", "rounded_back"]  # mixed na razie pomijamy

X, y, person = [], [], []
with open("data/features.csv") as f:
    for row in csv.DictReader(f):
        if row["intended"] not in CLASSES:
            continue
        X.append([float(row[name]) for name in FEATURE_NAMES])
        y.append(row["intended"])
        person.append(row["person"])

X = np.array(X)
y = np.array(y)
person = np.array(person)
print("dane:", X.shape, "klasy:", {c: int((y == c).sum()) for c in CLASSES})


def run(train_p, test_p):
    train = person == train_p
    test = person == test_p

    model = RandomForestClassifier(n_estimators=100, random_state=0)
    model.fit(X[train], y[train])
    pred = model.predict(X[test])

    print(f"\n=== trening na {train_p}, test na {test_p} ===")
    print("macierz pomylek (wiersze = prawda, kolumny = model):", CLASSES)
    print(confusion_matrix(y[test], pred, labels=CLASSES))
    print(classification_report(y[test], pred, labels=CLASSES, zero_division=0))
    return model


run("p1", "p2")
run("p2", "p1")

# na koniec model na wszystkich danych - ten pojdzie do apki
final = RandomForestClassifier(n_estimators=100, random_state=0)
final.fit(X, y)

print("na co model patrzy najbardziej:")
for name, imp in sorted(zip(FEATURE_NAMES, final.feature_importances_), key=lambda t: -t[1]):
    print(f"  {name:12s} {imp:.2f}")

os.makedirs("models", exist_ok=True)
joblib.dump(final, "models/form_rf.joblib")
print("zapisano models/form_rf.joblib")