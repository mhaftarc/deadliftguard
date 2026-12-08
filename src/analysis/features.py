import numpy as np

from src.analysis.landmarks import L_SHOULDER, L_WRIST, L_HIP, L_KNEE, L_ANKLE
from src.analysis.angles import angle, trunk_angle

# featury jednego powtorzenia
# uzywa tego build_features.py (trening) i pozniej apka na zywo,
# zeby oba liczyly dokladnie tak samo

FEATURE_NAMES = ["knee_start", "hip_start", "trunk_start", "hip_top"]


def find_start_top(rep_px):
    """Zwraca (start, top) - numery klatek w powtorzeniu.

    top = nadgarstki najwyzej (min y, bo y rosnie w dol)
    start = nadgarstki najnizej przed gora (sztanga na ziemi)
    nan-wersje, bo w paru klatkach mediapipe nikogo nie znalazl
    """
    wrist_y = rep_px[:, L_WRIST, 1]
    top = int(np.nanargmin(wrist_y))
    if top == 0:
        return 0, 0  # dziwne powtorzenie, gora na samym poczatku
    start = int(np.nanargmax(wrist_y[:top]))
    return start, top


def rep_features(rep_px):
    """rep_px: keypointy jednego powtorzenia w pikselach (klatki, 33, 4).
    Zwraca slownik {nazwa_featura: wartosc}."""
    start, top = find_start_top(rep_px)

    # punkty na starcie
    shoulder = rep_px[start, L_SHOULDER, :2]
    hip = rep_px[start, L_HIP, :2]
    knee = rep_px[start, L_KNEE, :2]
    ankle = rep_px[start, L_ANKLE, :2]

    # punkty na gorze (kolanu tu nie ufamy za bardzo, talerz je zaslania)
    shoulder_t = rep_px[top, L_SHOULDER, :2]
    hip_t = rep_px[top, L_HIP, :2]
    knee_t = rep_px[top, L_KNEE, :2]

    return {
        "knee_start": angle(hip, knee, ankle),
        "hip_start": angle(shoulder, hip, knee),
        "trunk_start": trunk_angle(hip, shoulder),
        "hip_top": angle(shoulder_t, hip_t, knee_t),
    }
