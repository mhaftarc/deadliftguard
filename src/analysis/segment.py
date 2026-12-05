import warnings

import numpy as np
from scipy.signal import find_peaks, medfilt

# indeksy mediapipe
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24


def fill_nan(x):
    # dziury (NaN) zapychamy liniowo z sasiednich klatek
    x = x.copy()
    bad = np.isnan(x)
    if bad.all():
        return x
    idx = np.arange(len(x))
    x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def mean_points(keypoints, ids):
    # srednia z kilku punktow, cicho jak w klatce same NaN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(keypoints[:, ids, :2], axis=1)


def wrist_height(keypoints, meta):
    # y nadgarstkow w pikselach, y rosnie w dol
    y = mean_points(keypoints, [L_WRIST, R_WRIST])[:, 1] * meta["height"]
    return fill_nan(y)


def trunk_length(keypoints, meta):
    # mediana dlugosci bark-biodro w px, zeby progi nie zalezaly od odleglosci kamery
    scale = [meta["width"], meta["height"]]
    sh = mean_points(keypoints, [L_SHOULDER, R_SHOULDER]) * scale
    hip = mean_points(keypoints, [L_HIP, R_HIP]) * scale
    return float(np.nanmedian(np.linalg.norm(sh - hip, axis=1)))


def find_reps(keypoints, meta):
    """Zwraca liste (start, end) klatek dla kazdego powtorzenia.

    Szukamy momentow kiedy nadgarstki sa wysoko (wyprost ze sztanga). Potem dla
    kazdego szukamy najnizszego punktu przed i po (sztanga na ziemi) - lokalnie,
    bo w niektorych filmach poziom "ziemi" troche plywa.
    """
    fps = meta["fps"]
    y = medfilt(wrist_height(keypoints, meta), 9)  # wywala pojedyncze skoki
    trunk = trunk_length(keypoints, meta)

    cand, _ = find_peaks(-y, prominence=0.5 * trunk, distance=int(1.5 * fps))

    def bottom(a, b):
        # najnizej nadgarstki w przedziale = sztanga na ziemi
        return a + int(np.argmax(y[a:b + 1]))

    # odsiewamy podrygi (poprawianie chwytu itp.): prawdziwe powtorzenie
    # podnosi nadgarstki min ~1 dlugosc tulowia nad ziemie
    tops = []
    for i, t in enumerate(cand):
        a = cand[i - 1] if i > 0 else 0
        b = cand[i + 1] if i + 1 < len(cand) else len(y) - 1
        floor = min(y[bottom(a, t)], y[bottom(t, b)])
        if floor - y[t] >= 1.0 * trunk:
            tops.append(t)

    reps = []
    for i, t in enumerate(tops):
        a = tops[i - 1] if i > 0 else 0
        b = tops[i + 1] if i + 1 < len(tops) else len(y) - 1

        # start: ostatnia klatka przy ziemi przed gora
        lo = bottom(a, t)
        near = np.where(y[lo:t] > y[lo] - 0.15 * trunk)[0]
        start = lo + near[-1]

        # koniec: pierwsza klatka przy ziemi po gorze
        hi = bottom(t, b)
        near = np.where(y[t:hi + 1] > y[hi] - 0.15 * trunk)[0]
        end = t + near[0]

        reps.append((int(start), int(end)))

    return reps, y, np.array(tops, dtype=int)
