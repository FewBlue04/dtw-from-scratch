"""Hook figure for the pitch and slide 2: Euclidean vs. DTW on the same gesture.

Picks two UWaveGestureLibraryX training recordings from the same class whose
timing differs the most: among all same-class pairs, the pair with the largest
ratio of Euclidean distance to 5%-window DTW distance. Then draws them twice:
left with Euclidean's point i <-> point i matching, right with the DTW
warping path.

Output (next to this script):
    figures/hook_euclid_vs_dtw.png

Usage:
    python figures/make_hook_figure.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# data.py and dtw.py live in ../src, so add that folder to the import path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import load
from dtw import dtw_distance

OUT = Path(__file__).resolve().parent / "hook_euclid_vs_dtw.png"

BLUE, ORANGE, GRAY, BG = "#2F5D8A", "#C2703D", "#9CA3AF", "#FAFAFA"
STEP = 6            # draw every 6th connecting line so the figure stays readable
WINDOW_PCT = 5


def euclidean(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def dtw_path(a, b, window):
    """Fill the same DP grid as dtw.py, then walk back from (n, m).

    Grid: squared local cost, infinity border with D[0, 0] = 0, and a
    Sakoe-Chiba window of `window` steps. Returns (distance, path), where
    path is a list of 0-based (index in a, index in b) pairs from start to end.
    """
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - window), min(m, i + window) + 1):
            cost = (a[i - 1] - b[j - 1]) ** 2
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    # walk back: at each cell, step to the cheapest of the three neighbors
    # (diagonal first on ties), until we reach the start corner
    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        moves = [(D[i - 1, j - 1], i - 1, j - 1),   # diagonal
                 (D[i - 1, j], i - 1, j),           # above
                 (D[i, j - 1], i, j - 1)]           # left
        _, i, j = min(moves, key=lambda t: t[0])
    path.reverse()
    return np.sqrt(D[n, m]), path


def pick_pair(X, y, window):
    """Same-class pair with the largest Euclidean / DTW distance ratio."""
    best = (-1.0, None)
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        for p in range(len(idx)):
            for q in range(p + 1, len(idx)):
                a, b = X[idx[p]], X[idx[q]]
                d_dtw = dtw_distance(a, b, window)
                if d_dtw == 0:
                    continue
                ratio = euclidean(a, b) / d_dtw
                if ratio > best[0]:
                    best = (ratio, (label, idx[p], idx[q]))
    return best[1]


def draw_panel(ax, a, b, offset, pairs, title, dist):
    t = np.arange(len(a))
    for i, j in pairs:
        ax.plot([i, j], [a[i], b[j] + offset], color=GRAY, alpha=0.6, lw=0.8,
                zorder=1)
    ax.plot(t, a, color=BLUE, lw=2, zorder=2)
    ax.plot(t, b + offset, color=ORANGE, lw=2, zorder=2)
    ax.set_title(title, fontsize=16, pad=24)
    ax.text(0.5, 1.02, f"distance = {dist:.1f}", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=12, color="#4B5563")
    ax.set_facecolor(BG)
    ax.axis("off")          # no axes, ticks, grid or spines


def main():
    X, y, _, _ = load("UWaveGestureLibraryX")
    window = max(1, round(WINDOW_PCT / 100 * X.shape[1]))

    label, ia, ib = pick_pair(X, y, window)
    a, b = X[ia], X[ib]
    d_euc = euclidean(a, b)
    d_dtw, path = dtw_path(a, b, window)

    # sanity check: the helper's grid must give the same distance as dtw.py
    assert np.isclose(d_dtw, dtw_distance(a, b, window))

    print(f"class {label}: train indices {ia} and {ib}")
    print(f"Euclidean distance        = {d_euc:.3f}")
    print(f"DTW distance (w={window}, 5%) = {d_dtw:.3f}")
    print(f"ratio Euclidean / DTW     = {d_euc / d_dtw:.2f}")

    # shift the second series down so its top sits below the first's bottom
    offset = a.min() - b.max() - 0.8

    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), dpi=200, facecolor=BG)
    euclid_pairs = [(i, i) for i in range(0, len(a), STEP)]
    draw_panel(axes[0], a, b, offset, euclid_pairs,
               "Euclidean: point i ↔ point i", d_euc)
    draw_panel(axes[1], a, b, offset, path[::STEP],
               "DTW: matching parts line up", d_dtw)
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.06, top=0.76, wspace=0.12)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor=BG)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
