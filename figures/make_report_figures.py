"""Make the four figures for the written report, sized for the IEEE two-column page.

The slide figures (make_figures.py, make_hook_figure.py) were drawn for a projector,
so their text becomes tiny in a 3.4-inch column. This script redraws the same four
figures at report size (small fonts, no baked-in titles, serif text). It writes new
files named report_*.png and leaves the slide PNGs untouched.

Run tune.py and run_experiments.py first (this reads results/cv_scores.csv and
results/predictions/*.npy), and run data.py so the data is in data/raw/.

Outputs (written next to this script, in figures/):
    report_hook.png      Fig. 1  two real UWave recordings, Euclidean vs DTW (full width)
    report_toy.png       Fig. 2  Q / Flick / Nudge toy example, three panels (full width)
    report_window_cv.png Fig. 3  best CV accuracy against window size (one column)
    report_confusion.png Fig. 4  UWave confusion matrix, tuned DTW (one column)

Usage:
    python figures/make_report_figures.py
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

# data.py and dtw.py live in ../src, so add that folder to the import path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import load
from make_hook_figure import dtw_path, euclidean, pick_pair   # same helpers as the slide figure

RESULTS = Path(__file__).resolve().parent.parent / "results"   # CSVs and predictions
FIGURES = Path(__file__).resolve().parent                       # PNGs go next to this script
NAME = "UWaveGestureLibraryX"
LENGTH = 315                       # time steps per UWave series

COL = 3.4                          # one IEEE column, in inches
FULL = 7.1                         # both columns, in inches
DPI = 300

BLUE = "#2F5D8A"
ORANGE = "#C2703D"
PURPLE = "#7B3FA0"
GRAY = "#6B7280"
INK = "#222222"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})


def hook_figure():
    """Fig. 1: the same-class UWave training pair with the largest Euclidean / DTW ratio."""
    X, y, _, _ = load(NAME)
    window = max(1, round(0.05 * X.shape[1]))          # 5% window, as in the slide figure
    label, ia, ib = pick_pair(X, y, window)
    a, b = X[ia], X[ib]
    d_euc = euclidean(a, b)
    d_dtw, path = dtw_path(a, b, window)

    # the numbers the caption quotes: check them against the printout
    print(f"hook pair: class {label}, train rows {ia} and {ib}, window {window}")
    print(f"  Euclidean {d_euc:.2f}   DTW {d_dtw:.2f}   ratio {d_euc / d_dtw:.1f}")

    step = 6                                           # draw every 6th line so it stays readable
    offset = a.min() - b.max() - 0.8                   # shift the second series below the first
    panels = [("Euclidean: point $i$ to point $i$", [(i, i) for i in range(0, len(a), step)], d_euc),
              ("DTW: matching parts line up", path[::step], d_dtw)]

    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.0))
    for ax, (title, pairs, dist) in zip(axes, panels):
        for i, j in pairs:
            ax.plot([i, j], [a[i], b[j] + offset], color=GRAY, alpha=0.6, lw=0.5, zorder=1)
        ax.plot(a, color=BLUE, lw=1.4, zorder=2)
        ax.plot(b + offset, color=ORANGE, lw=1.4, zorder=2)
        ax.set_title(f"{title}\ndistance = {dist:.1f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "report_hook.png", dpi=DPI)
    plt.close(fig)


# the toy example from the slides (same series as make_figures.py)
Q = [1, 3, 1, 1]
FLICK = [1, 1, 3, 1]
NUDGE = [1, 2, 2, 1]
DTW_PATH_FLICK = [(0, 0), (0, 1), (1, 2), (2, 3), (3, 3)]     # (index in Q, index in Flick)


def toy_figure():
    """Fig. 2: Q against Flick and Nudge with Euclidean pairing, then Q against Flick with DTW."""
    gap = -3.0                                          # draw the stored series below Q
    panels = [("Euclidean: Q vs Flick", FLICK, PURPLE, [(t, t) for t in range(4)]),
              ("Euclidean: Q vs Nudge", NUDGE, ORANGE, [(t, t) for t in range(4)]),
              ("DTW: Q vs Flick", FLICK, PURPLE, DTW_PATH_FLICK)]

    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.0))
    for ax, (title, other, color, pairs) in zip(axes, panels):
        for i, j in pairs:
            ax.plot([i + 1, j + 1], [Q[i], other[j] + gap], color=GRAY, lw=0.9,
                    linestyle=(0, (3, 2)), zorder=1)
        ax.plot(range(1, 5), Q, color=INK, lw=1.6, marker="o", ms=4, zorder=2)
        ax.plot(range(1, 5), [v + gap for v in other], color=color, lw=1.6,
                marker="s", ms=3.5, zorder=2)

        if title.startswith("Euclidean"):
            cost = sum((q - o) ** 2 for q, o in zip(Q, other))   # sum of squared differences
        else:
            cost = 0                                              # corner of the DTW grid (Table I)
        ax.set_title(f"{title}\nsum = {cost}", fontsize=8)
        ax.text(0.55, Q[0], "Q", ha="right", va="center", fontsize=8, color=INK)
        ax.text(0.55, other[0] + gap, "Flick" if other is FLICK else "Nudge",
                ha="right", va="center", fontsize=8, color=color)
        ax.set_xlim(-0.3, 4.4)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "report_toy.png", dpi=DPI)
    plt.close(fig)


def window_figure():
    """Fig. 3: best CV accuracy (over k) at each window size, UWave."""
    best = {}                                           # window -> best CV accuracy (%), file order
    with open(RESULTS / "cv_scores.csv") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == NAME:
                acc = 100 * float(row["cv_accuracy"])
                best[row["window"]] = max(acc, best.get(row["window"], 0))

    labels = ["none" if w == "full" else f"{round(100 * int(w) / LENGTH)}" for w in best]
    values = list(best.values())
    x = np.arange(len(values))
    top = int(np.argmax(values))

    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ax.axhline(values[0], color="#9CA3AF", lw=0.8, linestyle=":", zorder=1)
    ax.text(len(values) - 1, values[0] - 0.25, "Euclidean ($w=0$)", ha="right", va="top",
            fontsize=7, color="#6B7280")
    ax.plot(x, values, color=BLUE, lw=1.5, marker="o", ms=4, zorder=2)
    ax.annotate(f"peak {values[top]:.1f}\n(10%, $w$=32)", (x[top], values[top]),
                xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylim(min(values) - 0.8, max(values) + 1.6)
    ax.set_xlabel("warping window $w$ (% of series length)")
    ax.set_ylabel("5-fold CV accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "report_window_cv.png", dpi=DPI)
    plt.close(fig)


def confusion_figure():
    """Fig. 4: share of each true gesture (row) given each predicted label (column)."""
    _, _, _, y_te = load(NAME)
    pred = np.load(RESULTS / "predictions" / f"{NAME}_dtw_tuned.npy")
    labels = np.arange(1, 9)
    share = 100 * confusion_matrix(y_te, pred, labels=labels, normalize="true")

    ramp = LinearSegmentedColormap.from_list("blues", ["#ffffff", BLUE, "#0d366b"])
    fig, ax = plt.subplots(figsize=(COL, 3.1))
    ax.imshow(share, cmap=ramp, vmin=0, vmax=100)
    for i in range(8):
        for j in range(8):
            if share[i, j] >= 0.5:                      # leave near-zero cells blank
                ax.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if share[i, j] > 45 else INK)
    ax.set_xticks(range(8), labels)
    ax.set_yticks(range(8), labels)
    ax.set_xlabel("predicted gesture")
    ax.set_ylabel("true gesture")
    fig.tight_layout()
    fig.savefig(FIGURES / "report_confusion.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    hook_figure()
    toy_figure()
    window_figure()
    confusion_figure()
    print("Saved report_*.png to", FIGURES)
