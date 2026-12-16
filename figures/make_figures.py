"""Make the slide figures from the saved results (run tune.py first).

Outputs (written next to this script, in figures/):
    uwave_window_cv.png     CV accuracy against window size
    uwave_confusion.png     test confusion matrix, tuned DTW
    example_series.png      slide example: the three series
    example_matching.png    slide example: warped matching
    euclid_pairs.png        slide example: Euclidean step-by-step
    window_band.png         the warping window on a grid

Usage:
    python figures/make_figures.py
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

RESULTS = Path(__file__).resolve().parent.parent / "results"   # CSVs and predictions
FIGURES = Path(__file__).resolve().parent                       # PNGs go next to this script
NAME = "UWaveGestureLibraryX"
LENGTH = 315                      # time steps per UWave series
BLUE = "#2a78d6"
INK = "#222222"
plt.rcParams.update({"font.size": 15, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})


def window_chart():
    """Best CV accuracy (over k) at each window size."""
    best = {}                                    # window -> accuracy, in file order
    with open(RESULTS / "cv_scores.csv") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == NAME:
                acc = 100 * float(row["cv_accuracy"])
                best[row["window"]] = max(acc, best.get(row["window"], 0))

    labels = ["no\nlimit" if w == "full" else f"{round(100 * int(w) / LENGTH)}%"
              for w in best]
    values = list(best.values())
    x = np.arange(len(values))
    top = int(np.argmax(values))

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.plot(x, values, color=BLUE, linewidth=2.5, marker="o", markersize=9)
    for i in (0, top, len(values) - 1):          # label only the three that matter
        ax.annotate(f"{values[i]:.1f}%", (x[i], values[i]), xytext=(0, 12),
                    textcoords="offset points", ha="center")
    ax.set_xticks(x, labels)
    ax.set_ylim(min(values) - 1, max(values) + 1.5)
    ax.set_xlabel("Warping window (share of series length)")
    ax.set_ylabel("Cross-validation accuracy (%)")
    ax.set_title("UWave: some warping helps, too much hurts", loc="left", pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "uwave_window_cv.png", dpi=200)


def confusion_chart():
    """Share of each true gesture (row) given each predicted label (column)."""
    _, _, _, y_te = load(NAME)
    pred = np.load(RESULTS / "predictions" / f"{NAME}_dtw_tuned.npy")
    labels = np.arange(1, 9)
    share = 100 * confusion_matrix(y_te, pred, labels=labels, normalize="true")

    ramp = LinearSegmentedColormap.from_list("blues", ["#ffffff", BLUE, "#0d366b"])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(share, cmap=ramp, vmin=0, vmax=100)
    for i in range(8):
        for j in range(8):
            if share[i, j] >= 0.5:
                ax.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center",
                        color="white" if share[i, j] > 45 else INK)
    ax.set_xticks(range(8), labels)
    ax.set_yticks(range(8), labels)
    ax.set_xlabel("Predicted gesture")
    ax.set_ylabel("True gesture")
    ax.set_title("UWave test set, tuned DTW (% of each row)", loc="left", pad=14)
    fig.tight_layout()
    fig.savefig(FIGURES / "uwave_confusion.png", dpi=200)

    # print per-gesture accuracy next to Euclidean, for the talking points
    base = np.load(RESULTS / "predictions" / f"{NAME}_euclidean_tuned.npy")
    print("gesture  euclidean  dtw")
    for g in labels:
        mask = y_te == g
        print(f"{g:7d}  {100 * np.mean(base[mask] == g):8.1f}%  "
              f"{100 * np.mean(pred[mask] == g):.1f}%")


# The small teaching example used on the slides
Q = [1, 3, 1, 1]
FLICK = [1, 1, 3, 1]
NUDGE = [1, 2, 2, 1]
ORANGE = "#c2703d"
PURPLE = "#7b3fa0"                  # Flick (blue is kept for grid neighbors)


def example_series():
    """Three small line plots: the new recording and the two stored gestures."""
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.5), sharey=True)
    for ax, (title, series, color) in zip(axes, [("New: Q", Q, INK),
                                                 ("Flick", FLICK, PURPLE),
                                                 ("Nudge", NUDGE, ORANGE)]):
        ax.plot(range(1, 5), series, color=color, linewidth=3, marker="o", markersize=10)
        ax.set_title(title, fontsize=20, color=color)
        ax.set_xticks(range(1, 5))
        ax.set_yticks([1, 2, 3])
        ax.set_ylim(0.6, 3.4)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "example_series.png", dpi=200)


def example_matching():
    """Q above Flick, joined along the warping path from the grid."""
    path = [(0, 0), (0, 1), (1, 2), (2, 3), (3, 3)]     # (index in Q, index in Flick)
    offset = -3.0                                       # draw Flick below Q
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, j in path:
        ax.plot([i + 1, j + 1], [Q[i], FLICK[j] + offset], color="#4b5563",
                linestyle=(0, (4, 3)), linewidth=3, zorder=1)
    ax.plot(range(1, 5), Q, color=INK, linewidth=3.5, marker="o", markersize=13)
    ax.plot(range(1, 5), [v + offset for v in FLICK], color=PURPLE, linewidth=3.5,
            marker="o", markersize=13)
    ax.text(0.6, Q[0], "Q", ha="right", va="center", fontsize=22, weight="bold")
    ax.text(0.6, FLICK[0] + offset, "Flick", ha="right", va="center",
            fontsize=22, color=PURPLE, weight="bold")
    ax.text(2.05, -0.2, "peak meets peak", ha="center", fontsize=16, color="#4b5563",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=3)
    ax.set_xlim(-0.2, 4.3)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "example_matching.png", dpi=200)


def euclid_pairs():
    """Slide 4: Euclidean pairs step i with step i; label each squared difference."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, (name, other, color) in zip(axes, [("Flick", FLICK, PURPLE), ("Nudge", NUDGE, ORANGE)]):
        sq = [(q - o) ** 2 for q, o in zip(Q, other)]
        for t, (q, o, s) in enumerate(zip(Q, other, sq), start=1):
            ax.plot([t, t], [q, o], color="#4b5563", linestyle=(0, (4, 3)), linewidth=2.5, zorder=1)
            ax.text(t + 0.16, (q + o) / 2, f"{s}", fontsize=17, weight="bold", va="center",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=3)
        ax.plot(range(1, 5), Q, color=INK, linewidth=3, marker="o", markersize=11, label="Q")
        ax.plot(range(1, 5), other, color=color, linewidth=3, marker="s", markersize=10, label=name)
        ax.set_title(f"Q vs {name}: {' + '.join(map(str, sq))} = {sum(sq)}", fontsize=18, pad=10)
        ax.set_xticks(range(1, 5))
        ax.set_xlabel("time step i", fontsize=15)
        ax.set_yticks([1, 2, 3])
        ax.set_ylim(0.5, 3.5)
        ax.set_xlim(0.6, 4.5)
        ax.legend(loc="upper right", fontsize=14, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("value", fontsize=15)
    fig.tight_layout()
    fig.savefig(FIGURES / "euclid_pairs.png", dpi=200)


def window_band(size=12, w=2):
    """A DTW grid with the cells inside the warping window shaded."""
    i, j = np.indices((size, size))
    inside = (np.abs(i - j) <= w).astype(float)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(inside, cmap=LinearSegmentedColormap.from_list("band", ["#f3f4f6", "#86b6ef"]),
              vmin=0, vmax=1)
    ax.plot([0, size - 1], [0, size - 1], color="#0d366b", linewidth=2, linestyle="--")
    ax.set_xticks(np.arange(-0.5, size), minor=True)
    ax.set_yticks(np.arange(-0.5, size), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax.spines[:].set_visible(False)
    ax.set_title(f"Window w = {w}: only shaded cells are filled", fontsize=14, pad=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "window_band.png", dpi=200)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    window_chart()
    confusion_chart()
    example_series()
    example_matching()
    euclid_pairs()
    window_band()
