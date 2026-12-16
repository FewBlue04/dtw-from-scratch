"""First 1-NN results: Euclidean vs. DTW (full window and Sakoe-Chiba windows).

Runs on both datasets with their fixed UCR train/test splits. Windows here are
fixed percentages of the series length, not tuned (tune.py picks the window by
cross-validation). For speed, the test set is split into chunks that run in
parallel processes, each calling predict_1nn from knn_dtw.py unchanged.

Outputs:
    results/results_1nn.csv            accuracy, macro-F1, ms per query
    results/predictions/<run>.npy      test-set predictions (for confusion matrices)

Usage:
    python src/run_experiments.py
"""

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from data import DATASETS, load
from knn_dtw import predict_1nn

RESULTS = Path(__file__).resolve().parent.parent / "results"
WINDOW_PCTS = [None, 10, 5]          # None = full (unconstrained) DTW
N_WORKERS = os.cpu_count() or 1


def predict_1nn_euclidean(X_tr, y_tr, X_te):
    """Same 1-NN rule, Euclidean distance (vectorized with NumPy)."""
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, for all test/train pairs at once
    d2 = (X_te ** 2).sum(1)[:, None] + (X_tr ** 2).sum(1)[None, :] - 2 * X_te @ X_tr.T
    return y_tr[np.argmin(d2, axis=1)]


def _chunk(args):
    """Worker: run DTW 1-NN on one chunk of the test set and time it."""
    X_tr, y_tr, X_chunk, window = args
    t0 = time.perf_counter()
    pred = predict_1nn(X_tr, y_tr, X_chunk, window)
    return pred, time.perf_counter() - t0


def predict_1nn_dtw_parallel(pool, X_tr, y_tr, X_te, window):
    chunks = np.array_split(X_te, N_WORKERS)
    out = list(pool.map(_chunk, [(X_tr, y_tr, c, window) for c in chunks]))
    preds = np.concatenate([p for p, _ in out])
    cpu_seconds = sum(s for _, s in out)       # total compute time across workers
    return preds, cpu_seconds


def main():
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    rows = []

    # warm up: compile (or load cached) Numba code in each worker before timing
    with ProcessPoolExecutor(N_WORKERS) as pool:
        X_tr, y_tr, X_te, _ = load("ItalyPowerDemand")
        list(pool.map(_chunk, [(X_tr, y_tr, X_te[:2], w) for w in [None, 1] * N_WORKERS]))

        for name in DATASETS:
            X_tr, y_tr, X_te, y_te = load(name)
            L = X_tr.shape[1]

            runs = [("euclidean", None)]
            for pct in WINDOW_PCTS:
                runs.append(("dtw_full" if pct is None else f"dtw_w{pct}pct",
                             None if pct is None else max(1, round(pct / 100 * L))))

            for label, window in runs:
                t0 = time.perf_counter()
                if label == "euclidean":
                    pred = predict_1nn_euclidean(X_tr, y_tr, X_te)
                    cpu = time.perf_counter() - t0
                else:
                    pred, cpu = predict_1nn_dtw_parallel(pool, X_tr, y_tr, X_te, window)
                wall = time.perf_counter() - t0

                acc = np.mean(pred == y_te)
                f1 = f1_score(y_te, pred, average="macro")
                row = dict(dataset=name, method=label,
                           window=("" if window is None else window),
                           accuracy=round(acc, 4), error=round(1 - acc, 4),
                           macro_f1=round(f1, 4),
                           ms_per_query=round(1000 * cpu / len(X_te), 3),
                           wall_seconds=round(wall, 1))
                rows.append(row)
                np.save(RESULTS / "predictions" / f"{name}_{label}.npy", pred)
                print(f"{name:22s} {label:12s} w={str(window):5s} "
                      f"acc {acc:.4f}  F1 {f1:.4f}  "
                      f"{row['ms_per_query']:8.3f} ms/query  ({wall:.0f}s wall)",
                      flush=True)

    with open(RESULTS / "results_1nn.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {RESULTS / 'results_1nn.csv'}")


if __name__ == "__main__":
    main()
