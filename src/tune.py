import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from data import DATASETS, load
from dtw import dtw_distance
from knn_dtw import knn_vote

# choose the warping window w and the neighbor count k by cross-validation (CV).
# for each dataset:
#   1. for every window, compute all train-to-train distances once.
#   2. score every (window, k) pair with 5-fold CV on the TRAINING set only.
#   3. run the winning pair on the test set.
# a window of 0 allows no warping, so it is the euclidean baseline.
# its k is chosen the same way, which keeps the comparison fair.

# outputs:
# results/cv_scores.csv = CV accuracy for every (window, k)
# results/results_tuned.csv = test results for the chosen settings
# results/predictions/<run>.npy = test predictions (for confusion matrices)

# usage: python src/tune.py

# Variables:
# RESULTS = the results folder. __file__ is this file, .parent.parent goes up from src/ to the project folder.
# WINDOW_PCTS = the windows to try, as a percent of the series length. None = no window (full dtw).
# KS = the neighbor counts to try. all odd (see knn_vote in knn_dtw.py).
# N_WORKERS = how many processes run at once, one per cpu core.
# cpu_count() can return None, so "or 1" falls back to a single worker.
RESULTS = Path(__file__).resolve().parent.parent / "results"
WINDOW_PCTS = [0, 1, 2, 3, 5, 7, 10, 15, 20, None]
KS = [1, 3, 5, 7, 9]
N_WORKERS = os.cpu_count() or 1


# @njit compiles this function too, so both loops run as machine code (Numba).
@njit(cache=True)
def distance_rows(A, B, window):

    # A, B = two groups of time series, one series per row
    # window = passed straight through to dtw_distance
    # D = the distance grid. D[i, j] is the dtw distance from row i of A to row j of B.
    # this is not the same D as in dtw_distance. that D is the cost grid inside one comparison,
    # this D holds one finished distance per pair of series.

    # Explanation: compare every series in A to every series in B and store each distance in D.

    # np.zeros has the parameter (shape). shape is (rows, columns), so one row per series in A
    # and one column per series in B. every cell gets filled below, so starting at 0 is fine.
    D = np.zeros((len(A), len(B)))

    # loops start at 0 since there is no border here (unlike D in dtw).
    for i in range(len(A)):
        for j in range(len(B)):

            # distance
            # A[i] = row i of A, one full time series. same for B[j].
            D[i, j] = dtw_distance(A[i], B[j], window)

    return D


# same result as distance_rows, but the rows of A are split across processes so every cpu core works at once.
# pool = the ProcessPoolExecutor made in main, the group of worker processes
# A, B, window = same as distance_rows
def distance_matrix(pool, A, B, window):

    # chunks = A cut into smaller groups of rows. each chunk is one job for a worker.
    # parts = the distance grid for each chunk, in the same order as chunks.

    # Explanation: split A into chunks, have the workers run distance_rows on the chunks at the same time,
    # then stack the finished pieces back into one grid.

    # split
    # np.array_split has the parameters (array, number of pieces). unlike np.split, the pieces can be uneven sizes.
    # N_WORKERS * 4 makes 4 chunks per worker, so a worker that finishes early grabs another chunk
    # instead of sitting idle.
    chunks = np.array_split(A, N_WORKERS * 4)

    # run
    # pool.map has the parameters (function, first arguments, second arguments, ...).
    # it calls distance_rows(chunks[0], B, window), distance_rows(chunks[1], B, window), and so on,
    # spread across the workers. B and window are the same for every chunk, so they are repeated once per chunk.
    parts = pool.map(distance_rows, chunks, [B] * len(chunks), [window] * len(chunks))

    # stack
    # pool.map hands back its results one at a time, so list() collects them all first.
    # np.vstack stacks grids on top of each other (vertical stack). the chunks were cut in order and
    # pool.map keeps that order, so stacking them rebuilds the full len(A) by len(B) grid.
    return np.vstack(list(parts))


# D = the train-to-train distance grid for one window
# y = the training labels
# k = how many neighbors get a vote
# folds = the 5 (fit, validation) splits made in main
def cv_accuracy(D, y, k, folds):

    # fit_idx = positions of the training series used as neighbors in this fold
    # val_idx = positions of the training series held out and classified in this fold
    # preds = one predicted label per held out series
    # scores = the accuracy of each fold

    # Explanation: for each fold, pretend the held out series are a test set. classify each one using only
    # the fit series as neighbors, score the fold, and average the scores over all folds.

    scores = []

    for fit_idx, val_idx in folds:

        # predict
        # D[i, fit_idx] = row i of D, but only the columns for the fit series. this is the distance from
        # held out series i to every allowed neighbor. y[fit_idx] keeps their labels in the same order.
        # held out series never vote, so a series can never pick itself as a neighbor (distance 0).
        # [... for i in val_idx] is a list comprehension: the same as a for loop that appends one prediction per i.
        preds = [knn_vote(D[i, fit_idx], y[fit_idx], k) for i in val_idx]

        # accuracy
        # same trick as in knn_dtw: True counts as 1 and False as 0, so the mean is the fraction we got right.
        scores.append(np.mean(preds == y[val_idx]))

    # average over the folds
    return np.mean(scores)


# length = how many points are in each series of this dataset
def window_sizes(length):

    # pct = one window as a percent of the series length
    # w = that window as a number of steps off the diagonal
    # sizes = the windows to try, with repeats removed

    # Explanation: dtw_distance needs the window as a step count, not a percent, so convert each percent.
    # on short series, different percents can round to the same step count
    # (1% and 2% of 24 points both round to 0), so only keep the first of each.

    sizes = []

    for pct in WINDOW_PCTS:

        # convert
        # None stays None (no window). otherwise pct / 100 turns the percent into a fraction,
        # times length gives steps, and round makes it a whole number since steps are whole.
        if pct is None:
            w = None
        else:
            w = round(pct / 100 * length)

        # skip repeats
        if w not in sizes:
            sizes.append(w)

    return sizes


# path = where to save the file
# rows = a list of dicts, one dict per row. every dict has the same keys, and the keys become the column names.
def write_csv(path, rows):

    # Explanation: open the file, write the column names once, then write every row under them.

    # "w" means write, which replaces the file if it already exists.
    # newline="" stops python from adding a blank line between rows on windows.
    with open(path, "w", newline="") as f:

        # csv.DictWriter has the parameters (file, fieldnames). fieldnames is the column order,
        # taken from the keys of the first row.
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():

    # cv_rows = one row per (dataset, window, k), saved to cv_scores.csv
    # test_rows = one row per (dataset, method), saved to results_tuned.csv
    # X_tr, y_tr, X_te, y_te = training series and labels, testing series and labels
    # folds = the 5 (fit, validation) splits of the training set
    # scores = CV accuracy for every (window, k) pair. scores[(w, k)] looks one up.
    # D = the distance grid for the current window
    # best_dtw = the (window, k) pair with the highest CV accuracy, any window allowed
    # best_euclidean = the best (window, k) pair with the window locked at 0 (no warping)

    # Explanation: for each dataset, score every (window, k) pair on the training set only,
    # pick the best one, and only then touch the test set. the test set is used once per method,
    # so the test accuracy is an honest estimate.

    # parents=True also makes results/ if it is missing. exist_ok=True means no error if the folder is already there.
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    cv_rows = []
    test_rows = []

    # pool = the group of worker processes. "with" shuts them all down when the block ends.
    # making the pool once here, instead of inside distance_matrix, means the workers only start up once.
    with ProcessPoolExecutor(N_WORKERS) as pool:
        for name in DATASETS:
            X_tr, y_tr, X_te, y_te = load(name)

            # folds
            # StratifiedKFold has the parameters (n_splits, shuffle, random_state).
            # stratified = every fold keeps the same mix of classes as the full training set.
            # shuffle=True mixes the order first, random_state=0 makes that shuffle the same every run.
            # same folds as baseline_euclidean.py, so both scripts are scored on the same splits.
            # cv.split hands back the folds one at a time, so list() saves them and every window reuses the same 5.
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            folds = list(cv.split(X_tr, y_tr))

            scores = {}

            # X_tr.shape[1] = number of columns = the length of each series.
            for w in window_sizes(X_tr.shape[1]):

                # distances
                # the expensive part, done once per window. every k below reuses this same grid,
                # since changing k only changes how many neighbors vote, not the distances.
                D = distance_matrix(pool, X_tr, X_tr, w)

                # score every k
                # dict(...) builds one csv row. each name= becomes a column.
                # "full" is how no window (None) is written in the csv.
                for k in KS:
                    scores[(w, k)] = cv_accuracy(D, y_tr, k, folds)
                    cv_rows.append(dict(dataset=name, window="full" if w is None else w,
                                        k=k, cv_accuracy=round(scores[(w, k)], 4)))

                # progress
                # max with key= returns the k whose CV accuracy is highest for this window.
                best_k = max(KS, key=lambda k: scores[(w, k)])
                print(f"{name}  w={str(w):5s} best k={best_k}  "
                      f"CV acc {scores[(w, best_k)]:.4f}", flush=True)

            # pick
            # max(scores, key=scores.get) checks every (window, k) pair and returns the one with the highest CV accuracy.
            # ties go to the first pair listed: smallest window, then smallest k.
            # best_euclidean does the same but only looks at window 0.
            best_dtw = max(scores, key=scores.get)
            best_euclidean = (0, max(KS, key=lambda k: scores[(0, k)]))

            # test
            # each method runs with its own (window, k) pair. now every training series is a possible neighbor.
            for method, (w, k) in [("euclidean_tuned", best_euclidean),
                                   ("dtw_tuned", best_dtw)]:

                # start the timer
                # time.perf_counter is a stopwatch. subtracting two readings gives the seconds in between.
                t0 = time.perf_counter()

                # distances + predict
                # D is now test-to-train: one row per test series, one column per training series.
                # each row is everything knn_vote needs for one test series.
                D = distance_matrix(pool, X_te, X_tr, w)
                pred = np.array([knn_vote(row, y_tr, k) for row in D])
                wall = time.perf_counter() - t0

                # score
                # acc = the fraction of test series we got right (same trick as in knn_dtw).
                # f1_score with average="macro" scores each class on its own and then averages them evenly,
                # so a small class counts as much as a big one. accuracy alone can look good just by getting the big class right.
                acc = np.mean(pred == y_te)
                f1 = f1_score(y_te, pred, average="macro")

                # save
                # round(x, 4) keeps 4 decimal places in the csv.
                test_rows.append(dict(dataset=name, method=method,
                                      window="full" if w is None else w, k=k,
                                      cv_accuracy=round(scores[(w, k)], 4),
                                      test_accuracy=round(acc, 4),
                                      test_macro_f1=round(f1, 4),
                                      test_wall_seconds=round(wall, 1)))

                # np.save has the parameters (path, array). .npy is numpy's own file format, read back with np.load.
                np.save(RESULTS / "predictions" / f"{name}_{method}.npy", pred)
                print(f"TEST {name}  {method:15s} w={w} k={k}  "
                      f"acc {acc:.4f}  F1 {f1:.4f}", flush=True)

    # write both csv files once every dataset is done.
    write_csv(RESULTS / "cv_scores.csv", cv_rows)
    write_csv(RESULTS / "results_tuned.csv", test_rows)


# this block only runs when the file is run directly.
# ProcessPoolExecutor needs this guard: on mac and windows each worker re-imports this file,
# and without the guard every worker would start main() all over again.
if __name__ == "__main__":
    main()
