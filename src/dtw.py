import numpy as np
import math as math
from numba import njit

# from scratch Dynamic Time Warping distance.

# a = the first time series a 1-dimension NumPy Array
# b = the second time series. also a 1-dimension NumPy Array
# window = the sakoe-chiba radius, this is the measure of steps off the diagonal a match may drift
# default window should be none meaning no limit.


# @njit compiles this function to machine code the first time it is called
# (Numba). The algorithm is unchanged; the loops just run ~100x faster.
@njit(cache=True)
def dtw_distance(a, b, window=None):

    # n, m will be the length of a and length of b respectively
    # ai, bj the i-th point of a and the jth point of b
    # D is the grid (cost matrix), with n+1 rows and m+1 columns.
    # D(i,j) this is the cheapest total cost to match the first i points of a with the first j points of b
    # w = window: how far from the diagonal a match may drift.

    # Equation:
    # D(i,j) = (ai - bj)^2 + min(D(i-1,j), D(i,j-1), D(i-1,j-1))
    # (ai-bj)^2 is the local cost of matching the two points ai and bj.
    # min(D(i-1, j), D(i, j-1), D(i-1, j-1)) is the cheapest cost of the neighbor cell we arrive from (above, left, or diagonal).

    # Explanation: Cost to be here = how bad this match is + the cheapest path that got you here.

    n = len(a)
    m = len(b)

    if window is None:
        window = max(n, m)

    # storing the grid in variable D.
    # np.full has the parameters (shape, value).
    # this is a numpy function that creates a new array of n+1 rows and m+1 columns
    # the +1 is accounting for the border
    # np.inf sets every value in the grid to infinity. this way min will never choose that cell
    D = np.full((n + 1, m + 1), np.inf)

    D[0, 0] = 0.0

    for i in range(1, n + 1):

        # window change:
        # before, j looped over every column (range(1, m + 1)) and used
        # "if abs(i - j) > window: continue" to skip cells outside the window.
        # that still visited every cell in the grid, so a 5% window was only ~3x faster than no window.
        # now j only loops over the columns inside the window for row i, so skipped cells are never visited.
        # j_start = earliest column in the window (i - window), but never less than 1 (column 0 is the border)
        # j_end = latest column in the window (i + window), but never more than m (the last column)
        # range stops one before its end, so we use j_end + 1 to include j_end.
        # the abs(i - j) check isn't needed anymore since every j in this range is inside the window.
        j_start = max(1, i - window)
        j_end = min(m, i + window)

        for j in range(j_start, j_end + 1):

            # cost
            point1 = a[i - 1]
            point2 = b[j - 1]
            difference = point1 - point2
            cost = difference ** 2

            # best
            above = D[i - 1, j]
            left = D[i, j - 1]
            diagonal = D[i - 1, j - 1]

            best = min(above, left, diagonal)

            D[i, j] = cost + best

    return math.sqrt(D[n, m])


# hand-checkable tests. this block only runs when the file is run directly,
# not when another file (like verify_dtw.py) imports dtw_distance.
if __name__ == "__main__":
    # a's first 0 matches both of b's zeros, then everything lines up -> 0.0
    print(dtw_distance(np.array([0, 1, 2]), np.array([0, 0, 1, 2])))   # expect 0.0
    # only path is the diagonal: (0-0)^2 + (1-2)^2 = 1 -> sqrt(1) = 1.0
    print(dtw_distance(np.array([0, 1]), np.array([0, 2])))            # expect 1.0
