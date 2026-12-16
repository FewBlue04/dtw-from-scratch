import numpy as np
from numba import njit

from data import load
from dtw import dtw_distance

# 1-nearest-neighbor (1-NN) classifier using my from scratch DTW distance.
# this is the same k-NN from class. the only change is the distance:
# euclidean is swapped for dtw_distance, everything else stays the same.

# Variables:
# X_train, y_train = training series and labels
# X_test, y_test = testing series and labels (y_test is only used for accuracy, not passed in here)
# window = passed straight through to dtw_distance
# predictions = one predicted label per test series
# best_dist = smallest distance found so far for current test series
# best_label = the label of that closest training series


# @njit compiles this function too, so both loops run as machine code (Numba).
@njit(cache=True)
def predict_1nn(X_train, y_train, X_test, window=None):

    # Explanation: to classify one test series, measure its dtw distance to every training series,
    # find the closest one (its nearest neighbor), and copy that series' label as the prediction.

    # n_test, n_train = how many test and training series there are.
    # each row of X_test / X_train is one time series, so len() gives the number of rows.
    n_test = len(X_test)
    n_train = len(X_train)

    # predictions = one slot per test series, filled in as we go.
    # np.zeros has the parameters (size, dtype). labels are whole numbers so dtype is np.int64.
    # numba needs to know the type up front, which is why we don't use a python list.
    predictions = np.zeros(n_test, dtype=np.int64)

    # loop over each test series. starts at 0 since there is no border here (unlike D in dtw).
    for t in range(n_test):

        # reset "best so far" for every test series.
        # best_dist starts at infinity so the first real distance always beats it (same trick as the border in D).
        # best_label starts at -1 as a placeholder. no real label is -1, and numba needs
        # best_label to always be an integer, so we can't use None here.
        best_dist = np.inf
        best_label = -1

        # loop over each training series and compare it to this test series.
        for r in range(n_train):

            # distance
            # X_test[t] = row t of X_test, one full time series. same for X_train[r].
            d = dtw_distance(X_test[t], X_train[r], window)

            # closer neighbor?
            # if this training series is closer than the best so far,
            # remember both the new distance and that series' label.
            if d < best_dist:
                best_dist = d
                best_label = y_train[r]

        # after checking every training series, best_label is the nearest neighbor's label.
        # this is outside the inner loop so it saves once per test series.
        predictions[t] = best_label

    return predictions

# k-nearest-neighbor (k-NN) vote. this is what lets k be more than 1.
# instead of copying the label of the one closest series, the k closest series each get one vote
# and the label with the most votes wins. with k = 1 this gives the same answer as predict_1nn.

# distances = the distance from ONE test series to every training series. a 1-dimension NumPy Array
# y_train = the training labels, in the same order as distances
# k = how many neighbors get a vote
# k is odd so two classes can never tie. with three or more classes a tie can still happen (see winner below).
def knn_vote(distances, y_train, k):

    # nearest = the positions of the k smallest distances (the k nearest neighbors)
    # labels = the label of each of those k neighbors
    # counts = how many votes each label got. counts[c] is the number of votes for label c

    # Explanation: find the k closest training series, let each one vote for its own label,
    # and return the label with the most votes.

    # nearest
    # np.argsort has the parameter (array). it returns the positions that would sort the array, smallest first.
    # we use argsort and not sort because sort returns the distances themselves and loses track of
    # which training series each distance came from.
    # [:k] keeps only the first k positions, which are the k smallest distances.
    nearest = np.argsort(distances)[:k]

    # labels
    # distances and y_train are in the same order, so a position in nearest also points at the right label.
    # y_train[nearest] grabs the label at every position in nearest at once.
    labels = y_train[nearest]

    # votes
    # np.bincount has the parameter (array). it counts how many times each whole number shows up.
    # counts has one slot per label (0, 1, 2, ...), so counts[c] is how many of the k neighbors have label c.
    # this only works because labels are whole numbers starting at 0 (same reason no real label is -1 above).
    counts = np.bincount(labels)

    # winner
    # np.argmax has the parameter (array). it returns the position of the largest value.
    # the position in counts is the label, so this is the label with the most votes.
    # if two labels tie, argmax returns the first one it finds, so the smaller label wins.
    return np.argmax(counts)

# small test first: ItalyPowerDemand runs in under a second.
# euclidean 1-NN got 95.5% here, so dtw should land somewhere in the 90s.
if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te = load("ItalyPowerDemand")

    predictions = predict_1nn(X_tr, y_tr, X_te)

    # accuracy
    # predictions == y_te gives an array of True/False (one per test series).
    # the mean treats True as 1 and False as 0, so it's the fraction we got right.
    accuracy = np.mean(predictions == y_te)

    print("ItalyPowerDemand 1-NN DTW (no window) accuracy:", accuracy)
