"""Baseline from class: k-NN with Euclidean distance.

Uses each dataset's fixed UCR train/test split. Reports 1-NN test accuracy
(the number the UCR archive publishes, so we can check our pipeline) and
also k chosen by 5-fold cross-validation on the training set only.

Usage:
    python src/baseline_euclidean.py
"""

import time

from sklearn.metrics import accuracy_score, f1_score  # type: ignore[import-untyped]
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from data import DATASETS, load


def evaluate(clf, X_te, y_te):
    t0 = time.perf_counter()
    pred = clf.predict(X_te)
    ms_per_query = 1000 * (time.perf_counter() - t0) / len(X_te)
    return (accuracy_score(y_te, pred),
            f1_score(y_te, pred, average="macro"),
            ms_per_query)


for name in DATASETS:
    X_tr, y_tr, X_te, y_te = load(name)

    # 1-NN: directly comparable to the UCR archive's published ED baseline.
    one_nn = KNeighborsClassifier(n_neighbors=1).fit(X_tr, y_tr)
    acc, f1, ms = evaluate(one_nn, X_te, y_te)
    print(f"{name}  1-NN ED : acc {acc:.4f} (error {1 - acc:.4f}), "
          f"macro-F1 {f1:.4f}, {ms:.3f} ms/query")

    # Tuned k: chosen by cross-validation on the TRAINING set only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    search = GridSearchCV(KNeighborsClassifier(),
                          {"n_neighbors": [1, 3, 5, 7, 9]}, cv=cv)
    search.fit(X_tr, y_tr)
    acc, f1, ms = evaluate(search.best_estimator_, X_te, y_te)
    print(f"{name}  k-NN ED : best k={search.best_params_['n_neighbors']} "
          f"(CV acc {search.best_score_:.4f}), test acc {acc:.4f}, "
          f"macro-F1 {f1:.4f}")
