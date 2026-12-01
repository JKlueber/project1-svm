"""
Shared model code (used for both datasets):
  - baselines (1-NN, nearest class centroid)
  - SVM hyper-parameter tuning with cross-validation
  - final evaluation of the tuned SVMs
"""
import time
import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC


# ----------------------------------------------------------------------
# Helper: fit a model, time it, and collect train/test accuracy
# ----------------------------------------------------------------------
def _fit_and_score(dataset_label, name, clf, X_train, y_train, X_test, y_test, extra=None):
    # only the fit is timed (not the predictions)
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    tr_acc = accuracy_score(y_train, clf.predict(X_train))
    te_preds = clf.predict(X_test)
    te_acc = accuracy_score(y_test, te_preds)

    # one table row per model; overfit gap = train acc - test acc
    row = {
        "Dataset": dataset_label,
        "Model": name,
        "Train_Time_s": round(elapsed, 4),
        "Train_Acc": round(tr_acc, 4),
        "Test_Acc": round(te_acc, 4),
        "Overfit_Gap": round(tr_acc - te_acc, 4),
    }
    if extra:
        row.update(extra)  # e.g. kernel and CV accuracy for the SVMs
    return row, te_preds


# ----------------------------------------------------------------------
# Baselines required by the assignment: 1-NN and Nearest Class Centroid
# ----------------------------------------------------------------------
def evaluate_baselines(dataset_label, X_train, y_train, X_test, y_test):
    baselines = {
        "Nearest Neighbor (1-NN)": KNeighborsClassifier(n_neighbors=1),
        "Nearest Class Centroid": NearestCentroid(),
    }
    rows, models = [], {}
    for name, clf in baselines.items():
        row, preds = _fit_and_score(dataset_label, name, clf, X_train, y_train, X_test, y_test)
        rows.append(row)
        models[name] = (clf, preds)   # keep the fitted model + its test predictions
    return pd.DataFrame(rows), models


# ----------------------------------------------------------------------
# SVM hyper-parameter tuning with k-fold cross-validation
#
#   RBF kernel   K = exp(-||x-xi||^2 / sigma^2)   ->  gamma = 1 / sigma^2
#   Poly kernel  K = (xi^T x + tau)^d             ->  coef0 = tau, degree = d
#   C            = regularisation constant (trade-off margin vs. errors)
# ----------------------------------------------------------------------
def default_grids(X, class_weight=None):
    # Centre of the gamma grid: sklearn's "scale" value 1 / (d * var(X)).
    # Search a log-spaced range around it instead of guessing numbers.
    gamma0 = float(1.0 / (X.shape[1] * X.var()))

    # class_weight can be a single value (None / "balanced") or a list of values to compare.
    # Every value in the list becomes one more option in the grid.
    if isinstance(class_weight, (list, tuple)):
        cw_values = list(class_weight)
    else:
        cw_values = [class_weight]

    return {
        "linear": {
            "C": [1e-3, 1e-2, 1e-1, 1, 10],
            "class_weight": cw_values,
        },
        "rbf": {
            "C": [0.1, 1, 10, 100],
            "gamma": list(gamma0 * np.array([0.1, 0.3, 1, 3, 10])),
            "class_weight": cw_values,
        },
        "poly": {
            "C": [0.1, 1, 10],
            "degree": [2, 3, 4],
            "coef0": [0, 1],
            "gamma": [gamma0],
            "class_weight": cw_values,
        },
    }


def _run_grid(kernel, stage, grid, X, y, folds):
    # Cross-validate every combination in `grid` and return one row per combination.
    gs = GridSearchCV(SVC(kernel=kernel, cache_size=1000), grid, cv=folds, n_jobs=-1)
    gs.fit(X, y)

    res = pd.DataFrame(gs.cv_results_)
    out = pd.DataFrame(list(res["params"]))        # one column per hyper-parameter
    out["mean_cv_acc"] = res["mean_test_score"].values
    out["std_cv_acc"] = res["std_test_score"].values
    out["fit_time_s"] = res["mean_fit_time"].values
    out["params"] = list(res["params"])            # the full dict, used later to refit
    out.insert(0, "stage", stage)
    out.insert(0, "kernel", kernel)
    return out


def _zoom_grid(winner):
    # Fine grid: keep the winner's parameters, but try C and gamma x0.5, x1, x2
    grid = {p: [v] for p, v in winner.items()}
    for p in ("C", "gamma"):
        if p in grid:
            grid[p] = [grid[p][0] * f for f in (0.5, 1, 2)]
    return grid


def tune_svm(X_train, y_train, grids=None, n_tune=5000, cv=3, seed=42, class_weight=None):
    """
    Coarse-to-fine grid search with stratified k-fold CV, run on a stratified
    subsample of the TRAINING set only (the test set is never used here).

    Stage 1 (coarse): full grid per kernel.
    Stage 2 (fine):   zoom around the best C / gamma (x0.5, x1, x2).

    class_weight: None, "balanced", or a list like [None, "balanced"] to let CV decide.

    Returns
      best  : {kernel: best_params_dict}
      cv_df : one row per tried configuration with its CV accuracy
    """
    # Subsample so that CV on e.g. 50 000 CIFAR images stays affordable
    # (if the train set is already small, e.g. DNA, everything is used)
    if len(y_train) > n_tune:
        X_sub, _, y_sub, _ = train_test_split(
            X_train, y_train, train_size=n_tune, stratify=y_train, random_state=seed)
    else:
        X_sub, y_sub = X_train, y_train

    if grids is None:
        grids = default_grids(X_sub, class_weight=class_weight)

    # same folds for every configuration, so the scores are comparable
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)

    frames, best = [], {}
    for kernel, grid in grids.items():
        coarse = _run_grid(kernel, "coarse", grid, X_sub, y_sub, folds)
        winner = coarse.loc[coarse.mean_cv_acc.idxmax(), "params"]
        fine = _run_grid(kernel, "fine", _zoom_grid(winner), X_sub, y_sub, folds)

        both = pd.concat([coarse, fine], ignore_index=True)
        best[kernel] = both.loc[both.mean_cv_acc.idxmax(), "params"]   # best config of this kernel
        frames.append(both)

    return best, pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------
# Final evaluation of the tuned SVMs
# ----------------------------------------------------------------------
def _format_param(k, v):
    # numbers with 3 significant digits, everything else (e.g. "balanced", None) as it is
    if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
        return f"{k}={v:.3g}"
    return f"{k}={v}"


def evaluate_best_svms(dataset_label, best, cv_df, X_train, y_train, X_test, y_test):
    """Refit the best config of each kernel on the FULL training set and test it."""
    rows, models = [], {}
    for kernel, params in best.items():
        clf = SVC(kernel=kernel, cache_size=1000, random_state=42, **params)
        desc = f"SVM ({kernel}, " + ", ".join(_format_param(k, v) for k, v in params.items()) + ")"
        cv_acc = cv_df[cv_df.kernel == kernel].mean_cv_acc.max()   # CV score of the chosen config
        row, preds = _fit_and_score(dataset_label, desc, clf, X_train, y_train, X_test, y_test,
                                    extra={"Kernel": kernel, "CV_Acc": round(cv_acc, 4)})
        rows.append(row)
        models[desc] = (clf, preds)
    return pd.DataFrame(rows), models