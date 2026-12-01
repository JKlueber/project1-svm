"""Preprocessing shared by both datasets: standardization + PCA."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def standardize_pca(X_train, X_test, var=0.90, seed=42):
    # Fit scaler and PCA on the TRAINING data only, then apply to the test data
    scaler = StandardScaler()                    # every feature -> mean 0, std 1
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)

    # n_components=0.90 (a float < 1) means: keep the smallest number of components
    # that explains more than 90% of the variance
    pca = PCA(n_components=var, svd_solver="full", random_state=seed)
    X_train_pca = pca.fit_transform(X_train_std)
    X_test_pca = pca.transform(X_test_std)

    # the fitted scaler / pca are returned too, e.g. to reconstruct images from the PCA features
    return {
        "scaler": scaler,
        "pca": pca,
        "X_train_std": X_train_std,
        "X_test_std": X_test_std,
        "X_train_pca": X_train_pca,
        "X_test_pca": X_test_pca,
        "n_components": int(pca.n_components_),
        "cum_var": float(np.sum(pca.explained_variance_ratio_)),
    }