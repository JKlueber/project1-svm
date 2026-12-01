"""Dataset loading (returns flat numpy arrays ready for standardize + PCA)."""
import os
import numpy as np

from torchvision.datasets import CIFAR10
from libsvm.svmutil import svm_read_problem
from sklearn.model_selection import train_test_split


def _to_flat_float(images):
    # (N, 32, 32, 3) uint8 images -> (N, 3072) float32 vectors with values in [0, 1]
    images = np.asarray(images)
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def load_cifar10(data_dir="./data"):
    # CIFAR-10 already has an official train/test split (50 000 / 10 000)
    tr = CIFAR10(root=data_dir, train=True)
    te = CIFAR10(root=data_dir, train=False)

    labels = list(tr.classes)        # class names, index = label
    shape = tr.data.shape[1:]        # (32, 32, 3), needed later to plot the flat vectors as images

    X_train, y_train = _to_flat_float(tr.data), np.asarray(tr.targets, dtype=np.int64)
    X_test, y_test = _to_flat_float(te.data), np.asarray(te.targets, dtype=np.int64)

    return X_train, y_train, X_test, y_test, labels, shape


def load_dna(data_dir="./data"):
    # LIBSVM file format -> sparse matrix; DNA has only 180 binary features, so make it dense
    # (StandardScaler / PCA below need a dense array)
    y, X = svm_read_problem(os.path.join(data_dir, "dna.scale"), return_scipy=True)
    y = np.asarray(y)
    X = X.toarray()

    labels = np.unique(y).tolist()   # class labels (1, 2, 3)

    # no official test file is used, so split randomly: 70% train / 30% test (fixed seed)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    return X_train, y_train, X_test, y_test, labels