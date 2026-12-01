"""Small helpers to summarize a dataset (sizes, value range, class counts) and plot the class balance."""
import numpy as np
import matplotlib.pyplot as plt


def dataset_metadata(name, X_tr, y_tr, X_te, y_te, class_names=None):
    n_tr, n_feat = X_tr.shape
    n_te = X_te.shape[0]

    # value range of the features and number of train samples per class
    f_min = float(X_tr.min())
    f_max = float(X_tr.max())
    classes, counts = np.unique(y_tr, return_counts=True)

    return {
        "name": name,
        "train_samples": n_tr,
        "test_samples": n_te,
        "features": n_feat,
        "min_val": f_min,
        "max_val": f_max,
        "classes": classes,
        "train_counts": counts,
        "class_names": class_names,
    }


def print_metadata_table(meta):
    print(
        f"[{meta['name']}] train={meta['train_samples']}, test={meta['test_samples']}, "
        f"value_range=[{meta['min_val']:.3g}, {meta['max_val']:.3g}], "
        f"unique_train_classes={len(meta['classes'])}"
    )


def plot_dataset_metadata(meta, log_scale=False):
    # Bar chart of the train samples per class (shows whether the classes are balanced)
    fig, ax = plt.subplots(figsize=(8, 5))

    # bar labels: the i-th class name if given, otherwise the label value itself
    class_names = meta.get("class_names")
    labels = [
        str(class_names[idx]) if class_names is not None and idx < len(class_names) else str(c)
        for idx, c in enumerate(meta["classes"])
    ]

    ax.bar(labels, meta["train_counts"])
    ax.set_title(f"{meta['name']} (n_tr={meta['train_samples']}, d={meta['features']})")
    ax.set_ylabel("Train Sample Count")
    ax.tick_params(axis="x", rotation=45)
    if log_scale:                    
        ax.set_yscale("log")

    plt.tight_layout()
    plt.show()