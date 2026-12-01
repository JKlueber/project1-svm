# SVMs on CIFAR-10 and DNA

Assignment 1 of *Computational Intelligence – Statistical Learning*: SVM classification with linear, polynomial and RBF kernels on two datasets, compared with Nearest Neighbor (1-NN) and Nearest Class Centroid.

- **Group A:** CIFAR-10 (10 classes, 50 000 train / 10 000 test images)
- **Group B:** DNA splice junctions from LIBSVM (3 imbalanced classes, 180 binary features, 70/30 random split)

## Method

1. **Preprocessing:** standardize, then PCA keeping more than 90% of the variance (fitted on the train set only). This gives 103 components for CIFAR-10 and 117 for DNA.
2. **Tuning:** stratified 3-fold cross-validation with a coarse grid, then a finer grid around the best point, over `C`, `gamma` (RBF), `degree` and `coef0` (poly). The `gamma` grid is centred on `1/(d * var(X))`. CIFAR-10 is tuned on a 5000-sample subset.
3. **Class weights (DNA):** `class_weight=None` vs. `"balanced"` is part of the grid, so CV decides whether weights help.
4. **Final model:** the best config of each kernel is refitted on the full train set and evaluated once on the test set. The best SVM is picked by CV accuracy, not test accuracy.

## Results (test accuracy)

| Model | CIFAR-10 | DNA |
|---|---|---|
| SVM RBF | **0.558** | **0.928** |
| SVM poly | 0.552 | 0.925 |
| SVM linear | 0.411 | 0.915 |
| Nearest Class Centroid | 0.281 | 0.862 |
| 1-NN | 0.386 | 0.668 |

On DNA the class weights change the result only marginally (one test sample out of 600 for the RBF SVM).

## Files

| File | Content |
|---|---|
| `project1.ipynb` | Experiments, tables and plots for both datasets |
| `loader.py` | Loading of CIFAR-10 and DNA |
| `preprocess.py` | `standardize_pca` |
| `metadata.py` | Dataset summary and class-count plot |
| `models.py` | Baselines, `tune_svm` (CV grid search), `evaluate_best_svms` |
| `requirements.txt` | Package versions |

Code that works for both datasets is in the `.py` files; dataset-specific code and plots are in the notebook.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the data in `data/` (this folder is git-ignored):

- **CIFAR-10:** in torchvision format. `load_cifar10` does not download it, so download it once, e.g. `CIFAR10(root="data", download=True)`.
- **DNA:** the file `dna.scale` from the [LIBSVM multiclass datasets](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#dna).

Then open `project1.ipynb`.

**Note:** the notebook loads the slow tuning/refit results from `data/results/*.joblib`, which are not in the repo. To recompute them, uncomment the `tune_svm(...)` and `evaluate_best_svms(...)` lines (and the `joblib.dump` cell) in each section, and comment out the `joblib.load` lines. On CIFAR-10 each SVM refit on the full train set takes about 4 minutes. DNA runs in seconds.
