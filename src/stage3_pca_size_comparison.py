"""
Stage 3 (Extra Check): Compare PCA sizes 128, 256, and 512 across ALL 6 algorithms.

What this script does:
1. Loads ONLY the training data (X_train, y_train). Test photos are NEVER loaded.
2. Uses the exact same 5 stratified folds (random_state=42) as Stage 3.
3. For every combination of:
     - PCA size: 128, 256, 512 components
     - Algorithm: Logistic Regression, SVM, KNN, Naive Bayes, Decision Tree, Random Forest
   puts StandardScaler and PCA INSIDE a scikit-learn Pipeline so scaling and PCA
   are fitted only on each fold's training part (no leakage).
4. Uses each algorithm's winning non-PCA settings from Stage 3 (note: SVM uses
   probability=False here purely for speed; predictions are from the same linear SVM).
5. Prints and saves a clean table and chart comparing accuracy, spread, macro F1,
   and 5-fold fit time.
"""

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = PROJECT_ROOT / "features"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_FOLDS = 5
PCA_SIZES = [128, 256, 512]


def get_algorithms():
    """Return all 6 algorithms using their best non-PCA settings from Stage 3."""
    return [
        ("Logistic Regression", LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE)),
        ("SVM (linear, C=1.0)", SVC(kernel="linear", C=1.0, probability=False, random_state=RANDOM_STATE)),
        ("KNN (k=5, distance)", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ("Naive Bayes", GaussianNB(var_smoothing=1e-5)),
        ("Decision Tree (d=25)", DecisionTreeClassifier(max_depth=25, min_samples_split=2, random_state=RANDOM_STATE)),
        ("Random Forest (400)", RandomForestClassifier(n_estimators=400, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1)),
    ]


def compute_fold_variance(X_train, y_train, skf, pca_sizes):
    """Precompute average explained variance % per PCA size across the 5 train folds."""
    var_map = {k: [] for k in pca_sizes}
    for train_idx, _ in skf.split(X_train, y_train):
        Xs = StandardScaler().fit_transform(X_train[train_idx])
        pca = PCA(n_components=max(pca_sizes), random_state=RANDOM_STATE).fit(Xs)
        cumsum = np.cumsum(pca.explained_variance_ratio_)
        for k in pca_sizes:
            var_map[k].append(float(cumsum[k - 1]))
    return {k: float(np.mean(v)) for k, v in var_map.items()}


def save_chart(df, save_path):
    """Save a simple line chart showing CV accuracy vs PCA size for all 6 algorithms."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for algo_name, grp in df.groupby("algorithm", sort=False):
        grp = grp.sort_values("pca_components")
        ax.plot(
            grp["pca_components"],
            grp["mean_cv_accuracy"] * 100.0,
            marker="o",
            linewidth=2,
            label=algo_name,
        )

    ax.set_xticks(PCA_SIZES)
    ax.set_xlabel("Number of PCA Components", fontsize=11)
    ax.set_ylabel("5-Fold CV Mean Accuracy (%)", fontsize=11)
    ax.set_title("Effect of PCA Size (128, 256, 512) — Training Data Only", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved PCA comparison chart to: {save_path}")


def main():
    # Load training data ONLY (test set is never loaded!)
    X_train = np.load(FEATURES_DIR / "X_train.npy")
    y_train = np.load(FEATURES_DIR / "y_train.npy")
    print(f"Loaded training data only: X_train={X_train.shape}, y_train={y_train.shape}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Check how much variance each PCA size keeps (average across the 5 train folds)
    var_explained = compute_fold_variance(X_train, y_train, skf, PCA_SIZES)
    print("\nAverage variance explained across the 5 training folds:")
    for k in PCA_SIZES:
        print(f"  PCA {k:3d}: {var_explained[k] * 100:.2f}%")
    print()

    # Pre-split indices once so all algorithms share the exact same 5 folds
    rows = []
    for algo_name, clf in get_algorithms():
        for k in PCA_SIZES:
            print(f"Running {algo_name:22s} | PCA={k:3d} ...", end=" ", flush=True)
            t0 = time.time()
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=k, random_state=RANDOM_STATE)),
                ("clf", clf),
            ])
            scores = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=skf,
                scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
                n_jobs=1,
            )
            elapsed = time.time() - t0
            mean_acc = float(scores["test_accuracy"].mean())
            std_acc = float(scores["test_accuracy"].std())
            mean_f1 = float(scores["test_f1_macro"].mean())
            print(f"Acc={mean_acc * 100:.2f}% ± {std_acc * 100:.2f}% | F1={mean_f1 * 100:.2f}% | {elapsed:.1f}s")

            rows.append({
                "algorithm": algo_name,
                "pca_components": k,
                "mean_var_explained": var_explained[k],
                "mean_cv_accuracy": mean_acc,
                "std_cv_accuracy": std_acc,
                "mean_cv_macro_f1": mean_f1,
                "total_5fold_time_s": elapsed,
            })

    df = pd.DataFrame(rows)
    long_csv = OUTPUT_DIR / "stage3_pca_size_comparison.csv"
    df.to_csv(long_csv, index=False)

    # Create compact pivot table: rows = algorithms, cols = 128 / 256 / 512
    pivot_acc = df.pivot(index="algorithm", columns="pca_components", values="mean_cv_accuracy")
    pivot_acc = pivot_acc.reindex([name for name, _ in get_algorithms()])
    pivot_csv = OUTPUT_DIR / "stage3_pca_size_pivot.csv"
    pivot_acc.to_csv(pivot_csv)

    print("\n========== PCA Size Comparison — Mean 5-Fold CV Accuracy (Train Only) ==========")
    display_pivot = pivot_acc.copy()
    for k in PCA_SIZES:
        display_pivot[k] = [
            f"{row.mean_cv_accuracy * 100:.2f}% (±{row.std_cv_accuracy * 100:.2f}%, F1 {row.mean_cv_macro_f1 * 100:.2f}%)"
            for algo in display_pivot.index
            for row in [df[(df["algorithm"] == algo) & (df["pca_components"] == k)].iloc[0]]
        ]
    display_pivot.columns = [f"PCA {k} ({var_explained[k]*100:.1f}% var)" for k in PCA_SIZES]
    print(display_pivot.to_string())
    print("================================================================================\n")

    print(f"Saved detailed table to: {long_csv}")
    print(f"Saved pivot table to   : {pivot_csv}")
    save_chart(df, OUTPUT_DIR / "stage3_pca_size_comparison.png")


if __name__ == "__main__":
    main()
