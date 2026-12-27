"""
Stage 3: Train and compare 6 ML algorithms, evaluate the winner ONCE, and save it.

What this script does:
1. Loads ONLY the training features (X_train, y_train) from features/.
   The test set stays completely untouched until model selection is finished.
2. Uses the exact same 5 stratified cross-validation folds (random_state=42)
   for all 6 ML algorithms:
     - Logistic Regression
     - SVM (with probability=True so it outputs probabilities)
     - KNN
     - Naive Bayes (GaussianNB)
     - Decision Tree
     - Random Forest
3. Puts StandardScaler and PCA INSIDE a scikit-learn Pipeline so scaling and PCA
   are fitted ONLY on each fold's training part (no data leakage).
4. Tries a few hyperparameter settings per algorithm using GridSearchCV.
5. Prints and saves one clean comparison table (algorithm, best settings,
   mean accuracy, std spread across folds, macro F1, training time).
6. Chooses the best model by cross-validation accuracy ONLY (must support
   predict_proba). If Logistic Regression is within 0.5% (0.005) of the top
   score, prefers Logistic Regression because it is easier to explain.
7. Saves the winner's 5-fold cross-validation probabilities to
   features/cv_proba_best.npy (used in Stage 6 to set the "Not sure" threshold
   without peeking at test photos).
8. Refits the winning pipeline on all training data and saves it with joblib
   to models/best_flower_model.joblib (with no temp cache attached).
9. NOW loads X_test and y_test ONCE to compute:
   - accuracy, top-3 accuracy, macro precision, macro recall, macro F1
   - confusion matrix (saved as .npy and .png)
   - top 10 most confused flower pairs (saved as .csv and printed)
10. Reloads models/best_flower_model.joblib and confirms predictions and
    probabilities match the in-memory model exactly.
"""

from pathlib import Path
import json
import shutil
import tempfile
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ------------------------------------------------------------------
# 1. Folders and settings
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = PROJECT_ROOT / "features"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_FOLDS = 5
NEAR_TIE_MARGIN = 0.005  # 0.5 percentage points: prefer Logistic Regression if nearly tied
N_JOBS = 2               # Safe parallelism for Windows laptops


def format_params(params):
    """Turn GridSearchCV best_params_ dict into a clean short string for tables."""
    parts = []
    for k, v in sorted(params.items()):
        short_k = k.replace("pca__", "pca.").replace("clf__", "")
        parts.append(f"{short_k}={v}")
    return ", ".join(parts)


def build_model_specs():
    """Define the 6 ML algorithms and small, sensible hyperparameter grids."""
    return [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {
                "pca__n_components": [256, 512, 0.95],
                "clf__C": [0.01, 0.1, 1.0],
            },
        ),
        (
            "SVM",
            SVC(probability=True, random_state=RANDOM_STATE),
            {
                "pca__n_components": [256, 512],
                "clf__kernel": ["linear", "rbf"],
                "clf__C": [1.0, 5.0],
            },
        ),
        (
            "KNN",
            KNeighborsClassifier(),
            {
                "pca__n_components": [128, 256, 512],
                "clf__n_neighbors": [3, 5, 7],
                "clf__weights": ["uniform", "distance"],
            },
        ),
        (
            "Naive Bayes",
            GaussianNB(),
            {
                "pca__n_components": [128, 256, 512],
                "clf__var_smoothing": [1e-9, 1e-7, 1e-5],
            },
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "pca__n_components": [128, 256, 512],
                "clf__max_depth": [15, 25, None],
                "clf__min_samples_split": [2, 5],
            },
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=2),
            {
                "pca__n_components": [128, 256],
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [20, None],
            },
        ),
    ]


def save_cv_comparison_chart(summary_df, winner_name, save_path):
    """Save a simple horizontal bar chart comparing mean CV accuracy and fold spread."""
    plot_df = summary_df.sort_values("mean_cv_accuracy", ascending=True)

    colors = [
        "#2e7d32" if name == winner_name else "#546e7a"
        for name in plot_df["algorithm"]
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    y_pos = np.arange(len(plot_df))
    bars = ax.barh(
        y_pos,
        plot_df["mean_cv_accuracy"] * 100.0,
        xerr=plot_df["std_cv_accuracy"] * 100.0,
        capsize=4,
        color=colors,
        alpha=0.92,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["algorithm"], fontsize=11)
    ax.set_xlabel("5-Fold Cross-Validation Accuracy (%)", fontsize=11)
    ax.set_title("Model Comparison (5-Fold Stratified CV on Training Data Only)", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 105)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        acc_pct = row["mean_cv_accuracy"] * 100.0
        std_pct = row["std_cv_accuracy"] * 100.0
        f1_pct = row["mean_cv_macro_f1"] * 100.0
        ax.text(
            acc_pct + std_pct + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{acc_pct:.2f}% ± {std_pct:.2f}% (F1: {f1_pct:.2f}%)",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved CV comparison chart to: {save_path}")


def save_confusion_matrix_plot(cm, model_name, test_acc, save_path):
    """Save a heatmap image of the 101 x 101 confusion matrix."""
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(
        f"Confusion Matrix (101 Flower Classes) - {model_name}\n"
        f"Test Accuracy: {test_acc * 100:.2f}%",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted Class ID (0-100)", fontsize=11)
    ax.set_ylabel("True Class ID (0-100)", fontsize=11)

    ticks = np.arange(0, cm.shape[0], 10)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix image to: {save_path}")


def find_top_confused_pairs(cm, class_names, top_k=10):
    """List the top_k most common directed mistakes: (true flower -> predicted flower)."""
    mistakes = []
    n = cm.shape[0]
    for true_id in range(n):
        for pred_id in range(n):
            if true_id == pred_id:
                continue
            count = int(cm[true_id, pred_id])
            if count > 0:
                mistakes.append({
                    "true_id": true_id,
                    "true_species": class_names[true_id],
                    "predicted_id": pred_id,
                    "predicted_species": class_names[pred_id],
                    "count": count,
                })

    mistakes.sort(key=lambda r: (-r["count"], r["true_species"], r["predicted_species"]))
    return mistakes[:top_k]


def main():
    # ------------------------------------------------------------------
    # 2. Load ONLY training data (test data stays locked away!)
    # ------------------------------------------------------------------
    X_train = np.load(FEATURES_DIR / "X_train.npy")
    y_train = np.load(FEATURES_DIR / "y_train.npy")
    with open(FEATURES_DIR / "class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)

    print(f"Loaded training data: X_train={X_train.shape}, y_train={y_train.shape}, classes={len(class_names)}")
    print("Test set is NOT loaded yet (kept strictly unseen until final test).\n")

    # Exact same 5 stratified folds for every single algorithm
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Temporary folder so scikit-learn caches StandardScaler + PCA per fold
    cache_dir = tempfile.mkdtemp(prefix="flower_pca_cache_")
    results = []
    best_clean_pipelines = {}

    try:
        model_specs = build_model_specs()
        for algo_name, clf, param_grid in model_specs:
            print(f"--- Training & tuning: {algo_name} ---")
            t0 = time.time()

            # Pipeline puts scaling and PCA INSIDE every CV fold -> zero leakage
            pipe = Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    ("pca", PCA(random_state=RANDOM_STATE)),
                    ("clf", clf),
                ],
                memory=cache_dir,
            )

            search = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
                refit="accuracy",
                cv=skf,
                n_jobs=N_JOBS,
                return_train_score=False,
            )
            search.fit(X_train, y_train)
            wall_time = time.time() - t0

            best_idx = search.best_index_
            cv_res = search.cv_results_

            mean_acc = float(cv_res["mean_test_accuracy"][best_idx])
            std_acc = float(cv_res["std_test_accuracy"][best_idx])
            mean_f1 = float(cv_res["mean_test_f1_macro"][best_idx])
            # Total 5-fold fit time for the winning hyperparameter setting
            best_fit_time_5fold = float(cv_res["mean_fit_time"][best_idx] * N_FOLDS)

            # Build a clean unfitted Pipeline with the winning params and NO temp cache
            clean_pipe = Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    ("pca", PCA(random_state=RANDOM_STATE)),
                    ("clf", clone(clf)),
                ]
            )
            clean_pipe.set_params(**search.best_params_)
            best_clean_pipelines[algo_name] = clean_pipe

            supports_proba = hasattr(clean_pipe, "predict_proba")

            results.append({
                "algorithm": algo_name,
                "best_settings": format_params(search.best_params_),
                "mean_cv_accuracy": mean_acc,
                "std_cv_accuracy": std_acc,
                "mean_cv_macro_f1": mean_f1,
                "best_5fold_fit_time_s": best_fit_time_5fold,
                "grid_total_time_s": wall_time,
                "supports_proba": supports_proba,
                "best_params": search.best_params_,
            })

            print(
                f"  Best: {format_params(search.best_params_)}\n"
                f"  CV Accuracy: {mean_acc * 100:.2f}% ± {std_acc * 100:.2f}% | "
                f"Macro F1: {mean_f1 * 100:.2f}% | "
                f"5-Fold Fit Time: {best_fit_time_5fold:.1f}s | Grid Wall Time: {wall_time:.1f}s\n"
            )
    finally:
        # Remove temporary PCA cache folder
        shutil.rmtree(cache_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 3. Print and save the single comparison table
    # ------------------------------------------------------------------
    summary_df = pd.DataFrame(results).sort_values("mean_cv_accuracy", ascending=False).reset_index(drop=True)
    table_cols = [
        "algorithm",
        "best_settings",
        "mean_cv_accuracy",
        "std_cv_accuracy",
        "mean_cv_macro_f1",
        "best_5fold_fit_time_s",
        "grid_total_time_s",
    ]
    csv_path = OUTPUT_DIR / "stage3_cv_comparison.csv"
    summary_df[table_cols].to_csv(csv_path, index=False)

    print("========== 5-Fold Stratified CV Comparison (Training Data Only) ==========")
    display_df = summary_df[table_cols].copy()
    display_df["mean_cv_accuracy"] = display_df["mean_cv_accuracy"].map(lambda x: f"{x * 100:.2f}%")
    display_df["std_cv_accuracy"] = display_df["std_cv_accuracy"].map(lambda x: f"±{x * 100:.2f}%")
    display_df["mean_cv_macro_f1"] = display_df["mean_cv_macro_f1"].map(lambda x: f"{x * 100:.2f}%")
    display_df["best_5fold_fit_time_s"] = display_df["best_5fold_fit_time_s"].map(lambda x: f"{x:.1f}s")
    display_df["grid_total_time_s"] = display_df["grid_total_time_s"].map(lambda x: f"{x:.1f}s")
    print(display_df.to_string(index=False))
    print("==========================================================================\n")

    # ------------------------------------------------------------------
    # 4. Select best model by CV ONLY (must give probabilities; prefer LR on near-tie)
    # ------------------------------------------------------------------
    proba_candidates = summary_df[summary_df["supports_proba"]].copy()
    top_row = proba_candidates.iloc[0]
    chosen_row = top_row
    selection_reason = f"Highest 5-fold CV mean accuracy ({top_row['mean_cv_accuracy'] * 100:.2f}%)."

    lr_rows = proba_candidates[proba_candidates["algorithm"] == "Logistic Regression"]
    if not lr_rows.empty and top_row["algorithm"] != "Logistic Regression":
        lr_row = lr_rows.iloc[0]
        gap = float(top_row["mean_cv_accuracy"] - lr_row["mean_cv_accuracy"])
        if gap <= NEAR_TIE_MARGIN:
            chosen_row = lr_row
            selection_reason = (
                f"Logistic Regression ({lr_row['mean_cv_accuracy'] * 100:.2f}%) is within "
                f"{gap * 100:.2f}% of {top_row['algorithm']} ({top_row['mean_cv_accuracy'] * 100:.2f}%), "
                f"which is <= the {NEAR_TIE_MARGIN * 100:.2f}% near-tie margin. "
                f"Preferred Logistic Regression because it is easier to explain."
            )
        else:
            selection_reason = (
                f"Highest 5-fold CV mean accuracy ({top_row['mean_cv_accuracy'] * 100:.2f}%). "
                f"Gap over Logistic Regression ({lr_row['mean_cv_accuracy'] * 100:.2f}%) is "
                f"{gap * 100:.2f}%, above the {NEAR_TIE_MARGIN * 100:.2f}% near-tie margin."
            )

    winner_name = chosen_row["algorithm"]
    winner_params = chosen_row["best_params"]
    print(f"CHOSEN MODEL: {winner_name}")
    print(f"BEST SETTINGS: {chosen_row['best_settings']}")
    print(f"REASON: {selection_reason}\n")

    save_cv_comparison_chart(summary_df, winner_name, OUTPUT_DIR / "stage3_cv_comparison.png")

    # ------------------------------------------------------------------
    # 5. Compute & save out-of-fold CV probabilities of the chosen model
    #    (used in Stage 6 to choose the "Not sure" threshold without test data)
    # ------------------------------------------------------------------
    print(f"Computing 5-fold out-of-fold CV probabilities for {winner_name}...")
    winner_cv_pipe = clone(best_clean_pipelines[winner_name])
    cv_proba = cross_val_predict(
        winner_cv_pipe,
        X_train,
        y_train,
        cv=skf,
        method="predict_proba",
        n_jobs=N_JOBS,
    ).astype(np.float32)

    cv_proba_path = FEATURES_DIR / "cv_proba_best.npy"
    np.save(cv_proba_path, cv_proba)
    oof_acc = float(accuracy_score(y_train, cv_proba.argmax(axis=1)))
    print(f"Saved CV probabilities to: {cv_proba_path} | shape={cv_proba.shape}, dtype={cv_proba.dtype}")
    print(f"Sanity check - OOF probability argmax accuracy: {oof_acc * 100:.2f}% "
          f"(CV table mean: {chosen_row['mean_cv_accuracy'] * 100:.2f}%)\n")

    # ------------------------------------------------------------------
    # 6. Refit chosen pipeline on ALL training data and save with joblib
    # ------------------------------------------------------------------
    print(f"Fitting final {winner_name} pipeline on all {len(X_train)} training photos...")
    final_pipeline = clone(best_clean_pipelines[winner_name])
    t_fit = time.time()
    final_pipeline.fit(X_train, y_train)
    final_fit_time = time.time() - t_fit
    n_pca_components = int(final_pipeline.named_steps["pca"].n_components_)
    explained_var = float(final_pipeline.named_steps["pca"].explained_variance_ratio_.sum())
    print(f"Final fit done in {final_fit_time:.2f}s | PCA kept {n_pca_components} components "
          f"({explained_var * 100:.2f}% variance explained).")

    model_path = MODELS_DIR / "best_flower_model.joblib"
    joblib.dump(final_pipeline, model_path)
    print(f"Saved full pipeline to: {model_path}\n")

    # ------------------------------------------------------------------
    # 7. FINAL TEST (run ONCE, only for the chosen model!)
    # ------------------------------------------------------------------
    print("Loading unseen test set for the single final evaluation...")
    X_test = np.load(FEATURES_DIR / "X_test.npy")
    y_test = np.load(FEATURES_DIR / "y_test.npy")

    y_pred = final_pipeline.predict(X_test)
    y_proba = final_pipeline.predict_proba(X_test)

    test_acc = float(accuracy_score(y_test, y_pred))
    test_top3_acc = float(top_k_accuracy_score(y_test, y_proba, k=3, labels=np.arange(len(class_names))))
    test_macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    test_macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    test_macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    print("\n========== FINAL TEST RESULTS (Unseen Test Set - Evaluated ONCE) ==========")
    print(f"Model            : {winner_name} ({chosen_row['best_settings']})")
    print(f"Test photos      : {len(y_test)}")
    print(f"Accuracy         : {test_acc * 100:.2f}%")
    print(f"Top-3 Accuracy   : {test_top3_acc * 100:.2f}%")
    print(f"Macro Precision  : {test_macro_prec * 100:.2f}%")
    print(f"Macro Recall     : {test_macro_rec * 100:.2f}%")
    print(f"Macro F1-Score   : {test_macro_f1 * 100:.2f}%")
    print("===========================================================================\n")

    # Save classification report per species
    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    pd.DataFrame(report_dict).T.to_csv(OUTPUT_DIR / "stage3_classification_report.csv")

    # Confusion matrix (.npy and .png)
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
    np.save(OUTPUT_DIR / "stage3_confusion_matrix.npy", cm)
    save_confusion_matrix_plot(cm, winner_name, test_acc, OUTPUT_DIR / "stage3_confusion_matrix.png")

    # Top 10 most confused flower pairs
    top10 = find_top_confused_pairs(cm, class_names, top_k=10)
    top10_df = pd.DataFrame(top10)
    top10_path = OUTPUT_DIR / "stage3_top10_confused_pairs.csv"
    top10_df.to_csv(top10_path, index=False)

    print("Top 10 Most Confused Flower Pairs (True -> Predicted):")
    if top10:
        for i, pair in enumerate(top10, start=1):
            print(f"  {i:2d}. {pair['true_species']} -> {pair['predicted_species']} ({pair['count']} times)")
    else:
        print("  No misclassifications!")
    print(f"Saved top 10 confused pairs to: {top10_path}\n")

    # Save metrics & metadata JSON for downstream stages (Stages 5-7)
    metrics_payload = {
        "chosen_model": winner_name,
        "best_params": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                        for k, v in winner_params.items()},
        "best_settings_text": chosen_row["best_settings"],
        "selection_reason": selection_reason,
        "cv_folds": N_FOLDS,
        "cv_random_state": RANDOM_STATE,
        "mean_cv_accuracy": float(chosen_row["mean_cv_accuracy"]),
        "std_cv_accuracy": float(chosen_row["std_cv_accuracy"]),
        "mean_cv_macro_f1": float(chosen_row["mean_cv_macro_f1"]),
        "oof_probability_accuracy": oof_acc,
        "pca_n_components_fitted": n_pca_components,
        "pca_explained_variance": explained_var,
        "final_train_fit_time_s": final_fit_time,
        "test_photos": int(len(y_test)),
        "test_accuracy": test_acc,
        "test_top3_accuracy": test_top3_acc,
        "test_macro_precision": test_macro_prec,
        "test_macro_recall": test_macro_rec,
        "test_macro_f1": test_macro_f1,
        "num_classes": int(len(class_names)),
        "model_file": str(model_path),
        "cv_proba_file": str(cv_proba_path),
    }
    metrics_path = OUTPUT_DIR / "stage3_test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # ------------------------------------------------------------------
    # 8. Reload saved joblib pipeline and confirm identical predictions
    # ------------------------------------------------------------------
    reloaded_pipeline = joblib.load(model_path)
    y_pred_reloaded = reloaded_pipeline.predict(X_test)
    y_proba_reloaded = reloaded_pipeline.predict_proba(X_test)

    preds_match = bool(np.array_equal(y_pred, y_pred_reloaded))
    proba_match = bool(np.allclose(y_proba, y_proba_reloaded, atol=1e-12))
    assert preds_match and proba_match, "Reloaded model predictions do NOT match!"
    print(f"Reload check PASSED: predictions identical={preds_match}, probabilities identical={proba_match}")
    print("\nStage 3 complete!")


if __name__ == "__main__":
    main()
