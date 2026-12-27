"""
Stage 6: Calibrate the two "Not sure" limits using TRAINING DATA ONLY.

What this script does:
1. Check 1 (low confidence): evaluates probability thresholds using ONLY
   features/cv_proba_best.npy (out-of-fold 5-fold CV probabilities on train).
2. Check 2 (out-of-distribution distance): computes nearest-neighbor Euclidean
   distances in PCA space BETWEEN DIFFERENT FOLDS of the training set using the
   exact same 5 stratified folds (random_state=42) as Stage 3.
   In each fold, StandardScaler and PCA(0.95) are fitted ONLY on that fold's
   training part.
3. Prints and saves threshold tables showing:
   - Correct answers wrongly refused
   - Wrong answers caught
   - Remaining accuracy on accepted photos
4. Saves the recommended thresholds to models/uncertainty_config.json.
5. Saves PCA-transformed training features (features/X_train_pca.npy) using the
   saved Stage 3 pipeline so app.py can quickly compute nearest-neighbor distance
   and find the 3 most similar training photos.
6. Checks test_photos/not_flowers/ (if present) and reports honestly how many
   were refused and which were missed.
7. Picks 5 demo buttons from the test split (4 clear correct + 1 wrong or
   uncertain labeled "Difficult example") for Stage 6 UI showcase ONLY.
   (Never modifies thresholds or model based on test photos!)
"""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from PIL import UnidentifiedImageError
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flower_pipeline import (  # noqa: E402
    BEST_MODEL_PATH,
    FEATURES_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    build_frozen_mobilenet_extractor,
    build_preprocess_transform,
    extract_single_image_features,
    load_and_fix_image,
    load_species_lookup,
)

RANDOM_STATE = 42
N_FOLDS = 5
NOT_FLOWERS_DIR = PROJECT_ROOT / "test_photos" / "not_flowers"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Candidate thresholds for probability check (Check 1)
PROB_THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80]
# Candidate percentiles of cross-fold nearest-neighbor PCA distance (Check 2)
DIST_PERCENTILES = [90.0, 95.0, 97.0, 98.0, 99.0, 99.5, 99.9]

# Recommended operating point (chosen purely from training CV trade-offs)
RECOMMENDED_PROB_THRESHOLD = 0.45
RECOMMENDED_DIST_PERCENTILE = 99.0


def compute_cross_fold_nn_distances(X_train, y_train, skf):
    """
    For each fold, fit StandardScaler + PCA(0.95) on the fold's training split
    and compute Euclidean distance from each held-out validation photo to its
    nearest photo in the fold's training split.
    """
    nn_distances = np.zeros(len(X_train), dtype=np.float32)
    fold_components = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), start=1):
        scaler = StandardScaler()
        pca = PCA(n_components=0.95, random_state=RANDOM_STATE)

        X_tr_pca = pca.fit_transform(scaler.fit_transform(X_train[tr_idx]))
        X_va_pca = pca.transform(scaler.transform(X_train[va_idx]))
        fold_components.append(int(pca.n_components_))

        # Pairwise Euclidean distance from each val photo to every train photo in this fold
        dists = cdist(X_va_pca, X_tr_pca, metric="euclidean")
        nn_distances[va_idx] = dists.min(axis=1).astype(np.float32)
        print(
            f"  Fold {fold_idx}: PCA={pca.n_components_} dims | "
            f"val NN dist median={np.median(nn_distances[va_idx]):.2f}, "
            f"p99={np.percentile(nn_distances[va_idx], 99):.2f}"
        )

    return nn_distances, fold_components


def evaluate_flags(is_correct, refused_mask):
    """Compute refusal trade-off metrics on training CV data."""
    total = len(is_correct)
    n_correct = int(is_correct.sum())
    n_wrong = int((~is_correct).sum())

    correct_refused = int((is_correct & refused_mask).sum())
    wrong_caught = int((~is_correct & refused_mask).sum())
    accepted = int((~refused_mask).sum())
    accepted_acc = float((is_correct & ~refused_mask).sum() / accepted) if accepted > 0 else 0.0

    return {
        "total_refused": int(refused_mask.sum()),
        "total_refused_pct": float(refused_mask.sum() / total),
        "correct_wrongly_refused": correct_refused,
        "correct_refused_pct": float(correct_refused / n_correct),
        "wrong_caught": wrong_caught,
        "wrong_caught_pct": float(wrong_caught / n_wrong),
        "accepted_count": accepted,
        "accepted_accuracy": accepted_acc,
    }


def check_not_flowers(folder, pipeline, X_train_pca, prob_thresh, dist_thresh):
    """Evaluate every photo in test_photos/not_flowers honestly."""
    if not folder.exists():
        print(f"\nNon-flower test folder not found: {folder}")
        print("Add non-flower photos there and re-run this script to evaluate them.")
        return {"folder_exists": False, "total": 0, "refused": 0, "missed": 0, "items": []}

    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        print(f"\nNon-flower test folder is empty: {folder}")
        return {"folder_exists": True, "total": 0, "refused": 0, "missed": 0, "items": []}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = build_frozen_mobilenet_extractor(device)
    transform = build_preprocess_transform()
    scaler = pipeline.named_steps["scaler"]
    pca = pipeline.named_steps["pca"]

    species_lookup = load_species_lookup()
    items = []
    refused_count = 0

    print(f"\n========== Checking {len(files)} photos in {folder} ==========")
    for p in files:
        try:
            img = load_and_fix_image(p)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            print(f"  [UNREADABLE] {p.name}: {exc}")
            continue

        feats = extract_single_image_features(img, extractor, transform, device)
        probs = pipeline.predict_proba(feats)[0]
        top_id = int(np.argmax(probs))
        max_prob = float(probs[top_id])

        feat_pca = pca.transform(scaler.transform(feats))
        nn_dist = float(cdist(feat_pca, X_train_pca, metric="euclidean").min())

        low_prob = max_prob < prob_thresh
        too_far = nn_dist > dist_thresh
        is_refused = low_prob or too_far
        if is_refused:
            refused_count += 1

        reason_parts = []
        if low_prob:
            reason_parts.append("low_prob")
        if too_far:
            reason_parts.append("too_far")
        reason = "+".join(reason_parts) if reason_parts else "ACCEPTED (MISSED)"

        status = "REFUSED" if is_refused else "MISSED"
        top_name = species_lookup[top_id]["common_name"]
        print(
            f"  [{status:7s}] {p.name:28s} | top={top_name:22s} "
            f"| prob={max_prob*100:5.1f}% | pca_dist={nn_dist:5.2f} | {reason}"
        )
        items.append({
            "filename": p.name,
            "status": status,
            "top_species": top_name,
            "max_prob": max_prob,
            "nearest_pca_dist": nn_dist,
            "low_prob": low_prob,
            "too_far": too_far,
        })

    total_ok = len(items)
    missed_count = total_ok - refused_count
    print(f"Summary: refused {refused_count}/{total_ok}, missed {missed_count}/{total_ok}")
    print("=================================================================")
    return {
        "folder_exists": True,
        "total": total_ok,
        "refused": refused_count,
        "missed": missed_count,
        "items": items,
    }


def pick_test_demo_samples(pipeline, X_train_pca, prob_thresh, dist_thresh):
    """
    Pick 5 demo buttons from the TEST split (photos the model never learned from):
    - 4 clear, diverse, correctly identified flowers
    - 1 flower the model gets wrong OR flags "Not sure", labeled "Difficult example"
    NOTE: This is ONLY for choosing UI demo buttons; thresholds were fixed earlier on train CV.
    """
    X_test = np.load(FEATURES_DIR / "X_test.npy")
    y_test = np.load(FEATURES_DIR / "y_test.npy")
    with open(FEATURES_DIR / "test_paths.json", "r", encoding="utf-8") as f:
        test_paths = json.load(f)

    species_lookup = load_species_lookup()
    scaler = pipeline.named_steps["scaler"]
    pca = pipeline.named_steps["pca"]

    probs_all = pipeline.predict_proba(X_test)
    preds_all = probs_all.argmax(axis=1)
    max_probs = probs_all.max(axis=1)

    X_test_pca = pca.transform(scaler.transform(X_test))
    nn_dists = cdist(X_test_pca, X_train_pca, metric="euclidean").min(axis=1)

    # Preferred 4 clear diverse flowers (looked up by orig_class_id)
    preferred_orig_ids = [82, 14, 20, 92]  # Hibiscus, Yellow iris, Flame lily, Pink quill
    samples = []
    used_indices = set()

    for target_orig_id in preferred_orig_ids:
        for i, true_new_id in enumerate(y_test):
            sp = species_lookup[int(true_new_id)]
            if int(sp["orig_class_id"]) == target_orig_id:
                if preds_all[i] == true_new_id and max_probs[i] >= prob_thresh and nn_dists[i] <= dist_thresh:
                    samples.append({
                        "label": sp["common_name"],
                        "path": test_paths[i],
                        "orig_id": int(sp["orig_class_id"]),
                        "new_class_id": int(true_new_id),
                        "is_difficult": False,
                        "true_species": sp["common_name"],
                        "pred_species": species_lookup[int(preds_all[i])]["common_name"],
                        "max_prob": float(max_probs[i]),
                        "nearest_pca_dist": float(nn_dists[i]),
                    })
                    used_indices.add(i)
                    break

    # Pick 1 genuinely difficult test photo: prefer one that is WRONG & also low-confidence
    difficult_candidates = []
    for i in range(len(y_test)):
        if i in used_indices:
            continue
        is_wrong = preds_all[i] != y_test[i]
        is_unsure = (max_probs[i] < prob_thresh) or (nn_dists[i] > dist_thresh)
        if is_wrong and is_unsure:
            # Prefer moderately recognizable flower (not completely bizarre noise)
            difficult_candidates.append((0, abs(max_probs[i] - 0.35), i))
        elif is_wrong:
            difficult_candidates.append((1, max_probs[i], i))
        elif is_unsure:
            difficult_candidates.append((2, max_probs[i], i))

    difficult_candidates.sort(key=lambda t: (t[0], t[1]))
    assert difficult_candidates, "No difficult test example found!"
    diff_idx = difficult_candidates[0][2]
    true_sp = species_lookup[int(y_test[diff_idx])]
    pred_sp = species_lookup[int(preds_all[diff_idx])]
    samples.append({
        "label": "Difficult example",
        "path": test_paths[diff_idx],
        "orig_id": int(true_sp["orig_class_id"]),
        "new_class_id": int(y_test[diff_idx]),
        "is_difficult": True,
        "true_species": true_sp["common_name"],
        "pred_species": pred_sp["common_name"],
        "max_prob": float(max_probs[diff_idx]),
        "nearest_pca_dist": float(nn_dists[diff_idx]),
    })

    out_path = FEATURES_DIR / "demo_samples_stage6.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    print(f"\nSaved 5 test-split demo samples to: {out_path}")
    for s in samples:
        tag = "DIFFICULT" if s["is_difficult"] else "CLEAR    "
        print(
            f"  [{tag}] button='{s['label']}' | true='{s['true_species']}' | "
            f"pred='{s['pred_species']}' ({s['max_prob']*100:.1f}%) | "
            f"dist={s['nearest_pca_dist']:.2f} | {Path(s['path']).name}"
        )
    return samples


def main():
    # 1. Load training data ONLY for threshold calibration
    X_train = np.load(FEATURES_DIR / "X_train.npy")
    y_train = np.load(FEATURES_DIR / "y_train.npy")
    cv_proba = np.load(FEATURES_DIR / "cv_proba_best.npy")

    cv_max_prob = cv_proba.max(axis=1)
    cv_pred = cv_proba.argmax(axis=1)
    is_correct = (cv_pred == y_train)
    n_correct = int(is_correct.sum())
    n_wrong = int((~is_correct).sum())
    print(f"Loaded training CV data: {len(y_train)} photos ({n_correct} correct, {n_wrong} wrong).")

    # 2. Check 1 table: probability thresholds only
    prob_rows = []
    for p_th in PROB_THRESHOLDS:
        refused = cv_max_prob < p_th
        stats = evaluate_flags(is_correct, refused)
        prob_rows.append({"prob_threshold": p_th, **stats})
    prob_df = pd.DataFrame(prob_rows)
    prob_df.to_csv(OUTPUT_DIR / "stage6_prob_thresholds.csv", index=False)

    print("\n========== Check 1: Probability Threshold Table (Train CV Only) ==========")
    disp_p = prob_df.copy()
    disp_p["prob_threshold"] = disp_p["prob_threshold"].map(lambda x: f"< {x*100:.0f}%")
    disp_p["correct_wrongly_refused"] = [
        f"{r.correct_wrongly_refused} ({r.correct_refused_pct*100:.2f}%)" for r in prob_df.itertuples()
    ]
    disp_p["wrong_caught"] = [
        f"{r.wrong_caught} ({r.wrong_caught_pct*100:.2f}%)" for r in prob_df.itertuples()
    ]
    disp_p["accepted_accuracy"] = disp_p["accepted_accuracy"].map(lambda x: f"{x*100:.2f}%")
    print(disp_p[["prob_threshold", "correct_wrongly_refused", "wrong_caught", "accepted_count", "accepted_accuracy"]].to_string(index=False))

    # 3. Check 2: cross-fold nearest-neighbor PCA distances
    print("\nComputing cross-fold nearest-neighbor distances in PCA space (5 folds, train only)...")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_nn_dists, fold_components = compute_cross_fold_nn_distances(X_train, y_train, skf)
    np.save(FEATURES_DIR / "cv_nn_pca_distances.npy", cv_nn_dists)

    print(
        f"\nCross-fold NN PCA distance distribution (mean PCA dims={np.mean(fold_components):.1f}):\n"
        f"  min={cv_nn_dists.min():.2f}, median={np.median(cv_nn_dists):.2f}, "
        f"p90={np.percentile(cv_nn_dists, 90):.2f}, p95={np.percentile(cv_nn_dists, 95):.2f}, "
        f"p98={np.percentile(cv_nn_dists, 98):.2f}, p99={np.percentile(cv_nn_dists, 99):.2f}, "
        f"max={cv_nn_dists.max():.2f}"
    )

    dist_rows = []
    for pct in DIST_PERCENTILES:
        d_th = float(np.percentile(cv_nn_dists, pct))
        refused = cv_nn_dists > d_th
        stats = evaluate_flags(is_correct, refused)
        dist_rows.append({"percentile": pct, "dist_threshold": d_th, **stats})
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(OUTPUT_DIR / "stage6_dist_thresholds.csv", index=False)

    print("\n========== Check 2: PCA Distance Threshold Table (Train CV Only) ==========")
    disp_d = dist_df.copy()
    disp_d["percentile"] = disp_d["percentile"].map(lambda x: f"p{x:g}")
    disp_d["dist_threshold"] = disp_d["dist_threshold"].map(lambda x: f"> {x:.2f}")
    disp_d["correct_wrongly_refused"] = [
        f"{r.correct_wrongly_refused} ({r.correct_refused_pct*100:.2f}%)" for r in dist_df.itertuples()
    ]
    disp_d["wrong_caught"] = [
        f"{r.wrong_caught} ({r.wrong_caught_pct*100:.2f}%)" for r in dist_df.itertuples()
    ]
    disp_d["accepted_accuracy"] = disp_d["accepted_accuracy"].map(lambda x: f"{x*100:.2f}%")
    print(disp_d[["percentile", "dist_threshold", "correct_wrongly_refused", "wrong_caught", "accepted_count", "accepted_accuracy"]].to_string(index=False))

    # 4. Combined table: Check 1 OR Check 2
    combo_rows = []
    for p_th in [0.35, 0.40, 0.45, 0.50, 0.55]:
        for pct in [98.0, 99.0, 99.5]:
            d_th = float(np.percentile(cv_nn_dists, pct))
            refused = (cv_max_prob < p_th) | (cv_nn_dists > d_th)
            stats = evaluate_flags(is_correct, refused)
            combo_rows.append({
                "prob_threshold": p_th,
                "dist_percentile": pct,
                "dist_threshold": d_th,
                **stats,
            })
    combo_df = pd.DataFrame(combo_rows)
    combo_df.to_csv(OUTPUT_DIR / "stage6_combined_thresholds.csv", index=False)

    print("\n========== Combined Table (Low Prob OR Too Far in PCA Space) ==========")
    disp_c = combo_df.copy()
    disp_c["prob_threshold"] = disp_c["prob_threshold"].map(lambda x: f"< {x*100:.0f}%")
    disp_c["dist_limit"] = [f"p{r.dist_percentile:g} (> {r.dist_threshold:.2f})" for r in combo_df.itertuples()]
    disp_c["correct_wrongly_refused"] = [
        f"{r.correct_wrongly_refused} ({r.correct_refused_pct*100:.2f}%)" for r in combo_df.itertuples()
    ]
    disp_c["wrong_caught"] = [
        f"{r.wrong_caught} ({r.wrong_caught_pct*100:.2f}%)" for r in combo_df.itertuples()
    ]
    disp_c["accepted_accuracy"] = disp_c["accepted_accuracy"].map(lambda x: f"{x*100:.2f}%")
    print(disp_c[["prob_threshold", "dist_limit", "correct_wrongly_refused", "wrong_caught", "accepted_count", "accepted_accuracy"]].to_string(index=False))

    # 5. Save recommended config & PCA-transformed training features for app.py
    rec_dist_thresh = float(np.percentile(cv_nn_dists, RECOMMENDED_DIST_PERCENTILE))
    rec_refused = (cv_max_prob < RECOMMENDED_PROB_THRESHOLD) | (cv_nn_dists > rec_dist_thresh)
    rec_stats = evaluate_flags(is_correct, rec_refused)

    pipeline = joblib.load(BEST_MODEL_PATH)
    X_train_pca = pipeline.named_steps["pca"].transform(
        pipeline.named_steps["scaler"].transform(X_train)
    ).astype(np.float32)
    pca_train_path = FEATURES_DIR / "X_train_pca.npy"
    np.save(pca_train_path, X_train_pca)
    print(f"\nSaved training PCA vectors for fast app lookup: {pca_train_path} | shape={X_train_pca.shape}")

    # 6. Check test_photos/not_flowers honestly (does NOT change thresholds!)
    not_flower_report = check_not_flowers(
        NOT_FLOWERS_DIR, pipeline, X_train_pca, RECOMMENDED_PROB_THRESHOLD, rec_dist_thresh
    )

    config = {
        "prob_threshold": RECOMMENDED_PROB_THRESHOLD,
        "dist_percentile": RECOMMENDED_DIST_PERCENTILE,
        "dist_threshold": rec_dist_thresh,
        "calibration_source": "Training data only: cv_proba_best.npy and 5-fold cross-fold PCA NN Euclidean distances",
        "fold_pca_components": fold_components,
        "final_pca_components": int(X_train_pca.shape[1]),
        "train_cv_summary": rec_stats,
        "not_flowers_check": not_flower_report,
    }
    config_path = MODELS_DIR / "uncertainty_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved uncertainty config to: {config_path}")
    print(
        f"RECOMMENDED: prob < {RECOMMENDED_PROB_THRESHOLD*100:.0f}% OR "
        f"PCA distance > {rec_dist_thresh:.2f} (p{RECOMMENDED_DIST_PERCENTILE:g})"
    )
    print(
        f"  On train CV: wrongly refused {rec_stats['correct_wrongly_refused']}/{n_correct} "
        f"({rec_stats['correct_refused_pct']*100:.2f}%) correct, "
        f"caught {rec_stats['wrong_caught']}/{n_wrong} ({rec_stats['wrong_caught_pct']*100:.2f}%) wrong, "
        f"accepted accuracy = {rec_stats['accepted_accuracy']*100:.2f}%"
    )

    # 7. Pick 5 test-split demo samples (UI showcase only)
    pick_test_demo_samples(pipeline, X_train_pca, RECOMMENDED_PROB_THRESHOLD, rec_dist_thresh)
    print("\nStage 6 calibration complete!")


if __name__ == "__main__":
    main()
