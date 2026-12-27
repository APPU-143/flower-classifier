"""
Stage 7 — Part 1: Two checks before building.

1. Non-flower photos: checks test_photos/not_flowers/. If missing/empty,
   creates it and reports clearly that the check is still not done.
2. Near-identical photos between train (6,494) and test (1,624):
   Uses two complementary methods so we don't miss resized/recompressed copies:
     a) Exact SHA-256 byte hash (identical files)
     b) 64-bit difference hash (dHash) with Hamming distance <= 4
        (visually identical or nearly identical crops/recompressions)
     c) Also checks small PCA Euclidean distances (<= 5.0 and <= 10.0) for transparency
   Saves side-by-side visual examples to outputs/stage7_near_duplicates.png.
   Reports test accuracy again WITHOUT the near-identical test photos
   (never retrains or changes the model!).
"""

from pathlib import Path
import hashlib
import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, top_k_accuracy_score
import torch

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flower_pipeline import (  # noqa: E402
    BEST_MODEL_PATH,
    FEATURES_DIR,
    OUTPUT_DIR,
    build_frozen_mobilenet_extractor,
    build_preprocess_transform,
    extract_single_image_features,
    load_and_fix_image,
    load_species_lookup,
    load_uncertainty_config,
)

NOT_FLOWERS_DIR = PROJECT_ROOT / "test_photos" / "not_flowers"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(path, hash_size=8):
    """64-bit difference hash: robust to minor resizing and JPEG recompression."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    return diff.flatten().astype(np.uint8)


def check_not_flowers(pipeline, X_train_pca):
    NOT_FLOWERS_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in NOT_FLOWERS_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    print("=== Part 1.1: Non-Flower Photos Check ===")
    if not files:
        print(f"Folder: {NOT_FLOWERS_DIR}")
        print("Status: EMPTY (0 photos). This check is still NOT done.")
        return {"status": "empty", "total": 0, "refused": 0, "missed": []}

    cfg = load_uncertainty_config()
    prob_th = float(cfg["prob_threshold"])
    dist_th = float(cfg["dist_threshold"])
    scaler = pipeline.named_steps["scaler"]
    pca = pipeline.named_steps["pca"]
    species_lookup = load_species_lookup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = build_frozen_mobilenet_extractor(device)
    transform = build_preprocess_transform()

    refused = 0
    missed = []
    for p in files:
        img = load_and_fix_image(p)
        feats = extract_single_image_features(img, extractor, transform, device)
        probs = pipeline.predict_proba(feats)[0]
        top_id = int(np.argmax(probs))
        max_prob = float(probs[top_id])
        feat_pca = pca.transform(scaler.transform(feats))
        nn_dist = float(cdist(feat_pca, X_train_pca, metric="euclidean").min())
        is_refused = (max_prob < prob_th) or (nn_dist > dist_th)
        if is_refused:
            refused += 1
            print(f"  [REFUSED] {p.name:28s} | top={species_lookup[top_id]['common_name']} ({max_prob*100:.1f}%) | dist={nn_dist:.2f}")
        else:
            print(f"  [MISSED ] {p.name:28s} | top={species_lookup[top_id]['common_name']} ({max_prob*100:.1f}%) | dist={nn_dist:.2f}")
            missed.append({
                "file": p.name,
                "top_species": species_lookup[top_id]["common_name"],
                "max_prob": max_prob,
                "dist": nn_dist,
            })

    print(f"Refused: {refused}/{len(files)} | Missed: {len(missed)}/{len(files)}")
    return {"status": "done", "total": len(files), "refused": refused, "missed": missed}


def check_near_identical_photos(pipeline, X_train_pca):
    print("\n=== Part 1.2: Near-Identical Train/Test Photos Check ===")
    with open(FEATURES_DIR / "train_paths.json", "r", encoding="utf-8") as f:
        train_paths = json.load(f)
    with open(FEATURES_DIR / "test_paths.json", "r", encoding="utf-8") as f:
        test_paths = json.load(f)
    y_train = np.load(FEATURES_DIR / "y_train.npy")
    X_test = np.load(FEATURES_DIR / "X_test.npy")
    y_test = np.load(FEATURES_DIR / "y_test.npy")
    species_lookup = load_species_lookup()

    # 1) Exact SHA-256 hash
    train_sha = {}
    for i, p in enumerate(train_paths):
        train_sha.setdefault(sha256_file(p), []).append(i)

    exact_pairs = []
    for j, p in enumerate(test_paths):
        h = sha256_file(p)
        if h in train_sha:
            exact_pairs.append((j, train_sha[h][0]))
    print(f"Exact identical files (SHA-256 match): {len(exact_pairs)}")

    # 2) 64-bit dHash (Hamming distance <= 4 out of 64 bits)
    train_dhash = np.vstack([compute_dhash(p) for p in train_paths])  # (6494, 64)
    test_dhash = np.vstack([compute_dhash(p) for p in test_paths])    # (1624, 64)
    # Hamming distance matrix (1624, 6494) via float matrix multiply
    tf = train_dhash.astype(np.float32)
    sf = test_dhash.astype(np.float32)
    matches = sf @ tf.T + (1.0 - sf) @ (1.0 - tf).T
    hamming = np.rint(64.0 - matches).astype(np.int32)
    min_hamming = hamming.min(axis=1)
    best_tr_dhash = hamming.argmin(axis=1)

    dhash_le0 = np.where(min_hamming == 0)[0]
    dhash_le4 = np.where(min_hamming <= 4)[0]
    dhash_le6 = np.where(min_hamming <= 6)[0]
    print(f"dHash Hamming == 0 (visually identical)     : {len(dhash_le0)} test photos")
    print(f"dHash Hamming <= 4 (nearly identical)       : {len(dhash_le4)} test photos")
    print(f"dHash Hamming <= 6 (for sensitivity check)  : {len(dhash_le6)} test photos")

    # 3) PCA Euclidean distance check (for comparison with Stage 6 min=0.00!)
    scaler = pipeline.named_steps["scaler"]
    pca = pipeline.named_steps["pca"]
    X_test_pca = pca.transform(scaler.transform(X_test))
    pca_dists = cdist(X_test_pca, X_train_pca, metric="euclidean")
    min_pca_dist = pca_dists.min(axis=1)
    best_tr_pca = pca_dists.argmin(axis=1)

    pca_le1 = np.where(min_pca_dist <= 1.0)[0]
    pca_le5 = np.where(min_pca_dist <= 5.0)[0]
    pca_le10 = np.where(min_pca_dist <= 10.0)[0]
    print(f"PCA distance == 0 / <= 1.0                  : {len(pca_le1)} test photos")
    print(f"PCA distance <= 5.0                         : {len(pca_le5)} test photos")
    print(f"PCA distance <= 10.0                        : {len(pca_le10)} test photos")

    # Combined conservative definition of "identical or nearly identical":
    # dHash Hamming <= 4 OR PCA Euclidean distance <= 5.0
    flagged_mask = (min_hamming <= 4) | (min_pca_dist <= 5.0)
    flagged_indices = np.where(flagged_mask)[0]
    print(f"\nCombined flag (dHash <= 4 OR PCA dist <= 5.0): {len(flagged_indices)} test photos")

    # Re-evaluate existing saved model accuracy WITHOUT retraining
    test_proba = pipeline.predict_proba(X_test)
    test_pred = test_proba.argmax(axis=1)
    labels_all = np.arange(len(species_lookup))

    acc_all = float(accuracy_score(y_test, test_pred))
    top3_all = float(top_k_accuracy_score(y_test, test_proba, k=3, labels=labels_all))

    keep_mask = ~flagged_mask
    acc_clean = float(accuracy_score(y_test[keep_mask], test_pred[keep_mask]))
    top3_clean = float(top_k_accuracy_score(y_test[keep_mask], test_proba[keep_mask], k=3, labels=labels_all))

    # Also accuracy on the flagged near-duplicate subset itself
    acc_dup = float(accuracy_score(y_test[flagged_mask], test_pred[flagged_mask])) if len(flagged_indices) else None

    print(f"\nOriginal test set ({len(y_test)} photos): accuracy = {acc_all*100:.2f}%, top-3 = {top3_all*100:.2f}%")
    print(f"Without flagged   ({int(keep_mask.sum())} photos): accuracy = {acc_clean*100:.2f}%, top-3 = {top3_clean*100:.2f}%")
    if acc_dup is not None:
        print(f"On flagged only   ({len(flagged_indices)} photos): accuracy = {acc_dup*100:.2f}%")

    # Also show strict exact / dHash==0 / PCA<=1.0 impact
    strict_mask = (min_hamming == 0) | (min_pca_dist <= 1.0)
    keep_strict = ~strict_mask
    acc_strict = float(accuracy_score(y_test[keep_strict], test_pred[keep_strict]))
    print(f"Without strict    ({int(keep_strict.sum())} photos, {int(strict_mask.sum())} removed): accuracy = {acc_strict*100:.2f}%")

    # Sort flagged pairs by (min_hamming, min_pca_dist) and show up to 6 pairs visually
    pair_rows = []
    for j in flagged_indices:
        # Prefer the closer match by dHash if dHash triggered, else by PCA
        if min_hamming[j] <= 4:
            tr_i = int(best_tr_dhash[j])
        else:
            tr_i = int(best_tr_pca[j])
        pair_rows.append({
            "test_idx": int(j),
            "train_idx": tr_i,
            "test_file": Path(test_paths[j]).name,
            "train_file": Path(train_paths[tr_i]).name,
            "test_path": test_paths[j],
            "train_path": train_paths[tr_i],
            "test_species": species_lookup[int(y_test[j])]["common_name"],
            "train_species": species_lookup[int(y_train[tr_i])]["common_name"],
            "hamming_dhash": int(hamming[j, tr_i]),
            "pca_dist": float(pca_dists[j, tr_i]),
            "model_correct": bool(test_pred[j] == y_test[j]),
        })
    pair_rows.sort(key=lambda r: (r["hamming_dhash"], r["pca_dist"]))

    print("\nClosest train/test pairs (up to 10):")
    for r in pair_rows[:10]:
        print(
            f"  TEST {r['test_file']} ({r['test_species']}) <-> "
            f"TRAIN {r['train_file']} ({r['train_species']}) | "
            f"dHash_diff={r['hamming_dhash']}/64 | pca_dist={r['pca_dist']:.2f}"
        )

    # Save visual side-by-side grid (up to 6 pairs)
    show_pairs = pair_rows[:6]
    if show_pairs:
        fig, axes = plt.subplots(len(show_pairs), 2, figsize=(7.5, 2.7 * len(show_pairs)))
        if len(show_pairs) == 1:
            axes = np.array([axes])
        fig.suptitle(
            "Closest Test vs. Training Photo Pairs (dHash <= 4 or PCA dist <= 5.0)",
            fontsize=11.5,
            fontweight="bold",
            color="#3B1E6D",
        )
        for row_i, r in enumerate(show_pairs):
            t_img = load_and_fix_image(r["test_path"])
            tr_img = load_and_fix_image(r["train_path"])
            axes[row_i, 0].imshow(t_img)
            axes[row_i, 0].set_title(f"TEST: {r['test_file']}\n{r['test_species']}", fontsize=8.5)
            axes[row_i, 0].axis("off")
            axes[row_i, 1].imshow(tr_img)
            axes[row_i, 1].set_title(
                f"TRAIN: {r['train_file']} ({r['train_species']})\n"
                f"dHash={r['hamming_dhash']}/64 | PCA dist={r['pca_dist']:.2f}",
                fontsize=8.5,
            )
            axes[row_i, 1].axis("off")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        dup_img_path = OUTPUT_DIR / "stage7_near_duplicates.png"
        fig.savefig(dup_img_path, dpi=150)
        plt.close(fig)
        print(f"Saved visual pairs grid to: {dup_img_path}")

    summary = {
        "exact_sha256_pairs": len(exact_pairs),
        "dhash_le0": int(len(dhash_le0)),
        "dhash_le4": int(len(dhash_le4)),
        "dhash_le6": int(len(dhash_le6)),
        "pca_le1": int(len(pca_le1)),
        "pca_le5": int(len(pca_le5)),
        "pca_le10": int(len(pca_le10)),
        "combined_flagged_count": int(len(flagged_indices)),
        "original_test_count": int(len(y_test)),
        "original_test_accuracy": acc_all,
        "original_test_top3": top3_all,
        "clean_test_count": int(keep_mask.sum()),
        "clean_test_accuracy": acc_clean,
        "clean_test_top3": top3_clean,
        "strict_flagged_count": int(strict_mask.sum()),
        "strict_clean_accuracy": acc_strict,
        "sample_pairs": [
            {k: v for k, v in r.items() if not k.endswith("_path")}
            for r in pair_rows[:12]
        ],
    }
    out_json = OUTPUT_DIR / "stage7_part1_checks.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary JSON to: {out_json}")
    return summary


def main():
    pipeline = joblib.load(BEST_MODEL_PATH)
    X_train_pca = np.load(FEATURES_DIR / "X_train_pca.npy")
    check_not_flowers(pipeline, X_train_pca)
    check_near_identical_photos(pipeline, X_train_pca)


if __name__ == "__main__":
    main()
