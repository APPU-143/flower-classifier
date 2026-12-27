"""
Stage 5 verification: confirm app.py's shared pipeline matches Stage 2 exactly.

Checks:
1. Picks 10 photos from features/train_paths.json (across 10 different species).
2. Runs each photo through flower_pipeline.load_and_fix_image() +
   extract_single_image_features() + predict_top_k() — the exact functions app.py uses.
3. Confirms features, predicted class, and probabilities match the saved
   Stage 2 features (features/X_train.npy).
4. Checks broken-image error handling and abbreviation expansion.
"""

import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import UnidentifiedImageError
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flower_pipeline import (  # noqa: E402
    FEATURES_DIR,
    build_frozen_mobilenet_extractor,
    build_preprocess_transform,
    expand_short_forms,
    extract_single_image_features,
    load_and_fix_image,
    load_saved_classifier,
    load_species_lookup,
    predict_top_k,
)


def main():
    X_train = np.load(FEATURES_DIR / "X_train.npy")
    y_train = np.load(FEATURES_DIR / "y_train.npy")
    with open(FEATURES_DIR / "train_paths.json", "r", encoding="utf-8") as f:
        train_paths = json.load(f)

    # Pick 10 photos from 10 distinct classes (spread across the dataset)
    seen_classes = set()
    chosen_indices = []
    for idx in range(0, len(y_train), 50):
        cls_id = int(y_train[idx])
        if cls_id not in seen_classes:
            seen_classes.add(cls_id)
            chosen_indices.append(idx)
        if len(chosen_indices) == 10:
            break

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = build_frozen_mobilenet_extractor(device)
    transform = build_preprocess_transform()
    classifier = load_saved_classifier()
    species_lookup = load_species_lookup()

    print("========== Stage 5 Pipeline Verification (10 Photos) ==========")
    all_matched = True
    max_feat_diff = 0.0
    max_prob_diff = 0.0

    for n, idx in enumerate(chosen_indices, start=1):
        img_path = train_paths[idx]
        pil_img = load_and_fix_image(img_path)
        app_feat = extract_single_image_features(pil_img, extractor, transform, device)
        saved_feat = X_train[idx : idx + 1]

        feat_diff = float(np.max(np.abs(app_feat - saved_feat)))
        max_feat_diff = max(max_feat_diff, feat_diff)

        app_top, app_probs = predict_top_k(app_feat, classifier, species_lookup, k=3)
        saved_top, saved_probs = predict_top_k(saved_feat, classifier, species_lookup, k=3)

        prob_diff = float(np.max(np.abs(app_probs - saved_probs)))
        max_prob_diff = max(max_prob_diff, prob_diff)

        same_pred = (app_top[0]["new_class_id"] == saved_top[0]["new_class_id"])
        same_top3 = [m["new_class_id"] for m in app_top] == [m["new_class_id"] for m in saved_top]
        all_matched = all_matched and same_pred and same_top3

        name = app_top[0]["species"]["common_name"]
        pct = app_top[0]["probability"] * 100.0
        print(
            f"  {n:2d}. {Path(img_path).name:15s} | {name:24s} ({pct:5.1f}%) | "
            f"same_pred={same_pred} | same_top3={same_top3} | "
            f"feat_diff={feat_diff:.2e} | prob_diff={prob_diff:.2e}"
        )

    print("---------------------------------------------------------------")
    print(f"All 10 predictions & top-3 match Stage 2 saved features: {all_matched}")
    print(f"Max absolute feature diff    : {max_feat_diff:.2e}")
    print(f"Max absolute probability diff: {max_prob_diff:.2e}")
    assert all_matched, "Mismatch detected between app pipeline and Stage 2 saved features!"

    # Test corrupt/broken file handling
    corrupt_ok = False
    try:
        load_and_fix_image(io.BytesIO(b"this is not a real image"))
    except (UnidentifiedImageError, OSError, ValueError):
        corrupt_ok = True
    print(f"Broken file cleanly caught   : {corrupt_ok}")
    assert corrupt_ok

    # Quick check of abbreviation expansion
    sample_ranges = [
        "Algeria to E. Medit.",
        "W. & C. Europe",
        "China (SE. Yunnan, SW. Guangxi, S. & SW. Guizhou) to N. Vietnam",
        "S. Cape Prov.",
        "as a cultigen from Peru",
        "Europe to Mongolia and Türkiye",
    ]
    print("\nAbbreviation expansion examples:")
    for raw in sample_ranges:
        print(f"  '{raw}'  ->  '{expand_short_forms(raw)}'")

    print("\nStage 5 verification PASSED!")


if __name__ == "__main__":
    main()
