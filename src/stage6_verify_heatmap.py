"""
Stage 6 verification: confirm the exact Logistic Regression heatmap math
and save a side-by-side visual check image.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flower_pipeline import (  # noqa: E402
    OUTPUT_DIR,
    build_frozen_mobilenet_extractor,
    build_preprocess_transform,
    compute_comparison_heatmap,
    extract_features_and_map,
    extract_single_image_features,
    find_nearest_training_photos,
    load_and_fix_image,
    load_saved_classifier,
    load_species_lookup,
    load_stage6_demo_samples,
    load_train_reference_data,
    render_heatmap_overlay,
)


def main():
    ext = build_frozen_mobilenet_extractor()
    tr = build_preprocess_transform()
    clf = load_saved_classifier()
    sp = load_species_lookup()
    Xp, yt, tp = load_train_reference_data()
    tp_set = set(tp)
    samples = load_stage6_demo_samples()

    print("========== Stage 6 Exact LR Heatmap Verification ==========")
    overlays = []
    for s in samples:
        img = load_and_fix_image(s["path"])
        f, fmap, crop = extract_features_and_map(img, ext, tr)
        f_ref = extract_single_image_features(img, ext, tr)
        assert np.max(np.abs(f - f_ref)) < 1e-5, "Pooled feature mismatch!"

        top, _ = predict_top_k_wrap(f, clf, sp)
        hm = compute_comparison_heatmap(
            fmap, clf, top[0]["new_class_id"], top[1]["new_class_id"]
        )
        dist, nbs = find_nearest_training_photos(f, clf, Xp, yt, tp, sp, top_k=3)
        assert all(nb["path"] in tp_set for nb in nbs), "Neighbor not from training set!"
        assert hm["abs_error"] < 1e-3, f"Heatmap sum error too high: {hm['abs_error']}"

        nn_names = [nb["species"]["common_name"] for nb in nbs]
        print(
            f"  {s['label']:18s} | {top[0]['species']['common_name']} vs {top[1]['species']['common_name']} | "
            f"sum+bias={hm['sum_plus_bias']:+.5f} | real_gap={hm['actual_score_diff']:+.5f} | "
            f"abs_err={hm['abs_error']:.2e} | dist={dist:.2f} | nn={nn_names}"
        )

        if s["label"] in ("Hibiscus", "Difficult example"):
            overlays.append((
                f"{s['label']}: {top[0]['species']['common_name']} vs {top[1]['species']['common_name']}",
                render_heatmap_overlay(
                    crop,
                    hm["heatmap_7x7"],
                    top[0]["species"]["common_name"],
                    top[1]["species"]["common_name"],
                ),
            ))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.1))
    fig.patch.set_facecolor("#FFFFFF")
    for ax, (title, im) in zip(axes, overlays):
        ax.imshow(im)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#3B1E6D")
        ax.axis("off")
    plt.tight_layout()
    save_path = OUTPUT_DIR / "stage6_heatmap_check.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved heatmap visual check to: {save_path}")
    print("Stage 6 heatmap math PASSED!")


def predict_top_k_wrap(f, clf, sp):
    from flower_pipeline import predict_top_k
    return predict_top_k(f, clf, sp, k=3)


if __name__ == "__main__":
    main()
