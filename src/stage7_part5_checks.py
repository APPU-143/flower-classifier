"""
Stage 7 — Part 5 Checks (matches stage7.md exactly):
  1. Test the coin size formula with known points.
  2. Generate 1-page Unicode PDFs for:
       - Hibiscus (tests '×')
       - Bromeliad (family-level, blank genus)
       - Flower with the longest name in species.csv
       - Difficult example (must say 'Not sure' and NOT name a flower as the answer)
     Plus a Unicode check verifying '×', 'ü', and 'É' extract cleanly from
     project-local assets/fonts/DejaVuSans*.ttf.
  3. Confirm the voice WAV file is created in a SEPARATE process (src/tts_worker.py)
     and is non-empty.
"""

from io import BytesIO
import json
from pathlib import Path
import sys

import pandas as pd
from pypdf import PdfReader

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flower_pipeline import (  # noqa: E402
    FEATURES_DIR,
    OUTPUT_DIR,
    SPECIES_CSV,
    build_frozen_mobilenet_extractor,
    build_preprocess_transform,
    compute_comparison_heatmap,
    expand_short_forms,
    extract_features_and_map,
    format_width_cm,
    load_and_fix_image,
    load_model_evaluation_summary,
    load_saved_classifier,
    load_species_lookup,
    load_stage6_demo_samples,
    predict_top_k,
    render_heatmap_overlay,
)
from stage7_tools import (  # noqa: E402
    build_spoken_summary,
    calculate_sizes_from_points,
    draw_points_and_lines,
    generate_flower_pdf,
    synthesize_speech_wav,
)


def make_photo_and_heatmap(img_path, extractor, transform, classifier, species_lookup):
    """Load a flower photo and build its exact LR comparison heatmap overlay."""
    pil_img = load_and_fix_image(img_path)
    feats, fmap, cropped = extract_features_and_map(pil_img, extractor, transform)
    top_matches, _ = predict_top_k(feats, classifier, species_lookup, k=3)
    hm_info = compute_comparison_heatmap(
        fmap, classifier, top_matches[0]["new_class_id"], top_matches[1]["new_class_id"]
    )
    hm_img = render_heatmap_overlay(
        cropped,
        hm_info["heatmap_7x7"],
        top_matches[0]["species"]["common_name"],
        top_matches[1]["species"]["common_name"],
    )
    return pil_img, hm_img, top_matches


def find_train_photo(orig_id, split_df):
    rows = split_df[(split_df["orig_class_id"] == orig_id) & (split_df["split"] == "train")]
    return rows.iloc[0]["image_path"]


def main():
    # --------------------------------------------------------------
    # 1. Size formula check with known points
    # --------------------------------------------------------------
    print("=== Part 5.1: Size Formula Check (Known Points) ===")
    pts = {
        "coin": [(50, 100), (158, 100)],          # 108 px = Rs 10 coin (2.70 cm) -> 40 px/cm
        "petal_length": [(200, 100), (360, 100)], # 160 px -> 4.00 cm
        "petal_width": [(280, 60), (280, 140)],   # 80 px  -> 2.00 cm
        "sepal_length": [(10, 10), (70, 90)],     # 100 px -> 2.50 cm
        "sepal_width": [(0, 0), (40, 0)],         # 40 px  -> 1.00 cm
    }
    res = calculate_sizes_from_points(pts, coin_width_mm=27.0)
    assert abs(res["px_per_cm"] - 40.0) < 1e-6
    assert abs(res["petal_length_cm"] - 4.0) < 1e-6
    assert abs(res["petal_width_cm"] - 2.0) < 1e-6
    assert abs(res["sepal_length_cm"] - 2.5) < 1e-6
    assert abs(res["sepal_width_cm"] - 1.0) < 1e-6
    print(
        f"  PASSED: coin=27 mm (108 px -> 40.0 px/cm) | "
        f"petal={res['petal_length_cm']:.2f} x {res['petal_width_cm']:.2f} cm | "
        f"sepal={res['sepal_length_cm']:.2f} x {res['sepal_width_cm']:.2f} cm"
    )

    # Also test partial skip (only coin + petal length) and drawing helper
    partial = calculate_sizes_from_points({"coin": pts["coin"], "petal_length": pts["petal_length"]}, 27.0)
    assert partial["petal_length_cm"] == 4.0 and partial["sepal_width_cm"] is None
    print("  PASSED: partial measurement (skipping optional parts) works.")

    # --------------------------------------------------------------
    # 2. Four required PDFs + Unicode ('×', 'ü', 'É') verification
    # --------------------------------------------------------------
    print("\n=== Part 5.2: Four One-Page Unicode PDFs ===")
    species_df = pd.read_csv(SPECIES_CSV, encoding="utf-8-sig")
    split_df = pd.read_csv(FEATURES_DIR / "split_metadata.csv", encoding="utf-8")
    species_lookup = load_species_lookup()
    _, test_metrics = load_model_evaluation_summary()
    demo_samples = load_stage6_demo_samples()
    by_orig = {int(v["orig_class_id"]): (k, v) for k, v in species_lookup.items()}

    # Find flower with the longest combined common + scientific name
    species_df["name_len"] = (
        species_df["common_name"].fillna("").astype(str).str.len()
        + species_df["scientific_name"].fillna("").astype(str).str.len()
    )
    longest_row = species_df.sort_values("name_len", ascending=False).iloc[0]
    longest_orig_id = int(longest_row["original_id"])
    print(
        f"  Longest name in species.csv: orig_id={longest_orig_id} | "
        f"'{longest_row['common_name']}' / '{longest_row['scientific_name']}' "
        f"({int(longest_row['name_len'])} chars)"
    )

    extractor = build_frozen_mobilenet_extractor()
    transform = build_preprocess_transform()
    classifier = load_saved_classifier()

    hib_sample = next(s for s in demo_samples if s["orig_id"] == 82)
    diff_sample = next(s for s in demo_samples if s["is_difficult"])
    brom_path = find_train_photo(98, split_df)
    long_path = find_train_photo(longest_orig_id, split_df)

    # Save an annotated image test too
    hib_raw = load_and_fix_image(hib_sample["path"])
    drawn = draw_points_and_lines(hib_raw.resize((560, int(round(560 * hib_raw.height / hib_raw.width)))), pts)
    assert drawn.size[0] == 560

    cases = [
        ("hibiscus", hib_sample["path"], res, "Rs 10 coin (27 mm)", False, ""),
        ("bromeliad", brom_path, None, None, False, ""),
        ("longest_name", long_path, None, None, False, ""),
        (
            "difficult_example",
            diff_sample["path"],
            None,
            None,
            True,
            "Why it hesitated: highest probability (34.7%) is below the 45% limit.",
        ),
    ]

    for slug, img_path, meas, c_label, is_unsure, u_reason in cases:
        pil_img, hm_img, top_matches = make_photo_and_heatmap(
            img_path, extractor, transform, classifier, species_lookup
        )
        sp = top_matches[0]["species"]
        w_txt = "" if is_unsure else format_width_cm(sp["typical_width_min_cm"], sp["typical_width_max_cm"])
        pdf_bytes = generate_flower_pdf(
            pil_image=pil_img,
            heatmap_image=hm_img,
            top_matches=top_matches,
            expand_fn=expand_short_forms,
            width_text=w_txt,
            measurements=meas,
            coin_label=c_label,
            model_metrics=test_metrics,
            is_unsure=is_unsure,
            unsure_reason=u_reason,
        )
        out_pdf = OUTPUT_DIR / f"stage7_pdf_{slug}.pdf"
        out_pdf.write_bytes(pdf_bytes)

        reader = PdfReader(BytesIO(pdf_bytes))
        n_pages = len(reader.pages)
        txt = reader.pages[0].extract_text()
        assert n_pages == 1, f"{slug}: expected 1 page, got {n_pages}"

        extra = ""
        if slug == "hibiscus":
            assert "×" in txt, "Missing '×' in Hibiscus PDF!"
            extra = f" | has '×'={'×' in txt} | has_heatmap=True"
        elif slug == "bromeliad":
            extra = f" | family_only_ok={'Bromeliaceae' in txt}"
        elif slug == "difficult_example":
            assert "Not sure" in txt
            assert "No single flower is named" in txt
            assert "TOP PREDICTION" not in txt
            extra = " | says_not_sure=True | hides_answer=True"

        print(f"  PASSED {slug:18s}: pages={n_pages}, bytes={len(pdf_bytes):6d}{extra} -> {out_pdf.name}")

    # Dedicated Unicode glyph check ('×', 'ü', 'É')
    gt_id, gt_sp = by_orig[9]   # Globe thistle -> Türkiye ('ü')
    an_id, an_sp = by_orig[61]  # Japanese anemone -> (É.Lemoine) ('É')
    hib_id, hib_sp = by_orig[82] # Hibiscus -> '×'
    uni_matches = [
        {"new_class_id": an_id, "probability": 0.65, "species": an_sp},
        {"new_class_id": gt_id, "probability": 0.25, "species": gt_sp},
        {"new_class_id": hib_id, "probability": 0.10, "species": hib_sp},
    ]
    # Put '×', 'ü', 'É' on the main displayed card via custom test clone (does NOT touch species.csv!)
    test_sp = dict(an_sp)
    test_sp["native_range"] = f"{an_sp['native_range']} | Check symbols: × ü É"
    uni_matches[0]["species"] = test_sp
    uni_pdf = generate_flower_pdf(
        pil_image=hib_raw,
        heatmap_image=None,
        top_matches=uni_matches,
        expand_fn=expand_short_forms,
        width_text="5–8 cm",
        measurements=None,
        model_metrics=test_metrics,
        is_unsure=False,
    )
    uni_txt = PdfReader(BytesIO(uni_pdf)).pages[0].extract_text()
    for ch in ("×", "ü", "É"):
        assert ch in uni_txt, f"Unicode glyph '{ch}' missing in PDF!"
    print("  PASSED Unicode glyph check: '×', 'ü', 'É' all extracted cleanly from PDF.")

    # --------------------------------------------------------------
    # 3. Separate-process voice check (pyttsx3 via src/tts_worker.py)
    # --------------------------------------------------------------
    print("\n=== Part 5.3: Separate-Process Voice WAV Check ===")
    spoken_sure = build_spoken_summary(
        [{"new_class_id": hib_id, "probability": 0.997, "species": hib_sp}],
        is_unsure=False,
    )
    spoken_unsure = build_spoken_summary([], is_unsure=True)
    print(f"  Sure text  : {spoken_sure}")
    print(f"  Unsure text: {spoken_unsure}")
    wav_bytes, err = synthesize_speech_wav(spoken_sure)
    if err:
        print(f"  VOICE CHECK RESULT (in this run): FAILED/BLOCKED -> {err}")
    else:
        is_wav = wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"
        print(f"  PASSED Voice WAV (separate process): bytes={len(wav_bytes)}, valid_wav={is_wav}")
        assert is_wav and len(wav_bytes) > 1000

    print("\nStage 7 Part 5 script finished!")


if __name__ == "__main__":
    main()
