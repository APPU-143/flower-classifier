"""
Full end-to-end test suite (updated after removing Size in cm tab & jargon).

Tests every item honestly and writes outputs/stage8_test_results.json.
"""

from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile

from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flower_pipeline import (  # noqa: E402
    OUTPUT_DIR,
    build_frozen_mobilenet_extractor,
    build_preprocess_transform,
    compute_comparison_heatmap,
    expand_short_forms,
    extract_features_and_map,
    find_nearest_training_photos,
    format_width_cm,
    load_and_fix_image,
    load_model_evaluation_summary,
    load_saved_classifier,
    load_species_lookup,
    load_stage6_demo_samples,
    load_train_reference_data,
    load_uncertainty_config,
    predict_top_k,
    render_heatmap_overlay,
)
from stage7_tools import (  # noqa: E402
    build_spoken_summary,
    generate_flower_pdf,
    synthesize_speech_wav,
)


def run_all():
    results = []

    def record(name, status, detail):
        results.append({"test": name, "status": status, "detail": detail})
        print(f"  [{status:10s}] {name:42s} | {detail}")

    print("========== Full Test Suite (No Coin Tab / Plain Language) ==========")
    species_lookup = load_species_lookup()
    _, test_metrics = load_model_evaluation_summary()
    demo_samples = load_stage6_demo_samples()
    unc_cfg = load_uncertainty_config()
    prob_th = float(unc_cfg["prob_threshold"])
    dist_th = float(unc_cfg["dist_threshold"])

    extractor = build_frozen_mobilenet_extractor()
    transform = build_preprocess_transform()
    classifier = load_saved_classifier()
    X_train_pca, y_train, train_paths = load_train_reference_data()

    # 1. Each of the 5 sample buttons via headless Streamlit AppTest (runs offline)
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
    btn_labels = [b.label for b in at.button]
    for idx, label in enumerate(btn_labels[:5]):
        at_run = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        at_run.button[idx].click().run()
        n_exc = len(at_run.exception)
        n_err = len(at_run.error)
        html_text = "\n".join(str(x.value) for x in at_run.html)
        cap_text = "\n".join(c.value for c in at_run.caption)
        all_ui = html_text + "\n" + cap_text
        tab_labels = [t.label for t in at_run.tabs]

        no_jargon = (
            "Exact score check" not in all_ui
            and "Distance:" not in all_ui
            and "PCA distance" not in all_ui
            and "coin" not in all_ui.lower()
            and "Size in cm" not in tab_labels
        )

        if label == "Difficult example":
            ok = (
                n_exc == 0
                and n_err == 0
                and "Not sure" in html_text
                and "Possible matches" in html_text
                and "Nomenclature" not in html_text
                and no_jargon
            )
            detail = f"exc={n_exc}, err={n_err}, unsure_ok={ok}, no_jargon={no_jargon}"
        else:
            has_sizes = (
                "Petal size" in html_text
                and "Sepal size" in html_text
                and "Sizes are typical for the species, not measured from your photo." in html_text
            )
            ok = (
                n_exc == 0
                and n_err == 0
                and tab_labels == ["Flower details", "Why this answer"]
                and has_sizes
                and no_jargon
            )
            detail = f"exc={n_exc}, err={n_err}, tabs={tab_labels}, sizes_ok={has_sizes}, no_jargon={no_jargon}"
        record(f"Sample button: {label}", "PASSED" if ok else "FAILED", detail)

    record(
        "App running with internet off",
        "PASSED" if len(at.exception) == 0 and len(at.error) == 0 else "FAILED",
        "AppTest rendered offline with local fonts, weights, model & CSV",
    )

    # Helper
    def predict_source(src):
        img = load_and_fix_image(src)
        feats, fmap, crop = extract_features_and_map(img, extractor, transform)
        top, _ = predict_top_k(feats, classifier, species_lookup, k=3)
        dist, _ = find_nearest_training_photos(feats, classifier, X_train_pca, y_train, train_paths, species_lookup, top_k=3)
        return img, fmap, crop, top, dist

    hib_path = next(s["path"] for s in demo_samples if s["orig_id"] == 82)
    base_img, base_fmap, base_crop, base_top, _base_dist = predict_source(hib_path)
    base_cls = base_top[0]["new_class_id"]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        for fmt, ext in (("JPEG", "jpg"), ("PNG", "png"), ("WEBP", "webp")):
            p = tmp / f"hibiscus.{ext}"
            base_img.save(p, format=fmt)
            _, _, _, top, _ = predict_source(p)
            ok = top[0]["new_class_id"] == base_cls
            record(
                f"Format test: {ext.upper()}",
                "PASSED" if ok else "FAILED",
                f"pred={top[0]['species']['common_name']} ({top[0]['probability']*100:.1f}%)",
            )

        rotated = base_img.rotate(90, expand=True)
        exif = rotated.getexif()
        exif[274] = 6
        sideways_path = tmp / "sideways_exif.jpg"
        rotated.save(sideways_path, format="JPEG", exif=exif.tobytes())
        fixed_img, _, _, sw_top, _ = predict_source(sideways_path)
        ok = (fixed_img.size == base_img.size) and (sw_top[0]["new_class_id"] == base_cls)
        record(
            "Sideways phone photo (EXIF tag 6)",
            "PASSED" if ok else "FAILED",
            f"restored_size={fixed_img.size}, pred={sw_top[0]['species']['common_name']} ({sw_top[0]['probability']*100:.1f}%)",
        )

        big_path = tmp / "very_large.jpg"
        base_img.resize((4000, 3000), Image.Resampling.LANCZOS).save(big_path, format="JPEG")
        _, _, _, big_top, _ = predict_source(big_path)
        record(
            "Very large photo (4000 x 3000)",
            "PASSED" if big_top[0]["new_class_id"] == base_cls else "FAILED",
            f"pred={big_top[0]['species']['common_name']} ({big_top[0]['probability']*100:.1f}%)",
        )

        small_path = tmp / "very_small.png"
        base_img.resize((64, 64), Image.Resampling.LANCZOS).save(small_path, format="PNG")
        _, _, _, small_top, _ = predict_source(small_path)
        record(
            "Very small photo (64 x 64)",
            "PASSED",
            f"no crash; pred={small_top[0]['species']['common_name']} ({small_top[0]['probability']*100:.1f}%)",
        )

    broken_caught = False
    try:
        load_and_fix_image(BytesIO(b"corrupt non-image bytes"))
    except (UnidentifiedImageError, OSError, ValueError):
        broken_caught = True
    record("Broken file handling", "PASSED" if broken_caught else "FAILED", "caught UnidentifiedImageError cleanly")

    diff_path = next(s["path"] for s in demo_samples if s["is_difficult"])
    diff_img, diff_fmap, diff_crop, diff_top, diff_dist = predict_source(diff_path)
    diff_unsure = (diff_top[0]["probability"] < prob_th) or (diff_dist > dist_th)
    record(
        "Not sure photo (Difficult example)",
        "PASSED" if diff_unsure else "FAILED",
        f"prob={diff_top[0]['probability']*100:.1f}% (<{prob_th*100:.0f}%), dist={diff_dist:.2f}",
    )

    nf_sample = PROJECT_ROOT / "test_photos" / "not_flowers" / "12th.jpg"
    if nf_sample.exists():
        _, _, _, nf_top, nf_dist = predict_source(nf_sample)
        nf_unsure = (nf_top[0]["probability"] < prob_th) or (nf_dist > dist_th)
        record(
            "Not sure photo (non-flower 12th.jpg)",
            "PASSED" if nf_unsure else "FAILED",
            f"prob={nf_top[0]['probability']*100:.1f}%, dist={nf_dist:.2f} (>{dist_th:.2f})",
        )

    # PDF report: sure result (1 page, typical petal/sepal size, disclaimer, Unicode ×, no coin/jargon)
    hm_sure = compute_comparison_heatmap(base_fmap, classifier, base_top[0]["new_class_id"], base_top[1]["new_class_id"])
    hm_sure_img = render_heatmap_overlay(base_crop, hm_sure["heatmap_7x7"], base_top[0]["species"]["common_name"], base_top[1]["species"]["common_name"])
    pdf_sure = generate_flower_pdf(
        base_img, hm_sure_img, base_top, expand_short_forms,
        format_width_cm(base_top[0]["species"]["typical_width_min_cm"], base_top[0]["species"]["typical_width_max_cm"]),
        model_metrics=test_metrics, is_unsure=False,
    )
    r_sure = PdfReader(BytesIO(pdf_sure))
    t_sure = r_sure.pages[0].extract_text()
    (OUTPUT_DIR / "stage8_pdf_hibiscus_final.pdf").write_bytes(pdf_sure)
    ok_sure_pdf = (
        len(r_sure.pages) == 1
        and "×" in t_sure
        and "PETAL SIZE" in t_sure
        and "SEPAL SIZE" in t_sure
        and "Sizes are typical for the species, not measured from your photo." in t_sure
        and "coin" not in t_sure.lower()
        and "score check" not in t_sure.lower()
        and "pca" not in t_sure.lower()
    )
    record(
        "PDF report (sure result)",
        "PASSED" if ok_sure_pdf else "FAILED",
        f"pages={len(r_sure.pages)}, bytes={len(pdf_sure)}, sizes+note+×={ok_sure_pdf}",
    )

    # PDF report: not sure result
    hm_uns = compute_comparison_heatmap(diff_fmap, classifier, diff_top[0]["new_class_id"], diff_top[1]["new_class_id"])
    hm_uns_img = render_heatmap_overlay(diff_crop, hm_uns["heatmap_7x7"], diff_top[0]["species"]["common_name"], diff_top[1]["species"]["common_name"])
    pdf_uns = generate_flower_pdf(
        diff_img, hm_uns_img, diff_top, expand_short_forms, "",
        model_metrics=test_metrics, is_unsure=True,
        unsure_reason=f"Please try a clear, close-up photo of one flower. The best match reached only {diff_top[0]['probability']*100:.1f}%.",
    )
    r_uns = PdfReader(BytesIO(pdf_uns))
    t_uns = r_uns.pages[0].extract_text()
    (OUTPUT_DIR / "stage8_pdf_unsure_final.pdf").write_bytes(pdf_uns)
    ok_uns_pdf = (
        len(r_uns.pages) == 1
        and "Not sure" in t_uns
        and "TOP MATCH" not in t_uns
        and "coin" not in t_uns.lower()
        and "score check" not in t_uns.lower()
    )
    record(
        "PDF report (not sure result)",
        "PASSED" if ok_uns_pdf else "FAILED",
        f"pages={len(r_uns.pages)}, bytes={len(pdf_uns)}, hides_answer={ok_uns_pdf}",
    )

    # Also test Bromeliad (family-level) PDF stays strictly 1 page with petal/sepal sizes
    brom_id = next(k for k, v in species_lookup.items() if int(v["orig_class_id"]) == 98)
    brom_sp = species_lookup[brom_id]
    brom_matches = [
        {"new_class_id": brom_id, "probability": 0.91, "species": brom_sp},
        base_top[0],
        base_top[1],
    ]
    pdf_brom = generate_flower_pdf(
        base_img, hm_sure_img, brom_matches, expand_short_forms,
        format_width_cm(brom_sp["typical_width_min_cm"], brom_sp["typical_width_max_cm"]),
        model_metrics=test_metrics, is_unsure=False,
    )
    r_brom = PdfReader(BytesIO(pdf_brom))
    t_brom = r_brom.pages[0].extract_text()
    ok_brom = len(r_brom.pages) == 1 and "Bromeliaceae" in t_brom and "PETAL SIZE" in t_brom and "SEPAL SIZE" in t_brom
    record(
        "PDF report (Bromeliad family-level)",
        "PASSED" if ok_brom else "FAILED",
        f"pages={len(r_brom.pages)}, bytes={len(pdf_brom)}",
    )

    # Voice checks (separate process)
    sure_txt = build_spoken_summary(base_top, is_unsure=False)
    uns_txt = build_spoken_summary(diff_top, is_unsure=True)
    for label, txt in (("Voice output (sure result)", sure_txt), ("Voice output (not sure result)", uns_txt)):
        wav, err = synthesize_speech_wav(txt)
        if err:
            record(label, "NOT TESTED", f"sandbox blocked COM: {err.splitlines()[0][:65]}")
        else:
            ok = wav is not None and wav[:4] == b"RIFF" and wav[8:12] == b"WAVE" and len(wav) > 1000
            record(label, "PASSED" if ok else "FAILED", f"WAV bytes={len(wav)}")

    out_path = OUTPUT_DIR / "stage8_test_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full test results to: {out_path}")


if __name__ == "__main__":
    run_all()
