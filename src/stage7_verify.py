"""
Stage 7 verification:
  1. Verifies coin-based petal and sepal size math.
  2. Generates 3 sample PDF reports (Hibiscus with '×' and coin measurements,
     Globe thistle with 'Türkiye' and no coin, and an uncertain example).
  3. Confirms every PDF is strictly 1 page and preserves Unicode characters.
  4. Tests offline pyttsx3 WAV generation.
"""

from io import BytesIO
from pathlib import Path
import sys

from pypdf import PdfReader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flower_pipeline import (  # noqa: E402
    OUTPUT_DIR,
    expand_short_forms,
    format_width_cm,
    load_and_fix_image,
    load_model_evaluation_summary,
    load_species_lookup,
    load_stage6_demo_samples,
)
from stage7_tools import (  # noqa: E402
    build_spoken_summary,
    calculate_flower_sizes,
    generate_flower_pdf,
    synthesize_speech_wav,
)


def main():
    # 1. Coin math check
    print("=== 1. Coin Measurement Math Check ===")
    res = calculate_flower_sizes(
        coin_p1=(100, 200),
        coin_p2=(200, 200),       # 100 px
        coin_diameter_cm=2.50,    # -> 40 px/cm
        petal_len_pts=((0, 0), (160, 0)),   # 160 px -> 4.00 cm
        petal_wid_pts=((0, 0), (0, 80)),    # 80 px  -> 2.00 cm
        sepal_len_pts=((0, 0), (60, 80)),   # 100 px -> 2.50 cm
        sepal_wid_pts=((0, 0), (40, 0)),    # 40 px  -> 1.00 cm
    )
    assert abs(res["px_per_cm"] - 40.0) < 1e-6
    assert abs(res["petal_length_cm"] - 4.0) < 1e-6
    assert abs(res["petal_width_cm"] - 2.0) < 1e-6
    assert abs(res["sepal_length_cm"] - 2.5) < 1e-6
    assert abs(res["sepal_width_cm"] - 1.0) < 1e-6
    print(
        f"  PASSED: scale={res['px_per_cm']:.1f} px/cm | "
        f"petal={res['petal_length_cm']:.2f} x {res['petal_width_cm']:.2f} cm | "
        f"sepal={res['sepal_length_cm']:.2f} x {res['sepal_width_cm']:.2f} cm"
    )

    # 2. PDF generation & Unicode verification
    print("\n=== 2. One-Page Unicode PDF Check ===")
    species_lookup = load_species_lookup()
    _, test_metrics = load_model_evaluation_summary()
    demo_samples = load_stage6_demo_samples()
    hib_sample = next(s for s in demo_samples if s["orig_id"] == 82)
    hib_img = load_and_fix_image(hib_sample["path"])

    # Helper to find species dict by orig_class_id
    by_orig = {int(v["orig_class_id"]): (k, v) for k, v in species_lookup.items()}

    hib_id, hib_sp = by_orig[82]       # Hibiscus × rosa-sinensis
    gt_id, gt_sp = by_orig[9]          # Globe thistle -> Türkiye
    an_id, an_sp = by_orig[61]         # Japanese anemone -> (É.Lemoine)
    ant_id, ant_sp = by_orig[79]       # Anthurium -> André

    # PDF A: Hibiscus with coin measurements & '×' symbol
    hib_matches = [
        {"new_class_id": hib_id, "probability": 0.997, "species": hib_sp},
        {"new_class_id": gt_id, "probability": 0.002, "species": gt_sp},
        {"new_class_id": an_id, "probability": 0.001, "species": an_sp},
    ]
    hib_pdf = generate_flower_pdf(
        pil_image=hib_img,
        top_matches=hib_matches,
        expand_fn=expand_short_forms,
        width_text=format_width_cm(hib_sp["typical_width_min_cm"], hib_sp["typical_width_max_cm"]),
        measurements=res,
        coin_label="Indian ₹2 coin (2.50 cm)",
        model_metrics=test_metrics,
        is_unsure=False,
    )
    hib_pdf_path = OUTPUT_DIR / "stage7_sample_hibiscus.pdf"
    hib_pdf_path.write_bytes(hib_pdf)
    reader_a = PdfReader(BytesIO(hib_pdf))
    text_a = reader_a.pages[0].extract_text()
    assert len(reader_a.pages) == 1, f"Expected 1 page, got {len(reader_a.pages)}"
    assert "×" in text_a, "Missing '×' symbol in PDF text!"
    assert "₹" in text_a, "Missing '₹' symbol in PDF text!"
    print(f"  PASSED Hibiscus PDF: pages={len(reader_a.pages)}, bytes={len(hib_pdf)}, has '×'={'×' in text_a}, has '₹'={'₹' in text_a}")

    # PDF B: Globe thistle + Japanese anemone author (tests ü, É, é)
    unicode_matches = [
        {"new_class_id": gt_id, "probability": 0.912, "species": gt_sp},
        {"new_class_id": an_id, "probability": 0.055, "species": an_sp},
        {"new_class_id": ant_id, "probability": 0.033, "species": ant_sp},
    ]
    uni_pdf = generate_flower_pdf(
        pil_image=hib_img,
        top_matches=unicode_matches,
        expand_fn=expand_short_forms,
        width_text=format_width_cm(gt_sp["typical_width_min_cm"], gt_sp["typical_width_max_cm"]),
        measurements=None,
        model_metrics=test_metrics,
        is_unsure=False,
    )
    uni_pdf_path = OUTPUT_DIR / "stage7_sample_unicode.pdf"
    uni_pdf_path.write_bytes(uni_pdf)
    reader_b = PdfReader(BytesIO(uni_pdf))
    text_b = reader_b.pages[0].extract_text()
    assert len(reader_b.pages) == 1
    assert "Türkiye" in text_b, "Missing 'Türkiye' in PDF text!"
    assert "approximate" in text_b.lower()
    print(f"  PASSED Unicode PDF : pages={len(reader_b.pages)}, bytes={len(uni_pdf)}, has 'Türkiye'={'Türkiye' in text_b}")

    # PDF C: Uncertain case
    diff_sample = next(s for s in demo_samples if s["is_difficult"])
    diff_img = load_and_fix_image(diff_sample["path"])
    unsure_pdf = generate_flower_pdf(
        pil_image=diff_img,
        top_matches=hib_matches,
        expand_fn=expand_short_forms,
        width_text="",
        measurements=None,
        model_metrics=test_metrics,
        is_unsure=True,
        unsure_reason="Why it hesitated: highest probability (34.7%) is below the 45% limit.",
    )
    unsure_pdf_path = OUTPUT_DIR / "stage7_sample_uncertain.pdf"
    unsure_pdf_path.write_bytes(unsure_pdf)
    reader_c = PdfReader(BytesIO(unsure_pdf))
    text_c = reader_c.pages[0].extract_text()
    assert len(reader_c.pages) == 1
    assert "Not sure" in text_c
    print(f"  PASSED Unsure PDF  : pages={len(reader_c.pages)}, bytes={len(unsure_pdf)}, has 'Not sure'={'Not sure' in text_c}")

    # 3. Offline voice check (pyttsx3)
    print("\n=== 3. Offline Voice Output Check (pyttsx3) ===")
    spoken = build_spoken_summary(
        hib_matches,
        measurements=res,
        width_text="8–15 cm",
        is_unsure=False,
    )
    print(f"  Text: {spoken}")
    wav_bytes, err = synthesize_speech_wav(spoken)
    if err:
        print(f"  Voice warning (non-fatal): {err}")
    else:
        is_wav = wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"
        print(f"  PASSED Voice WAV   : bytes={len(wav_bytes)}, valid_wav_header={is_wav}")
        assert is_wav

    print("\nStage 7 verification PASSED!")


if __name__ == "__main__":
    main()
