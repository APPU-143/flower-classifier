"""
Flower species classifier — Streamlit web app (green, white & yellow design).

Uses the shared ML pipeline in src/flower_pipeline.py and Stage 7 tools in
src/stage7_tools.py. Typical petal and sepal sizes come from species.csv.
No coin measurement, no technical jargon on user-facing screens.

Run with:
    streamlit run app.py
"""

from html import escape
import json
from pathlib import Path
import sys

from PIL import UnidentifiedImageError
import streamlit as st
import torch

HERE = Path(__file__).resolve().parent
SRC_DIR = HERE / "src"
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


# ------------------------------------------------------------------
# Page setup & stylesheet (all colours/fonts live in style.css + .streamlit/config.toml)
# ------------------------------------------------------------------
st.set_page_config(page_title="Flower species classifier", layout="wide")
st.html(f"<style>{(HERE / 'style.css').read_text(encoding='utf-8')}</style>")


def html(snippet):
    st.html(snippet)


def esc(val):
    return escape(str(val)) if val is not None else ""


# ------------------------------------------------------------------
# Cached models & metadata
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Looking at your photo...")
def load_models_and_refs():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = build_frozen_mobilenet_extractor(device)
    transform = build_preprocess_transform()
    classifier = load_saved_classifier()
    X_train_pca, y_train, train_paths = load_train_reference_data()
    return extractor, transform, classifier, device, X_train_pca, y_train, train_paths


@st.cache_data(show_spinner=False)
def load_cached_metadata():
    species_lookup = load_species_lookup()
    cv_df, test_metrics = load_model_evaluation_summary()
    demo_samples = load_stage6_demo_samples()
    uncertainty_cfg = load_uncertainty_config()

    part1_path = OUTPUT_DIR / "stage7_part1_checks.json"
    part1_info = {}
    if part1_path.exists():
        part1_info = json.loads(part1_path.read_text(encoding="utf-8"))

    return species_lookup, cv_df, test_metrics, demo_samples, uncertainty_cfg, part1_info


# ------------------------------------------------------------------
# Shared UI helpers (keep container keys matching style.css)
# ------------------------------------------------------------------
def bars(caption, matches):
    rows = "".join(
        f'<div class="bar"><span>{esc(name)}</span><b>{pct:.1f}%</b><i style="--w:{max(0.0, min(100.0, pct)):.2f}%"></i></div>'
        for name, pct in matches
    )
    html(f'<div class="bars"><div class="cap">{esc(caption)}</div>{rows}</div>')


def facts(title, rows):
    body = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in rows)
    html(f'<h2 class="h">{esc(title)}</h2><dl class="facts">{body}</dl>')


def reset_to_start():
    st.session_state.view = "start"
    st.session_state.analysis = None
    st.session_state.uploader_nonce = st.session_state.get("uploader_nonce", 0) + 1
    st.session_state.to_top = True


def scroll_to_top():
    """Open every new screen at its top, not where the last one was scrolled."""
    if st.session_state.pop("to_top", False):
        st.session_state.scroll_n = st.session_state.get("scroll_n", 0) + 1
        st.html(
            f"<script>/* {st.session_state.scroll_n} */"
            "document.querySelector('[data-testid=\"stMain\"]').scrollTo(0, 0)</script>",
            unsafe_allow_javascript=True,
        )


def topbar(on_idx):
    with st.container(
        key="topbar",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        html('<div class="brand">Flower species classifier</div>')
        with st.container(horizontal=True, width="content", gap="medium"):
            for i, (page, label) in enumerate(
                ((identify_page, "Identify"), (how_page, "How it works"))
            ):
                with st.container(key="nav_on" if i == on_idx else "nav_off", width="content"):
                    st.page_link(page, label=label)


# ------------------------------------------------------------------
# Core real analysis (runs once per uploaded/selected photo)
# ------------------------------------------------------------------
def run_analysis(image_source, img_key, source_label):
    species_lookup, _cv_df, test_metrics, _demos, uncertainty_cfg, _p1 = load_cached_metadata()

    try:
        pil_image = load_and_fix_image(image_source)
    except (UnidentifiedImageError, OSError, ValueError):
        st.session_state.upload_error = (
            "This file could not be opened as a valid image. "
            "Please upload a clear JPG, PNG, or WEBP photo."
        )
        return False

    st.session_state.upload_error = None
    with st.spinner("Looking at your photo..."):
        extractor, transform, classifier, device, X_train_pca, y_train, train_paths = load_models_and_refs()
        features, feature_map, cropped_pil = extract_features_and_map(
            pil_image, extractor, transform, device
        )
        top_matches, _all_probs = predict_top_k(features, classifier, species_lookup, k=3)
        nearest_dist, neighbors = find_nearest_training_photos(
            features, classifier, X_train_pca, y_train, train_paths, species_lookup, top_k=3
        )

        # Comparison heatmap (top 1 vs top 2)
        top_m, second_m = top_matches[0], top_matches[1]
        hm_info = compute_comparison_heatmap(
            feature_map, classifier, top_m["new_class_id"], second_m["new_class_id"]
        )
        hm_img = render_heatmap_overlay(
            cropped_pil,
            hm_info["heatmap_7x7"],
            top_m["species"]["common_name"],
            second_m["species"]["common_name"],
        )

        # Two-check "Not sure" rule (limits calibrated on training data only)
        prob_th = float(uncertainty_cfg["prob_threshold"])
        dist_th = float(uncertainty_cfg["dist_threshold"])
        top_prob = float(top_m["probability"])
        low_prob = top_prob < prob_th
        too_far = nearest_dist > dist_th
        is_unsure = low_prob or too_far

        # Plain-language explanation (no PCA distance numbers or technical jargon)
        unsure_reason = ""
        if is_unsure:
            if low_prob and too_far:
                unsure_reason = (
                    f"Please try a clear, close-up photo of one flower. This photo looks very "
                    f"different from the flowers the app knows, and the best match reached only {top_prob * 100:.1f}%."
                )
            elif low_prob:
                unsure_reason = (
                    f"Please try a clear, close-up photo of one flower. The best match reached "
                    f"only {top_prob * 100:.1f}%, and the app needs at least {prob_th * 100:.0f}%."
                )
            else:
                unsure_reason = (
                    "Please try a clear, close-up photo of one flower. "
                    "This photo looks very different from the flowers the app knows."
                )

    st.session_state.analysis = {
        "img_key": img_key,
        "source_label": source_label,
        "pil_image": pil_image,
        "cropped_pil": cropped_pil,
        "top_matches": top_matches,
        "neighbors": neighbors,
        "hm_img": hm_img,
        "is_unsure": is_unsure,
        "unsure_reason": unsure_reason,
        "test_metrics": test_metrics,
    }
    st.session_state.view = "unsure" if is_unsure else "result"
    st.session_state.to_top = True
    return True


def select_sample(sample):
    img_key = f"sample_{Path(sample['path']).stem}"
    run_analysis(sample["path"], img_key=img_key, source_label=sample["label"])


# ------------------------------------------------------------------
# Shared "Why this answer" block (plain language only — no score math or distances)
# ------------------------------------------------------------------
def render_why_block(data):
    top_m = data["top_matches"][0]
    second_m = data["top_matches"][1]
    top_name = top_m["species"]["common_name"]
    second_name = second_m["species"]["common_name"]

    a, b = st.columns([1, 1.5], gap="large")
    with a:
        st.image(data["hm_img"], width="stretch")
    with b:
        html(
            f'<p class="big">Red areas pushed the model toward {esc(top_name)} '
            f'instead of {esc(second_name)}, while blue areas favoured {esc(second_name)}.</p>'
            '<div style="margin:14px 0 8px;"><b>Most similar training photos</b></div>'
        )
        cols = st.columns(3, gap="small")
        for col, nb in zip(cols, data["neighbors"]):
            with col:
                try:
                    nb_img = load_and_fix_image(nb["path"])
                    col.image(nb_img, width="stretch")
                except (UnidentifiedImageError, OSError, ValueError):
                    col.caption("Photo unavailable")
                nb_name = nb["species"]["common_name"]
                diff_txt = (
                    '<div class="note" style="padding:4px 8px;margin:4px 0 0;font-size:12px;font-weight:600;">'
                    'Different flower</div>'
                    if nb["new_class_id"] != top_m["new_class_id"]
                    else ""
                )
                html(
                    f'<div style="font-size:14px;font-weight:600;margin-top:4px;">{esc(nb_name)}</div>'
                    f'{diff_txt}'
                )


def render_pdf_and_voice_buttons(data):
    """Download PDF, Read aloud, and Try another photo buttons + inline audio player."""
    top_sp = data["top_matches"][0]["species"]
    width_text = (
        "" if data["is_unsure"] else format_width_cm(top_sp["typical_width_min_cm"], top_sp["typical_width_max_cm"])
    )

    pdf_bytes = generate_flower_pdf(
        pil_image=data["pil_image"],
        heatmap_image=data["hm_img"],
        top_matches=data["top_matches"],
        expand_fn=expand_short_forms,
        width_text=width_text,
        model_metrics=data["test_metrics"],
        is_unsure=data["is_unsure"],
        unsure_reason=data["unsure_reason"],
    )
    safe_name = "not_sure" if data["is_unsure"] else str(top_sp["common_name"]).lower().replace(" ", "_")

    spoken_text = build_spoken_summary(data["top_matches"], is_unsure=data["is_unsure"])
    audio_key = f"voice_{data['img_key']}_{data['is_unsure']}"

    with st.container(horizontal=True):
        if data["is_unsure"]:
            with st.container(key="main_action", width="content"):
                st.button("Try another photo", on_click=reset_to_start)
            st.download_button(
                "Download PDF",
                pdf_bytes,
                file_name=f"flower_report_{safe_name}.pdf",
                mime="application/pdf",
            )
            read_clicked = st.button("Read aloud", key=f"read_{data['img_key']}_u")
        else:
            st.download_button(
                "Download PDF",
                pdf_bytes,
                file_name=f"flower_report_{safe_name}.pdf",
                mime="application/pdf",
            )
            read_clicked = st.button("Read aloud", key=f"read_{data['img_key']}_r")
            st.button("Try another photo", on_click=reset_to_start)

    if read_clicked:
        with st.spinner("Making voice audio..."):
            wav_bytes, err = synthesize_speech_wav(spoken_text)
        if err:
            st.warning(err)
        else:
            st.session_state["voice_key"] = audio_key
            st.session_state["voice_wav"] = wav_bytes

    if st.session_state.get("voice_key") == audio_key and st.session_state.get("voice_wav"):
        st.audio(st.session_state["voice_wav"], format="audio/wav")


# ------------------------------------------------------------------
# Screen 1: Start
# ------------------------------------------------------------------
def start_screen():
    _sp, _cv, _tm, demo_samples, _unc, _p1 = load_cached_metadata()
    hero_path = HERE / "static" / "start_picture.png"

    if "uploader_nonce" not in st.session_state:
        st.session_state.uploader_nonce = 0

    with st.container(key="band"):
        left, right = st.columns([1, 1], gap="large", vertical_alignment="center")
        with left:
            html(
                '<h1 class="name long">Which flower is this?</h1>'
                '<p class="lead">Upload one clear, close-up photo to get its name and details.</p>'
            )
            uploaded = st.file_uploader(
                "Flower photo",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
                key=f"uploader_{st.session_state.uploader_nonce}",
            )
            if st.session_state.get("upload_error"):
                st.error(st.session_state.upload_error)

            if uploaded is not None:
                img_key = f"upload_{uploaded.name}_{uploaded.size}"
                if run_analysis(uploaded, img_key=img_key, source_label=uploaded.name):
                    st.rerun()

        if hero_path.exists():
            with right:
                html(
                    "<style>.st-key-hero_pic img{border-radius:0!important;"
                    "background:transparent!important;object-fit:contain!important;"
                    "width:100%!important;height:auto!important;}</style>"
                )
                with st.container(key="hero_pic"):
                    st.image(str(hero_path))

    with st.container(key="body"):
        html('<h2 class="h">No photo? Try one of these</h2>')
        sample_cols = st.columns(len(demo_samples), gap="medium")
        for col, sample in zip(sample_cols, demo_samples):
            with col:
                col.image(sample["path"], width="stretch")
                col.button(
                    sample["label"],
                    key=f"sample_{Path(sample['path']).stem}",
                    on_click=select_sample,
                    args=(sample,),
                    width="stretch",
                )


# ------------------------------------------------------------------
# Screen 2: Result (sure)
# ------------------------------------------------------------------
def result_screen():
    data = st.session_state.get("analysis")
    if data is None:
        reset_to_top_start()
        return

    top_m = data["top_matches"][0]
    sp = top_m["species"]
    common_name = str(sp["common_name"])
    long_cls = " long" if len(common_name) > 14 else ""
    author_text = f" {esc(sp['author'])}" if str(sp.get("author", "")).strip() else ""

    with st.container(key="band"):
        photo, info = st.columns([1, 1.35], gap="large", vertical_alignment="center")
        photo.image(data["pil_image"], width="stretch")
        with info:
            html(
                f'<h1 class="name{long_cls}">{esc(common_name)}</h1>'
                f'<p class="sci"><i>{esc(sp["scientific_name"])}</i>{author_text}</p>'
            )
            bars(
                "Top 3 matches",
                [(m["species"]["common_name"], m["probability"] * 100.0) for m in data["top_matches"]],
            )
            render_pdf_and_voice_buttons(data)

    with st.container(key="tabs"):
        details_tab, why_tab = st.tabs(["Flower details", "Why this answer"])

        with details_tab:
            a, b = st.columns(2, gap="large")
            with a:
                width_text = format_width_cm(sp["typical_width_min_cm"], sp["typical_width_max_cm"])
                facts(
                    "What it looks like",
                    [
                        ("Colour", str(sp["colour"])),
                        ("Petals", str(sp["petals"])),
                        ("Petal size", str(sp.get("petal_size", ""))),
                        ("Sepals", str(sp["sepals"])),
                        ("Sepal size", str(sp.get("sepal_size", ""))),
                        ("Special", str(sp["special_characters"])),
                        ("Width", f"{width_text} (typical, approximate)"),
                    ],
                )
            with b:
                raw_genus = str(sp.get("genus", "")).strip()
                genus_disp = raw_genus if raw_genus else "Not applicable (family level)"
                facts(
                    "Nomenclature",
                    [
                        ("Rank", str(sp["rank"]).capitalize()),
                        ("Genus", genus_disp),
                        ("Family", str(sp["family"])),
                        ("Order", str(sp["order"])),
                        ("Origin", expand_short_forms(sp.get("native_range", ""))),
                    ],
                )
            html('<p class="soft" style="margin:14px 0 0;font-size:15px;">Sizes are typical for the species, not measured from your photo.</p>')
            note_text = str(sp.get("name_note", "")).strip()
            if note_text:
                html(f'<p class="note"><b>Note:</b> {esc(note_text)}</p>')

        with why_tab:
            render_why_block(data)


# ------------------------------------------------------------------
# Screen 3: Not sure
# ------------------------------------------------------------------
def unsure_screen():
    data = st.session_state.get("analysis")
    if data is None:
        reset_to_top_start()
        return

    with st.container(key="band_unsure"):
        photo, info = st.columns([1, 1.35], gap="large", vertical_alignment="center")
        photo.image(data["pil_image"], width="stretch")
        with info:
            html(
                '<h1 class="name">Not sure</h1>'
                f'<p class="lead">{esc(data["unsure_reason"])}</p>'
            )
            bars(
                "Possible matches",
                [(m["species"]["common_name"], m["probability"] * 100.0) for m in data["top_matches"]],
            )
            render_pdf_and_voice_buttons(data)

    with st.container(key="body"):
        html('<h2 class="h" style="margin-bottom:14px;">Why this answer</h2>')
        render_why_block(data)


def reset_to_top_start():
    st.session_state.view = "start"
    st.session_state.analysis = None
    start_screen()


# ------------------------------------------------------------------
# Pages
# ------------------------------------------------------------------
def identify():
    topbar(0)
    view = st.session_state.get("view", "start")
    {"start": start_screen, "result": result_screen, "unsure": unsure_screen}.get(view, start_screen)()
    scroll_to_top()


def how():
    topbar(1)
    _sp, cv_df, test_metrics, _demos, _unc, _part1 = load_cached_metadata()

    pca_dims = int(test_metrics.get("pca_n_components_fitted", 877))
    num_classes = int(test_metrics.get("num_classes", 101))
    test_photos = int(test_metrics.get("test_photos", 1624))
    test_acc = test_metrics["test_accuracy"] * 100.0
    test_top3 = test_metrics["test_top3_accuracy"] * 100.0

    steps = [
        ("Photo", "Cropped to a square and resized to 224 × 224"),
        ("Numbers", "A frozen MobileNetV2 turns it into 1,280 numbers"),
        ("PCA", f"Keeps the {pca_dims} most useful combinations"),
        ("Logistic regression", f"Gives each of {num_classes} flowers a probability"),
        ("Answer", "Shown only if the app is sure enough"),
    ]

    with st.container(key="band"):
        html(
            '<h1 class="name long">From a photo to a flower name</h1>'
            '<div class="flow">'
            + "".join(f"<div><b>{esc(title)}</b>{esc(desc)}</div>" for title, desc in steps)
            + "</div>"
        )

    with st.container(key="body"):
        a, b = st.columns([1.7, 1], gap="large")
        with a:
            winner = test_metrics["chosen_model"]
            algo_rows = []
            for _, row in cv_df.iterrows():
                name = str(row["algorithm"])
                acc = float(row["mean_cv_accuracy"]) * 100.0
                best_cls = " best" if name == winner else ""
                algo_rows.append(
                    f'<div class="algo{best_cls}"><span>{esc(name)}</span>'
                    f'<i style="--w:{acc:.2f}%"></i><span>{acc:.2f}%</span></div>'
                )
            html(
                '<h2 class="h">Six machine learning algorithms compared</h2>'
                '<p class="soft">Average accuracy in 5-fold cross-validation</p>'
                + "".join(algo_rows)
            )
        with b:
            html(
                f'<p class="fig">{test_acc:.2f}%</p>'
                f'<p class="figt">correct on {test_photos:,} unseen test photos</p>'
                f'<p class="fig">{test_top3:.2f}%</p>'
                '<p class="figt">had the right flower in the top 3</p>'
                '<p class="fig">19 of 20</p>'
                '<p class="figt">photos without a flower were refused</p>'
            )


identify_page = st.Page(identify, title="Identify", default=True)
how_page = st.Page(how, title="How it works", url_path="how")
st.navigation([identify_page, how_page], position="hidden").run()
