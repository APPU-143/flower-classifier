"""
Stage 5: Botanical Streamlit App for Flower Species Classification.

Uses the shared pipeline in src/flower_pipeline.py so every uploaded photo
goes through the EXACT SAME preprocessing and frozen MobileNetV2 extractor
used in Stage 2, followed by the saved Stage 3 Logistic Regression pipeline.

Run with:
    streamlit run app.py
"""

import html
from pathlib import Path
import sys

from PIL import UnidentifiedImageError
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
import torch

# Make sure src/ imports work when running `streamlit run app.py` from project root
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flower_pipeline import (  # noqa: E402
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
    MEASUREMENT_PARTS,
    PART_LABEL_MAP,
    build_spoken_summary,
    calculate_sizes_from_points,
    draw_points_and_lines,
    generate_flower_pdf,
    resize_for_clicking,
    synthesize_speech_wav,
)


# ------------------------------------------------------------------
# Page configuration & botanical theme styling
# ------------------------------------------------------------------
st.set_page_config(
    page_title="FloraID — Flower Species Classifier",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,400;1,500&display=swap');

:root {
    --violet: #3B1E6D;
    --violet-mid: #5E3A96;
    --lilac: #F6F1FC;
    --lilac-border: #E2D6F3;
    --gold: #C99700;
    --gold-soft: #FDF6DB;
    --ink: #241D30;
    --muted: #665B78;
}

/* White canvas, clean sans-serif body */
.stApp {
    background-color: #FFFFFF;
    color: var(--ink);
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

/* Comfortable max width and spacing */
.block-container {
    max-width: 1120px;
    padding-top: 2.2rem;
    padding-bottom: 3.5rem;
}

/* Hide default Streamlit hamburger / footer clutter gently */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] { background: rgba(255, 255, 255, 0.9); }

/* Hero header */
.hero-wrap {
    border-top: 4px solid var(--violet);
    border-bottom: 1px solid var(--lilac-border);
    padding: 1.5rem 0 1.4rem 0;
    margin-bottom: 1.8rem;
}
.hero-eyebrow {
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 0.35rem;
}
.hero-title {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-size: 2.4rem;
    font-weight: 700;
    color: var(--violet);
    line-height: 1.15;
    margin: 0 0 0.5rem 0;
}
.hero-subtitle {
    font-size: 1rem;
    color: var(--muted);
    max-width: 680px;
    line-height: 1.55;
    margin: 0;
}

/* Subtle section headings */
.section-kicker {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: var(--gold);
    margin: 0.3rem 0 0.35rem 0;
}
.section-heading {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-size: 1.45rem;
    font-weight: 600;
    color: var(--violet);
    margin: 0 0 0.8rem 0;
}

/* Result header card */
.result-card {
    background-color: var(--lilac);
    border: 1px solid var(--lilac-border);
    border-left: 5px solid var(--violet);
    border-radius: 12px;
    padding: 1.5rem 1.7rem;
    margin-bottom: 1.2rem;
}
.species-common {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-size: 2.15rem;
    font-weight: 700;
    color: var(--violet);
    line-height: 1.15;
    margin: 0 0 0.35rem 0;
}
.species-scientific {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-size: 1.15rem;
    color: var(--ink);
    margin: 0 0 1.0rem 0;
}
.species-scientific em {
    font-style: italic;
}
.prob-pill {
    display: inline-block;
    background-color: var(--gold-soft);
    border: 1px solid #EED682;
    color: #5C4300;
    font-weight: 600;
    font-size: 0.88rem;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
}

/* Top-3 probability bars */
.match-row {
    margin-bottom: 0.85rem;
}
.match-label-line {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
    margin-bottom: 0.28rem;
}
.match-name {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-size: 1.02rem;
    color: var(--ink);
    font-weight: 600;
}
.match-name-secondary {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-size: 0.96rem;
    color: var(--muted);
    font-weight: 500;
}
.match-pct {
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--violet);
    white-space: nowrap;
}
.bar-track {
    width: 100%;
    height: 10px;
    background-color: #EDE6F7;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill-primary {
    height: 100%;
    background: linear-gradient(90deg, var(--violet), var(--violet-mid));
    border-radius: 999px;
}
.bar-fill-secondary {
    height: 100%;
    background-color: #A68ED1;
    border-radius: 999px;
}

/* Lilac detail panels */
.info-panel {
    background-color: var(--lilac);
    border: 1px solid var(--lilac-border);
    border-radius: 12px;
    padding: 1.3rem 1.5rem;
    height: 100%;
    margin-bottom: 1rem;
}
.info-panel-title {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-size: 1.2rem;
    font-weight: 600;
    color: var(--violet);
    border-bottom: 1px solid var(--lilac-border);
    padding-bottom: 0.5rem;
    margin: 0 0 0.9rem 0;
}
.detail-item {
    margin-bottom: 0.72rem;
}
.detail-item:last-child {
    margin-bottom: 0;
}
.detail-label {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.12rem;
}
.detail-value {
    font-size: 0.96rem;
    color: var(--ink);
    line-height: 1.48;
}
.approx-tag {
    display: inline-block;
    background-color: var(--gold-soft);
    border: 1px solid #EED682;
    color: #5C4300;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
    margin-left: 0.35rem;
    vertical-align: middle;
}

/* Note callout for name_note */
.note-box {
    background-color: var(--gold-soft);
    border-left: 4px solid var(--gold);
    border-radius: 6px;
    padding: 0.75rem 1rem;
    margin-top: 0.9rem;
    font-size: 0.9rem;
    color: #4A3700;
    line-height: 1.45;
}

/* "Not sure" card (soft yellow/lilac, calm and clear) */
.unsure-card {
    background-color: var(--gold-soft);
    border: 1px solid #EED682;
    border-left: 5px solid var(--gold);
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
}
.unsure-title {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: #5C4300;
    line-height: 1.25;
    margin: 0 0 0.45rem 0;
}
.unsure-reason {
    font-size: 0.92rem;
    color: #4A3700;
    line-height: 1.5;
    margin: 0;
}

/* Neighbor photo caption card */
.neighbor-caption {
    background-color: var(--lilac);
    border: 1px solid var(--lilac-border);
    border-radius: 8px;
    padding: 0.55rem 0.65rem;
    margin-top: 0.4rem;
    font-size: 0.84rem;
    line-height: 1.35;
}
.neighbor-name {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-weight: 600;
    color: var(--violet);
    font-size: 0.92rem;
}
.neighbor-sci {
    font-style: italic;
    color: var(--muted);
    font-size: 0.78rem;
}
.neighbor-meta {
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 0.18rem;
}
.neighbor-diff-tag {
    display: inline-block;
    background-color: var(--gold-soft);
    border: 1px solid #EED682;
    color: #5C4300;
    font-size: 0.68rem;
    font-weight: 600;
    padding: 0.08rem 0.42rem;
    border-radius: 999px;
    margin-top: 0.25rem;
}

/* Sample & regular buttons */
div.stButton > button {
    background-color: #FFFFFF;
    color: var(--violet);
    border: 1px solid var(--lilac-border);
    border-radius: 8px;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    font-size: 0.88rem;
    font-weight: 500;
    padding: 0.45rem 0.85rem;
    transition: all 0.15s ease;
    width: 100%;
}
div.stButton > button:hover {
    background-color: var(--lilac);
    border-color: var(--violet);
    color: var(--violet);
}

/* File uploader framing */
div[data-testid="stFileUploader"] {
    background-color: var(--lilac);
    border: 1px dashed #BFAAD9;
    border-radius: 12px;
    padding: 0.9rem 1rem;
}

/* Clean rounded preview image */
div[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid var(--lilac-border);
}

/* Divider */
.subtle-rule {
    border: none;
    border-top: 1px solid var(--lilac-border);
    margin: 2.2rem 0 1.6rem 0;
}

/* Stat cards in How it works */
.metric-tile {
    background-color: var(--lilac);
    border: 1px solid var(--lilac-border);
    border-top: 3px solid var(--gold);
    border-radius: 10px;
    padding: 1rem 1.1rem;
    text-align: center;
    margin-bottom: 0.8rem;
}
.metric-number {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif;
    font-size: 1.85rem;
    font-weight: 700;
    color: var(--violet);
    line-height: 1.15;
}
.metric-caption {
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: 0.2rem;
}

/* Model table */
.algo-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.92rem;
    margin-top: 0.5rem;
}
.algo-table th {
    text-align: left;
    font-size: 0.75rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--violet);
    border-bottom: 2px solid var(--violet);
    padding: 0.6rem 0.7rem;
}
.algo-table td {
    border-bottom: 1px solid var(--lilac-border);
    padding: 0.58rem 0.7rem;
    color: var(--ink);
}
.algo-table tr.winner-row td {
    background-color: var(--lilac);
    font-weight: 600;
    color: var(--violet);
}

/* Responsive adjustments for phone screens */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1.2rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .hero-title {
        font-size: 1.75rem;
    }
    .species-common {
        font-size: 1.6rem;
    }
    .result-card, .info-panel {
        padding: 1.1rem 1.15rem;
    }
    .algo-table {
        font-size: 0.82rem;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Cached resources (loaded ONCE per session/server so the app stays fast)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading flower recognition models...")
def load_models_and_transforms():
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
    return species_lookup, cv_df, test_metrics, demo_samples, uncertainty_cfg


# ------------------------------------------------------------------
# Display helpers
# ------------------------------------------------------------------
def esc(value):
    """Safely HTML-escape text while preserving Unicode characters (×, é, ü)."""
    return html.escape(str(value)) if value is not None else ""


def render_top3_bars(matches, uncertain=False):
    """Render the top 3 species matches as clean violet probability bars."""
    parts = []
    for rank, match in enumerate(matches):
        sp = match["species"]
        pct = match["probability"] * 100.0
        pct_width = max(0.8, min(100.0, pct))
        name_class = "match-name" if (rank == 0 and not uncertain) else "match-name-secondary"
        fill_class = "bar-fill-primary" if (rank == 0 and not uncertain) else "bar-fill-secondary"
        common = esc(sp["common_name"])
        sci = esc(sp["scientific_name"])

        parts.append(
            f'<div class="match-row">'
            f'  <div class="match-label-line">'
            f'    <span class="{name_class}">{rank + 1}. {common} <em style="font-size:0.86em;color:#665B78;">({sci})</em></span>'
            f'    <span class="match-pct">{pct:.1f}%</span>'
            f'  </div>'
            f'  <div class="bar-track">'
            f'    <div class="{fill_class}" style="width:{pct_width:.2f}%;"></div>'
            f'  </div>'
            f'</div>'
        )
    return "\n".join(parts)


def render_why_this_answer(
    cropped_pil,
    feature_map,
    classifier,
    top_matches,
    neighbors,
    top_class_id,
):
    """Render the exact Logistic Regression comparison heatmap and 3 similar training photos."""
    st.markdown('<hr class="subtle-rule">', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Explainability</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Why This Answer</div>', unsafe_allow_html=True)

    top_match = top_matches[0]
    second_match = top_matches[1]
    top_name = top_match["species"]["common_name"]
    second_name = second_match["species"]["common_name"]

    hmap_info = compute_comparison_heatmap(
        feature_map,
        classifier,
        top_match["new_class_id"],
        second_match["new_class_id"],
    )
    overlay_img = render_heatmap_overlay(
        cropped_pil,
        hmap_info["heatmap_7x7"],
        top_name,
        second_name,
    )

    left_col, right_col = st.columns([1.0, 1.35], gap="large")

    with left_col:
        st.image(overlay_img, width="stretch")
        st.markdown(
            f'<p style="font-size:0.9rem;color:#241D30;line-height:1.48;margin-top:0.45rem;">'
            f'Red areas pushed the model toward <strong>{esc(top_name)}</strong> instead of '
            f'<strong>{esc(second_name)}</strong>, while blue areas favoured {esc(second_name)}.'
            f'</p>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Exact LR score check: heatmap sum ({hmap_info['heatmap_sum']:+.3f}) "
            f"+ bias ({hmap_info['bias_diff']:+.3f}) = {hmap_info['sum_plus_bias']:+.3f} "
            f"vs. real score gap {hmap_info['actual_score_diff']:+.3f}."
        )

    with right_col:
        st.markdown(
            '<div style="font-size:0.86rem;font-weight:600;color:#3B1E6D;margin-bottom:0.6rem;">'
            '3 Most Similar Training Photos (PCA Distance)'
            '</div>',
            unsafe_allow_html=True,
        )
        n_cols = st.columns(3, gap="medium")
        for col, nb in zip(n_cols, neighbors):
            with col:
                try:
                    nb_img = load_and_fix_image(nb["path"])
                    st.image(nb_img, width="stretch")
                except (UnidentifiedImageError, OSError, ValueError):
                    st.caption("Photo unavailable")

                sp_nb = nb["species"]
                diff_badge = (
                    '<div class="neighbor-diff-tag">Different flower</div>'
                    if nb["new_class_id"] != top_class_id
                    else ""
                )
                st.markdown(
                    f'<div class="neighbor-caption">'
                    f'  <div class="neighbor-name">{esc(sp_nb["common_name"])}</div>'
                    f'  <div class="neighbor-sci">{esc(sp_nb["scientific_name"])}</div>'
                    f'  <div class="neighbor-meta">Distance: {nb["distance"]:.2f}</div>'
                    f'  {diff_badge}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    return overlay_img


def render_size_measurement_section(pil_image, sp, is_unsure, img_key):
    """
    Stage 7 Part 2: Optional click-to-mark petal and sepal size calculator.
    Uses streamlit-image-coordinates on one fixed-scale photo so every click
    keeps the exact same image scale across reruns.
    """
    st.markdown('<hr class="subtle-rule">', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Measurements (Optional)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Petal and Sepal Size</div>', unsafe_allow_html=True)

    width_text = (
        format_width_cm(sp["typical_width_min_cm"], sp["typical_width_max_cm"])
        if not is_unsure
        else ""
    )

    has_coin = st.radio(
        "Does this photo include a coin beside the flower for scale?",
        options=[
            "No coin in this photo",
            "Yes, click points to measure in cm",
        ],
        horizontal=True,
        key=f"coin_mode_{img_key}",
    )

    if has_coin.startswith("No coin"):
        if not is_unsure:
            st.markdown(
                '<div class="info-panel" style="height:auto;margin-top:0.6rem;">'
                '  <div class="detail-label">Typical Flower Width (No Coin Reference)</div>'
                f'  <div class="detail-value" style="font-size:1.05rem;font-weight:600;color:#3B1E6D;margin-top:0.2rem;">'
                f'    {esc(width_text)}'
                '    <span class="approx-tag">approximate</span>'
                '  </div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("No coin selected. Species typical width is hidden while the result is uncertain.")
        return None, None, width_text

    # Initialize per-photo click state so points survive page reruns
    state_key = f"measure_state_{img_key}"
    if state_key not in st.session_state:
        st.session_state[state_key] = {
            "points": {key: [] for key, _, _ in MEASUREMENT_PARTS},
            "history": [],          # list of part keys pushed in click order (for Undo)
            "active_part": "coin",
            "last_click": None,     # prevents duplicate point on rerun
            "widget_nonce": 0,      # incremented on Undo/Reset/photo change
        }
    mstate = st.session_state[state_key]

    st.markdown(
        '<div class="note-box" style="margin-top:0.4rem;margin-bottom:0.9rem;">'
        '<strong>Photo tip:</strong> Keep the coin beside the flower, at the same distance from the camera, '
        'and take the photo straight on. Click 2 points for the coin first, then any petal or sepal '
        'measurements you want (you can skip any part).'
        '</div>',
        unsafe_allow_html=True,
    )

    # Coin choice: Rs 10 coin (27 mm), or type the width in mm
    c_col1, c_col2 = st.columns([1.0, 1.0])
    with c_col1:
        coin_choice = st.radio(
            "Coin width",
            options=["Rs 10 coin (27 mm)", "Enter width in mm"],
            horizontal=True,
            key=f"coin_choice_{img_key}",
        )
    with c_col2:
        if coin_choice.startswith("Rs 10"):
            coin_mm = 27.0
            coin_label = "Rs 10 coin (27 mm)"
        else:
            coin_mm = float(
                st.number_input(
                    "Coin width (mm)",
                    min_value=5.0,
                    max_value=80.0,
                    value=25.0,
                    step=0.5,
                    key=f"coin_mm_{img_key}",
                )
            )
            coin_label = f"Custom coin ({coin_mm:g} mm)"

    part_keys = [key for key, _, _ in MEASUREMENT_PARTS]
    selected_part = st.radio(
        "Select which part you are clicking (2 points each):",
        options=part_keys,
        index=part_keys.index(mstate["active_part"]),
        format_func=lambda k: f"{PART_LABEL_MAP[k]} ({len(mstate['points'][k])}/2)",
        horizontal=True,
        key=f"active_part_radio_{img_key}_{mstate['widget_nonce']}",
    )
    mstate["active_part"] = selected_part

    # Fixed-scale display image so all clicked coordinates share ONE scale
    display_img = resize_for_clicking(pil_image, max_width=560)
    annotated = draw_points_and_lines(display_img, mstate["points"])

    img_col, info_col = st.columns([1.3, 1.0], gap="large")

    with img_col:
        coords = streamlit_image_coordinates(
            annotated,
            key=f"img_coords_{img_key}_{mstate['widget_nonce']}",
        )
        if coords is not None:
            click_pt = (int(coords["x"]), int(coords["y"]))
            # Deduplicate identical consecutive click returned by Streamlit rerun
            click_token = (click_pt, mstate["widget_nonce"])
            if click_token != mstate["last_click"]:
                mstate["last_click"] = click_token
                part_pts = mstate["points"][mstate["active_part"]]
                if len(part_pts) < 2:
                    part_pts.append(click_pt)
                    mstate["history"].append(mstate["active_part"])
                    # Auto-advance to the next incomplete part when 2 points are placed
                    if len(part_pts) == 2:
                        for next_key in part_keys:
                            if len(mstate["points"][next_key]) < 2:
                                mstate["active_part"] = next_key
                                break
                    mstate["widget_nonce"] += 1
                    st.rerun()

        b_undo, b_reset = st.columns(2)
        with b_undo:
            if st.button("Undo last point", key=f"undo_{img_key}", disabled=(len(mstate["history"]) == 0)):
                last_part = mstate["history"].pop()
                if mstate["points"][last_part]:
                    mstate["points"][last_part].pop()
                mstate["active_part"] = last_part
                mstate["last_click"] = None
                mstate["widget_nonce"] += 1
                st.rerun()
        with b_reset:
            if st.button("Reset all points", key=f"reset_{img_key}", disabled=(len(mstate["history"]) == 0)):
                mstate["points"] = {key: [] for key, _, _ in MEASUREMENT_PARTS}
                mstate["history"] = []
                mstate["active_part"] = "coin"
                mstate["last_click"] = None
                mstate["widget_nonce"] += 1
                st.rerun()

    measurements = None
    with info_col:
        try:
            measurements = calculate_sizes_from_points(mstate["points"], coin_mm)
        except ValueError as exc:
            st.warning(str(exc))

        if measurements is None:
            st.markdown(
                '<div class="info-panel" style="height:auto;">'
                '  <h3 class="info-panel-title">Measured Sizes</h3>'
                '  <p style="font-size:0.9rem;color:#665B78;margin:0;line-height:1.5;">'
                '    Click 2 points on opposite edges of the coin at its widest part to set the scale. '
                '    Then click 2 points each for any petal or sepal length and width you wish to measure.'
                '  </p>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            def _fmt_cm(val):
                return f"<strong>{val:.2f} cm</strong>" if val is not None else '<span style="color:#665B78;">Skipped</span>'

            st.markdown(
                '<div class="info-panel" style="height:auto;">'
                '  <h3 class="info-panel-title">Measured Sizes</h3>'
                f'  <div class="detail-item"><div class="detail-label">Reference Coin</div><div class="detail-value">{esc(coin_label)} ({measurements["coin_pixels"]:.1f} px = {measurements["coin_width_cm"]:.2f} cm)</div></div>'
                f'  <div class="detail-item"><div class="detail-label">Petal Length</div><div class="detail-value">{_fmt_cm(measurements["petal_length_cm"])}</div></div>'
                f'  <div class="detail-item"><div class="detail-label">Petal Width</div><div class="detail-value">{_fmt_cm(measurements["petal_width_cm"])}</div></div>'
                f'  <div class="detail-item"><div class="detail-label">Sepal Length</div><div class="detail-value">{_fmt_cm(measurements["sepal_length_cm"])}</div></div>'
                f'  <div class="detail-item"><div class="detail-label">Sepal Width</div><div class="detail-value">{_fmt_cm(measurements["sepal_width_cm"])}</div></div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.caption("Formula: cm = (object pixels / coin pixels) × coin width in cm.")

    return measurements, coin_label, width_text


def render_report_and_voice_section(
    pil_image,
    heatmap_image,
    top_matches,
    width_text,
    measurements,
    coin_label,
    test_metrics,
    is_unsure,
    unsure_reason,
    img_key,
):
    """Stage 7 Parts 3 & 4: One-page Unicode PDF download and separate-process voice output."""
    st.markdown('<hr class="subtle-rule">', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Export & Audio</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">PDF Report and Voice Output</div>', unsafe_allow_html=True)

    pdf_col, voice_col = st.columns(2, gap="large")

    with pdf_col:
        st.markdown(
            '<div class="info-panel" style="height:auto;margin-bottom:0.65rem;">'
            '  <h3 class="info-panel-title">One-Page PDF Report</h3>'
            '  <p style="font-size:0.9rem;color:#241D30;line-height:1.45;margin:0;">'
            '    Printable A4 report with the photo, species, top 3 matches, nomenclature, '
            '    colour, special characters, sizes, date, and a small comparison heatmap.'
            '  </p>'
            '</div>',
            unsafe_allow_html=True,
        )
        pdf_bytes = generate_flower_pdf(
            pil_image=pil_image,
            heatmap_image=heatmap_image,
            top_matches=top_matches,
            expand_fn=expand_short_forms,
            width_text=width_text,
            measurements=measurements,
            coin_label=coin_label,
            model_metrics=test_metrics,
            is_unsure=is_unsure,
            unsure_reason=unsure_reason,
        )
        safe_name = "uncertain_flower" if is_unsure else str(top_matches[0]["species"]["common_name"]).lower().replace(" ", "_")
        st.download_button(
            label="Download One-Page PDF Report",
            data=pdf_bytes,
            file_name=f"floraid_{safe_name}.pdf",
            mime="application/pdf",
            width="stretch",
        )

    with voice_col:
        spoken_text = build_spoken_summary(
            top_matches=top_matches,
            is_unsure=is_unsure,
        )
        st.markdown(
            '<div class="info-panel" style="height:auto;margin-bottom:0.65rem;">'
            '  <h3 class="info-panel-title">Voice Output</h3>'
            f'  <p style="font-size:0.9rem;color:#241D30;line-height:1.45;margin:0;">'
            f'    {esc(spoken_text)}'
            '  </p>'
            '</div>',
            unsafe_allow_html=True,
        )
        audio_cache_key = f"voice_{img_key}_{hash(spoken_text)}"
        if st.button("Read aloud", key=f"btn_voice_{img_key}"):
            with st.spinner("Generating offline voice audio..."):
                wav_bytes, err_msg = synthesize_speech_wav(spoken_text)
            if err_msg:
                st.warning(err_msg)
            else:
                st.session_state["last_voice_key"] = audio_cache_key
                st.session_state["last_voice_wav"] = wav_bytes

        if st.session_state.get("last_voice_key") == audio_cache_key and st.session_state.get("last_voice_wav"):
            st.audio(st.session_state["last_voice_wav"], format="audio/wav")


def render_how_it_works(cv_df, test_metrics):
    """Render the compact methodology and model benchmark section."""
    st.markdown('<hr class="subtle-rule">', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Methodology</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">How It Works</div>', unsafe_allow_html=True)

    st.write(
        "Every photo is cropped to a square, resized to 224 × 224, and converted into "
        "1,280 numbers by a frozen pretrained MobileNetV2 network (no CNN training is performed). "
        "Standard scaling and Principal Component Analysis (PCA) reduce those numbers inside a "
        "scikit-learn pipeline, and classical machine learning classifies the flower across 101 species."
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="metric-tile">'
            f'  <div class="metric-number">{test_metrics["test_accuracy"] * 100:.2f}%</div>'
            f'  <div class="metric-caption">Final Test Accuracy ({test_metrics["test_photos"]} unseen photos)</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric-tile">'
            f'  <div class="metric-number">{test_metrics["test_top3_accuracy"] * 100:.2f}%</div>'
            f'  <div class="metric-caption">Top-3 Test Accuracy</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric-tile">'
            f'  <div class="metric-number">{test_metrics["num_classes"]}</div>'
            f'  <div class="metric-caption">Verified Flower Classes</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    winner_name = test_metrics["chosen_model"]
    rows_html = []
    for _, row in cv_df.iterrows():
        algo = str(row["algorithm"])
        is_winner = algo == winner_name
        tr_cls = ' class="winner-row"' if is_winner else ""
        label = f"{esc(algo)} (selected)" if is_winner else esc(algo)
        acc = row["mean_cv_accuracy"] * 100.0
        std = row["std_cv_accuracy"] * 100.0
        f1 = row["mean_cv_macro_f1"] * 100.0
        rows_html.append(
            f"<tr{tr_cls}>"
            f"  <td>{label}</td>"
            f"  <td>{acc:.2f}% ± {std:.2f}%</td>"
            f"  <td>{f1:.2f}%</td>"
            f"</tr>"
        )

    table_html = (
        '<table class="algo-table">'
        "  <thead>"
        "    <tr>"
        "      <th>ML Algorithm</th>"
        "      <th>5-Fold CV Accuracy (Train Only)</th>"
        "      <th>Macro F1</th>"
        "    </tr>"
        "  </thead>"
        f"  <tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)
    st.caption(
        "Model selection used 5-fold stratified cross-validation on training photos only. "
        "The test set was evaluated once at the end for the chosen Logistic Regression pipeline."
    )


# ------------------------------------------------------------------
# Main application layout
# ------------------------------------------------------------------
def main():
    # Hero header
    st.markdown(
        '<div class="hero-wrap">'
        '  <div class="hero-eyebrow">Machine Learning Botanical Guide</div>'
        '  <h1 class="hero-title">Flower Species Identifier</h1>'
        '  <p class="hero-subtitle">'
        '    Upload a photograph of a flower—or choose one of the sample specimens below—to '
        '    identify the species, compare the top three matches, and inspect its botanical profile.'
        '  </p>'
        '</div>',
        unsafe_allow_html=True,
    )

    species_lookup, cv_df, test_metrics, demo_samples, uncertainty_cfg = load_cached_metadata()

    # Track active sample photo selection in session state
    if "active_sample_path" not in st.session_state:
        st.session_state.active_sample_path = None
    if "active_sample_meta" not in st.session_state:
        st.session_state.active_sample_meta = None
    if "last_uploaded_key" not in st.session_state:
        st.session_state.last_uploaded_key = None

    # Upload area
    uploaded_file = st.file_uploader(
        "Upload a flower photo (JPG, PNG, or WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        help="For the best result, center the flower in clear lighting.",
    )

    # Clear sample selection automatically when the user uploads a new file
    if uploaded_file is not None:
        upload_key = (uploaded_file.name, uploaded_file.size)
        if upload_key != st.session_state.last_uploaded_key:
            st.session_state.active_sample_path = None
            st.session_state.active_sample_meta = None
            st.session_state.last_uploaded_key = upload_key
    else:
        st.session_state.last_uploaded_key = None

    # Sample specimen buttons (Stage 6: unseen TEST split, including 1 "Difficult example")
    if demo_samples:
        st.markdown(
            '<div style="font-size:0.84rem;color:#665B78;margin:0.8rem 0 0.45rem 0;font-weight:500;">'
            'Or try a sample photo from the unseen test collection:'
            '</div>',
            unsafe_allow_html=True,
        )
        btn_cols = st.columns(len(demo_samples))
        for col, sample in zip(btn_cols, demo_samples):
            with col:
                btn_key = f"sample_{sample['orig_id']}_{'diff' if sample.get('is_difficult') else 'ok'}"
                if st.button(sample["label"], key=btn_key):
                    st.session_state.active_sample_path = sample["path"]
                    st.session_state.active_sample_meta = sample

    # Determine which image source to analyse
    image_source = None
    source_caption = ""
    if st.session_state.active_sample_path is not None:
        image_source = st.session_state.active_sample_path
        meta = st.session_state.active_sample_meta or {}
        if meta.get("is_difficult"):
            source_caption = f"Unseen test photo (difficult example): {Path(image_source).name}"
        else:
            source_caption = f"Unseen test photo: {Path(image_source).name}"
    elif uploaded_file is not None:
        image_source = uploaded_file
        source_caption = f"Uploaded photo: {uploaded_file.name}"

    # Run prediction if an image is available
    if image_source is not None:
        try:
            pil_image = load_and_fix_image(image_source)
        except (UnidentifiedImageError, OSError, ValueError):
            st.error(
                "This file could not be opened as a valid image. "
                "Please upload a clear, undamaged JPG, PNG, or WEBP photograph."
            )
            render_how_it_works(cv_df, test_metrics)
            return

        extractor, transform, classifier, device, X_train_pca, y_train, train_paths = load_models_and_transforms()

        with st.spinner("Analysing flower features..."):
            features, feature_map, cropped_pil = extract_features_and_map(
                pil_image, extractor, transform, device
            )
            top_matches, _all_probs = predict_top_k(features, classifier, species_lookup, k=3)
            nearest_dist, neighbors = find_nearest_training_photos(
                features, classifier, X_train_pca, y_train, train_paths, species_lookup, top_k=3
            )

        # Stage 6 two-check "Not sure" rule (calibrated on training data only)
        prob_thresh = float(uncertainty_cfg["prob_threshold"])
        dist_thresh = float(uncertainty_cfg["dist_threshold"])
        top_match = top_matches[0]
        top_prob = float(top_match["probability"])
        low_prob = top_prob < prob_thresh
        too_far = nearest_dist > dist_thresh
        is_unsure = low_prob or too_far

        st.markdown('<hr class="subtle-rule">', unsafe_allow_html=True)

        # Two-column layout (stacks cleanly on phones)
        img_col, res_col = st.columns([1.0, 1.25], gap="large")

        with img_col:
            st.image(pil_image, caption=source_caption, width="stretch")

        unsure_reason = ""
        with res_col:
            if is_unsure:
                reasons = []
                if low_prob:
                    reasons.append(
                        f"highest probability ({top_prob * 100:.1f}%) is below the {prob_thresh * 100:.0f}% limit"
                    )
                if too_far:
                    reasons.append(
                        f"nearest training distance ({nearest_dist:.2f}) is above the {dist_thresh:.2f} limit"
                    )
                unsure_reason = "Why it hesitated: " + " and ".join(reasons) + "."

                st.markdown(
                    '<div class="unsure-card">'
                    '  <div class="section-kicker">Low Certainty</div>'
                    '  <h2 class="unsure-title">Not sure. Please try a clear, close-up photo of one flower</h2>'
                    f'  <p class="unsure-reason">{esc(unsure_reason)}</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="section-kicker" style="margin-top:1.1rem;">Possible Matches</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(render_top3_bars(top_matches, uncertain=True), unsafe_allow_html=True)
            else:
                sp = top_match["species"]
                top_pct = top_prob * 100.0
                author_text = f" {esc(sp['author'])}" if sp.get("author") else ""
                note_html = ""
                if str(sp.get("name_note", "")).strip():
                    note_html = (
                        f'<div class="note-box">'
                        f'  <strong>Botanical note:</strong> {esc(sp["name_note"])}'
                        f'</div>'
                    )

                st.markdown(
                    f'<div class="result-card">'
                    f'  <div class="section-kicker">Top Prediction</div>'
                    f'  <h2 class="species-common">{esc(sp["common_name"])}</h2>'
                    f'  <div class="species-scientific"><em>{esc(sp["scientific_name"])}</em>{author_text}</div>'
                    f'  <span class="prob-pill">Confidence: {top_pct:.1f}%</span>'
                    f'  {note_html}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    '<div class="section-kicker" style="margin-top:1.1rem;">Top 3 Matches</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(render_top3_bars(top_matches, uncertain=False), unsafe_allow_html=True)

        # Only show botanical details as an answer when the model is sure
        if not is_unsure:
            sp = top_match["species"]
            st.markdown('<div style="height:0.6rem;"></div>', unsafe_allow_html=True)
            nom_col, char_col = st.columns(2, gap="large")

            with nom_col:
                raw_genus = str(sp.get("genus", "")).strip()
                genus_html = (
                    f"<em>{esc(raw_genus)}</em>"
                    if raw_genus
                    else "Not applicable (identified to family level)"
                )
                native_full = expand_short_forms(sp.get("native_range", ""))
                st.markdown(
                    '<div class="info-panel">'
                    '  <h3 class="info-panel-title">Nomenclature</h3>'
                    f'  <div class="detail-item"><div class="detail-label">Rank</div><div class="detail-value">{esc(str(sp["rank"]).capitalize())}</div></div>'
                    f'  <div class="detail-item"><div class="detail-label">Genus</div><div class="detail-value">{genus_html}</div></div>'
                    f'  <div class="detail-item"><div class="detail-label">Family</div><div class="detail-value">{esc(sp["family"])}</div></div>'
                    f'  <div class="detail-item"><div class="detail-label">Order</div><div class="detail-value">{esc(sp["order"])}</div></div>'
                    f'  <div class="detail-item"><div class="detail-label">Native Range</div><div class="detail-value">{esc(native_full)}</div></div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

            with char_col:
                width_text = format_width_cm(sp["typical_width_min_cm"], sp["typical_width_max_cm"])
                st.markdown(
                    '<div class="info-panel">'
                    '  <h3 class="info-panel-title">Characteristics</h3>'
                    f'  <div class="detail-item"><div class="detail-label">Colour</div><div class="detail-value">{esc(sp["colour"])}</div></div>'
                    f'  <div class="detail-item"><div class="detail-label">Petals</div><div class="detail-value">{esc(sp["petals"])}</div></div>'
                    f'  <div class="detail-item"><div class="detail-label">Sepals</div><div class="detail-value">{esc(sp["sepals"])}</div></div>'
                    f'  <div class="detail-item"><div class="detail-label">Special Characters</div><div class="detail-value">{esc(sp["special_characters"])}</div></div>'
                    f'  <div class="detail-item"><div class="detail-label">Typical Width</div>'
                    f'    <div class="detail-value">{esc(width_text)}<span class="approx-tag">typical, approximate</span></div>'
                    f'  </div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

        # Stage 6 Part B: Explain why this answer (exact LR heatmap + 3 similar training photos)
        heatmap_img = render_why_this_answer(
            cropped_pil,
            feature_map,
            classifier,
            top_matches,
            neighbors,
            top_match["new_class_id"],
        )

        # Stage 7: Petal/sepal size measurement, one-page Unicode PDF report, and voice output
        if st.session_state.active_sample_path is not None:
            img_key = f"sample_{Path(st.session_state.active_sample_path).stem}"
        else:
            img_key = f"upload_{uploaded_file.name}_{uploaded_file.size}"

        measurements, coin_label, width_text = render_size_measurement_section(
            pil_image=pil_image,
            sp=top_match["species"],
            is_unsure=is_unsure,
            img_key=img_key,
        )
        render_report_and_voice_section(
            pil_image=pil_image,
            heatmap_image=heatmap_img,
            top_matches=top_matches,
            width_text=width_text,
            measurements=measurements,
            coin_label=coin_label,
            test_metrics=test_metrics,
            is_unsure=is_unsure,
            unsure_reason=unsure_reason,
            img_key=img_key,
        )

    render_how_it_works(cv_df, test_metrics)


if __name__ == "__main__":
    main()
