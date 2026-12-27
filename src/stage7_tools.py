"""
Stage 7 tools (follows stage7.md exactly):
  1. Click-to-mark petal and sepal size calculator using a coin reference.
     Formula: cm = (object pixels / coin pixels) * coin width in cm.
  2. One-page Unicode A4 PDF report (fpdf2) using project-local DejaVu Sans
     fonts inside assets/fonts/ so '×', 'ü', and 'É' render cleanly, including
     a small comparison heatmap.
  3. Offline voice output using pyttsx3 run in a SEPARATE process
     (src/tts_worker.py) so Streamlit never freezes.
"""

from datetime import datetime
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from fpdf import FPDF
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = PROJECT_ROOT / "fonts"
TTS_WORKER_PATH = Path(__file__).resolve().parent / "tts_worker.py"

# Coin measurement parts in order (each takes 2 clicked points)
MEASUREMENT_PARTS = [
    ("coin", "Coin", (249, 189, 31)),                 # sunflower yellow
    ("petal_length", "Petal length", (18, 64, 44)),   # deep leaf green
    ("petal_width", "Petal width", (77, 139, 102)),   # soft leaf green
    ("sepal_length", "Sepal length", (20, 120, 140)), # deep teal
    ("sepal_width", "Sepal width", (75, 175, 190)),   # soft teal
]
PART_COLOR_MAP = {key: color for key, _, color in MEASUREMENT_PARTS}
PART_LABEL_MAP = {key: label for key, label, _ in MEASUREMENT_PARTS}


# ------------------------------------------------------------------
# 1. Click-to-mark measurement math & drawing (same scale for all points)
# ------------------------------------------------------------------
def pixel_distance(p1, p2):
    """Euclidean distance in pixels between two (x, y) points."""
    return math.hypot(float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1]))


def resize_for_clicking(pil_image, max_width=560):
    """
    Resize the photo ONCE to a single consistent display width for clicking.
    Every clicked point uses this exact same image scale.
    """
    rgb = pil_image.convert("RGB")
    w, h = rgb.size
    if w <= max_width:
        return rgb.copy()
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)


def calculate_sizes_from_points(points_by_part, coin_width_mm):
    """
    Calculate petal and sepal sizes in cm using:
        cm = (object pixels / coin pixels) * coin width in cm

    points_by_part: dict mapping part key -> list of (x, y) tuples (0, 1, or 2 pts)
    coin_width_mm: float coin diameter in millimetres (e.g. 27.0 for Rs 10 coin)
    """
    coin_mm = float(coin_width_mm)
    if coin_mm <= 0:
        raise ValueError("Coin width must be greater than 0 mm.")
    coin_cm = coin_mm / 10.0

    coin_pts = points_by_part.get("coin", [])
    if len(coin_pts) < 2:
        return None  # Coin not fully marked yet

    coin_px = pixel_distance(coin_pts[0], coin_pts[1])
    if coin_px < 5.0:
        raise ValueError("The two coin points are too close together (less than 5 pixels).")

    result = {
        "coin_width_mm": coin_mm,
        "coin_width_cm": coin_cm,
        "coin_pixels": coin_px,
        "px_per_cm": coin_px / coin_cm,
        "petal_length_cm": None,
        "petal_width_cm": None,
        "sepal_length_cm": None,
        "sepal_width_cm": None,
    }

    for part_key, out_key in (
        ("petal_length", "petal_length_cm"),
        ("petal_width", "petal_width_cm"),
        ("sepal_length", "sepal_length_cm"),
        ("sepal_width", "sepal_width_cm"),
    ):
        pts = points_by_part.get(part_key, [])
        if len(pts) == 2:
            obj_px = pixel_distance(pts[0], pts[1])
            result[out_key] = (obj_px / coin_px) * coin_cm

    return result


def draw_points_and_lines(display_image, points_by_part):
    """
    Draw all clicked points and connecting lines directly onto a copy of
    the fixed-scale display image (1:1 match with streamlit-image-coordinates).
    """
    canvas = display_image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)

    for key, _, color in MEASUREMENT_PARTS:
        pts = points_by_part.get(key, [])
        if len(pts) == 2:
            p1, p2 = pts[0], pts[1]
            # Subtle dark outline for contrast on bright petals
            draw.line([p1, p2], fill=(25, 18, 35), width=6)
            draw.line([p1, p2], fill=color, width=3)

            # For coin, also draw a dashed-feel thin circle matching the marked diameter
            if key == "coin":
                cx = (p1[0] + p2[0]) / 2.0
                cy = (p1[1] + p2[1]) / 2.0
                r = pixel_distance(p1, p2) / 2.0
                if r > 3:
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=2)

        for (x, y) in pts:
            r = 5
            draw.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], fill=(25, 18, 35))
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(255, 255, 255), width=1)

    return canvas


# ------------------------------------------------------------------
# 2. One-page Unicode A4 PDF report (fpdf2 + project-local TTF fonts)
# ------------------------------------------------------------------
def _get_project_unicode_fonts():
    """Return the 4 DejaVu Sans TTF paths stored inside fonts/ (no matplotlib needed)."""
    fonts = {
        "": FONTS_DIR / "DejaVuSans.ttf",
        "B": FONTS_DIR / "DejaVuSans-Bold.ttf",
        "I": FONTS_DIR / "DejaVuSans-Oblique.ttf",
        "BI": FONTS_DIR / "DejaVuSans-BoldOblique.ttf",
    }
    for path in fonts.values():
        if not path.exists():
            raise FileNotFoundError(f"Project Unicode font missing: {path}")
    return fonts


def _save_temp_jpeg(pil_image, max_dim=850):
    img = pil_image.convert("RGB").copy()
    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    img.save(tmp_path, format="JPEG", quality=90)
    return tmp_path


def generate_flower_pdf(
    pil_image,
    heatmap_image,
    top_matches,
    expand_fn,
    width_text,
    model_metrics=None,
    is_unsure=False,
    unsure_reason="",
):
    """
    Create a strictly ONE-PAGE A4 Unicode PDF report (green, white, yellow) including:
      - Photo, common name, scientific name, probability, top 3 matches
      - Nomenclature, colour, petals, petal size, sepals, sepal size, special characters
      - Typical-size disclaimer line (no coin measurement, no technical jargon)
      - Date and a small comparison heatmap
    """
    fonts = _get_project_unicode_fonts()
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)  # Guarantee strictly 1 page
    pdf.add_page()

    for style, path in fonts.items():
        pdf.add_font("DejaVu", style=style, fname=str(path))

    # Theme palette (matches new green, white & yellow design)
    GREEN = (18, 64, 44)         # #12402c (--leaf)
    GREEN_MID = (44, 93, 69)     # #2c5d45 (--leaf2)
    TINT = (238, 244, 238)       # #eef4ee (--tint)
    LINE = (211, 223, 213)       # #d3dfd5 (--line)
    BAR_TRACK = (223, 233, 224)  # #dfe9e0
    SUN = (249, 189, 31)         # #f9bd1f (--sun)
    INK = (20, 38, 28)           # #14261c (--ink)
    MUTED = (77, 97, 85)         # #4d6155 (--soft)

    # Header banner
    pdf.set_fill_color(*GREEN)
    pdf.rect(0, 0, 210, 25, style="F")
    pdf.set_fill_color(*SUN)
    pdf.rect(0, 25, 210, 2, style="F")

    pdf.set_xy(14, 6)
    pdf.set_font("DejaVu", "B", 15.5)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(125, 7.5, "Flower species classifier", align="L")

    pdf.set_xy(14, 14)
    pdf.set_font("DejaVu", "", 8.2)
    pdf.set_text_color(219, 233, 222)
    pdf.cell(125, 5.5, "Flower Identification Report", align="L")

    pdf.set_xy(140, 10)
    pdf.set_font("DejaVu", "", 8.5)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(56, 5.5, datetime.now().strftime("%Y-%m-%d  %H:%M"), align="R")

    top_match = top_matches[0]
    second_match = top_matches[1] if len(top_matches) > 1 else top_match
    sp = top_match["species"]
    top_pct = top_match["probability"] * 100.0

    # Row 1: Photo (left) + Result & Top 3 (right)
    tmp_photo = _save_temp_jpeg(pil_image)
    try:
        bx, by, bw, bh = 14, 33, 68, 68
        pdf.set_fill_color(*TINT)
        pdf.set_draw_color(*LINE)
        pdf.set_line_width(0.3)
        pdf.rect(bx, by, bw, bh, style="DF")

        iw, ih = pil_image.size
        sc = min((bw - 4) / max(iw, 1), (bh - 4) / max(ih, 1))
        dw, dh = iw * sc, ih * sc
        pdf.image(tmp_photo, x=bx + (bw - dw) / 2.0, y=by + (bh - dh) / 2.0, w=dw, h=dh)
    finally:
        if os.path.exists(tmp_photo):
            os.remove(tmp_photo)

    rx, ry, rw, rh = 87, 33, 109, 68
    if is_unsure:
        pdf.set_fill_color(*TINT)
        pdf.set_draw_color(*LINE)
    else:
        pdf.set_fill_color(*GREEN)
        pdf.set_draw_color(*GREEN)
    pdf.rect(rx, ry, rw, rh, style="DF")

    pdf.set_xy(rx + 5, ry + 4)
    pdf.set_font("DejaVu", "B", 7.2)
    pdf.set_text_color(*(MUTED if is_unsure else SUN))
    pdf.cell(rw - 10, 4, "NOT SURE" if is_unsure else "TOP MATCH")

    if is_unsure:
        pdf.set_xy(rx + 5, ry + 9.5)
        pdf.set_font("DejaVu", "B", 11)
        pdf.set_text_color(*INK)
        pdf.multi_cell(rw - 10, 5.2, "Not sure. Please try a clear, close-up photo of one flower.", align="L")
        if unsure_reason:
            pdf.set_xy(rx + 5, pdf.get_y() + 1)
            pdf.set_font("DejaVu", "", 7.3)
            pdf.set_text_color(*MUTED)
            pdf.multi_cell(rw - 10, 3.6, unsure_reason, align="L")
    else:
        pdf.set_xy(rx + 5, ry + 9)
        pdf.set_font("DejaVu", "B", 15)
        pdf.set_text_color(255, 255, 255)
        pdf.multi_cell(rw - 10, 6.2, str(sp["common_name"]), align="L")

        pdf.set_xy(rx + 5, pdf.get_y() + 0.6)
        pdf.set_font("DejaVu", "I", 10)
        pdf.set_text_color(219, 233, 222)
        pdf.write(4.8, str(sp["scientific_name"]))
        author_str = str(sp.get("author", "")).strip()
        if author_str:
            pdf.set_font("DejaVu", "", 8.8)
            pdf.set_text_color(219, 233, 222)
            pdf.write(4.8, f"  {author_str}")

        pdf.set_fill_color(*SUN)
        pdf.set_draw_color(*SUN)
        pdf.set_xy(rx + 5, pdf.get_y() + 5.8)
        pdf.set_font("DejaVu", "B", 8.5)
        pdf.set_text_color(*INK)
        pdf.cell(42, 6, f"Probability: {top_pct:.1f}%", border=1, align="C", fill=True)

    # Top 3 matches bars
    bar_y = ry + 37
    pdf.set_xy(rx + 5, bar_y)
    pdf.set_font("DejaVu", "B", 7.0)
    pdf.set_text_color(*(MUTED if is_unsure else (219, 233, 222)))
    pdf.cell(rw - 10, 3.8, "POSSIBLE MATCHES" if is_unsure else "TOP 3 MATCHES")
    bar_y += 4.5

    for idx, match in enumerate(top_matches[:3]):
        m_sp = match["species"]
        m_pct = match["probability"] * 100.0
        pdf.set_xy(rx + 5, bar_y)
        pdf.set_font("DejaVu", "B" if (idx == 0 and not is_unsure) else "", 7.6)
        pdf.set_text_color(*(INK if is_unsure else (255, 255, 255)))
        pdf.cell(rw - 24, 3.8, f"{idx + 1}. {m_sp['common_name']}"[:36])
        pdf.set_font("DejaVu", "B", 7.6)
        pdf.set_text_color(*(GREEN if is_unsure else SUN))
        pdf.cell(14, 3.8, f"{m_pct:.1f}%", align="R")

        bar_y += 4.1
        track_w = rw - 10
        pdf.set_fill_color(*(BAR_TRACK if is_unsure else GREEN_MID))
        pdf.rect(rx + 5, bar_y, track_w, 2.2, style="F")
        fill_w = max(0.8, track_w * min(1.0, match["probability"]))
        pdf.set_fill_color(*(GREEN if is_unsure else SUN))
        pdf.rect(rx + 5, bar_y, fill_w, 2.2, style="F")
        bar_y += 4.1

    # Row 2: Botanical details (ONLY when sure) OR explanation notice (when not sure)
    cur_y = 107
    if not is_unsure:
        panel_w = 88.5
        panel_h = 91
        # Left panel: What it looks like (includes Petal size & Sepal size!)
        pdf.set_fill_color(*TINT)
        pdf.set_draw_color(*LINE)
        pdf.rect(14, cur_y, panel_w, panel_h, style="DF")

        pdf.set_xy(19, cur_y + 3.5)
        pdf.set_font("DejaVu", "B", 10.2)
        pdf.set_text_color(*GREEN)
        pdf.cell(panel_w - 10, 5.5, "What it looks like")
        pdf.line(19, cur_y + 10, 14 + panel_w - 5, cur_y + 10)

        char_fields = [
            ("Colour", str(sp.get("colour", ""))),
            ("Petals", str(sp.get("petals", ""))),
            ("Petal size", str(sp.get("petal_size", ""))),
            ("Sepals", str(sp.get("sepals", ""))),
            ("Sepal size", str(sp.get("sepal_size", ""))),
            ("Special", str(sp.get("special_characters", ""))),
            ("Width", f"{width_text} (typical, approximate)"),
        ]
        cy = cur_y + 12.2
        for label, val in char_fields:
            pdf.set_xy(19, cy)
            pdf.set_font("DejaVu", "B", 6.4)
            pdf.set_text_color(*MUTED)
            pdf.cell(panel_w - 10, 3.0, label.upper())
            cy += 3.1
            pdf.set_xy(19, cy)
            pdf.set_font("DejaVu", "", 7.7)
            pdf.set_text_color(*INK)
            pdf.multi_cell(panel_w - 10, 3.5, val, align="L")
            cy = pdf.get_y() + 1.3

        # Right panel: Nomenclature
        cx = 107.5
        pdf.set_fill_color(*TINT)
        pdf.set_draw_color(*LINE)
        pdf.rect(cx, cur_y, panel_w, panel_h, style="DF")

        pdf.set_xy(cx + 5, cur_y + 3.5)
        pdf.set_font("DejaVu", "B", 10.2)
        pdf.set_text_color(*GREEN)
        pdf.cell(panel_w - 10, 5.5, "Nomenclature")
        pdf.line(cx + 5, cur_y + 10, cx + panel_w - 5, cur_y + 10)

        raw_genus = str(sp.get("genus", "")).strip()
        genus_disp = raw_genus if raw_genus else "Not applicable (family level)"
        native_full = expand_fn(sp.get("native_range", ""))
        nom_fields = [
            ("Rank", str(sp.get("rank", "")).capitalize()),
            ("Genus", genus_disp),
            ("Family", str(sp.get("family", ""))),
            ("Order", str(sp.get("order", ""))),
            ("Origin", native_full),
        ]
        note_text = str(sp.get("name_note", "")).strip()
        if note_text:
            nom_fields.append(("Note", note_text))

        ny = cur_y + 12.2
        for label, val in nom_fields:
            pdf.set_xy(cx + 5, ny)
            pdf.set_font("DejaVu", "B", 6.4)
            pdf.set_text_color(*MUTED)
            pdf.cell(panel_w - 10, 3.0, label.upper())
            ny += 3.1
            pdf.set_xy(cx + 5, ny)
            pdf.set_font("DejaVu", "I" if (label == "Genus" and raw_genus) else "", 8.0)
            pdf.set_text_color(*INK)
            pdf.multi_cell(panel_w - 10, 3.7, val, align="L")
            ny = pdf.get_y() + 1.8

        # Required plain-language size note below the details panels
        cur_y += panel_h + 2.5
        pdf.set_xy(14, cur_y)
        pdf.set_font("DejaVu", "I", 7.8)
        pdf.set_text_color(*MUTED)
        pdf.cell(182, 4.5, "Sizes are typical for the species, not measured from your photo.", align="L")
        cur_y += 7.5
    else:
        pdf.set_fill_color(*TINT)
        pdf.set_draw_color(*LINE)
        pdf.rect(14, cur_y, 182, 22, style="DF")
        pdf.set_xy(19, cur_y + 5.5)
        pdf.set_font("DejaVu", "", 9.0)
        pdf.set_text_color(*INK)
        pdf.multi_cell(
            172,
            4.8,
            "No single flower is named as the answer because the app is not sure enough. "
            "Flower details are hidden to avoid showing the wrong species.",
            align="L",
        )
        cur_y += 28

    # Row 3: Why this answer (small heatmap + one plain-language sentence)
    bottom_h = 54
    pdf.set_fill_color(*TINT)
    pdf.set_draw_color(*LINE)
    pdf.rect(14, cur_y, 182, bottom_h, style="DF")

    if heatmap_image is not None:
        tmp_hm = _save_temp_jpeg(heatmap_image, max_dim=480)
        try:
            hm_w, hm_h = heatmap_image.size
            hm_scale = min(46 / max(hm_w, 1), (bottom_h - 6) / max(hm_h, 1))
            dw, dh = hm_w * hm_scale, hm_h * hm_scale
            pdf.image(tmp_hm, x=18, y=cur_y + (bottom_h - dh) / 2.0, w=dw, h=dh)
        finally:
            if os.path.exists(tmp_hm):
                os.remove(tmp_hm)

    pdf.set_xy(70, cur_y + 10)
    pdf.set_font("DejaVu", "B", 10.2)
    pdf.set_text_color(*GREEN)
    pdf.cell(120, 5.5, "Why this answer")

    pdf.set_xy(70, cur_y + 18)
    pdf.set_font("DejaVu", "", 8.8)
    pdf.set_text_color(*INK)
    top_name = str(sp["common_name"])
    second_name = str(second_match["species"]["common_name"])
    pdf.multi_cell(
        118,
        4.6,
        f"Red areas pointed the app toward {top_name} instead of {second_name}, "
        f"while blue areas favoured {second_name}.",
        align="L",
    )

    # Kew reference link (only when sure)
    if not is_unsure and str(sp.get("kew_link", "")).strip():
        pdf.set_xy(14, 266)
        pdf.set_font("DejaVu", "", 7.2)
        pdf.set_text_color(*MUTED)
        pdf.cell(182, 4.2, f"Reference: {sp['kew_link']}", align="C")

    # Simple non-technical footer
    pdf.set_draw_color(*LINE)
    pdf.line(14, 274, 196, 274)
    pdf.set_xy(14, 276.5)
    pdf.set_font("DejaVu", "", 7.5)
    pdf.set_text_color(*MUTED)
    if model_metrics:
        footer_text = (
            f"Flower species classifier  |  {model_metrics.get('test_accuracy', 0) * 100:.2f}% "
            f"correct on unseen test flowers  |  Top 3 accuracy: {model_metrics.get('test_top3_accuracy', 0) * 100:.2f}%"
        )
    else:
        footer_text = "Flower species classifier"
    pdf.cell(182, 5, footer_text, align="C")

    return bytes(pdf.output())


# ------------------------------------------------------------------
# 3. Offline voice output (pyttsx3 in a SEPARATE process)
# ------------------------------------------------------------------
def build_spoken_summary(top_matches, is_unsure=False):
    """
    Build spoken text per stage7.md:
      - If sure: common name, scientific name, probability, colour, special characters.
      - If not sure: says it is not sure and does NOT name a flower as the answer.
    """
    if is_unsure:
        return "I am not sure about this flower. Please try a clear, close-up photo of one flower."

    top = top_matches[0]
    sp = top["species"]
    pct = top["probability"] * 100.0
    sci_spoken = str(sp["scientific_name"]).replace("×", "hybrid")
    colour = str(sp.get("colour", "")).strip()
    special = str(sp.get("special_characters", "")).strip()

    parts = [
        f"{sp['common_name']}. Scientific name {sci_spoken}.",
        f"Probability {pct:.1f} percent.",
    ]
    if colour:
        parts.append(f"Colour: {colour}.")
    if special:
        parts.append(f"Special characters: {special}.")
    return " ".join(parts)


def synthesize_speech_wav(text, timeout_seconds=30):
    """
    Run src/tts_worker.py in a SEPARATE Python process so Streamlit does not
    freeze, and return (wav_bytes, error_message).
    """
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

        proc = subprocess.run(
            [sys.executable, str(TTS_WORKER_PATH), text, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "Unknown voice worker error").strip()
            return None, f"Voice output could not be generated ({err})."

        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
            return None, "Voice worker finished but the WAV file is empty."

        with open(tmp_path, "rb") as f:
            return f.read(), None
    except subprocess.TimeoutExpired:
        return None, "Voice synthesis timed out."
    except Exception as exc:
        return None, f"Voice output could not be generated ({exc})."
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
