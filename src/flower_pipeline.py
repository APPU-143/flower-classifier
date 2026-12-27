"""
Shared image preprocessing, feature extraction, and prediction helpers.

Both the Streamlit app (app.py) and our verification scripts import from this
single module so that uploaded photos go through the EXACT SAME steps used in
Stage 2:
  1. Fix phone rotation (EXIF) and convert to RGB
  2. Center-crop to a square (no stretching)
  3. Resize to 224 x 224
  4. Scale to tensor [0, 1] and normalise with ImageNet mean & std
  5. Pass through frozen MobileNetV2 (MobileNet_V2_Weights.DEFAULT) -> 1,280 numbers
  6. Pass through the saved scikit-learn Pipeline (StandardScaler -> PCA -> LogisticRegression)
"""

from pathlib import Path
import json
import re

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torchvision import models, transforms


# ------------------------------------------------------------------
# Project paths and Stage 2 constants (keep identical to Stage 2!)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = PROJECT_ROOT / "features"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

SPECIES_CSV = PROJECT_ROOT / "species.csv"
CLASS_MAPPING_CSV = FEATURES_DIR / "class_mapping.csv"
SPLIT_METADATA_CSV = FEATURES_DIR / "split_metadata.csv"
CLASS_NAMES_JSON = FEATURES_DIR / "class_names.json"
BEST_MODEL_PATH = MODELS_DIR / "best_flower_model.joblib"
UNCERTAINTY_CONFIG_JSON = MODELS_DIR / "uncertainty_config.json"
TRAIN_PCA_PATH = FEATURES_DIR / "X_train_pca.npy"
TRAIN_LABELS_PATH = FEATURES_DIR / "y_train.npy"
TRAIN_PATHS_JSON = FEATURES_DIR / "train_paths.json"
DEMO_SAMPLES_STAGE6_JSON = FEATURES_DIR / "demo_samples_stage6.json"
CV_COMPARISON_CSV = OUTPUT_DIR / "stage3_cv_comparison.csv"
TEST_METRICS_JSON = OUTPUT_DIR / "stage3_test_metrics.json"

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Curated diverse demo species (looked up by orig_class_id from the TRAINING split only)
DEMO_ORIG_IDS = [
    (82, "Hibiscus"),
    (14, "Yellow iris"),
    (20, "Flame lily"),
    (92, "Pink quill"),
    (95, "Camellia"),
]


# ------------------------------------------------------------------
# Image loading & preprocessing (exact match to Stage 2)
# ------------------------------------------------------------------
def load_and_fix_image(source):
    """
    Open an image from a file path or file-like object, fix phone camera
    rotation using EXIF orientation tags, and convert to 3-channel RGB.
    """
    img = Image.open(source)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def center_crop_square(pil_image):
    """Crop a PIL image to the largest centered square (no stretching)."""
    width, height = pil_image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return pil_image.crop((left, top, left + side, top + side))


def build_preprocess_transform():
    """Return the exact Stage 2 preprocessing transform for MobileNetV2."""
    return transforms.Compose([
        transforms.Lambda(center_crop_square),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ------------------------------------------------------------------
# Model loading & feature extraction
# ------------------------------------------------------------------
def build_frozen_mobilenet_extractor(device=None):
    """Load frozen pretrained MobileNetV2 (exact same layers & weights as Stage 2)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)

    feature_extractor = nn.Sequential(
        model.features,
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
    )

    for param in feature_extractor.parameters():
        param.requires_grad = False

    feature_extractor.to(device)
    feature_extractor.eval()
    return feature_extractor


def extract_single_image_features(pil_image, feature_extractor, transform, device=None):
    """
    Turn a single RGB PIL image into a (1, 1280) float32 MobileNetV2 feature array.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rgb_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    tensor = transform(rgb_image).unsqueeze(0).to(device)  # Shape: (1, 3, 224, 224)

    with torch.no_grad():
        feats = feature_extractor(tensor)  # Shape: (1, 1280)

    return feats.cpu().numpy().astype(np.float32)


def load_saved_classifier(model_path=BEST_MODEL_PATH):
    """Load the saved scikit-learn Pipeline (StandardScaler -> PCA -> ML model)."""
    return joblib.load(model_path)


def predict_top_k(features, classifier_pipeline, species_by_new_id, k=3):
    """
    Predict probabilities for a (1, 1280) feature vector and return the top k matches.
    Each item includes new_class_id, probability (0..1), and the matching species row.
    """
    probs = classifier_pipeline.predict_proba(features)[0]
    top_indices = np.argsort(probs)[::-1][:k]

    matches = []
    for idx in top_indices:
        class_id = int(idx)
        matches.append({
            "new_class_id": class_id,
            "probability": float(probs[class_id]),
            "species": species_by_new_id[class_id],
        })
    return matches, probs


# ------------------------------------------------------------------
# Species metadata & display formatting helpers
# ------------------------------------------------------------------
def load_species_lookup():
    """
    Read species.csv (utf-8-sig) and join strictly to features/class_mapping.csv
    using original_id == orig_class_id (NOT class names).
    Returns: dict mapping new_class_id (0..100) -> dict of species facts.
    """
    species_df = pd.read_csv(SPECIES_CSV, encoding="utf-8-sig")
    mapping_df = pd.read_csv(CLASS_MAPPING_CSV, encoding="utf-8")

    merged = mapping_df.merge(
        species_df,
        left_on="orig_class_id",
        right_on="original_id",
        how="inner",
        validate="one_to_one",
    )
    assert len(merged) == 101, f"Expected 101 matched species, got {len(merged)}"

    lookup = {}
    for _, row in merged.iterrows():
        rec = {}
        for col in merged.columns:
            val = row[col]
            rec[col] = "" if pd.isna(val) else val
        lookup[int(row["new_class_id"])] = rec
    return lookup


def load_class_names():
    """Load the 101 clean class names indexed 0..100."""
    with open(CLASS_NAMES_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_evaluation_summary():
    """Load the real Stage 3 CV comparison table and final test metrics."""
    cv_df = pd.read_csv(CV_COMPARISON_CSV)
    with open(TEST_METRICS_JSON, "r", encoding="utf-8") as f:
        test_metrics = json.load(f)
    return cv_df, test_metrics


def get_demo_samples():
    """
    Return a small list of sample photos from the TRAINING split only
    so visitors can test the app without uploading a photo.
    """
    split_df = pd.read_csv(SPLIT_METADATA_CSV, encoding="utf-8")
    train_df = split_df[split_df["split"] == "train"]

    samples = []
    for orig_id, label in DEMO_ORIG_IDS:
        matches = train_df[train_df["orig_class_id"] == orig_id]
        if not matches.empty:
            path = Path(matches.iloc[0]["image_path"])
            if path.exists():
                samples.append({
                    "orig_id": orig_id,
                    "label": label,
                    "path": str(path),
                })
    return samples


# Display-only expansion map for short forms in species.csv (does NOT edit the CSV)
_EXACT_PHRASE_REPLACEMENTS = [
    ("N. America", "North America"),
    ("S. America", "South America"),
    ("S. Africa", "South Africa"),
    ("N. Korea", "North Korea"),
    ("S. California", "Southern California"),
    ("U.S.A.", "United States"),
    ("St. Helena", "Saint Helena"),
]

_TOKEN_REPLACEMENTS = [
    (r"\bEC\.", "East-Central"),
    (r"\bNC\.", "North-Central"),
    (r"\bSC\.", "South-Central"),
    (r"\bNE\.", "North-Eastern"),
    (r"\bNW\.", "North-Western"),
    (r"\bSE\.", "South-Eastern"),
    (r"\bSW\.", "South-Western"),
    (r"\bN\.", "Northern"),
    (r"\bS\.", "Southern"),
    (r"\bE\.", "Eastern"),
    (r"\bW\.", "Western"),
    (r"\bC\.", "Central"),
    (r"\bMedit\.", "Mediterranean"),
    (r"\bSubtrop\.", "Subtropical"),
    (r"\bTrop\.", "Tropical"),
    (r"\bTemp\.", "Temperate"),
    (r"\bPen\.", "Peninsula"),
    (r"\bProv\.", "Province"),
    (r"\bMts\.", "Mountains"),
    (r"\bIs\.", "Islands"),
]


def expand_short_forms(text):
    """Expand botanical/geographic abbreviations like 'Medit.' for clearer display."""
    if not text:
        return ""
    result = str(text).strip()

    for old, new in _EXACT_PHRASE_REPLACEMENTS:
        result = result.replace(old, new)

    for pattern, repl in _TOKEN_REPLACEMENTS:
        result = re.sub(pattern, repl, result)

    # Tidy spacing and capitalise the first letter if a phrase starts lowercase
    result = re.sub(r"\s{2,}", " ", result).strip()
    if result and result[0].islower():
        result = result[0].upper() + result[1:]
    return result


def format_width_cm(min_val, max_val):
    """Format typical width cleanly, e.g., '8 to 15 cm' or '1.5 to 3 cm'."""
    def _fmt(num):
        f = float(num)
        return f"{int(f)}" if f.is_integer() else f"{f:g}"

    return f"{_fmt(min_val)}–{_fmt(max_val)} cm"


# ------------------------------------------------------------------
# Stage 6 helpers: "Not sure" check, exact LR heatmap & similar photos
# ------------------------------------------------------------------
def load_uncertainty_config(config_path=UNCERTAINTY_CONFIG_JSON):
    """Load the calibrated Stage 6 probability and PCA distance thresholds."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_train_reference_data():
    """Load training PCA vectors, labels, and file paths for distance & similarity search."""
    X_train_pca = np.load(TRAIN_PCA_PATH)
    y_train = np.load(TRAIN_LABELS_PATH)
    with open(TRAIN_PATHS_JSON, "r", encoding="utf-8") as f:
        train_paths = json.load(f)
    return X_train_pca, y_train, train_paths


def load_stage6_demo_samples():
    """Load the 5 test-split demo samples (4 clear + 1 'Difficult example')."""
    if DEMO_SAMPLES_STAGE6_JSON.exists():
        with open(DEMO_SAMPLES_STAGE6_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return get_demo_samples()


def extract_features_and_map(pil_image, feature_extractor, transform, device=None):
    """
    Run frozen MobileNetV2's convolutional trunk ONCE and return:
      - features: pooled (1, 1280) float32 array (exact match to Stage 2!)
      - feature_map: spatial (1280, 7, 7) float32 array for the exact heatmap
      - cropped_pil: the exact 224 x 224 square-cropped RGB photo
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rgb_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    cropped_pil = center_crop_square(rgb_image).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    tensor = transform(rgb_image).unsqueeze(0).to(device)

    # feature_extractor is nn.Sequential(model.features, AdaptiveAvgPool2d(1,1), Flatten())
    conv_trunk = feature_extractor[0]
    with torch.no_grad():
        fmap_tensor = conv_trunk(tensor)               # Shape: (1, 1280, 7, 7)
        pooled_tensor = fmap_tensor.mean(dim=(2, 3))   # Shape: (1, 1280)

    feature_map = fmap_tensor[0].cpu().numpy().astype(np.float32)
    features = pooled_tensor.cpu().numpy().astype(np.float32)
    return features, feature_map, cropped_pil


def find_nearest_training_photos(features, classifier_pipeline, X_train_pca, y_train, train_paths, species_by_new_id, top_k=3):
    """
    Project the photo into the saved pipeline's PCA space, measure Euclidean
    distance to all training photos, and return the nearest distance plus the
    top_k closest training photos (even if one belongs to another species).
    """
    scaler = classifier_pipeline.named_steps["scaler"]
    pca = classifier_pipeline.named_steps["pca"]

    feat_pca = pca.transform(scaler.transform(features))  # Shape: (1, K)
    dists = cdist(feat_pca, X_train_pca, metric="euclidean")[0]

    nearest_indices = np.argsort(dists)[:top_k]
    neighbors = []
    for rank, idx in enumerate(nearest_indices, start=1):
        i = int(idx)
        cls_id = int(y_train[i])
        neighbors.append({
            "rank": rank,
            "distance": float(dists[i]),
            "new_class_id": cls_id,
            "path": train_paths[i],
            "species": species_by_new_id[cls_id],
        })

    return float(dists[nearest_indices[0]]), neighbors


def compute_comparison_heatmap(feature_map, classifier_pipeline, top_class_id, second_class_id):
    """
    Convert Logistic Regression weights back through PCA and StandardScaler
    into the 1,280-feature space, then multiply by MobileNetV2's 7 x 7 feature
    maps to compare top_class_id vs second_class_id.

    Exact math (no approximation):
        score_k(x) = W_k @ (V @ (((x - mu) / sigma) - pca_mean)) + b_k
                   = u_k @ x + b_tilde_k
        where:
          u_k       = (V.T @ W_k) / sigma
          b_tilde_k = b_k - W_k @ (V @ pca_mean) - u_k @ mu
        Since x_c = mean(F[c, :, :]), dividing by 49 gives:
          sum(heatmap[h, w]) + (b_tilde_top - b_tilde_second) == score_top - score_second
    """
    scaler = classifier_pipeline.named_steps["scaler"]
    pca = classifier_pipeline.named_steps["pca"]
    clf = classifier_pipeline.named_steps["clf"]

    # Do back-projection in float64 for clean numerical precision
    mu = scaler.mean_.astype(np.float64)            # (1280,)
    sigma = scaler.scale_.astype(np.float64)        # (1280,)
    V = pca.components_.astype(np.float64)          # (K, 1280)
    pca_mean = pca.mean_.astype(np.float64)         # (1280,)

    w_diff_pca = (clf.coef_[top_class_id] - clf.coef_[second_class_id]).astype(np.float64)
    b_diff_pca = float(clf.intercept_[top_class_id] - clf.intercept_[second_class_id])

    u_diff = (V.T @ w_diff_pca) / sigma             # (1280,)
    bias_diff = float(b_diff_pca - np.dot(w_diff_pca, V @ pca_mean) - np.dot(u_diff, mu))

    fmap64 = feature_map.astype(np.float64)         # (1280, 7, 7)
    n_cells = fmap64.shape[1] * fmap64.shape[2]     # 49
    heatmap_7x7 = np.tensordot(u_diff, fmap64, axes=([0], [0])) / n_cells  # (7, 7)

    # Verify against the real Logistic Regression decision scores
    pooled = fmap64.mean(axis=(1, 2)).reshape(1, -1)
    scores = classifier_pipeline.decision_function(pooled.astype(np.float32))[0]
    actual_score_diff = float(scores[top_class_id] - scores[second_class_id])
    heatmap_sum = float(heatmap_7x7.sum())
    sum_plus_bias = heatmap_sum + bias_diff
    abs_error = abs(sum_plus_bias - actual_score_diff)

    return {
        "heatmap_7x7": heatmap_7x7.astype(np.float32),
        "bias_diff": bias_diff,
        "heatmap_sum": heatmap_sum,
        "sum_plus_bias": sum_plus_bias,
        "actual_score_diff": actual_score_diff,
        "abs_error": abs_error,
    }


def render_heatmap_overlay(cropped_pil, heatmap_7x7, top_name, second_name):
    """
    Overlay the signed 7 x 7 comparison heatmap smoothly over the cropped
    224 x 224 flower photo. Warm red/orange favors the top flower; cool blue
    favors the second flower.
    """
    # Symmetric color scale around 0 so red vs blue stays honest
    vmax = float(np.max(np.abs(heatmap_7x7)))
    if vmax < 1e-8:
        vmax = 1.0

    # Upsample smoothly from 7 x 7 to 224 x 224 for clear display
    hmap_img = Image.fromarray(heatmap_7x7.astype(np.float32), mode="F").resize(
        (IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BICUBIC
    )
    hmap_arr = np.asarray(hmap_img, dtype=np.float32)

    fig, ax = plt.subplots(figsize=(4.4, 4.9), dpi=160)
    fig.patch.set_facecolor("#eef4ee")
    ax.imshow(cropped_pil)
    im = ax.imshow(
        hmap_arr,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        alpha=0.50,
        interpolation="bilinear",
    )
    ax.axis("off")

    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.05, aspect=26)
    cbar.ax.tick_params(labelsize=7.5, colors="#14261c")
    cbar.set_label(
        f"Blue: favors {second_name}   |   Red: favors {top_name}",
        fontsize=7.8,
        color="#12402c",
        labelpad=4,
    )

    plt.tight_layout(pad=0.6)
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")

