"""
Stage 2: Clean labels, split the dataset, and extract MobileNetV2 features.

What this script does:
1. Loads all 3 original Oxford 102 Flowers splits (train, val, test) and merges them.
2. Uses Flowers102's built-in class name list (0..101) to find classes by NAME:
   - Saves 6 sample photos of "pelargonium" BEFORE removing it.
   - Saves sample photos of the 5 relabelled classes (old name -> new name).
   - Fixes the 5 wrong class names and removes "pelargonium" (leaves 101 classes).
3. Performs a stratified 80/20 train/test split with random_state=42.
   - Confirms ZERO overlap between training and test photo paths.
   - Saves the split metadata and class mapping to features/.
4. Preprocesses every photo (center-crop to square -> resize 224x224 -> normalise).
5. Passes each photo through a FROZEN pretrained MobileNetV2 (no CNN training)
   to turn each photo into a 1,280-number feature vector.
6. Saves X_train, y_train, X_test, y_test inside features/.

Note: PCA is NOT fitted here. We fit PCA only on the training set in Stage 3
so that the test photos stay completely unseen until the final test.
"""

from pathlib import Path
import json
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.datasets import Flowers102


# ------------------------------------------------------------------
# 1. Folders and settings
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FEATURES_DIR = PROJECT_ROOT / "features"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

FEATURES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
IMAGE_SIZE = 224
BATCH_SIZE = 32  # Number of photos sent through MobileNetV2 at one time

# Class to remove (matched by name, not by guessing a number)
CLASS_TO_REMOVE = "pelargonium"

# Wrong labels in Oxford 102 Flowers -> corrected common names
RELABEL_MAP = {
    "watercress": "garden nasturtium",
    "ball moss": "pink quill",
    "fire lily": "flame lily",
    "mallow": "flowering maple",
    "geranium": "zonal geranium",
}


# ------------------------------------------------------------------
# 2. Helper functions for preprocessing & loading
# ------------------------------------------------------------------
def center_crop_square(pil_image):
    """Crop a PIL image to the largest centered square (no stretching)."""
    width, height = pil_image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return pil_image.crop((left, top, left + side, top + side))


def build_preprocess_transform():
    """
    Create the image preprocessing pipeline required by MobileNetV2:
    1. Center-crop to a square
    2. Resize to 224 x 224
    3. Convert to tensor (values scaled 0..1)
    4. Normalise using standard ImageNet mean and standard deviation
    """
    return transforms.Compose([
        transforms.Lambda(center_crop_square),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


class FlowerPathDataset(Dataset):
    """Simple PyTorch Dataset that loads flower images from file paths."""

    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Convert to RGB in case any photo is grayscale
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img


def load_merged_flowers102():
    """
    Load all three original Oxford 102 splits (train, val, test) and merge them.
    Returns:
        records: list of dicts with image_path, filename, orig_class_id, orig_name
        class_names: list of 102 original class names (indexed 0..101)
    """
    records = []
    class_names = None

    for split_name in ("train", "val", "test"):
        ds = Flowers102(root=str(DATA_DIR), split=split_name, download=False)
        if class_names is None:
            # Built-in torchvision class name list (0..101)
            class_names = [name.strip().lower() for name in ds.classes]

        for img_path, label in zip(ds._image_files, ds._labels):
            orig_id = int(label)
            path_obj = Path(img_path).resolve()
            records.append({
                "image_path": str(path_obj),
                "filename": path_obj.name,
                "orig_class_id": orig_id,
                "orig_name": class_names[orig_id],
            })

    # Safety check: verify there are no duplicate photo paths after merging
    all_paths = [r["image_path"] for r in records]
    assert len(all_paths) == len(set(all_paths)), "Duplicate image paths found after merging!"

    return records, class_names


def save_pelargonium_grid(records, remove_name, save_path, num_photos=6, seed=42):
    """Save 6 sample photos of the class we are about to remove."""
    rng = random.Random(seed)
    matches = [r for r in records if r["orig_name"] == remove_name]
    chosen = rng.sample(matches, k=min(num_photos, len(matches)))

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    fig.suptitle(
        f"Removed Class: '{remove_name}' "
        f"(Class ID: {chosen[0]['orig_class_id']}, {len(matches)} photos total)",
        fontsize=14,
        fontweight="bold",
    )

    for ax, rec in zip(axes.flat, chosen):
        img = Image.open(rec["image_path"]).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"{rec['filename']}\n({img.width} x {img.height} px)", fontsize=9)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved {len(chosen)} photos of '{remove_name}' to: {save_path}")


def save_relabelled_grid(records, relabel_map, save_path, per_class=3, seed=42):
    """Save sample photos of the 5 relabelled classes showing old -> new names."""
    rng = random.Random(seed)
    num_classes = len(relabel_map)
    fig, axes = plt.subplots(num_classes, per_class, figsize=(9, 2.8 * num_classes))
    fig.suptitle("Sample Photos of the 5 Relabelled Classes", fontsize=15, fontweight="bold")

    for row_idx, (old_name, new_name) in enumerate(relabel_map.items()):
        matches = [r for r in records if r["orig_name"] == old_name]
        chosen = rng.sample(matches, k=min(per_class, len(matches)))
        orig_id = chosen[0]["orig_class_id"]

        for col_idx, rec in enumerate(chosen):
            ax = axes[row_idx, col_idx]
            img = Image.open(rec["image_path"]).convert("RGB")
            ax.imshow(img)
            if col_idx == 1:
                ax.set_title(
                    f"'{old_name}' (ID {orig_id}) -> '{new_name}' ({len(matches)} photos)",
                    fontsize=10,
                    fontweight="bold",
                )
            else:
                ax.set_title(rec["filename"], fontsize=8)
            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved sample photos of 5 relabelled classes to: {save_path}")


def build_frozen_mobilenet_extractor(device):
    """
    Load pretrained MobileNetV2 and turn off training (freeze all weights).
    Remove its final 1000-class head so it outputs 1,280 numbers per photo.
    """
    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)

    # Replace the final classifier with pooling + flattening so we get features only
    feature_extractor = nn.Sequential(
        model.features,
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
    )

    # Freeze all parameters: no CNN training happens in this project
    for param in feature_extractor.parameters():
        param.requires_grad = False

    feature_extractor.to(device)
    feature_extractor.eval()
    return feature_extractor


def extract_features(image_paths, model, transform, device, batch_size=32, split_label=""):
    """Run images through the frozen MobileNetV2 and return a NumPy array (N, 1280)."""
    dataset = FlowerPathDataset(image_paths, transform=transform)
    # num_workers=0 avoids multiprocessing issues on Windows
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_features = []
    total = len(dataset)
    done = 0
    start_time = time.time()

    with torch.no_grad():  # Disable gradient tracking for speed & lower memory
        for batch in loader:
            batch = batch.to(device)
            feats = model(batch)  # Shape: (batch_size, 1280)
            all_features.append(feats.cpu().numpy().astype(np.float32))
            done += len(batch)
            if done % 640 == 0 or done == total:
                elapsed = time.time() - start_time
                print(f"  [{split_label}] {done}/{total} photos extracted ({elapsed:.1f}s)")

    return np.vstack(all_features)


# ------------------------------------------------------------------
# 3. Main Stage 2 pipeline
# ------------------------------------------------------------------
def main():
    # Step 1: Merge all original splits
    records, orig_class_names = load_merged_flowers102()
    print(f"Merged Oxford 102 Flowers: {len(records)} photos across {len(orig_class_names)} classes.")

    # Step 2: Find 'pelargonium' and the 5 relabelled classes BY NAME (never guessing IDs)
    assert CLASS_TO_REMOVE in orig_class_names, f"'{CLASS_TO_REMOVE}' not found in class list!"
    remove_id = orig_class_names.index(CLASS_TO_REMOVE)
    print(f"Found '{CLASS_TO_REMOVE}' by name -> original class ID: {remove_id}")

    print("\nRelabelling map (matched by name):")
    for old_name, new_name in RELABEL_MAP.items():
        assert old_name in orig_class_names, f"'{old_name}' not found in class list!"
        print(f"  ID {orig_class_names.index(old_name):3d}: '{old_name}' -> '{new_name}'")

    # Step 3: Save sample photos BEFORE removing 'pelargonium'
    pelargonium_plot = OUTPUT_DIR / "stage2_removed_pelargonium.png"
    save_pelargonium_grid(records, CLASS_TO_REMOVE, pelargonium_plot, num_photos=6, seed=RANDOM_STATE)

    relabelled_plot = OUTPUT_DIR / "stage2_relabelled_samples.png"
    save_relabelled_grid(records, RELABEL_MAP, relabelled_plot, per_class=3, seed=RANDOM_STATE)

    # Step 4: Remove 'pelargonium' and apply the 5 name fixes
    cleaned_records = []
    for rec in records:
        if rec["orig_name"] == CLASS_TO_REMOVE:
            continue
        clean_name = RELABEL_MAP.get(rec["orig_name"], rec["orig_name"])
        cleaned_records.append({
            **rec,
            "class_name": clean_name,
        })

    removed_count = len(records) - len(cleaned_records)
    print(f"\nRemoved {removed_count} photos of '{CLASS_TO_REMOVE}'. Remaining photos: {len(cleaned_records)}")

    # Assign clean continuous class IDs 0..100 (preserving original dataset order)
    kept_orig_ids = sorted({r["orig_class_id"] for r in cleaned_records})
    orig_to_new_id = {orig_id: new_id for new_id, orig_id in enumerate(kept_orig_ids)}

    clean_class_names = []
    for orig_id in kept_orig_ids:
        old_name = orig_class_names[orig_id]
        clean_class_names.append(RELABEL_MAP.get(old_name, old_name))

    for rec in cleaned_records:
        rec["label"] = orig_to_new_id[rec["orig_class_id"]]

    num_classes = len(clean_class_names)
    assert num_classes == 101, f"Expected 101 classes, got {num_classes}"

    # Step 5: Stratified 80/20 split (keeps the same class proportions in train & test)
    df = pd.DataFrame(cleaned_records)
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    test_df["split"] = "test"

    # Confirm zero overlap between training and test photo paths
    train_paths_set = set(train_df["image_path"])
    test_paths_set = set(test_df["image_path"])
    overlap = train_paths_set & test_paths_set
    assert len(overlap) == 0, f"DATA LEAKAGE! {len(overlap)} photos appear in both train and test!"
    print(f"\nSplit overlap check PASSED: {len(overlap)} photos in both train and test.")

    # Save the split metadata and class mappings
    split_df = pd.concat([train_df, test_df], ignore_index=True)
    split_csv_path = FEATURES_DIR / "split_metadata.csv"
    split_df[["image_path", "filename", "split", "label", "class_name", "orig_class_id", "orig_name"]].to_csv(
        split_csv_path, index=False
    )

    class_names_path = FEATURES_DIR / "class_names.json"
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(clean_class_names, f, indent=2)

    # Save a handy class mapping CSV with train/test counts per species
    train_counts = train_df["label"].value_counts().to_dict()
    test_counts = test_df["label"].value_counts().to_dict()
    mapping_rows = []
    for new_id, orig_id in enumerate(kept_orig_ids):
        mapping_rows.append({
            "new_class_id": new_id,
            "orig_class_id": orig_id,
            "orig_name": orig_class_names[orig_id],
            "clean_name": clean_class_names[new_id],
            "train_count": train_counts.get(new_id, 0),
            "test_count": test_counts.get(new_id, 0),
            "total_count": train_counts.get(new_id, 0) + test_counts.get(new_id, 0),
        })
    class_mapping_path = FEATURES_DIR / "class_mapping.csv"
    pd.DataFrame(mapping_rows).to_csv(class_mapping_path, index=False)

    print(f"Saved split metadata to : {split_csv_path}")
    print(f"Saved class names to    : {class_names_path}")
    print(f"Saved class mapping to  : {class_mapping_path}")

    # Step 6: Extract features with frozen MobileNetV2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nLoading frozen MobileNetV2 on device: {device}")
    model = build_frozen_mobilenet_extractor(device)
    transform = build_preprocess_transform()

    print("\nExtracting features (no CNN training, torch.no_grad() enabled)...")
    X_train = extract_features(
        train_df["image_path"].tolist(), model, transform, device, BATCH_SIZE, split_label="train"
    )
    y_train = train_df["label"].to_numpy(dtype=np.int64)

    X_test = extract_features(
        test_df["image_path"].tolist(), model, transform, device, BATCH_SIZE, split_label="test"
    )
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    # Step 7: Save extracted features and labels separately for train and test
    np.save(FEATURES_DIR / "X_train.npy", X_train)
    np.save(FEATURES_DIR / "y_train.npy", y_train)
    np.save(FEATURES_DIR / "X_test.npy", X_test)
    np.save(FEATURES_DIR / "y_test.npy", y_test)

    # Save aligned photo paths so Stage 6 ("Why this answer" similar photos) can look them up
    with open(FEATURES_DIR / "train_paths.json", "w", encoding="utf-8") as f:
        json.dump(train_df["image_path"].tolist(), f, indent=2)
    with open(FEATURES_DIR / "test_paths.json", "w", encoding="utf-8") as f:
        json.dump(test_df["image_path"].tolist(), f, indent=2)

    # Final summary printout
    print("\n========== Stage 2 Summary ==========")
    print(f"Original total photos      : {len(records)} (102 classes)")
    print(f"Removed '{CLASS_TO_REMOVE}' photos : {removed_count} (orig ID {remove_id})")
    print(f"Final total photos         : {len(cleaned_records)}")
    print(f"Final number of classes    : {num_classes} (IDs 0 to {num_classes - 1})")
    print(f"Training photos (80%)      : {len(train_df)}")
    print(f"Test photos (20%)          : {len(test_df)}")
    print(f"Train/Test overlap count   : {len(overlap)}")
    print(f"X_train shape              : {X_train.shape} (dtype: {X_train.dtype})")
    print(f"y_train shape              : {y_train.shape} (dtype: {y_train.dtype})")
    print(f"X_test shape               : {X_test.shape} (dtype: {X_test.dtype})")
    print(f"y_test shape               : {y_test.shape} (dtype: {y_test.dtype})")
    print("=====================================")
    print("\nStage 2 complete! PCA is saved for Stage 3 (fit on train only).")


if __name__ == "__main__":
    main()
