"""
Stage 1: Set up dataset and display sample photos.

What this script does:
1. Downloads the Oxford 102 Flowers dataset using torchvision.datasets.Flowers102.
   (Downloads all three original splits: train, val, and test into the data/ folder.)
2. Prints basic dataset counts so we can verify the download.
3. Saves a 3 x 4 grid of sample flower photos to outputs/stage1_sample_photos.png.

Note: We do NOT clean labels, merge splits, or train any model in Stage 1.
"""

from pathlib import Path
import random
import matplotlib.pyplot as plt
from torchvision.datasets import Flowers102

# ------------------------------------------------------------------
# 1. Define project folders relative to this script
# ------------------------------------------------------------------
# Path(__file__).resolve().parent is .../flower-classifier/src
# .parent takes us up to .../flower-classifier
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Make sure the folders exist before saving anything
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_flowers102():
    """Download all three original splits of Oxford 102 Flowers."""
    print(f"Checking / downloading Oxford 102 Flowers into: {DATA_DIR}")

    # Flowers102 stores images once in data/flowers-102/jpg and split indices in .mat files.
    # Passing download=True skips downloading if the files are already on disk.
    train_split = Flowers102(root=str(DATA_DIR), split="train", download=True)
    val_split = Flowers102(root=str(DATA_DIR), split="val", download=True)
    test_split = Flowers102(root=str(DATA_DIR), split="test", download=True)

    return train_split, val_split, test_split


def print_summary(train_split, val_split, test_split):
    """Print simple counts to verify the downloaded dataset."""
    total_images = len(train_split) + len(val_split) + len(test_split)

    # Combine all labels just to count how many unique classes exist
    all_labels = list(train_split._labels) + list(val_split._labels) + list(test_split._labels)
    unique_classes = len(set(all_labels))

    print("\n--- Oxford 102 Flowers Summary ---")
    print(f"Original 'train' split : {len(train_split)} photos")
    print(f"Original 'val' split   : {len(val_split)} photos")
    print(f"Original 'test' split  : {len(test_split)} photos")
    print(f"Total photos           : {total_images}")
    print(f"Unique class IDs       : {unique_classes} (numbered 0 to {unique_classes - 1})")
    print("----------------------------------")


def save_sample_grid(dataset, save_path, num_samples=12, seed=42):
    """Pick sample photos from different classes and save them in a 3 x 4 grid."""
    rng = random.Random(seed)

    # Group image indices by their class label so every sample comes from a different species
    class_to_indices = {}
    for idx, label in enumerate(dataset._labels):
        class_to_indices.setdefault(label, []).append(idx)

    # Randomly choose 12 different classes
    chosen_classes = rng.sample(sorted(class_to_indices.keys()), k=num_samples)

    # Create a 3-row by 4-column figure
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    fig.suptitle("Oxford 102 Flowers - Sample Photos (Stage 1)", fontsize=16, fontweight="bold")

    for ax, class_id in zip(axes.flat, chosen_classes):
        # Pick one random photo from this class
        sample_idx = rng.choice(class_to_indices[class_id])
        image, label = dataset[sample_idx]  # image is a PIL Image (original size)

        ax.imshow(image)
        ax.set_title(f"Class ID: {label}\n({image.width} x {image.height} px)", fontsize=10)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved sample photo grid to: {save_path}")


def main():
    train_split, val_split, test_split = download_flowers102()
    print_summary(train_split, val_split, test_split)

    # Use the original 'test' split (6,149 photos) to display diverse samples quickly
    sample_grid_path = OUTPUT_DIR / "stage1_sample_photos.png"
    save_sample_grid(test_split, sample_grid_path, num_samples=12, seed=42)

    print("\nStage 1 complete!")


if __name__ == "__main__":
    main()
