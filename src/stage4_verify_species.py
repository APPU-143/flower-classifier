"""
Stage 4: Verify species.csv against features/class_mapping.csv.

What this script does:
1. Reads species.csv with encoding="utf-8-sig" (so BOM and Unicode symbols like
   '×' and accented letters are kept cleanly).
2. Reads features/class_mapping.csv and matches strictly using original_id
   (species.csv) == orig_class_id (class_mapping.csv) — NOT by class name,
   because some names are spelled differently.
3. Confirms all 101 classes match 1-to-1 with none missing and none repeated.
4. Audits data quality WITHOUT changing any facts:
   - Name spelling differences between the two files
   - Blank cells, numeric size checks (min <= max)
   - Non-ASCII / Unicode characters (important for Stage 7 PDF font!)
5. Picks 5 random flowers, prints their full rows, and saves one photo of each
   (from the training split) next to its key facts in outputs/stage4_species_check.png.
"""

from pathlib import Path
import random
import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPECIES_CSV = PROJECT_ROOT / "species.csv"
CLASS_MAPPING_CSV = PROJECT_ROOT / "features" / "class_mapping.csv"
SPLIT_METADATA_CSV = PROJECT_ROOT / "features" / "split_metadata.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


def find_non_ascii_chars(df):
    """Collect every non-ASCII character and a few sample cells where it appears."""
    char_info = {}
    for col in df.columns:
        for row_idx, val in df[col].items():
            if pd.isna(val):
                continue
            text = str(val)
            for ch in text:
                if ord(ch) > 127:
                    entry = char_info.setdefault(ch, {"codepoint": f"U+{ord(ch):04X}", "count": 0, "examples": []})
                    entry["count"] += 1
                    ex = f"ID {df.loc[row_idx, 'original_id']} [{col}]: {text}"
                    if len(entry["examples"]) < 3 and ex not in entry["examples"]:
                        entry["examples"].append(ex)
    return char_info


def save_5_random_flowers_grid(merged_df, split_df, save_path, n=5, seed=42):
    """Show 5 random species: one training photo on the left, its CSV facts on the right."""
    rng = random.Random(seed)
    chosen_ids = sorted(rng.sample(merged_df["original_id"].tolist(), k=n))
    chosen_rows = merged_df[merged_df["original_id"].isin(chosen_ids)].sort_values("original_id")

    fig, axes = plt.subplots(n, 2, figsize=(13, 3.1 * n), gridspec_kw={"width_ratios": [1, 2.2]})
    fig.suptitle("Stage 4 Check: 5 Random Flowers — Photo vs. species.csv Facts", fontsize=15, fontweight="bold")

    for i, (_, row) in enumerate(chosen_rows.iterrows()):
        ax_img = axes[i, 0]
        ax_txt = axes[i, 1]

        # Pick 1 photo from the training split for this original_id
        photo_matches = split_df[(split_df["orig_class_id"] == row["original_id"]) & (split_df["split"] == "train")]
        photo_rec = photo_matches.iloc[0]
        img = Image.open(photo_rec["image_path"]).convert("RGB")
        ax_img.imshow(img)
        ax_img.set_title(
            f"orig_id={row['original_id']} | new_id={row['new_class_id']}\n{photo_rec['filename']}",
            fontsize=9,
            fontweight="bold",
        )
        ax_img.axis("off")

        # Format key facts neatly on the right
        ax_txt.axis("off")
        lines = [
            f"Common name (CSV) : {row['common_name']}   (CSV class_name: {row['class_name']})",
            f"Mapping clean_name: {row['clean_name']}",
            f"Scientific name   : {row['scientific_name']} {row['author']}  (rank: {row['rank']})",
            f"Family / Order    : {row['family']} / {row['order']}",
            f"Colour            : {row['colour']}",
            f"Petals            : {row['petals']}",
            f"Sepals            : {row['sepals']}",
            f"Special chars     : {row['special_characters']}",
            f"Typical width (cm): {row['typical_width_min_cm']} – {row['typical_width_max_cm']} cm",
            f"Native range      : {row['native_range']}",
            f"Checks            : name_checked={row['name_checked']}, other_facts_checked={row['other_facts_checked']}",
        ]
        wrapped = []
        for line in lines:
            wrapped.extend(textwrap.wrap(line, width=82) or [""])
        ax_txt.text(
            0.01,
            0.96,
            "\n".join(wrapped),
            va="top",
            ha="left",
            fontsize=9,
            family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f5f7f5", edgecolor="#cfd8dc"),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved 5-flower verification grid to: {save_path}")
    return chosen_rows


def main():
    # 1. Read species.csv with utf-8-sig (handles optional UTF-8 BOM safely)
    species_df = pd.read_csv(SPECIES_CSV, encoding="utf-8-sig")
    mapping_df = pd.read_csv(CLASS_MAPPING_CSV, encoding="utf-8")
    split_df = pd.read_csv(SPLIT_METADATA_CSV, encoding="utf-8")

    # 2. Check for missing / repeated IDs in both files
    species_ids = species_df["original_id"].tolist()
    mapping_ids = mapping_df["orig_class_id"].tolist()

    species_dups = species_df[species_df.duplicated("original_id", keep=False)]["original_id"].tolist()
    mapping_dups = mapping_df[mapping_df.duplicated("orig_class_id", keep=False)]["orig_class_id"].tolist()

    species_id_set = set(species_ids)
    mapping_id_set = set(mapping_ids)
    missing_in_species = sorted(mapping_id_set - species_id_set)
    extra_in_species = sorted(species_id_set - mapping_id_set)

    print("========== Stage 4: species.csv Match Check (by original_id) ==========")
    print(f"species.csv rows       : {len(species_df)} (unique original_id: {len(species_id_set)})")
    print(f"class_mapping.csv rows : {len(mapping_df)} (unique orig_class_id: {len(mapping_id_set)})")
    print(f"Repeated in species.csv: {species_dups}")
    print(f"Repeated in mapping    : {mapping_dups}")
    print(f"Missing in species.csv : {missing_in_species}")
    print(f"Extra in species.csv   : {extra_in_species}")
    print(f"ID 54 (pelargonium) in species.csv: {54 in species_id_set}")

    assert len(species_df) == 101 and len(mapping_df) == 101
    assert not species_dups and not mapping_dups
    assert not missing_in_species and not extra_in_species
    print("MATCH CHECK PASSED: All 101 classes match 1-to-1 by original_id!")
    print("=======================================================================\n")

    # 3. Merge strictly on original_id == orig_class_id (NOT by name!)
    merged_df = mapping_df.merge(
        species_df,
        left_on="orig_class_id",
        right_on="original_id",
        how="inner",
        validate="one_to_one",
    )

    # 4. Report name spelling differences between class_mapping.csv and species.csv
    name_diffs = merged_df[
        merged_df["clean_name"].str.strip().str.lower() != merged_df["class_name"].str.strip().str.lower()
    ][["orig_class_id", "new_class_id", "clean_name", "class_name", "common_name"]]

    print("Name differences (matched safely by original_id, NOT changed):")
    if name_diffs.empty:
        print("  None.")
    else:
        print(name_diffs.to_string(index=False))

    # 5. Audit blank cells and numeric ranges (without modifying species.csv!)
    print("\nBlank / missing values in species.csv:")
    blank_found = False
    for col in species_df.columns:
        na_rows = species_df[species_df[col].isna()]["original_id"].tolist()
        if na_rows:
            blank_found = True
            print(f"  {col}: {len(na_rows)} blank (original_id: {na_rows})")
    if not blank_found:
        print("  None.")

    bad_sizes = species_df[
        species_df["typical_width_min_cm"].isna()
        | species_df["typical_width_max_cm"].isna()
        | (species_df["typical_width_min_cm"] <= 0)
        | (species_df["typical_width_min_cm"] > species_df["typical_width_max_cm"])
    ]
    print(f"\nInvalid width ranges (<=0 or min > max): {len(bad_sizes)}")

    # Check verification flag counts
    print("\nname_checked counts:")
    print(species_df["name_checked"].value_counts(dropna=False).to_string())
    print("\nother_facts_checked counts:")
    print(species_df["other_facts_checked"].value_counts(dropna=False).to_string())

    # 6. Check non-ASCII / Unicode characters (needed for Stage 7 PDF Unicode font!)
    non_ascii = find_non_ascii_chars(species_df)
    print("\nNon-ASCII / Unicode characters found in species.csv (keep Unicode font in Stage 7 PDF):")
    for ch, info in sorted(non_ascii.items(), key=lambda kv: ord(kv[0])):
        print(f"  '{ch}' ({info['codepoint']}): {info['count']} occurrences")
        for ex in info["examples"]:
            print(f"      e.g. {ex}")

    # 7. Show 5 random flowers next to one training photo each
    grid_path = OUTPUT_DIR / "stage4_species_check.png"
    chosen_rows = save_5_random_flowers_grid(merged_df, split_df, grid_path, n=5, seed=RANDOM_SEED)

    print("\n========== 5 Random Flowers (Full species.csv Rows, Unmodified) ==========")
    for _, r in chosen_rows.iterrows():
        print(f"\n--- original_id={r['original_id']} | new_class_id={r['new_class_id']} ---")
        for col in species_df.columns:
            print(f"  {col}: {r[col]}")
    print("\nStage 4 complete! species.csv was NOT modified.")


if __name__ == "__main__":
    main()
