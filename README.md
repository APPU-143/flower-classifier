# Flower Species Classification Using Machine Learning

An interactive Streamlit web application that identifies **101 flower species** from a photo using a **frozen pretrained MobileNetV2** feature extractor paired with **classical machine learning algorithms**. It displays botanical details (including typical petal and sepal sizes), top 3 matches, a **"Not sure"** safety check, a **comparison heatmap** with 3 similar training photos, a **one-page Unicode PDF report**, and **offline voice output**.

---

## Objectives

1. **Photo upload:** identify the flower species from a JPG, PNG, or WEBP photo (with EXIF rotation handling).
2. **Top 3 matches:** display the three most likely species with probability bars.
3. **"Not sure" message:** refuse low-confidence or out-of-distribution photos (such as unclear shots or non-flowers) instead of guessing blindly.
4. **Why this answer:** overlay a comparison heatmap derived from Logistic Regression weights onto the flower photo and show the 3 closest training photos (plain language on screen, exact math check kept in `src/stage6_verify_heatmap.py`).
5. **PDF report:** export a single-page A4 Unicode PDF containing the photo, species, nomenclature, colour, petals, typical petal size, sepals, typical sepal size, special characters, probability, top 3 matches, date, and a small heatmap.
6. **Voice output:** read the result aloud offline in a separate process using `pyttsx3`.
7. **Typical petal and sepal sizes:** display species-typical petal and sepal sizes from `species.csv`, clearly marked *"Sizes are typical for the species, not measured from your photo."* *(The earlier coin-measurement version of the app is preserved in `app_with_size.py`.)*

---

## Dataset & Label Corrections

- **Dataset:** Oxford 102 Flowers (`~8,189` photos, `102` original classes)
- **Source:** https://www.robots.ox.ac.uk/~vgg/data/flowers/102/ (downloaded with `torchvision.datasets.Flowers102`)
- **Split strategy:** merged all three original splits (`train`: 1,020, `val`: 1,020, `test`: 6,149), cleaned labels, then created a **stratified 80/20 split** (`random_state=42`):
  - **Training set (80%):** **6,494** photos
  - **Test set (20%):** **1,624** photos (kept unseen until final evaluation; `0` overlapping paths)
- **Removed class (by name, not guessed ID):**
  - `pelargonium` (original ID `54`, **71 photos**) removed because its photos show purple mallow-like flowers that do not match *Pelargonium*, leaving **101 classes** (`8,118` photos total).
- **Corrected labels (by name):**
  - `watercress` (ID `88`) -> **garden nasturtium** (*Tropaeolum majus*)
  - `ball moss` (ID `92`) -> **pink quill** (*Wallisia cyanea*)
  - `fire lily` (ID `20`) -> **flame lily** (*Gloriosa superba*)
  - `mallow` (ID `96`) -> **flowering maple** (*Abutilon*)
  - `geranium` (ID `57`) -> **zonal geranium** (*Pelargonium × hybridum*)
- **Species details:** stored in `species.csv` (`utf-8-sig`), matched to `features/class_mapping.csv` strictly by `original_id`.

---

## Method & ML Workflow

```text
Photos -> Clean labels & remove pelargonium -> Stratified 80/20 split (seed=42)
-> Center-crop square, resize 224x224, ImageNet normalise
-> Frozen MobileNetV2 features (1,280 numbers per photo; NO CNN training)
-> Pipeline: StandardScaler -> PCA -> ML classifier
-> 5-fold stratified CV on train only (6 algorithms) -> Pick best by CV
-> Evaluate winner ONCE on unseen test set -> Save full pipeline (.joblib)
```

- **App workflow:** Upload photo -> Preprocess -> Frozen MobileNetV2 features -> Saved Pipeline (`StandardScaler` -> `PCA` -> `Logistic Regression`) -> **Two-check "Not sure" gate** (`max_prob < 45%` OR `nearest_pca_dist > 67.69`) -> Top 3 matches -> Flower details (including typical petal and sepal sizes, if sure) -> Why this answer (heatmap + 3 similar training photos) -> PDF report & Voice output.

---

## Results

### 5-Fold Stratified Cross-Validation (Training Data Only)

| Algorithm | Best Settings | Mean CV Accuracy | Fold Spread (Std) | Macro F1 | Best 5-Fold Fit Time |
| --- | --- | ---: | ---: | ---: | ---: |
| **Logistic Regression** (selected) | `C=0.1, pca.n_components=0.95` (877 comps) | **92.45%** | ±0.50% | **91.60%** | 9.3s |
| SVM | `C=1.0, kernel=linear, pca.n_components=512` | 91.19% | ±0.52% | 90.13% | 47.5s |
| KNN | `n_neighbors=5, weights=distance, pca.n_components=128` | 81.72% | ±1.11% | 79.84% | 0.9s |
| Random Forest | `max_depth=None, n_estimators=400, pca.n_components=128` | 80.80% | ±0.49% | 78.83% | 251.0s |
| Naive Bayes | `var_smoothing=1e-05, pca.n_components=128` | 69.71% | ±1.08% | 70.84% | 0.8s |
| Decision Tree | `max_depth=25, min_samples_split=2, pca.n_components=128` | 39.73% | ±1.68% | 35.56% | 21.7s |

### PCA Size Comparison (128, 256, 512 — Training Data Only)

| Algorithm | PCA 128 (56.1% var) | PCA 256 (70.0% var) | PCA 512 (84.8% var) |
| --- | --- | --- | --- |
| Logistic Regression (`C=0.1`) | 90.25% | 91.33% | **91.99%** |
| SVM (`linear, C=1.0`) | 89.36% | 90.48% | **91.19%** |
| KNN (`k=5, distance`) | **81.72%** | 80.84% | 78.83% |
| Random Forest (`400 trees`) | **81.03%** | 79.20% | 77.61% |
| Naive Bayes (`var_smoothing=1e-5`) | **69.71%** | 66.12% | 60.78% |
| Decision Tree (`max_depth=25`) | **39.71%** | 38.56% | 37.45% |

### Final Test Results (Unseen Test Set, Evaluated Once)

- **Chosen model:** `Logistic Regression (C=0.1, pca.n_components=0.95 -> 877 components, 95.00% variance)`
- **Test photos:** `1,624`
- **Accuracy:** **`92.73%`**
- **Top-3 Accuracy:** **`97.48%`**
- **Macro Precision:** **`93.26%`**
- **Macro Recall:** **`91.35%`**
- **Macro F1-Score:** **`91.91%`**

### Extra Honesty & Safety Checks

- **"Not sure" thresholds (calibrated on training CV only):** `max_prob < 45%` OR `nearest_pca_dist > 67.69` (`p99`).
  - On training CV: wrongly refused **305 / 6,004 (5.08%)** correct answers, caught **291 / 490 (59.39%)** wrong answers, accepted accuracy rose from **92.45% -> 96.63%**.
- **Non-flower test (`test_photos/not_flowers`, 20 photos):** refused **19 / 20 (95.0%)**; missed **1** (`1st.jpg`, a macro insect on a green stem predicted as *Water lily* at 51.8%, PCA distance 56.52).
- **Near-identical train/test photos:** `0` exact SHA-256 matches, `6` near-identical photos (`dHash Hamming <= 4` or `PCA dist <= 5.0`). Without those 6 photos (`1,618` remaining), test accuracy is **`92.71%`** (Top-3: **`97.47%`**) — a drop of only `0.02%`.

---

## Limits

- **Only 101 kinds of flower:** any flower species outside these 101 classes (or removed class `pelargonium`) cannot be named correctly.
- **Sizes are typical for the species, not measured from your photo:** a single photograph alone has no physical scale, so petal and sepal sizes shown in the app and PDF are typical reference values from `species.csv`.
- **"Not sure" does not catch every wrong answer:** on training CV it caught **59.39%** of wrong predictions (and missed **1/20** non-flower macro photos, `1st.jpg`), so some look-alike or unusual photos can still pass through.
- **Flower facts other than scientific names need checking:** scientific names in `species.csv` were checked against the Kew checklist (`WCVP`, except family-level `Bromeliaceae`), while `other_facts_checked` is marked `no` for all 101 rows, and `size_checked` is `no` for 97 rows (`yes`: 2, `length only`: 1, `petals only`: 1) — please verify traits and sizes at https://powo.science.kew.org.

---

## Folder Structure

```text
flower-classifier/
├── app.py                     # Main Streamlit web application (green, white & yellow design)
├── app_with_size.py           # Saved backup with earlier coin-measurement tab
├── app_backup.py              # Saved backup of earlier violet design
├── style.css                  # Custom styling for the Streamlit app
├── requirements.txt           # Exact installed Python package versions
├── species.csv                # Botanical details & typical sizes for 101 classes (utf-8-sig)
├── README.md                  # Project documentation
├── viva_notes.md              # 15 concise Q&A notes for viva/presentation
├── .streamlit/
│   └── config.toml            # Theme colours, local font faces & static serving
├── static/                    # Local Instrument Serif/Sans fonts + start_picture.png
├── fonts/                     # Self-contained DejaVu Sans TTF fonts + LICENSE_DEJAVU
├── data/                      # Downloaded Oxford 102 Flowers dataset
├── features/                  # Saved splits, class mapping, MobileNetV2 & PCA features
├── models/                    # Saved joblib pipeline, metadata, uncertainty_config.json
├── outputs/                   # Charts, CSV tables, PDFs, near-duplicate grid
│   ├── for_report/            # Clean report-ready figures
│   └── screenshots/           # Place laptop & phone app screenshots here
├── test_photos/
│   └── not_flowers/           # 20 non-flower test photos
└── src/                       # Modular Python scripts for Stages 1–8
    ├── flower_pipeline.py     # Shared preprocessing, MobileNetV2, heatmap, neighbor search
    ├── stage7_tools.py        # One-page PDF report, subprocess TTS wrapper (+ legacy backup helpers)
    ├── tts_worker.py          # Standalone pyttsx3 worker process
    ├── stage1_setup_and_download.py
    ├── stage2_prepare_and_extract.py
    ├── stage3_train_and_evaluate.py
    ├── stage3_pca_size_comparison.py
    ├── stage4_verify_species.py
    ├── stage5_verify_app_pipeline.py
    ├── stage6_calibrate_uncertainty.py
    ├── stage6_verify_heatmap.py
    ├── stage7_part1_checks.py
    ├── stage7_part5_checks.py
    └── stage8_full_tests.py
```

---

## How to Install and Run

1. Open a terminal in the project folder:
   ```powershell
   cd "C:\Users\DELL\Desktop\ML LAB\flower-classifier"
   ```
2. Install the exact dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app:
   ```powershell
   streamlit run app.py
   ```
4. Open the local URL shown in the terminal (usually `http://localhost:8501`).
   - Once the dataset/model weights are downloaded, the app works **offline** with local fonts in `static/` (UI) and `fonts/` (PDF).
