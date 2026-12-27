# Machine Learning Lab Project Report Content

> Ready-to-copy content tailored to the template **`C:\Users\DELL\Downloads\ML_LAB_REPORT.docx`** for the **Flower Species Classifier** project.  
> Every metric, parameter, file name, and limitation below comes directly from the actual project files and test runs.

---

## Formatting Rules (from Template Page 6)

- **Font style:** Times New Roman
- **Section heading size:** 16 pt (Bold)
- **Sub-heading size:** 14 pt (Bold) *(recommended for subsections such as i. Objectives, ii. Problem Statement)*
- **Body text size:** 12 pt
- **Alignment & spacing:** Justified alignment with **1.5 line spacing**
- **Header text:** `FLOWER SPECIES CLASSIFICATION USING MACHINE LEARNING`
- **Footer text:** `Dept. Of AI&ML, BITM, Ballari`
- **Placeholders to fill manually:** Team member names, USNs (`3BR24AIXXX`), Faculty guide names & designations, and final page numbers in the Table of Contents.

---

## Front Matter

### Cover Page Details

- **Project Title:** Flower Species Classification Using Machine Learning
- **Alternative Formal Title (if preferred):** Explainable Flower Species Classification Using Pretrained MobileNetV2 Features and Classical Machine Learning
- **Course:** Machine Learning Lab (`22AIL54`)
- **Academic Year:** 2026–2027
- **Department:** Department of Artificial Intelligence and Machine Learning
- **Institution:** Ballari Institute of Technology & Management (BITM), Ballari – 583 104, Karnataka
- **Affiliated To:** Visvesvaraya Technological University (VTU), Belagavi
- **Submitted By:** `[Team Member Name 1 – 3BR24AIXXX]`, `[Team Member Name 2 – 3BR24AIXXX]`, `[Team Member Name 3 – 3BR24AIXXX]`, `[Team Member Name 4 – 3BR24AIXXX]`
- **Under the Guidance of:** `[Faculty Name 1, Designation]`, `[Faculty Name 2, Designation]`, Dept. of AIML, BITM, Ballari

### Certificate Text Replacement

Replace the title placeholder in the Certificate page with:

> **“FLOWER SPECIES CLASSIFICATION USING MACHINE LEARNING”**

and replace `TEAM MEMBERS’ NAMES (USNs)` and `Faculty Name` with your team details and guide names. Retain **Dr. B. M. Vidyavathi** as HOD as given in the template.

---

### ABSTRACT *(Page i)*

Identifying flower species manually from photographs is challenging because many species share similar colours, petal arrangements, and shapes, while botanical field guides are time-consuming to consult. This project presents an end-to-end, offline-capable web application for **Flower Species Classification** covering **101 flower species** derived from the Oxford 102 Flowers dataset. Rather than training a deep convolutional neural network from scratch, the system uses a **frozen pretrained MobileNetV2** model strictly as a feature extractor to convert each preprocessed 224 × 224 photograph into a 1,280-dimensional numerical feature vector. Before modelling, the dataset was audited and cleaned by removing one mislabelled class (`pelargonium`, 71 photos) and correcting five erroneous class names, resulting in **8,118 photographs** split using a leak-free stratified **80/20 split** (6,494 training, 1,624 unseen test photos).

Six classical machine learning algorithms—Logistic Regression, Support Vector Machine (SVM), K-Nearest Neighbours (KNN), Random Forest, Gaussian Naive Bayes, and Decision Tree—were compared inside scikit-learn pipelines (`StandardScaler → PCA → Classifier`) using the same **5-fold stratified cross-validation** on the training data only. **Logistic Regression** (`C = 0.1`, PCA retaining 95% variance with 877 components) achieved the highest mean cross-validation accuracy of **92.45% ± 0.50%** (Macro F1: **91.60%**). Evaluated once on the 1,624 unseen test photographs, the final model attained **92.73% accuracy**, **97.48% Top-3 accuracy**, **93.26% Macro Precision**, **91.35% Macro Recall**, and **91.91% Macro F1-score**.

To make predictions reliable and transparent for non-technical users, the application integrates a dual-check **“Not sure” safety gate** calibrated solely on training data (`max_prob < 45%` or `nearest_pca_dist > 67.69`), which caught **59.39%** of wrong cross-validation predictions and rejected **19 out of 20 (95.0%)** real non-flower test images. The deployed Streamlit web application additionally provides top-3 match probability bars, botanical taxonomy and typical petal/sepal sizes sourced from `species.csv`, a **comparison heatmap** derived mathematically from the Logistic Regression weights alongside the three closest training images, a **one-page Unicode A4 PDF report**, and **offline voice output** via `pyttsx3`.

**Keywords:** Flower Species Classification, MobileNetV2, Feature Extraction, Principal Component Analysis (PCA), Logistic Regression, Out-of-Distribution Detection, Explainable AI, Streamlit.

---

### ACKNOWLEDGEMENT *(Page ii)*

> *Keep the wording from your template and update only the title, faculty names, and team table:*

The successful completion of this Machine Learning Lab project on **“Flower Species Classification Using Machine Learning”** was made possible through the guidance and support of several people. We sincerely thank everyone who supported and encouraged us throughout the machine learning project.

We are grateful to our faculty in-charge, **`[Faculty Name 1]`**, **`[Faculty Name 2]`**, Department of AIML, for guidance, coordination and valuable suggestions during this project. We also thank **Dr. B. M. Vidyavathi**, HOD, Department of AIML, the Principal, the Management and all those who supported us in completing this laboratory project.

| NAME | USN |
| :--- | :--- |
| `[Team Member 1]` | `[3BR24AIXXX]` |
| `[Team Member 2]` | `[3BR24AIXXX]` |
| `[Team Member 3]` | `[3BR24AIXXX]` |
| `[Team Member 4]` | `[3BR24AIXXX]` |

---

### TABLE OF CONTENTS *(Page iii)*

| Sl. No | Chapter Name | Page No |
| :---: | :--- | :---: |
| | Abstract | i |
| | Acknowledgement | ii |
| | Table of Contents | iii |
| 1 | Introduction | `[Update]` |
| | i. Objectives | `[Update]` |
| | ii. Problem Statement | `[Update]` |
| 2 | System Analysis | `[Update]` |
| 3 | Dataset & Software Requirements | `[Update]` |
| 4 | ML Workflow | `[Update]` |
| 5 | Model Development & Evaluation | `[Update]` |
| 6 | Applications | `[Update]` |
| 7 | Conclusion | `[Update]` |
| | References | `[Update]` |

---

## Chapter 1: Introduction

Flowers represent one of the most diverse groups of living organisms, with hundreds of thousands of documented species showing intricate variations in colour, symmetry, petal count, sepal structure, and texture. Accurate flower identification is important in botany, horticulture, agriculture, biodiversity documentation, and education. However, manual identification typically requires domain expertise or laborious cross-referencing with taxonomic keys and botanical atlases. For students, gardeners, and researchers working in the field, mistaking one look-alike species for another is common—for example, distinguishing *carnation* from *rose* or *morning glory* from *petunia*.

Machine learning offers a practical way to automate visual recognition from ordinary smartphone or camera photographs. At the same time, conventional deep learning classifiers trained from scratch require large datasets, expensive GPUs, and long training times, while often behaving like “black boxes” that blindly assign a confident label even to blurry shots or non-flower objects.

This project takes a balanced, classical machine learning approach that is accurate, fast, explainable, and runnable offline on a standard laptop CPU. A **frozen pretrained MobileNetV2** network is used solely to convert each flower photograph into a compact vector of **1,280 numerical features**; no neural network weights are retrained or fine-tuned. All classification, dimensionality reduction, uncertainty calibration, and explainability are performed by classical scikit-learn algorithms—specifically `StandardScaler`, Principal Component Analysis (`PCA`), and six compared supervised classifiers—culminating in an interactive **Streamlit** web application with safety checks, botanical reference details, a visual comparison heatmap, downloadable PDF reports, and offline voice read-aloud.

### i. Objectives

The main objectives of this project are:

1. **Photo Upload and Classification:** To accurately classify uploaded flower photographs (JPG, PNG, or WEBP, with automatic EXIF phone-rotation handling) into one of **101 cleaned flower species** from the Oxford 102 Flowers dataset.
2. **Dataset Cleaning and Leak-Free Evaluation:** To audit the dataset for mislabelled classes, remove invalid categories, correct erroneous labels, prevent data leakage via a stratified 80/20 split and pipeline-encapsulated preprocessing, and check for near-duplicate images across train and test sets.
3. **Comparative Classical ML Benchmarking:** To compare six classical ML algorithms—Logistic Regression, SVM, KNN, Random Forest, Naive Bayes, and Decision Tree—along with PCA component sizes (128, 256, 512, and 95% variance) using identical 5-fold stratified cross-validation folds on training data only.
4. **Top-3 Matches:** To present the three most likely flower species along with their predicted probabilities as easy-to-read horizontal bars.
5. **“Not Sure” Safety Check:** To refuse low-confidence or out-of-distribution photographs (such as unclear photos or non-flowers) using dual thresholds calibrated strictly on training data instead of guessing blindly.
6. **Explainable “Why This Answer” View:** To overlay a comparison heatmap mathematically derived from the winning Logistic Regression weights onto the flower image (top match versus runner-up) and display the three most similar training photographs.
7. **Botanical Reference and Typical Sizes:** To display curated botanical details (common name, scientific name, author, family, order, colour, petals, sepals, special characters, typical width, and native range) along with typical petal and sepal sizes clearly labelled as *“Sizes are typical for the species, not measured from your photo.”*
8. **One-Page Unicode PDF Report:** To generate a clean, single-page A4 PDF containing the uploaded photo, species details, typical petal/sepal sizes, probability, top-3 matches, date, and comparison heatmap using bundled DejaVu Sans fonts so botanical symbols (such as `×`, `ü`, and `É`) render correctly.
9. **Offline Voice Output:** To read the classification result, colour, and special characters aloud offline using `pyttsx3` executed in a separate worker process so the web interface never freezes.

### ii. Problem Statement

Given a real-world photograph uploaded by a user, conventional image classification prototypes suffer from four practical problems:

1. **High visual similarity and label noise:** Closely related flower species share very similar visual features, and public datasets (such as Oxford 102 Flowers) contain mislabelled classes that reduce reliability if used without inspection.
2. **High computation and black-box predictions:** Training deep CNNs from scratch is slow on standard lab computers and gives users little insight into *why* a particular species was predicted.
3. **Blind overconfident guessing:** Standard classifiers always output one of their known classes—even for non-flower images, blurry photos, or unknown species—misleading users with high softmax probabilities.
4. **Lack of practical, accessible output:** Simple command-line scripts only print a class index or name, offering no botanical traits, typical dimensions, downloadable summary report, or spoken accessibility output.

Therefore, the problem addressed by this project is to design, train, evaluate, and deploy an **accurate, explainable, CPU-friendly, and safety-aware machine learning system** that classifies 101 flower species from photos using frozen MobileNetV2 features and classical ML algorithms, refuses unreliable or non-flower inputs, explains its reasoning visually, and presents complete botanical results through an offline-ready web interface.

---

## Chapter 2: System Analysis

### 2.1 Existing System

Traditional and baseline approaches to flower identification generally fall into two categories:

- **Manual Botanical Identification:** Experts and students inspect petals, sepals, leaf structure, and colour against printed field guides or online databases such as Plants of the World Online (POWO). While authoritative, this method is slow, subjective, and inaccessible to non-specialists.
- **Basic Automated Classifiers:** Existing student or online flower-recognition demos typically train a CNN end-to-end or apply a single classifier directly on raw benchmark labels without auditing label quality. Such systems commonly:
  - Require GPU acceleration or active internet APIs for inference.
  - Omit rigorous cross-validation, PCA trade-off analysis, or near-duplicate checks.
  - Output a forced class label even for non-flowers or poor-quality images.
  - Provide no explanation of which image regions drove the prediction.
  - Lack formatted PDF export or offline audio output.

### 2.2 Proposed System

The proposed **Flower Species Classifier** overcomes these limitations through a modular, eight-stage engineering pipeline combining feature extraction, classical ML, statistical calibration, explainability, and accessible UI design:

- **Cleaned Dataset & Leak-Free Splits:** The mislabelled class `pelargonium` (71 photos) was removed and 5 class names were corrected before applying a stratified 80/20 split with zero overlapping paths.
- **Frozen Pretrained Feature Extraction:** Pretrained **MobileNetV2** (`MobileNet_V2_Weights.DEFAULT`) runs strictly in inference mode (`requires_grad = False`, `torch.no_grad()`), converting every preprocessed photo into a 1,280-number feature vector on a standard CPU.
- **Classical ML Pipeline & Model Selection:** Six classical ML algorithms were benchmarked inside `StandardScaler → PCA → Classifier` pipelines using identical 5-fold stratified CV on training data only, preventing scaling/PCA leakage.
- **Dual-Check “Not Sure” Gate:** A prediction is flagged as **“Not sure”** if either `max_prob < 45%` **or** `nearest_pca_dist > 67.69` (99th percentile of cross-fold nearest-neighbour PCA Euclidean distances), catching both ambiguous flowers and out-of-distribution non-flowers.
- **Transparent Mathematical Explainability:** Because Logistic Regression is linear, its weights are projected back mathematically through `PCA` and `StandardScaler` onto MobileNetV2’s `7 × 7` spatial feature map to compare the top match against the runner-up, supplemented by the 3 nearest training photos.
- **Rich Offline Streamlit Interface:** The web app (`app.py`) uses a clean green, white, and yellow theme with bundled local web fonts (`static/`) and PDF fonts (`fonts/`), displaying results, botanical traits, typical petal/sepal sizes, downloadable 1-page PDF reports, and subprocess-isolated offline speech synthesis. *(An earlier interactive coin-based size-measurement prototype is also preserved separately in `app_with_size.py`.)*

### 2.3 Feasibility Study

| Feasibility Aspect | Analysis |
| :--- | :--- |
| **Technical Feasibility** | All core libraries (`PyTorch CPU`, `torchvision`, `scikit-learn`, `Streamlit`, `fpdf2`, `pyttsx3`) run reliably on Python 3.13.2 on Windows 11 without a dedicated GPU. Total model size (`best_flower_model.joblib`) is approximately 4.89 MB. |
| **Operational Feasibility** | Users need only a browser to upload a JPG/PNG/WEBP photo or try built-in sample buttons. Plain-language labels avoid technical jargon, and voice/PDF outputs support diverse accessibility needs. |
| **Economic Feasibility** | The entire system is built using free, open-source software and a publicly available academic dataset (Oxford 102 Flowers), requiring zero paid APIs or cloud hosting fees. |

### 2.4 Functional and Non-Functional Requirements

**Functional Requirements:**
- Accept JPG, PNG, and WEBP photo uploads (with EXIF rotation correction) and handle invalid/corrupted files gracefully.
- Display the top-3 predicted species with probability bars.
- Trigger a plain-language “Not sure” warning when confidence or proximity thresholds are violated.
- Render a comparison heatmap (top 1 vs. top 2) and show the 3 closest training images.
- Display botanical details and typical petal/sepal sizes from `species.csv` with a clear disclaimer.
- Export a single-page A4 Unicode PDF report including the image, details, heatmap, and date.
- Generate offline spoken output describing the result, colour, and special characters (or stating uncertainty).

**Non-Functional Requirements:**
- **Offline Operation:** Works with internet disconnected once packages, dataset, and pretrained weights are cached locally; fonts are bundled inside `static/` and `fonts/`.
- **Responsiveness:** Heavy resources (MobileNetV2, joblib pipeline, training reference matrix) are cached with `@st.cache_resource`, and TTS runs in an isolated subprocess (`src/tts_worker.py`).
- **Maintainability:** Modular scripts split cleanly across Stages 1–8 inside `src/`, sharing a single preprocessing module (`src/flower_pipeline.py`) to guarantee training-serving consistency.

---

## Chapter 3: Dataset & Software Requirements

### 3.1 Dataset Description

The project uses the **Oxford 102 Flowers** dataset created by Nilsback and Zisserman at the Visual Geometry Group, University of Oxford.

- **Source URL:** `https://www.robots.ox.ac.uk/~vgg/data/flowers/102/`
- **Download Method:** `torchvision.datasets.Flowers102` (`src/stage1_setup_and_download.py`)
- **Original Size:** ~8,189 RGB JPEG images across **102** flower categories (original splits: `train` = 1,020, `val` = 1,020, `test` = 6,149).
- **Cleaned Dataset Size:** **8,118 images** across **101 classes** spanning **94 genera** and **47 plant families**.
- **Images per Class (after cleaning):** Minimum **40** (e.g., *pink primrose*, *canterbury bells*, *moon orchid*, *flame lily*, *prince of wales feathers*), Maximum **258** (*petunia*), Median **66**.
- **Stratified Split (`random_state=42`):**
  - **Training set (80%):** **6,494** images (32–206 per class)
  - **Unseen test set (20%):** **1,624** images (8–52 per class)
  - **Path overlap between train and test:** **0**

> *Note:* Place Figure 1 (`outputs/for_report/sample_dataset_photos.png`) here.

### 3.2 Label Cleaning and Botanical Metadata (`species.csv`)

A manual inspection of class folders revealed one systematically mislabelled class and five incorrectly named classes. All corrections were applied strictly **by class name** (never by guessed numeric ID) in `src/stage2_prepare_and_extract.py`:

| Action | Original Oxford 102 Name | Original ID | Corrected Name / Outcome | Scientific Name |
| :--- | :--- | :---: | :--- | :--- |
| **Removed** | `pelargonium` | 54 | Removed (**71 photos**; images show purple mallow-like flowers not matching *Pelargonium*) | — |
| **Relabelled** | `watercress` | 88 | **garden nasturtium** | *Tropaeolum majus* |
| **Relabelled** | `ball moss` | 92 | **pink quill** | *Wallisia cyanea* |
| **Relabelled** | `fire lily` | 20 | **flame lily** | *Gloriosa superba* |
| **Relabelled** | `mallow` | 96 | **flowering maple** | *Abutilon* |
| **Relabelled** | `geranium` | 57 | **zonal geranium** | *Pelargonium × hybridum* |

Botanical traits and typical petal/sepal dimensions are stored in `species.csv` (`utf-8-sig`, 101 rows, linked strictly by `original_id`):
- **Taxonomic ranks:** 83 species-level, 17 genus-level, 1 family-level (*Bromeliaceae*).
- **Name verification:** 100 entries checked against the **Kew Checklist (WCVP)**; 1 family-level entry (`bromelia` / *Bromeliaceae*).
- **Honest verification tracking:** `other_facts_checked = no` for all 101 rows; `size_checked`: `no` (97 rows), `yes` (2 rows), `length only` (1 row), `petals only` (1 row). Users are directed to verify traits and sizes at `https://powo.science.kew.org`.

> *Note:* Place Figures 2 and 3 (`outputs/for_report/removed_pelargonium.png` and `outputs/for_report/relabelled_classes.png`) here.

### 3.3 Software and Library Requirements

The project was developed and verified using **Python 3.13.2** on **Windows 11 (CPU)**. Exact versions from `requirements.txt`:

| Category | Package | Exact Version | Purpose in Project |
| :--- | :--- | :--- | :--- |
| **Deep Learning (Frozen Extractor)** | `torch` | `2.16.0+cpu` | Dataset loading & frozen MobileNetV2 inference |
| | `torchvision` | `0.29.2` | `Flowers102` loader, image transforms, `MobileNetV2` |
| **Scientific & ML** | `scikit-learn` | `1.9.1` | Pipelines, `StandardScaler`, `PCA`, 6 classifiers, CV, metrics |
| | `numpy` | `2.5.5` | Feature arrays, matrix math, heatmap projection |
| | `pandas` | `3.1.1` | Metadata CSV handling, CV tables, `species.csv` |
| | `scipy` | `1.18.1` | `.mat` dataset file loading & Euclidean distance (`cdist`) |
| | `joblib` | `1.6.0` | Saving & reloading `best_flower_model.joblib` |
| **Image & Visualisation** | `pillow` | `12.2.0` | EXIF rotation fix, cropping, resizing, overlays |
| | `matplotlib` | `3.11.2` | Generating report charts & heatmap colour mapping |
| **Web App, PDF & Voice** | `streamlit` | `1.68.0` | Interactive web application & caching |
| | `fpdf2` | `2.9.0` | Single-page Unicode A4 PDF report generation |
| | `pyttsx3` | `2.99` | Offline text-to-speech synthesis (`tts_worker.py`) |
| | `pywin32` / `comtypes` | `312` / `1.5.0` | Windows SAPI5 voice backend support |
| **Verification** | `pypdf` | `7.2.0` | Automated page-count and text verification of PDFs |

### 3.4 Minimum Hardware Requirements

- **Processor:** Dual-core or quad-core x64 CPU (e.g., Intel Core i5 or equivalent; no GPU required)
- **RAM:** Minimum 4 GB (8 GB recommended for 5-fold GridSearchCV)
- **Storage:** ~1.5 GB free disk space (dataset images, extracted `.npy` feature matrices, models, fonts, and outputs)
- **Display & Audio:** Standard laptop/mobile browser viewport; speakers/headphones optional for voice read-aloud

### 3.5 Project Architecture (Folder Layout)

| Path | Role |
| :--- | :--- |
| `app.py`, `style.css`, `.streamlit/config.toml` | Main Streamlit web UI (green, white & yellow theme, local font loading) |
| `src/flower_pipeline.py` | Shared preprocessing, frozen MobileNetV2 extractor, heatmap & neighbour search |
| `src/stage1_setup_and_download.py` – `src/stage8_full_tests.py` | Modular scripts for Stages 1–8 |
| `src/stage7_tools.py`, `src/tts_worker.py` | One-page Unicode PDF generator & subprocess offline TTS worker |
| `species.csv` | Curated botanical facts and typical petal/sepal sizes for 101 classes |
| `features/` | Saved splits, `class_mapping.csv`, `X_train.npy`, `X_test.npy`, `X_train_pca.npy`, CV arrays |
| `models/` | `best_flower_model.joblib`, `model_metadata.json`, `uncertainty_config.json` |
| `static/`, `fonts/` | Bundled UI fonts (Instrument Serif/Sans) & PDF fonts (DejaVu Sans + licence) |
| `outputs/for_report/` | Clean report-ready charts and sample grids |
| `test_photos/not_flowers/` | 20 real non-flower photos for out-of-distribution testing |
| `app_with_size.py`, `app_backup.py` | Preserved earlier versions (coin-measurement tab & previous violet UI) |

---

## Chapter 4: ML Workflow

The system follows two closely aligned workflows that share the exact same preprocessing and feature extraction module (`src/flower_pipeline.py`) to eliminate training-serving skew.

### 4.1 Offline Training & Evaluation Workflow

```text
[Oxford 102 Flowers (8,189 photos, 102 classes)]
          │
          ▼
[Stage 1–2: Merge Splits → Remove 'pelargonium' (71) → Fix 5 Wrong Labels]
          │  (8,118 photos, 101 classes)
          ▼
[Stratified 80/20 Split (random_state=42, 0 path overlap)]
   ├──► Training Set (6,494 photos) ──────────┐
   └──► Unseen Test Set (1,624 photos) [LOCKED]
          │
          ▼
[Preprocessing: EXIF Fix → RGB → Center-Crop Square → Resize 224×224 → ImageNet Norm]
          │
          ▼
[Frozen Pretrained MobileNetV2 (no training, torch.no_grad())]
          │  (1,280 numerical features per photo)
          ▼
[scikit-learn Pipeline: StandardScaler → PCA → ML Classifier]
          │  (5-Fold Stratified CV on Training Set ONLY; 6 algorithms + PCA size study)
          ▼
[Select Winner by CV Accuracy → Logistic Regression (92.45% ± 0.50%)]
          │
          ├──► Save Out-of-Fold CV Probs & Cross-Fold PCA Distances
          │        └──► Stage 6: Calibrate "Not sure" Gate (max_prob < 45% OR dist > 67.69)
          │
          ├──► Refit Winner on Full Training Set → Save models/best_flower_model.joblib
          │
          └──► Unlock Test Set ONCE → Final Metrics, Confusion Matrix, Near-Duplicate Audit
```

### 4.2 Stage-by-Stage Implementation

1. **Stage 1 — Setup & Download (`stage1_setup_and_download.py`):** Downloads Oxford 102 Flowers into `data/` using `torchvision.datasets.Flowers102` and saves a grid of sample photos (`stage1_sample_photos.png`).
2. **Stage 2 — Cleaning, Split & Feature Extraction (`stage2_prepare_and_extract.py`):** Merges all three original splits, saves verification grids for `pelargonium` and the 5 relabelled classes, removes `pelargonium`, creates the stratified 80/20 split (`X_train`, `X_test`), and passes each image through **frozen pretrained MobileNetV2** (`MobileNet_V2_Weights.DEFAULT`) with `batch_size = 32` to produce 1,280-dimensional feature vectors. Images are center-cropped to a square (avoiding distortion), resized to `224 × 224`, scaled to `[0, 1]`, and normalised with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
3. **Stage 3 — Training, PCA Study & Final Test (`stage3_train_and_evaluate.py`, `stage3_pca_size_comparison.py`):** Evaluates six ML classifiers inside `StandardScaler → PCA → Classifier` pipelines across identical 5-fold stratified folds (`random_state = 42`) using `GridSearchCV`. A separate controlled study measures PCA sizes 128, 256, and 512. After picking the winner by CV accuracy, the model is refitted on all 6,494 training vectors, saved as `models/best_flower_model.joblib`, reloaded to verify identical outputs, and evaluated **once** on the 1,624 unseen test photos.
4. **Stage 4 — Species Verification (`stage4_verify_species.py`):** Confirms `species.csv` maps cleanly to `features/class_mapping.csv` strictly by `original_id`, checks Unicode characters, and generates visual sanity grids.
5. **Stage 5 — Pipeline Consistency Check (`stage5_verify_app_pipeline.py`):** Verifies that single-image inference through `flower_pipeline.py` matches Stage 2 batch extraction and saved predictions.
6. **Stage 6 — Uncertainty Calibration & Explainability (`stage6_calibrate_uncertainty.py`, `stage6_verify_heatmap.py`):** Uses out-of-fold probabilities (`cv_proba_best.npy`) and cross-fold nearest-neighbour PCA Euclidean distances (`cv_nn_pca_distances.npy`) to calibrate the “Not sure” thresholds without peeking at test photos. Verifies that the spatial comparison heatmap satisfies exact linear algebra consistency (`sum(heatmap) + bias == exact score gap`, error `< 6 × 10⁻⁶`).
7. **Stage 7 — Integrity Checks, PDF & Voice (`stage7_part1_checks.py`, `stage7_tools.py`, `tts_worker.py`):** Audits exact/near-duplicate images across train and test sets, builds the single-page Unicode PDF generator using project-local DejaVu Sans fonts, and implements subprocess-isolated offline `pyttsx3` voice synthesis.
8. **Stage 8 — Full System Testing (`stage8_full_tests.py`):** Runs end-to-end automated tests on sample buttons, JPG/PNG/WEBP formats, EXIF rotation, extreme image sizes, corrupted files, “Not sure” triggers, offline rendering, PDFs, and voice output.

### 4.3 Live Application (Inference) Workflow

```text
User Photo Upload / Sample Button
   → EXIF Orientation Fix & RGB Conversion
   → Center-Crop Square → Resize 224×224 → ImageNet Normalise
   → Frozen MobileNetV2 (1,280 features + 7×7 spatial feature map)
   → Saved Pipeline: StandardScaler → PCA (877 comps) → Logistic Regression
   → Two-Check "Not sure" Gate (max_prob < 45% OR nearest_pca_dist > 67.69)
        ├── If UNSURE → Plain-language warning + Top 3 tentative matches + Try another
        └── If SURE   → Top flower & probability + Top 3 bars + Botanical details & typical sizes
   → Why This Answer (7×7 LR Comparison Heatmap + 3 Closest Training Photos)
   → One-Page A4 Unicode PDF Download & Offline Voice Read-Aloud
```

---

## Chapter 5: Model Development & Evaluation

### 5.1 Feature Extraction and Pipeline Design

A frozen pretrained **MobileNetV2** backbone serves purely as a fixed feature converter: its convolutional weights remain locked (`requires_grad = False`), yielding **1,280 correlated features** per image after global average pooling. Because MobileNetV2 features have varying scales and strong correlations, every classifier is wrapped inside a scikit-learn `Pipeline`:

$$\text{StandardScaler} \rightarrow \text{PCA} \rightarrow \text{Classifier}$$

Placing `StandardScaler` and `PCA` *inside* the pipeline ensures that mean, variance, and principal component axes are computed **strictly from each training fold** during cross-validation, eliminating data leakage.

### 5.2 Algorithms Compared and Hyperparameter Grids

All six algorithms were tuned via `GridSearchCV` using the exact same 5-fold stratified split (`random_state = 42`):

| Algorithm | Tuned Hyperparameters |
| :--- | :--- |
| **Logistic Regression** (`max_iter=1000`) | `pca__n_components`: `[256, 512, 0.95]`, `clf__C`: `[0.01, 0.1, 1.0]` |
| **SVM** (`SVC(probability=True)`) | `pca__n_components`: `[256, 512]`, `clf__kernel`: `["linear", "rbf"]`, `clf__C`: `[1.0, 5.0]` |
| **KNN** | `pca__n_components`: `[128, 256, 512]`, `clf__n_neighbors`: `[3, 5, 7]`, `clf__weights`: `["uniform", "distance"]` |
| **Random Forest** | `pca__n_components`: `[128, 256]`, `clf__n_estimators`: `[200, 400]`, `clf__max_depth`: `[20, None]` |
| **Gaussian Naive Bayes** | `pca__n_components`: `[128, 256, 512]`, `clf__var_smoothing`: `[1e-9, 1e-7, 1e-5]` |
| **Decision Tree** | `pca__n_components`: `[128, 256, 512]`, `clf__max_depth`: `[15, 25, None]`, `clf__min_samples_split`: `[2, 5]` |

*Selection policy:* Choose the highest mean 5-fold CV accuracy among models supporting `predict_proba` (preferring Logistic Regression if within 0.5% of the top score due to its interpretability).

### 5.3 Five-Fold Stratified Cross-Validation Results (Training Data Only)

| Algorithm | Best Settings | Mean CV Accuracy | Fold Std (±) | Mean CV Macro F1 | Best 5-Fold Fit Time | Grid Total Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Selected)* | `C=0.1, pca.n_components=0.95` *(877 comps)* | **92.45%** | ±0.50% | **91.60%** | 9.3 s | 63.1 s |
| SVM | `C=1.0, kernel=linear, pca.n_components=512` | 91.19% | ±0.52% | 90.13% | 47.5 s | 367.0 s |
| KNN | `n_neighbors=5, weights=distance, pca.n_components=128` | 81.72% | ±1.11% | 79.84% | 0.9 s | 17.6 s |
| Random Forest | `max_depth=None, n_estimators=400, pca.n_components=128` | 80.80% | ±0.49% | 78.83% | 251.0 s | 948.6 s |
| Naive Bayes | `var_smoothing=1e-05, pca.n_components=128` | 69.71% | ±1.08% | 70.84% | 0.8 s | 11.1 s |
| Decision Tree | `max_depth=25, min_samples_split=2, pca.n_components=128` | 39.73% | ±1.68% | 35.56% | 21.7 s | 347.8 s |

**Key observation:** Logistic Regression outperformed every other classifier—including linear SVM by **+1.26 percentage points**—while fitting nearly **5× faster** than SVM (9.3 s vs. 47.5 s across 5 folds) and producing well-calibrated probabilities directly suited for uncertainty gating and exact linear weight attribution.

> *Note:* Place Figure 4 (`outputs/for_report/algorithm_comparison.png`) here.

### 5.4 Controlled PCA Component Size Comparison (Training Data Only)

To study how dimensionality affects different model families, all six algorithms were evaluated at PCA sizes **128** (56.1% variance), **256** (70.0% variance), and **512** (84.8% variance) on the same 5 folds:

| Algorithm | PCA 128 (56.1% var) | PCA 256 (70.0% var) | PCA 512 (84.8% var) | Trend |
| :--- | :---: | :---: | :---: | :--- |
| Logistic Regression (`C=0.1`) | 90.25% | 91.33% | **91.99%** | Improves with more comps |
| SVM (`linear, C=1.0`) | 89.36% | 90.48% | **91.19%** | Improves with more comps |
| KNN (`k=5, distance`) | **81.72%** | 80.84% | 78.83% | Declines (curse of dimensionality) |
| Random Forest (`400 trees`) | **81.03%** | 79.20% | 77.61% | Declines (low-variance noise splits) |
| Naive Bayes (`var_smoothing=1e-5`) | **69.71%** | 66.12% | 60.78% | Declines sharply |
| Decision Tree (`max_depth=25`) | **39.71%** | 38.56% | 37.45% | Declines |

This clearly explains why linear models benefit from preserving **95% variance (877 components)**, whereas distance-, variance-, and axis-aligned tree models peak at **128 components** where noisy trailing dimensions are discarded.

> *Note:* Place Figure 5 (`outputs/for_report/pca_size_comparison.png`) here.

### 5.5 Final Unseen Test Set Evaluation (Evaluated Once)

After refitting the winning pipeline on all **6,494** training vectors (`pca_n_components_fitted = 877`, explained variance = **95.00%**, fit time = **5.94 s**), it was evaluated **once** on the **1,624 unseen test images**:

| Metric | Final Test Value |
| :--- | :---: |
| **Test Images** | 1,624 |
| **Top-1 Accuracy** | **92.73%** |
| **Top-3 Accuracy** | **97.48%** |
| **Macro Precision** | **93.26%** |
| **Macro Recall** | **91.35%** |
| **Macro F1-Score** | **91.91%** |
| **Weighted F1-Score** | **92.61%** |

- **Per-class summary:** **27 / 101** classes achieved a perfect F1-score of **1.00** (including *bird of paradise*, *passion flower*, *lotus*, *anthurium*, *magnolia*, *poinsettia*, *bromelia*, and *zonal geranium*), and **70 / 101** achieved F1 ≥ 0.90.
- **Lowest F1 classes:** *carnation* (0.5333, support 10), *pink primrose* (0.7143, support 8), *canterbury bells* (0.7143, support 8), *garden phlox* (0.7368, support 9), and *canna lily* (0.7407, support 16). Notice that classes with smaller test support and strong visual overlap account for most errors.

> *Note:* Place Figure 6 (`outputs/for_report/confusion_matrix.png`) here.

### 5.6 Error Analysis: Top 10 Most Confused Pairs

| Rank | True Flower | Predicted Flower | Error Count |
| :---: | :--- | :--- | :---: |
| 1 | carnation | rose | 3 |
| 2 | morning glory | petunia | 3 |
| 3 | canna lily | camellia | 2 |
| 4 | canna lily | sword lily | 2 |
| 5 | canterbury bells | snapdragon | 2 |
| 6 | flowering maple | hibiscus | 2 |
| 7 | great masterwort | pincushion flower | 2 |
| 8 | primula | wallflower | 2 |
| 9 | sweet pea | snapdragon | 2 |
| 10 | sword lily | thorn apple | 2 |

All top confusions occur between genuinely look-alike species (for example, layered petals in *carnation* vs. *rose*, or trumpet shapes in *morning glory* vs. *petunia*).

### 5.7 Reliability, Honesty & Safety Checks

#### a) “Not Sure” Uncertainty Gate (Training CV Only)

Thresholds were selected on **training CV data only** to balance wrong-answer catching against refusing good predictions:

- **Rule 1 (Low confidence):** `max_prob < 0.45` (45%)
- **Rule 2 (Out-of-distribution distance):** `nearest_pca_dist > 67.69` (99th percentile of cross-fold nearest-neighbour PCA Euclidean distances; fold PCA dimensions: 851–854)

| Metric (on 6,494 Training CV Photos) | Result |
| :--- | :---: |
| Total photos refused | 596 (9.18%) |
| Correct answers wrongly refused | **305 / 6,004 (5.08%)** |
| Wrong answers successfully caught | **291 / 490 (59.39%)** |
| Accepted photos count | 5,898 |
| **Accuracy on accepted photos** | **96.63%** *(up from 92.45%)* |

#### b) Real Non-Flower Test (`test_photos/not_flowers`, 20 Photos)

- **Refused:** **19 / 20 (95.0%)**
- **Missed:** **1 photo** (`1st.jpg` — a macro insect on a bright green stem, predicted as *Water lily* at 51.8% probability and PCA distance 56.52).
- **Why both rules are essential:** Several non-flower photos received high softmax confidence (e.g., *Colt’s-foot* at 98.7%, and `12th.jpg` at 92.0% with PCA distance **97.42 > 67.69**). The PCA distance rule caught these confidently wrong out-of-distribution inputs.

#### c) Near-Duplicate Train/Test Leakage Audit

To verify that test accuracy was not inflated by duplicate photographs between train and test splits, every test image was compared against all 6,494 training images using SHA-256 exact hashing, 64-bit perceptual difference hash (`dHash`), and PCA Euclidean distance:

- **Exact SHA-256 matches:** **0**
- **Near-identical matches (`dHash Hamming ≤ 4` or `PCA dist ≤ 5.0`):** **6 pairs** (4 *Sacred lotus*, 2 *Siam tulip*).
- **Accuracy without the 6 flagged photos (1,618 remaining):** **92.71%** (Top-3: **97.47%**) — a change of only **−0.02%**, confirming zero meaningful leakage inflation.

> *Note:* Place Figure 7 (`outputs/for_report/near_duplicate_pairs.png`) here.

#### d) Exact Comparison Heatmap Verification

Because Logistic Regression computes a linear score $s_c(x) = w_c^\top x_{\text{pca}} + b_c$, its decision weights for the top class ($c_1$) minus the runner-up ($c_2$) are mathematically mapped back through PCA and `StandardScaler` into the 1,280-channel space and applied directly to MobileNetV2’s `7 × 7` spatial feature map. On all 5 demo samples, `sum(heatmap) + bias` matched the exact classifier score gap within an absolute error of **`< 6 × 10⁻⁶`**. Red regions push the prediction toward the top match; blue regions favour the runner-up.

> *Note:* Place Figure 8 (`outputs/for_report/heatmap_example.png`) here.

### 5.8 End-to-End Application Verification (`outputs/stage8_test_results.json`)

| Test Category | Result | Key Detail |
| :--- | :---: | :--- |
| Sample buttons (5 buttons: Hibiscus, Yellow iris, Flame lily, Pink quill, Difficult example) | **5 / 5 PASSED** | Zero exceptions, clean plain-language output, tabs & sizes ok |
| Offline rendering (internet disconnected) | **PASSED** | Loaded local fonts, weights, model, and CSV cleanly |
| Image formats (JPG, PNG, WEBP) | **3 / 3 PASSED** | Consistent *Hibiscus* predictions (99.6%–99.9%) |
| Sideways phone photo (EXIF tag 6) | **PASSED** | Auto-rotated properly; predicted *Hibiscus* (99.8%) |
| Extreme resolutions (4000×3000 & 64×64) | **2 / 2 PASSED** | No crashes; *Hibiscus* (99.9% and 93.1%) |
| Broken / corrupted file handling | **PASSED** | Caught `UnidentifiedImageError` with friendly message |
| “Not sure” checks (Difficult flower & non-flower `12th.jpg`) | **2 / 2 PASSED** | Flagged by `prob=34.7%` and `dist=97.42 > 67.69` |
| PDF reports (sure result, unsure result, family-level Bromeliad) | **3 / 3 PASSED** | Strictly 1 A4 page each; Unicode `×` rendered cleanly |
| Voice output (sure & unsure results) | **2 / 2 NOT TESTED** | Automated test sandbox blocked Windows COM for `pyttsx3` (must be tested interactively on local Windows speakers) |

> *Note:* Add laptop and phone screenshots of the live Streamlit app (`streamlit run app.py`) into `outputs/screenshots/` and paste them at the end of Chapter 5.

### 5.9 Known Limitations

1. **Fixed 101-class coverage:** Flowers outside the 101 supported classes (including the removed class `pelargonium`) cannot be named correctly.
2. **Typical sizes, not photo-measured:** A single photograph without a reference scale cannot determine true physical dimensions; petal and sepal sizes displayed in the main app and PDF are typical species values from `species.csv`. *(A coin-reference prototype is archived in `app_with_size.py`.)*
3. **Imperfect “Not sure” gate:** On training CV it caught **59.39%** of wrong predictions (and missed **1/20** non-flower macro photos, `1st.jpg`), so some unusual or look-alike photos can still pass through.
4. **Partial verification of botanical traits:** Scientific names (100 of 101) were verified against the Kew checklist (`WCVP`, with 1 family-level entry *Bromeliaceae*), whereas `other_facts_checked` is marked `no` for all 101 rows, and `size_checked` is `no` for 97 rows (`yes`: 2, `length only`: 1, `petals only`: 1). Users should cross-check traits at `https://powo.science.kew.org`.

---

## Chapter 6: Applications

The developed Flower Species Classifier has practical value across several real-world domains:

1. **Botany & Biodiversity Education:** Helps students, teachers, and nature clubs identify flowers interactively, inspect botanical taxonomy (order, family, genus, species), learn typical petal and sepal structures, and download structured one-page PDF study sheets.
2. **Horticulture, Gardening & Nurseries:** Assists gardeners and nursery staff in confirming ornamental species quickly, reviewing flower colour and distinguishing features, and maintaining accurate plant catalogues.
3. **Ecological Field Surveys & Citizen Science:** Because the application runs completely offline once installed, field volunteers and researchers can classify flowers in remote parks or rural areas without relying on mobile internet connectivity.
4. **Accessibility & Inclusive Learning:** Built-in offline voice read-aloud (`pyttsx3`) enables visually impaired users or hands-free learners to hear the identified species, colour, special traits, or uncertainty notice directly.
5. **Explainable ML & Academic Demonstration:** The project serves as a transparent benchmark demonstrating how frozen pretrained visual representations, PCA dimensionality studies, cross-validated classical classifiers, OOD uncertainty gating, and exact linear heatmap attributions work together without needing expensive GPUs.
6. **Future Scope:** Potential extensions include expanding coverage beyond 101 species (e.g., native Indian flora), completing expert verification of all traits and sizes in `species.csv` via Kew POWO, adding an optional calibrated physical-scale mode (building on `app_with_size.py`), integrating camera capture for mobile field use, and exploring calibrated ensembles or temperature scaling to further boost “Not sure” detection.

---

## Chapter 7: Conclusion

This project successfully designed, trained, evaluated, and deployed an **offline-capable, explainable Flower Species Classification system** using frozen pretrained **MobileNetV2** features paired with classical machine learning algorithms on a cleaned version of the **Oxford 102 Flowers** dataset (**8,118 photos, 101 classes**). By auditing labels before training, encapsulating `StandardScaler` and `PCA` inside scikit-learn pipelines, and evaluating six algorithms on identical 5-fold stratified cross-validation folds, the project ensured fair, leak-free model comparison.

**Logistic Regression** (`C = 0.1`, PCA retaining 95% variance with **877 components**) emerged as the best classifier with **92.45% ± 0.50%** cross-validation accuracy and achieved **92.73% Top-1 accuracy**, **97.48% Top-3 accuracy**, and **91.91% Macro F1-score** on the 1,624 unseen test photos. A near-duplicate audit confirmed zero exact matches and only a **0.02%** accuracy difference after excluding 6 near-identical pairs, demonstrating genuine generalisation. The calibrated dual-check **“Not sure” gate** improved accepted CV accuracy from **92.45% to 96.63%** and rejected **19/20 (95.0%)** real non-flower images.

Finally, packaging the pipeline into an accessible **Streamlit** web application—with plain-language explanations, an exact mathematical comparison heatmap, nearest training examples, curated botanical traits and typical sizes, single-page Unicode PDF export, and subprocess-isolated offline voice output—transformed a rigorous machine learning experiment into a practical, trustworthy, and user-friendly tool.

---

## References

1. M.-E. Nilsback and A. Zisserman, “Automated Flower Classification over a Large Number of Classes,” *Proceedings of the Indian Conference on Computer Vision, Graphics and Image Processing (ICVGIP)*, pp. 722–729, 2008. Dataset URL: `https://www.robots.ox.ac.uk/~vgg/data/flowers/102/`
2. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 4510–4520, 2018.
3. F. Pedregosa *et al.*, “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
4. A. Paszke *et al.*, “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019.
5. Royal Botanic Gardens, Kew, “Plants of the World Online (POWO) & World Checklist of Vascular Plants (WCVP).” Available: `https://powo.science.kew.org/`
6. I. T. Jolliffe, *Principal Component Analysis*, 2nd ed., Springer-Verlag, New York, 2002.
7. Streamlit Documentation, “Streamlit — A faster way to build and share data apps.” Available: `https://docs.streamlit.io/`
8. `fpdf2` Documentation, “Minimalist PDF creation library for Python with Unicode TrueType font support.” Available: `https://py-pdf.github.io/fpdf2/`
9. `pyttsx3` Documentation, “Offline Text-to-Speech (TTS) converter for Python.” Available: `https://pypi.org/project/pyttsx3/`
10. DejaVu Fonts Project, “DejaVu Sans TrueType Font Family.” Bundled locally in `fonts/` with `LICENSE_DEJAVU`.
