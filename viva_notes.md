# Viva Notes — 15 Questions and Simple Answers

All numbers below come directly from this project's real runs.

### 1. Why did you use a pretrained CNN if this is a machine learning project?
We used a **frozen pretrained MobileNetV2** only as a photo-to-numbers converter. We did **not** train the CNN (`requires_grad = False`, `torch.no_grad()`). It turns every 224 × 224 photo into 1,280 numbers, and classical machine learning algorithms do all the classifying.

### 2. Which dataset did you use and how did you clean it?
We used **Oxford 102 Flowers** (8,189 photos, 102 classes). We merged its three original splits, removed the mislabelled class **`pelargonium`** (original ID 54, 71 photos) by name, and corrected 5 wrong class names (`watercress` -> garden nasturtium, `ball moss` -> pink quill, `fire lily` -> flame lily, `mallow` -> flowering maple, `geranium` -> zonal geranium). That left **8,118 photos across 101 classes**.

### 3. How did you split the data and prevent data leakage?
We used a **stratified 80/20 split** (`random_state=42`): **6,494 training** photos and **1,624 unseen test** photos, with **0 overlapping file paths**. Inside 5-fold cross-validation, `StandardScaler` and `PCA` were placed **inside a scikit-learn `Pipeline`**, so they were fitted strictly on each fold's training split.

### 4. Why did you use PCA, and how many components were kept?
MobileNetV2 gives 1,280 correlated numbers per photo. PCA compresses them into fewer uncorrelated directions and removes noise. In our final winning pipeline, `PCA(0.95)` kept **877 components**, preserving **95.00%** of the variance.

### 5. What happened when you compared PCA sizes 128, 256, and 512?
On the same 5 training folds, **linear models improved with more components** (Logistic Regression: `90.25% -> 91.33% -> 91.99%`; Linear SVM: `89.36% -> 90.48% -> 91.19%`). In contrast, **KNN, Random Forest, Naive Bayes, and Decision Tree scored best at 128 components** because extra low-variance components add noise to distances and tree splits.

### 6. Which 6 algorithms did you compare, and which one won?
Using the same 5 stratified folds on training data only: **Logistic Regression (`92.45% ± 0.50%`)**, **SVM (`91.19% ± 0.52%`)**, **KNN (`81.72% ± 1.11%`)**, **Random Forest (`80.80% ± 0.49%`)**, **Naive Bayes (`69.71% ± 1.08%`)**, and **Decision Tree (`39.73% ± 1.68%`)**. **Logistic Regression** won by CV accuracy, gives well-behaved probabilities, trained in 9.3s across 5 folds, and is easy to explain.

### 7. What were your final unseen test results?
Evaluated **once** on the 1,624 unseen test photos:
- **Accuracy:** **92.73%**
- **Top-3 Accuracy:** **97.48%**
- **Macro Precision:** **93.26%**
- **Macro Recall:** **91.35%**
- **Macro F1-Score:** **91.91%**

### 8. Which flowers did the model confuse most often?
Its top mix-ups were genuine look-alike flowers: `carnation -> rose` (3 times), `morning glory -> petunia` (3 times), `canna lily -> camellia` (2), `canna lily -> sword lily` (2), `canterbury bells -> snapdragon` (2), and `flowering maple -> hibiscus` (2).

### 9. Did duplicate photos inflate your test accuracy?
No. We checked exact SHA-256 hashes, 64-bit dHash (`<= 4/64`), and PCA distance (`<= 5.0`). There were **0 exact duplicate files** and **6 near-identical train/test pairs** (4 Sacred lotus, 2 Siam tulip). Removing those 6 photos changed test accuracy only from **92.73% to 92.71%**.

### 10. How does your "Not sure" check work without using test photos?
It uses two rules calibrated strictly on **training data**:
1. **Low probability:** `max_prob < 45%` (from out-of-fold CV probabilities, `cv_proba_best.npy`).
2. **Too far from known flowers:** `nearest_pca_dist > 67.69` (99th percentile of cross-fold nearest-neighbor PCA distances).
On training CV, this caught **291 / 490 (59.39%)** wrong predictions while only refusing **305 / 6,004 (5.08%)** correct answers, raising accepted accuracy from **92.45% to 96.63%**.

### 11. How well did the "Not sure" check reject non-flower photos?
On **20 real non-flower photos** in `test_photos/not_flowers`, it refused **19 / 20 (95.0%)**. It missed **1** photo (`1st.jpg`, a macro insect on a bright green stem predicted as *Water lily* at `51.8%`, PCA distance `56.52`). Several non-flowers received high confidence (e.g., *Colt's-foot* `98.7%`), so the **PCA distance check** was essential to catch them.

### 12. How does the "Why this answer" heatmap work?
Because Logistic Regression is a linear model, we reverse its weights mathematically back through `PCA` and `StandardScaler` into the 1,280-feature space and multiply them by MobileNetV2's `7 × 7` spatial feature maps, comparing the **top flower vs. the second flower**. We verified on all 5 demo photos that `heatmap sum + bias == exact score gap` (error `< 6e-6`). Red pushes toward the top match; blue favors the runner-up.

### 13. Are the petal and sepal sizes measured from the uploaded photo?
No. A single photo alone has no physical scale—a close-up small flower looks as big in pixels as a distant large flower. The main app shows **typical petal and sepal sizes for the species** from `species.csv`, clearly labelled *"Sizes are typical for the species, not measured from your photo."* (An earlier optional coin-measurement version is kept separately in `app_with_size.py`.)

### 14. How do Unicode symbols (`×`, `ü`, `É`) work in your PDF report and voice output?
Standard PDF fonts crash or drop symbols like `×` in *Hibiscus × rosa-sinensis*. We bundled **DejaVu Sans** `.ttf` fonts and `LICENSE_DEJAVU` directly inside `fonts/`, keeping every PDF **strictly 1 A4 page** with zero dependency on matplotlib. For voice output, `pyttsx3` runs in a **separate Python process** (`src/tts_worker.py`) to save a WAV file played via `st.audio`, so the Streamlit app does not freeze.

### 15. What are the main limitations of this project?
1. It only recognizes **101 flower classes** (any other species cannot be named correctly).
2. **Petal and sepal sizes are typical values for the species**, not measured from the user's photo.
3. The **"Not sure" check does not catch every wrong answer** (it caught 59.39% of wrong CV answers and missed 1/20 non-flowers).
4. In `species.csv`, **scientific names were checked against Kew WCVP**, but non-name traits (`other_facts_checked = no`) and most sizes (`size_checked = no` for 97 of 101 rows) still need verification at `https://powo.science.kew.org`.
