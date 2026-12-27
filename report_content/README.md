# Report Content Guide

This folder contains ready-to-paste content matched to your Word template **`C:\Users\DELL\Downloads\ML_LAB_REPORT.docx`**.

## Files in This Folder

- [ML_LAB_REPORT_CONTENT.md](ML_LAB_REPORT_CONTENT.md) — Complete text, tables, metrics, and diagrams for every section of the template (Cover Page, Certificate, Abstract, Acknowledgement, Table of Contents, Chapters 1–7, and References).

## Template Formatting Rules (from Template Page 6)

- **Font:** Times New Roman
- **Section Heading Size:** 16 pt (Bold)
- **Body Text Size:** 12 pt
- **Alignment & Line Spacing:** Justified, 1.5 line spacing
- **Header:** `FLOWER SPECIES CLASSIFICATION USING MACHINE LEARNING`
- **Footer:** `Dept. Of AI&ML, BITM, Ballari`

## Figures to Insert (from `../outputs/for_report/`)

| Figure | Recommended Chapter | File Path | Suggested Caption |
| :---: | :--- | :--- | :--- |
| Fig. 1 | Ch. 3 (Dataset) | `outputs/for_report/sample_dataset_photos.png` | Sample photographs from the Oxford 102 Flowers dataset. |
| Fig. 2 | Ch. 3 (Cleaning) | `outputs/for_report/removed_pelargonium.png` | Sample images from the removed `pelargonium` class (ID 54, 71 photos). |
| Fig. 3 | Ch. 3 (Cleaning) | `outputs/for_report/relabelled_classes.png` | Sample images of the five corrected class labels. |
| Fig. 4 | Ch. 5 (CV Results) | `outputs/for_report/algorithm_comparison.png` | 5-fold stratified CV accuracy comparison of 6 ML algorithms (training data only). |
| Fig. 5 | Ch. 5 (PCA Study) | `outputs/for_report/pca_size_comparison.png` | Effect of PCA component count (128, 256, 512) on classifier accuracy. |
| Fig. 6 | Ch. 5 (Test Results) | `outputs/for_report/confusion_matrix.png` | 101 × 101 confusion matrix on the 1,624 unseen test images (92.73% accuracy). |
| Fig. 7 | Ch. 5 (Leakage Check) | `outputs/for_report/near_duplicate_pairs.png` | Six flagged near-identical train/test image pairs (dHash ≤ 4 or PCA dist ≤ 5.0). |
| Fig. 8 | Ch. 5 (Explainability) | `outputs/for_report/heatmap_example.png` | Logistic Regression comparison heatmap (top match vs. runner-up). |
| Fig. 9 | Ch. 5 (Web App UI) | `outputs/screenshots/` *(capture manually)* | Laptop and phone views of the running Streamlit app (`streamlit run app.py`). |

## Checklist Before Submitting

1. Replace `[Team Member Name]` and `[3BR24AIXXX]` on Cover Page, Certificate, and Acknowledgement.
2. Replace `[Faculty Name 1]` and `[Faculty Name 2]` with your guides' full names and designations.
3. Run `streamlit run app.py`, test the **Read aloud** button once on your Windows laptop (since voice tests could not run inside the sandbox), and save laptop/phone screenshots in `outputs/screenshots/`.
4. Insert Figures 1–9 from the table above into your Word document.
5. Update page numbers in the Table of Contents after pasting and formatting in Word.
