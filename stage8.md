# Stage 8 instructions (final stage)

Work through the parts in order. Finish and test each part before starting the next.

## Part 1: Finish what is missing from Stage 7

1. **Click to measure.** The user must be able to click on the photo, not type or slide coordinates. Use `streamlit-image-coordinates`, or another component that works with Streamlit 1.68. Two clicks for each: coin width, petal length, petal width, sepal length, sepal width. Any part can be skipped. Draw each line after its second click, keep the points when the page reruns, and add undo and reset buttons. If no click component works, tell me clearly and keep the current method.
2. **Coins.** Keep only the Rs 10 coin (27 mm) and "type the width in mm". Remove Rs 1, Rs 2 and Rs 5, because older and newer coins have different sizes.
3. **Near-identical photos.** This check was not reported. Count the test photos that have an identical or nearly identical copy in the training set. Explain how you decided "nearly identical", save some example pairs as an image, and report the test accuracy again without those photos. Do not retrain the model or change any settings.
4. **PDF report.** Add the small heatmap and the date if they are missing. Make and check PDFs for Bromeliad and for the flower with the longest name. Each must be exactly one page with no cut-off or overlapping text. Copy the font files and their licence into a `fonts` folder in the project, so the report does not depend on matplotlib.
5. **Voice.** Make it also say the colour and special characters. If the app is not sure, it must say that and not name a flower as the answer. Check that the app does not freeze while the voice is being made.
6. **Non-flower photos.** If `test_photos/not_flowers` has photos, run the "Not sure" check and report how many were refused and which were missed. If it is empty, say clearly that this is still not tested.

## Part 2: Final design

- Page order: title and upload, result with top 3 matches, flower details, why this answer, size in cm, PDF and voice, how it works.
- Keep the white, deep violet, soft lilac and small yellow style. No emojis.
- The most important thing on the screen after a photo is uploaded must be the flower's name and probability.
- Check the page at laptop width and phone width. Save screenshots of both in `outputs/screenshots` if you can. If you cannot take screenshots, tell me which ones to take.
- Fix text that is cut off, overlaps, or is hard to read.

## Part 3: Full test

Make one table with the result of each test:

- Each sample button
- A JPG, a PNG and a WEBP photo
- A sideways phone photo
- A very large photo and a very small photo
- A broken file
- A "Not sure" photo
- Size measuring with known points
- PDF for a sure result and for a not sure result
- Voice for a sure result and for a not sure result
- The app running with the internet turned off

Write PASSED, FAILED or NOT TESTED. Do not write PASSED for anything you did not actually run.

## Part 4: Documents

1. `README.md`: title, what the project does, objectives, dataset and its source, label corrections, method, ML workflow, results table for all 6 algorithms, final test results, limits, folder structure, how to install and run.
2. `requirements.txt`: the exact versions installed now.
3. `outputs/for_report`: clear images for my report, including the algorithm comparison chart, confusion matrix, heatmap example, sample dataset photos and app screenshots.
4. `viva_notes.md`: short, simple answers to 15 questions a professor may ask about this project, using only real numbers from this project.

In the limits section, include: only 101 kinds of flower, sizes need a coin in the photo, "Not sure" does not catch every wrong answer, and the flower facts other than scientific names need checking.

## Rules

- Do not retrain the model or change the limits.
- Do not change facts in `species.csv`.
- Report only real results. If something failed or was not tested, say so.
- When finished, stop and give me a short report.
