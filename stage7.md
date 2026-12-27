# Stage 7 instructions

Work through the parts in order. Do not start Stage 8.

## Part 1: Two checks before building

1. **Non-flower photos.** If `test_photos/not_flowers` exists and has photos, run the "Not sure" check on them. Report how many were refused and show the ones that were missed. If the folder is missing or empty, create it, say clearly that this check is still not done, and continue.
2. **Near-identical photos.** Count the test photos that have an identical or nearly identical copy in the training set. Explain how you decided "nearly identical" and show me some pairs. Then report the test accuracy again without those photos. Do not retrain the model or change any settings.

## Part 2: Petal and sepal size in cm (optional for the user)

- The user clicks 2 points on each of these: the coin's edges at its widest part, petal length, petal width, sepal length, sepal width. Any part can be skipped.
- Use `streamlit-image-coordinates`, or another component that works with Streamlit 1.68. Keep the points when the page reruns.
- Coin choices: Rs 10 coin (27 mm), or type the width in mm.
- Formula: cm = (object pixels / coin pixels) x coin width in cm. Use the same image scale for all points.
- Draw the lines on the photo. Add an undo button and a reset button.
- Tell the user to keep the coin beside the flower, at the same distance from the camera, and to take the photo straight on.
- Without a coin, show only the typical width from `species.csv`, marked "approximate".

## Part 3: PDF report (one page, fpdf2)

- Include: photo, common name, scientific name, probability, top 3 matches, nomenclature, colour, special characters, sizes, date, and a small heatmap.
- Put a Unicode font file in the project so that "×", "ü" and "É" print correctly.
- If the result is "Not sure", the report must say so and must not name a flower as the answer.

## Part 4: Voice output

- Add a "Read aloud" button. It says the common name, scientific name, probability, colour and special characters. If the app is not sure, it says that instead.
- Use `pyttsx3` offline. Save the speech to a WAV file in a separate process, so Streamlit does not freeze, and play it with `st.audio`.

## Part 5: Checks

- Test the size formula with known points.
- Make PDFs for Hibiscus, Bromeliad, the flower with the longest name, and the difficult example. Confirm that each one is exactly one page.
- Confirm that the voice file is created and is not empty.
- Run the app test again and report any errors.

## Rules

- Keep the same design as the rest of the app.
- Report only real results from the code. If something was not tested, say so.
- When finished, stop, give me a short report, and explain it in simple words for my professor.
