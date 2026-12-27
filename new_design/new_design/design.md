# New design for app.py

This folder holds a new look for the app, tested with Streamlit 1.68.0:

- `design_demo.py`: a working demo of every screen, with sample data
- `style.css`: all the styling
- `.streamlit/config.toml`: colours, fonts and the upload limit
- `static/`: the two fonts, stored locally so the app looks the same offline
- `screens/`: pictures of the finished look on laptop and phone
- `sample/`: two photos used by the demo

## Before you start

1. Save a copy of the current `app.py` as `app_backup.py`.
2. Run `streamlit run design_demo.py` inside this folder and look at each screen.

## What to do

1. Copy `style.css` and the `static` folder into the project folder. Copy `.streamlit/config.toml` into the project's `.streamlit` folder. If a config file is already there, merge the two.
2. Rebuild the layout of `app.py` to match `design_demo.py`. Keep the same container keys (`topbar`, `nav_on`, `nav_off`, `band`, `band_unsure`, `main_action`, `tabs`, `body`), because `style.css` depends on them.
3. Replace all sample data with the app's real results. Nothing from the demo's sample data may stay in the app.
4. Remove the old violet styling completely.

## Screens

1. **Start:** green area with the title, the upload box and one large flower photo. Below it, the 5 sample photos as buttons in one row.
2. **Result:** photo on the left. On the right: flower name, scientific name with author, top 3 bars, then the buttons Download PDF, Read aloud and Try another photo. Use the class `long` on the name when it has more than 14 letters.
3. **Three tabs under the result:**
   - Flower details: what it looks like, and nomenclature. Show `name_note` with the class `note` when it is not empty.
   - Why this answer: real heatmap, one sentence, and the 3 similar photos. Keep the "Different flower" label.
   - Size in cm: photo to click on at the left, the list of parts at the right. The part being measured uses the class `now`.
4. **Not sure:** pale background, the reason in one sentence, possible matches, and Try another photo. Keep Why this answer below it. Do not show flower details.
5. **How it works:** a separate page with the 5 steps, the algorithm chart and the 3 main results.

## Rules

- Change only the look and layout. Do not change the model, the limits, the photo preparation or `species.csv`.
- Keep every feature that works now: upload, samples, top 3, not sure, heatmap, similar photos, click to measure, undo, reset, PDF and voice.
- Show a short "Looking at your photo" message while the app is working.
- Keep the user's photo, result and clicked points when they change tabs.
- No emojis. Nothing may be cut off or overlap at 1280 px or 390 px wide.

## Two more changes

1. The Yellow iris sample photo (`image_06386.jpg`) has a watermark saying its use is prohibited. Replace it with another Yellow iris photo from the test split that has no watermark and that the model gets right. Check the other sample photos for watermarks too.
2. Change the PDF report to the same green, white and yellow colours. It must still be exactly one page.

## Check at the end

- Run the full Stage 8 tests again and show the table.
- Say clearly what you could not test.
- Then stop and give me a short report.
