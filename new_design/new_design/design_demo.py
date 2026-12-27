"""Design demo with sample data. It shows how the page is put together.
Run:  streamlit run design_demo.py
Copy the layout into app.py and connect the real results."""
from html import escape
from pathlib import Path
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Flower species classifier", layout="wide")
st.html(f"<style>{(HERE / 'style.css').read_text(encoding='utf-8')}</style>")
html = lambda s: st.html(s)


def bars(caption, matches):
    rows = "".join(
        f'<div class="bar"><span>{escape(n)}</span><b>{p:.1f}%</b><i style="--w:{p}%"></i></div>'
        for n, p in matches)
    html(f'<div class="bars"><div class="cap">{caption}</div>{rows}</div>')


def facts(title, rows):
    body = "".join(f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>" for k, v in rows)
    html(f'<h2 class="h">{title}</h2><dl class="facts">{body}</dl>')


def go(view):
    st.session_state.view = view
    st.session_state.to_top = True


def scroll_to_top():
    """Open every new screen at its top, not where the last one was scrolled."""
    if st.session_state.pop("to_top", False):
        st.session_state.n = st.session_state.get("n", 0) + 1
        st.html(f"<script>/* {st.session_state.n} */document.querySelector('[data-testid=\"stMain\"]')"
                ".scrollTo(0, 0)</script>", unsafe_allow_javascript=True)


def topbar(on):
    with st.container(key="topbar", horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):
        html('<div class="brand">Flower species classifier</div>')
        with st.container(horizontal=True, width="content", gap="medium"):
            for i, (page, label) in enumerate(((identify_page, "Identify"), (how_page, "How it works"))):
                with st.container(key="nav_on" if i == on else "nav_off", width="content"):
                    st.page_link(page, label=label)


def start():
    with st.container(key="band"):
        left, right = st.columns([1, 1], gap="large", vertical_alignment="center")
        with left:
            html('<h1 class="name long">Which flower is this?</h1>'
                 '<p class="lead">Upload one clear, close-up photo to get its name, details and size.</p>')
            if st.file_uploader("Flower photo", type=["jpg", "jpeg", "png", "webp"],
                                label_visibility="collapsed"):
                go("result")
                st.rerun()
        right.image(str(HERE / "sample/hibiscus.jpg"))
    with st.container(key="body"):
        html('<h2 class="h">No photo? Try one of these</h2>')
        for col, (name, img, view) in zip(st.columns(5), (("Hibiscus", "hibiscus", "result"),
                                                         ("Difficult example", "azalea", "unsure"))):
            col.image(str(HERE / f"sample/{img}.jpg"))
            col.button(name, on_click=go, args=(view,), width="stretch")


def result():
    with st.container(key="band"):
        photo, info = st.columns([1, 1.35], gap="large", vertical_alignment="center")
        photo.image(str(HERE / "sample/hibiscus.jpg"))
        with info:
            # add class "long" when the name has more than 14 letters
            html('<h1 class="name">Hibiscus</h1><p class="sci"><i>Hibiscus × rosa-sinensis</i> L.</p>')
            bars("Top 3 matches", [("Hibiscus", 99.7), ("Primula", 0.1), ("Garden petunia", 0.1)])
            with st.container(horizontal=True):
                st.download_button("Download PDF", b"demo", "report.pdf")
                st.button("Read aloud")
                st.button("Try another photo", on_click=go, args=("start",))
    with st.container(key="tabs"):
        details, why, size = st.tabs(["Flower details", "Why this answer", "Size in cm"])
        with details:
            a, b = st.columns(2, gap="large")
            with a:
                facts("What it looks like", [("Colour", "Red, pink, orange, yellow or white"),
                      ("Petals", "5 large petals"), ("Sepals", "5 sepals fused into a cup"),
                      ("Special", "Stamens form a long central column"),
                      ("Width", "8 to 15 cm (typical, approximate)")])
            with b:
                facts("Nomenclature", [("Rank", "Species"), ("Genus", "Hibiscus"), ("Family", "Malvaceae"),
                      ("Order", "Malvales"), ("Origin", "Garden hybrid from the South Pacific")])
        with why:
            a, b = st.columns([1, 1.5], gap="large")
            a.image(str(HERE / "sample/hibiscus.jpg"))
            with b:
                html('<p class="big">The central column of stamens pointed most strongly to Hibiscus.</p>'
                     '<b>Most similar training photos</b>')
                for c in st.columns(3):
                    c.image(str(HERE / "sample/hibiscus.jpg"), caption="Hibiscus")
        with size:
            a, b = st.columns([1, 1.2], gap="large")
            a.image(str(HERE / "sample/hibiscus.jpg"))
            with b:
                html('<h2 class="h">Click two points for each part</h2>'
                     '<div class="step"><span>Coin, ₹10</span><span>2.7 cm</span></div>'
                     '<div class="step"><span>Petal length</span><span>4.9 cm</span></div>'
                     '<div class="step now"><span>Petal width</span><span>Click 2 points</span></div>')
                with st.container(horizontal=True):
                    st.button("Undo")
                    st.button("Start again")


def unsure():
    with st.container(key="band_unsure"):
        photo, info = st.columns([1, 1.35], gap="large", vertical_alignment="center")
        photo.image(str(HERE / "sample/azalea.jpg"))
        with info:
            html('<h1 class="name">Not sure</h1><p class="lead">Please try a clear, close-up photo of one '
                 'flower. The best match reached only 34.7%, and the app needs at least 45%.</p>')
            bars("Possible matches", [("Great masterwort", 34.7), ("Azalea", 16.4), ("Garden phlox", 6.0)])
            with st.container(key="main_action"):
                st.button("Try another photo", on_click=go, args=("start",))


def identify():
    topbar(0)
    {"start": start, "result": result, "unsure": unsure}[st.session_state.get("view", "start")]()
    scroll_to_top()


def how():
    topbar(1)
    steps = [("Photo", "Cropped to a square and resized to 224 × 224"),
             ("Numbers", "A frozen MobileNetV2 turns it into 1,280 numbers"),
             ("PCA", "Keeps the 877 most useful combinations"),
             ("Logistic regression", "Gives each of 101 flowers a probability"),
             ("Answer", "Shown only if the app is sure enough")]
    algos = [("Logistic regression", 92.45), ("SVM", 91.19), ("KNN", 81.72),
             ("Random forest", 80.80), ("Naive Bayes", 69.71), ("Decision tree", 39.73)]
    with st.container(key="band"):
        html('<h1 class="name long">From a photo to a flower name</h1><div class="flow">'
             + "".join(f"<div><b>{a}</b>{b}</div>" for a, b in steps) + "</div>")
    with st.container(key="body"):
        a, b = st.columns([1.7, 1], gap="large")
        with a:
            html('<h2 class="h">Six machine learning algorithms compared</h2>'
                 '<p class="soft">Average accuracy in 5-fold cross-validation</p>'
                 + "".join(f'<div class="algo{" best" if i == 0 else ""}"><span>{n}</span>'
                           f'<i style="--w:{p}%"></i><span>{p:.2f}%</span></div>'
                           for i, (n, p) in enumerate(algos)))
        with b:
            html('<p class="fig">92.73%</p><p class="figt">correct on 1,624 unseen test photos</p>'
                 '<p class="fig">97.48%</p><p class="figt">had the right flower in the top 3</p>'
                 '<p class="fig">19 of 20</p><p class="figt">photos without a flower were refused</p>')


identify_page = st.Page(identify, title="Identify", default=True)
how_page = st.Page(how, title="How it works", url_path="how")
st.navigation([identify_page, how_page], position="hidden").run()
