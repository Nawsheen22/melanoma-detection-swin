"""Streamlit app: melanoma detection with a fine-tuned Swin Transformer Small."""
from pathlib import Path

import streamlit as st
from PIL import Image

from model_utils import CLASS_NAMES, grad_cam, load_model, predict, preprocess

ROOT = Path(__file__).parent
WEIGHTS_PATH = ROOT / "swin_s_melanoma.pth"

TEST_ACCURACY = 93.10
TEST_AUC = 0.9819
AUTHOR = "Nawsheen Salsabeel"
UNIVERSITY = "East Delta University"
DISCLAIMER = "Research prototype, not a medical diagnosis. Consult a dermatologist."

st.set_page_config(page_title="Melanoma Detection | Swin-S", page_icon="🩺", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --blue: #1E6FD9;
        --teal: #14A3A3;
        --ink: #1B2A3A;
        --muted: #5B6B7D;
        --line: #E3EAF3;
        --red: #D93B3B;
        --red-bg: #FDF1F1;
        --green: #1E9E62;
        --green-bg: #EFFAF4;
    }
    .stApp { background: #FFFFFF; color: var(--ink); }
    .block-container { padding-top: 3.5rem; max-width: 1200px; }
    h1, h2, h3 { color: var(--ink); }

    .app-header {
        background: linear-gradient(120deg, var(--blue) 0%, var(--teal) 100%);
        color: #fff; border-radius: 18px; padding: 1.6rem 2rem; margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(30, 111, 217, 0.18);
    }
    .app-header h1 { color: #fff; margin: 0; font-size: 1.9rem; font-weight: 700; }
    .app-header p { margin: .35rem 0 0; opacity: .92; font-size: 1rem; }

    .card {
        background: #fff; border: 1px solid var(--line); border-radius: 16px;
        padding: 1.3rem 1.5rem; box-shadow: 0 4px 18px rgba(27, 42, 58, 0.07);
        margin-bottom: 1rem;
    }
    .card h4 { margin: 0 0 .6rem; color: var(--blue); font-size: 1.05rem; }

    .result-card { border-radius: 16px; padding: 1.5rem; box-shadow: 0 6px 22px rgba(27, 42, 58, 0.09); }
    .result-card.malignant { background: var(--red-bg); border: 1px solid #F3C6C6; border-left: 6px solid var(--red); }
    .result-card.benign { background: var(--green-bg); border: 1px solid #BFE6D2; border-left: 6px solid var(--green); }
    .result-label { font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin: 0; }
    .result-title { font-size: 1.7rem; font-weight: 700; margin: .2rem 0 .8rem; }
    .malignant .result-title { color: var(--red); }
    .benign .result-title { color: var(--green); }
    .conf { font-size: 2.4rem; font-weight: 700; color: var(--ink); line-height: 1; }
    .conf small { font-size: .9rem; font-weight: 500; color: var(--muted); margin-left: .4rem; }

    .bar-row { margin-top: 1rem; }
    .bar-head { display: flex; justify-content: space-between; font-size: .9rem; color: var(--ink); margin-bottom: .25rem; }
    .bar { height: 10px; background: #E9EEF4; border-radius: 99px; overflow: hidden; }
    .bar > span { display: block; height: 100%; border-radius: 99px; }

    .placeholder { text-align: center; color: var(--muted); padding: 2.5rem 1rem; }
    .placeholder .icon { font-size: 2.4rem; }

    .disclaimer {
        background: #FFF8E6; border: 1px solid #F2DFA7; border-radius: 12px;
        padding: .8rem 1rem; color: #7A5B00; font-size: .92rem; margin: .4rem 0 1.2rem;
    }

    .metric-tile {
        background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: .7rem .9rem;
        box-shadow: 0 2px 10px rgba(27, 42, 58, 0.05); margin-bottom: .6rem;
    }
    .metric-tile .k { font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
    .metric-tile .v { font-size: 1.4rem; font-weight: 700; color: var(--blue); }

    section[data-testid="stSidebar"] { background: #F5F9FE; border-right: 1px solid var(--line); }
    section[data-testid="stSidebar"] h2 { color: var(--blue); font-size: 1.2rem; }

    [data-testid="stTabs"] [role="tablist"] { gap: .4rem; }
    [data-testid="stTab"] {
        background: #F1F6FD; border-radius: 10px 10px 0 0; padding: .5rem 1.1rem !important; color: var(--ink);
    }
    [data-testid="stTab"][aria-selected="true"] { background: var(--blue) !important; color: #fff !important; }
    [data-testid="stTab"][aria-selected="true"] p { color: #fff !important; }

    [data-testid="stFileUploaderDropzone"] { border-radius: 12px; border: 2px dashed #B9CDEB; background: #F8FBFF; }
    [data-testid="stImage"] img { border-radius: 12px; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 16px !important; border-color: var(--line) !important;
        box-shadow: 0 4px 18px rgba(27, 42, 58, 0.07); background: #fff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model…")
def get_model():
    return load_model(WEIGHTS_PATH)


def result_card_html(pred, probs):
    label = CLASS_NAMES[pred]
    cls = "malignant" if label == "malignant" else "benign"
    title = "Malignant risk" if label == "malignant" else "Likely benign"
    bars = ""
    for name, color in (("benign", "var(--green)"), ("malignant", "var(--red)")):
        p = probs[CLASS_NAMES.index(name)] * 100
        bars += (
            f'<div class="bar-row"><div class="bar-head"><span>{name.capitalize()}</span><span>{p:.1f}%</span></div>'
            f'<div class="bar"><span style="width:{p:.1f}%;background:{color}"></span></div></div>'
        )
    return (
        f'<div class="result-card {cls}">'
        f'<p class="result-label">Model prediction</p>'
        f'<div class="result-title">{title}</div>'
        f'<div class="conf">{probs[pred] * 100:.1f}%<small>confidence</small></div>'
        f"{bars}</div>"
    )


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## 🩺 Melanoma Detection")
    st.markdown(
        "Thesis project: classifying dermoscopic skin-lesion images as **benign** or **malignant** "
        "with a fine-tuned **Swin Transformer Small**."
    )
    st.markdown("#### Test performance")
    st.markdown(
        f'<div class="metric-tile"><div class="k">Accuracy</div><div class="v">{TEST_ACCURACY:.2f}%</div></div>'
        f'<div class="metric-tile"><div class="k">ROC-AUC</div><div class="v">{TEST_AUC:.4f}</div></div>',
        unsafe_allow_html=True,
    )
    st.caption("Held-out test set: 1,000 images (500 benign / 500 malignant).")
    st.markdown("#### Author")
    st.markdown(f"**{AUTHOR}**  \n{UNIVERSITY}")
    st.divider()
    st.caption(DISCLAIMER)

# ---------------- Header ----------------
st.markdown(
    '<div class="app-header"><h1>Melanoma Detection</h1>'
    "<p>AI-assisted skin-lesion analysis with Swin Transformer and Grad-CAM explanations</p></div>",
    unsafe_allow_html=True,
)
st.markdown(f'<div class="disclaimer">⚠️ <b>Disclaimer:</b> {DISCLAIMER}</div>', unsafe_allow_html=True)

tab_analyze, tab_model, tab_howto = st.tabs(["Analyze", "About the Model", "How to Use"])

# ---------------- Analyze ----------------
with tab_analyze:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### 1 · Upload a skin-lesion image")
            uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    image = None
    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
        except Exception:
            left.error("Could not read this file as an image. Please upload a valid JPG or PNG.")

    if image is not None:
        model = get_model()
        x = preprocess(image)
        with st.spinner("Analyzing image…"):
            pred, probs = predict(model, x)
            overlay, _ = grad_cam(model, x)

        with left:
            st.markdown("#### Preview & Grad-CAM")
            c1, c2 = st.columns(2)
            c1.image(image.resize((224, 224)), caption="Uploaded image (224×224)", width="stretch")
            c2.image(overlay, caption="Grad-CAM heatmap", width="stretch", clamp=True)
            st.caption("Warmer colors (red/yellow) mark the regions that most influenced the prediction.")

        with right:
            st.markdown("#### 2 · Result")
            st.markdown(result_card_html(pred, probs), unsafe_allow_html=True)
            st.markdown(
                '<div class="card" style="margin-top:1rem"><h4>What this means</h4>'
                + (
                    "The model found features associated with melanoma. Please have this lesion examined by a "
                    "dermatologist as soon as possible."
                    if CLASS_NAMES[pred] == "malignant"
                    else "The model did not find strong signs of melanoma. Keep monitoring the lesion and see a "
                    "dermatologist if it changes in size, shape or color."
                )
                + "</div>",
                unsafe_allow_html=True,
            )
    else:
        with right:
            st.markdown("#### 2 · Result")
            st.markdown(
                '<div class="card placeholder"><div class="icon">🔬</div>'
                "<p>Upload a JPG or PNG image to see the prediction, confidence and Grad-CAM heatmap.</p></div>",
                unsafe_allow_html=True,
            )

# ---------------- About the Model ----------------
with tab_model:
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(
            """
<div class="card"><h4>Architecture</h4>
<ul>
<li><b>Backbone:</b> Swin Transformer Small (torchvision <code>swin_s</code>), pretrained on ImageNet-1K</li>
<li><b>Head:</b> final layer replaced with <code>Linear(768 → 2)</code></li>
<li><b>Output:</b> softmax over two classes: 0 = benign, 1 = malignant</li>
<li><b>Explainability:</b> Grad-CAM on the last Swin stage (after the final norm layer)</li>
</ul></div>

<div class="card"><h4>Preprocessing</h4>
<ul>
<li>Convert to RGB, resize to 224 × 224</li>
<li>Normalize with ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]</li>
</ul></div>
""",
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            f"""
<div class="card"><h4>Dataset</h4>
<p>Balanced subset (5,000 benign / 5,000 malignant) of the Kaggle
<i>Melanoma Skin Cancer Dataset of 10000 Images</i>, split 80/20 into training and validation.
Evaluated on the dataset's separate test set of 1,000 images.</p></div>

<div class="card"><h4>Training</h4>
<ul>
<li>AdamW, learning rate 3e-5, weight decay 1e-4, batch size 32</li>
<li>Augmentation: horizontal/vertical flips, ±15° rotation</li>
<li>Early stopping on validation loss (best epoch 6)</li>
</ul></div>

<div class="card"><h4>Test results</h4>
<ul>
<li><b>Accuracy:</b> {TEST_ACCURACY:.2f}%</li>
<li><b>ROC-AUC:</b> {TEST_AUC:.4f}</li>
<li>Benign: precision 0.915, recall 0.950 · Malignant: precision 0.948, recall 0.912</li>
</ul></div>
""",
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="card"><h4>Limitations</h4>The model was trained on a single public dataset and has not been '
        "clinically validated. Performance may drop on images from other cameras, lighting conditions or skin "
        "types. It must not replace examination by a qualified dermatologist.</div>",
        unsafe_allow_html=True,
    )

# ---------------- How to Use ----------------
with tab_howto:
    st.markdown(
        """
<div class="card"><h4>Steps</h4>
<ol>
<li>Open the <b>Analyze</b> tab.</li>
<li>Upload a clear, close-up image of the skin lesion (JPG or PNG).</li>
<li>Wait a few seconds while the model analyzes the image on the CPU.</li>
<li>Read the result card: <span style="color:#D93B3B;font-weight:600">red = malignant risk</span>,
<span style="color:#1E9E62;font-weight:600">green = likely benign</span>, with the model's confidence.</li>
<li>Check the Grad-CAM heatmap to see which regions the model focused on.</li>
</ol></div>

<div class="card"><h4>Tips for good images</h4>
<ul>
<li>Center the lesion and fill most of the frame.</li>
<li>Use even lighting; avoid glare, shadows and blur.</li>
<li>Dermoscopic images, like those the model was trained on, work best.</li>
</ul></div>
""",
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="disclaimer">⚠️ {DISCLAIMER}</div>', unsafe_allow_html=True)
