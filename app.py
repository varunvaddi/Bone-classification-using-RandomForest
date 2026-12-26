"""Streamlit app: which body part does this medical image show?"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
LABELS = ["Chest", "Elbow", "Finger", "Hand", "Head", "Shoulder", "Wrist"]
UNSURE_BELOW = 0.40

st.set_page_config(page_title="Body Part Classifier", page_icon="🦴", layout="centered")


@st.cache_resource(show_spinner="Training the random forest...")
def load_model():
    """Train from the saved features, with the same split and settings as BoneClassification.py."""
    X = np.load(ROOT / "X.txt.npy")
    y = np.load(ROOT / "Y.txt.npy")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    model = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train)
    return model, accuracy_score(y_test, model.predict(X_test)), len(y_train), len(y_test)


def features(image):
    """32x32 pixels in BGR order scaled to 0-1, matching how the training data was built with OpenCV."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    bgr = np.array(image)[:, :, ::-1]
    return (cv2.resize(bgr, (32, 32)).astype("float32") / 255).reshape(1, -1)


model, accuracy, n_train, n_test = load_model()

st.title("🦴 Body Part Classifier")
st.write("A random forest that says which body part a medical image shows: " + ", ".join(LABELS).lower() + ".")
st.info("It does **not** detect fractures or any other condition. Student project, not for medical use.")

upload = st.file_uploader("Upload an X-ray (head: brain MRI slice)", type=["png", "jpg", "jpeg", "bmp"])
examples = sorted((ROOT / "examples").glob("*.png"))
choice = st.selectbox(
    "Or try a test image the model was not trained on",
    [None] + examples,
    format_func=lambda p: "Choose..." if p is None else p.stem.replace("_", " ").title(),
)

source = upload or choice
if source:
    try:
        image = Image.open(source)
        probs = model.predict_proba(features(image))[0]
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Could not read that file as an image.")
        st.stop()

    order = np.argsort(probs)[::-1]
    left, right = st.columns(2)
    left.image(image, caption="Input", width=300)
    with right:
        best = order[0]
        if probs[best] < UNSURE_BELOW:
            st.warning(f"Not sure. Closest match: **{LABELS[best]}** ({probs[best]:.0%} of trees)")
        else:
            st.success(f"**{LABELS[best]}** ({probs[best]:.0%} of trees)")
        for i in order[:3]:
            st.progress(float(probs[i]), text=f"{LABELS[i]}: {probs[i]:.0%}")

with st.expander("About the model"):
    st.markdown(
        f"- 200 trees on raw 32×32 pixel values\n"
        f"- {n_train} training and {n_test} test images, test accuracy **{accuracy:.0%}**\n"
        "- A small dataset with some near-copies, so expect lower accuracy on new images\n"
        "- It always picks one of the seven classes, even for an unrelated picture"
    )
