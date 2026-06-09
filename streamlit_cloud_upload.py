#!/usr/bin/env python3
"""Dice face detection — upload app for Streamlit Community Cloud.

No ROCm setup; runs on CPU (or CUDA if the host has a GPU).
Point Main file to this script when deploying on share.streamlit.io.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent

# --- change default model here ---
DEFAULT_MODEL = ROOT / "models" / "best.pt"
CONFIDENCE = 0.25
IMAGE_SIZE = 640
# ---------------------------------


def get_model_path() -> Path:
    """Env var locally; Streamlit Cloud → App settings → Secrets."""
    if path := os.environ.get("YOLO_WEIGHTS"):
        return Path(path)
    if "YOLO_WEIGHTS" in st.secrets:
        return Path(st.secrets["YOLO_WEIGHTS"])
    return DEFAULT_MODEL


@st.cache_resource
def load_model(weights_path: str):
    from ultralytics import YOLO

    path = Path(weights_path)
    if not path.is_file():
        st.error(
            f"Model weights not found at `{path}`.\n\n"
            "Commit `models/best.pt` to the repo, or set `YOLO_WEIGHTS` "
            "in Streamlit secrets."
        )
        st.stop()
    return YOLO(str(path))


def predict_image(model, image: Image.Image):
    results = model.predict(
        source=image,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False,
    )
    result = results[0]
    annotated_bgr = result.plot()
    annotated = Image.fromarray(annotated_bgr[:, :, ::-1])

    detections = []
    boxes = result.boxes
    if boxes is not None and len(boxes):
        names = result.names
        for box in boxes:
            cls_id = int(box.cls[0])
            detections.append(
                {
                    "class": names.get(cls_id, str(cls_id)),
                    "confidence": float(box.conf[0]),
                }
            )
    return annotated, detections


st.set_page_config(page_title="Dice detection", layout="wide")
st.title("Dice face detection")

model_path = get_model_path()
st.caption(f"Model: `{model_path.name}` · conf ≥ {CONFIDENCE} · imgsz {IMAGE_SIZE}")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")

    col_orig, col_pred = st.columns(2)
    with col_orig:
        st.subheader("Original")
        st.image(image, use_container_width=True)

    with st.spinner("Running detection..."):
        model = load_model(str(model_path))
        annotated, detections = predict_image(model, image)

    with col_pred:
        st.subheader("Predictions")
        st.image(annotated, use_container_width=True)

    if detections:
        st.subheader("Detected faces")
        for i, det in enumerate(detections, start=1):
            st.write(
                f"{i}. face **{det['class']}** — confidence {det['confidence']:.2f}"
            )
    else:
        st.info("No dice faces detected.")
