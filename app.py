from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from lib.models import AutoEncoder, UNetSegmenter
from lib.utils import get_all_bboxes, segment_anomaly


ROOT = Path(__file__).resolve().parent
MODEL_OPTIONS = {
    "U-Net · supervised": {
        "path": ROOT / "saved_models" / "unet_supervised_pill.keras",
        "results": ROOT / "saved_models" / "unet_supervised_results.json",
        "description": "Pixel-wise defect segmentation trained with labelled masks.",
        "kind": "unet",
    },
    "Autoencoder · reconstruction": {
        "path": ROOT / "saved_models" / "ae_pill.keras",
        "description": "Highlights regions that differ from a healthy-pill reconstruction.",
        "kind": "autoencoder",
        "image_threshold": 0.239240,
        "pixel_threshold": 0.092752,
    },
}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@st.cache_resource
def load_model(model_path: str) -> tf.keras.Model:
    return tf.keras.models.load_model(model_path, compile=False)


def load_calibration(model_config: dict) -> tuple[float, float]:
    if model_config["kind"] == "unet":
        results_path = model_config["results"]
        if not results_path.is_file():
            raise FileNotFoundError(f"Calibration file not found: {results_path}")
        with results_path.open(encoding="utf-8") as file:
            results = json.load(file)
        return float(results["image_threshold"]), float(results["pixel_threshold"])

    return model_config["image_threshold"], model_config["pixel_threshold"]


def analyze_image(
    image: Image.Image,
    model: tf.keras.Model,
    model_kind: str,
    image_threshold: float,
    pixel_threshold: float,
) -> dict:
    input_height, input_width = model.input_image_shape[:2]
    original = ImageOps.exif_transpose(image).convert("RGB")
    original_width, original_height = original.size
    resized = original.resize(
        (input_width, input_height), Image.Resampling.BILINEAR
    )
    input_array = np.asarray(resized, dtype=np.float32) / 255.0
    prediction = model(input_array[None, ...], training=False).numpy()[0]

    if model_kind == "unet":
        anomaly_map = prediction[..., 0]
        binary_mask = (anomaly_map >= pixel_threshold).astype(np.uint8)
        boxes = get_all_bboxes(binary_mask, min_area=4)
        score = float(anomaly_map.max())
    else:
        reconstruction = np.clip(prediction, 0.0, 1.0)
        anomaly_map, binary_mask, _ = segment_anomaly(
            input_array,
            reconstruction,
            pixel_threshold,
            gaussian_ksize=5,
            border_margin=3,
            min_area=5,
        )
        boxes = get_all_bboxes(binary_mask, min_area=5)
        score = float(anomaly_map.max())

    scaled_map = cv2.resize(
        anomaly_map, (original_width, original_height), interpolation=cv2.INTER_LINEAR
    )
    scaled_mask = cv2.resize(
        binary_mask,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.uint8)
    heatmap_rgb = cv2.cvtColor(
        cv2.applyColorMap(
            cv2.normalize(scaled_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
            cv2.COLORMAP_INFERNO,
        ),
        cv2.COLOR_BGR2RGB,
    )
    heatmap = Image.fromarray(heatmap_rgb)
    mask_image = Image.fromarray(scaled_mask * 255)
    overlay = original.copy().convert("RGBA")
    red_mask = Image.new("RGBA", original.size, (255, 54, 74, 0))
    red_mask.putalpha(Image.fromarray((scaled_mask * 105).astype(np.uint8)))
    overlay = Image.alpha_composite(overlay, red_mask)
    drawing = ImageDraw.Draw(overlay)

    scaled_boxes = []
    for x, y, width, height in boxes:
        left = round(x * original_width / input_width)
        top = round(y * original_height / input_height)
        right = round((x + width) * original_width / input_width)
        bottom = round((y + height) * original_height / input_height)
        scaled_boxes.append((left, top, right - left, bottom - top))
        drawing.rectangle(
            (left, top, right, bottom),
            outline=(130, 255, 135, 255),
            width=max(2, round(min(original_width, original_height) / 250)),
        )

    return {
        "original": original,
        "heatmap": heatmap,
        "mask": mask_image,
        "overlay": overlay.convert("RGB"),
        "score": score,
        "is_anomalous": score >= image_threshold,
        "boxes": scaled_boxes,
    }


st.set_page_config(
    page_title="PillScope · Anomaly inspection",
    page_icon="🔬",
    layout="wide",
)

dark_mode = st.session_state.get("dark_mode", False)
theme = {
    "page_bg": "#101613" if dark_mode else "#f7f9f7",
    "surface": "#18211c" if dark_mode else "#ffffff",
    "surface_soft": "#202b24" if dark_mode else "#f0f5f1",
    "ink": "#edf4ef" if dark_mode else "#17241f",
    "muted": "#a1afa5" if dark_mode else "#59675f",
    "line": "#314037" if dark_mode else "#e5eae6",
    "green": "#72d3a9" if dark_mode else "#196b51",
    "green_hover": "#55bd91" if dark_mode else "#14543f",
    "accent_soft": "#1d3c2d" if dark_mode else "#e9f4ed",
    "control_bg": "#1b251f" if dark_mode else "#ffffff",
    "control_border": "#405147" if dark_mode else "#cbd6ce",
    "good_text": "#9ae5bb" if dark_mode else "#176346",
    "good_bg": "#1d3c2d" if dark_mode else "#e8f4ec",
    "alert_text": "#ffb9ae" if dark_mode else "#9b392f",
    "alert_bg": "#492c29" if dark_mode else "#fdecea",
    "color_scheme": "dark" if dark_mode else "light",
}

st.markdown(
    f"""
    <style>
    :root {{
      color-scheme: {theme["color_scheme"]};
      --page-bg: {theme["page_bg"]};
      --surface: {theme["surface"]};
      --surface-soft: {theme["surface_soft"]};
      --ink: {theme["ink"]};
      --muted: {theme["muted"]};
      --line: {theme["line"]};
      --green: {theme["green"]};
      --green-hover: {theme["green_hover"]};
      --accent-soft: {theme["accent_soft"]};
      --control-bg: {theme["control_bg"]};
      --control-border: {theme["control_border"]};
      --good-text: {theme["good_text"]};
      --good-bg: {theme["good_bg"]};
      --alert-text: {theme["alert_text"]};
      --alert-bg: {theme["alert_bg"]};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
    .stApp { background: var(--page-bg); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { background: var(--surface); }
    [data-testid="stMarkdownContainer"] { color: var(--ink); }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
    [data-testid="stAlertContainer"] {
      background: var(--surface-soft) !important;
      border: 1px solid var(--line) !important;
      color: var(--ink) !important;
    }
    [data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"],
    [data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"] p {
      color: var(--ink) !important;
    }
    [data-testid="stSelectbox"] [role="group"] {
      background: var(--control-bg) !important;
      border: 1px solid var(--control-border) !important;
      color: var(--ink) !important;
    }
    [data-testid="stSelectbox"] input[role="combobox"],
    [data-testid="stSelectbox"] [role="group"] button { color: var(--ink) !important; }
    [role="listbox"] {
      background: var(--surface) !important;
      border: 1px solid var(--line) !important;
    }
    [role="option"], [role="option"] * { color: var(--ink) !important; }
    [role="option"][aria-selected="true"],
    [role="option"][data-focused="true"] { background: var(--accent-soft) !important; }
    [data-testid="stFileUploaderDropzone"] {
      background: var(--control-bg); border-color: var(--control-border); color: var(--ink);
    }
    [data-testid="stFileUploaderDropzone"] * { color: var(--muted) !important; }
    [data-testid="stFileUploaderDropzone"] button {
      background: var(--surface); border-color: var(--control-border); color: var(--ink) !important;
    }
    [data-testid="stFileUploaderDropzone"] button * { color: var(--ink) !important; }
    [data-testid="stCheckbox"] label:has(input[role="switch"]:checked) > div:first-of-type {
      background: var(--green) !important;
    }
    [data-testid="stCheckbox"] label:has(input[role="switch"]:not(:checked)) > div:first-of-type {
      background: var(--control-border) !important;
    }
    hr { border-color: var(--line); }
    .brand { display:flex; align-items:center; gap:12px; margin: 4px 0 34px; }
    .brand-mark { width:38px; height:38px; display:grid; place-items:center; border-radius:12px; background:var(--accent-soft); font-size:20px; }
    .brand-name { font-weight:700; font-size:18px; letter-spacing:-.5px; }
    .brand-tag { color:var(--muted); font-size:11px; margin-top:1px; }
    .eyebrow { color:var(--green); text-transform:uppercase; font:500 11px 'DM Mono', monospace; letter-spacing:1.6px; margin-bottom:8px; }
    .hero-title { font-size:36px; line-height:1.14; letter-spacing:-1.6px; font-weight:700; margin:0; }
    .hero-copy { color:var(--muted); font-size:15px; margin:10px 0 25px; }
    .section-label { font:500 11px 'DM Mono', monospace; color:var(--muted); letter-spacing:1px; text-transform:uppercase; margin:22px 0 10px; }
    .result-head { display:flex; align-items:center; gap:10px; margin: 24px 0 12px; }
    .result-title { font-size:18px; font-weight:700; letter-spacing:-.3px; }
    .pill { font:500 11px 'DM Mono', monospace; padding:5px 9px; border-radius:20px; }
    .pill-alert { color:var(--alert-text); background:var(--alert-bg); }
    .pill-good { color:var(--good-text); background:var(--good-bg); }
    .metric-label { color:var(--muted); font-size:12px; margin-bottom:5px; }
    .metric-value { font:500 20px 'DM Mono', monospace; color:var(--ink); }
    .stButton > button { border-radius:9px; font-weight:600; }
    .stButton > button[kind="primary"] { background:var(--green); border-color:var(--green); color:#fff; }
    .stButton > button[kind="primary"]:hover { background:var(--green-hover); border-color:var(--green-hover); }
    [data-testid="stFileUploader"] { background:var(--surface); border:1px dashed var(--control-border); border-radius:12px; padding:8px; }
    .footnote { color:var(--muted); font-size:12px; line-height:1.6; margin-top:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">◉</div>
          <div><div class="brand-name">PillScope</div><div class="brand-tag">ANOMALY INSPECTION</div></div>
        </div>
        <div class="eyebrow">Inference setup</div>
        """,
        unsafe_allow_html=True,
    )
    selected_model = st.selectbox("Choose a model", list(MODEL_OPTIONS))
    model_config = MODEL_OPTIONS[selected_model]
    st.caption(model_config["description"])
    st.toggle("Dark mode", key="dark_mode")
    st.markdown('<div class="section-label">Workflow</div>', unsafe_allow_html=True)
    st.markdown("1. Select a trained model  \n2. Upload a pill image  \n3. Run inspection")
    st.markdown("---")
    st.caption("Images are processed locally by the selected model.")

st.markdown('<div class="eyebrow">Quality control · MVTec Pill</div>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Inspect a pill image.</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-copy">Upload an image to detect defects and inspect their location, pixel mask, and bounding boxes.</p>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Drop an image here or browse files",
    type=["png", "jpg", "jpeg", "bmp"],
    help="PNG, JPG, or BMP · up to 20 MB",
)

if uploaded_file is not None:
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        st.error("This image is larger than 20 MB. Please choose a smaller file.")
        st.stop()
    try:
        uploaded_image = Image.open(uploaded_file)
        uploaded_image.load()
    except (UnidentifiedImageError, OSError) as error:
        st.error(f"Could not read this image: {error}")
        st.stop()

    st.caption(f"{uploaded_file.name} · {uploaded_image.width} × {uploaded_image.height} px")
    run_inference = st.button("Run inspection", type="primary", use_container_width=True)
    if run_inference:
        if not model_config["path"].is_file():
            st.error(f"Model file not found: {model_config['path']}")
            st.stop()
        try:
            with st.spinner("Running inference…"):
                image_threshold, pixel_threshold = load_calibration(model_config)
                model = load_model(str(model_config["path"]))
                result = analyze_image(
                    uploaded_image,
                    model,
                    model_config["kind"],
                    image_threshold,
                    pixel_threshold,
                )
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
            st.error(f"Could not run inference: {error}")
            st.stop()

        st.markdown('<div class="result-head">', unsafe_allow_html=True)
        status_class = "pill-alert" if result["is_anomalous"] else "pill-good"
        status_text = "Anomaly detected" if result["is_anomalous"] else "No anomaly detected"
        st.markdown(
            f'<span class="result-title">Inspection result</span><span class="pill {status_class}">{status_text}</span>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        metric_columns = st.columns(3)
        with metric_columns[0]:
            st.markdown(
                f'<div class="metric-label">Peak anomaly score</div><div class="metric-value">{result["score"]:.4f}</div>',
                unsafe_allow_html=True,
            )
        with metric_columns[1]:
            st.markdown(
                f'<div class="metric-label">Regions found</div><div class="metric-value">{len(result["boxes"])}</div>',
                unsafe_allow_html=True,
            )
        with metric_columns[2]:
            st.markdown(
                f'<div class="metric-label">Detection threshold</div><div class="metric-value">{image_threshold:.4f}</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-label">Visual analysis</div>', unsafe_allow_html=True)
        image_columns = st.columns(4)
        for column, label, key in zip(
            image_columns,
            ("Original", "Anomaly heatmap", "Binary mask", "Mask + boxes"),
            ("original", "heatmap", "mask", "overlay"),
        ):
            with column:
                st.image(result[key], caption=label, use_container_width=True)

        if result["boxes"]:
            st.markdown('<div class="section-label">Detected regions · x, y, width, height (px)</div>', unsafe_allow_html=True)
            for index, box in enumerate(result["boxes"], start=1):
                st.caption(f"Region {index}: {box[0]}, {box[1]}, {box[2]}, {box[3]}")
        st.markdown(
            '<p class="footnote">Thresholds were calibrated on validation data. Results may vary with image scale, lighting, and pill orientation.</p>',
            unsafe_allow_html=True,
        )
else:
    st.info("Choose a model in the sidebar, then upload an image to get started.")
