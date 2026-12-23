"""
IMAGE FREQUENCY ANALYSIS — AI-Based Intelligent Image Processing and Analysis System
DSC4019 – Digital Image Processing Mini Project

Launch command:
    streamlit run app.py
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modules.compression import dct_compress_8x8, sweep_compression_qualities
from modules.enhancement import (
    add_synthetic_noise,
    enhance_edges,
    equalize_histogram,
    improve_contrast,
    remove_noise,
    sharpen_enhancement,
    smooth_image,
)
from modules.evaluation import (
    benchmark_all_algorithms,
    build_evaluation_report,
    calculate_mse,
    calculate_psnr,
    calculate_ssim,
)
from modules.feature_extraction import extract_all_features
from modules.frequency_analysis import (
    compare_fft_and_dft,
    compute_dft_opencv,
    compute_fft_2d,
    inspect_frequency_point,
    reconstruct_frequency_band,
    reconstruct_from_fft,
    reconstruct_magnitude_only,
    reconstruct_phase_only,
)
from modules.frequency_filters import (
    FILTER_EXPLANATIONS,
    FILTER_LIST,
    apply_frequency_filter,
    compute_radial_transfer_curves,
)
from modules.preprocessing import (
    adjust_brightness,
    apply_gaussian_blur,
    apply_median_filter,
    enhance_contrast,
    histogram_equalization,
    resize_image,
    rgb_to_grayscale,
    rgb_to_hsv,
    sharpen_image,
)
from modules.segmentation import (
    adaptive_threshold,
    binary_threshold,
    canny_edge_detection,
    morphological_operation,
    otsu_threshold,
    sobel_edge_detection,
)
from utils.image_utils import (
    ImageValidationError,
    array_to_image_bytes,
    ensure_grayscale,
    figure_to_bytes,
    format_bytes,
    generate_sample_images,
    load_image_from_path,
    save_output_image,
    validate_and_load_image,
)
from utils.visualization import (
    plot_3d_spectrum_surface,
    plot_compression_curve,
    plot_energy_bands_bar,
    plot_fft_overview,
    plot_filter_pipeline,
    plot_filter_transfer_comparison,
    plot_glcm_heatmap,
    plot_grayscale_histogram,
    plot_image_grid,
    plot_metric_bar,
    plot_radial_power_spectrum,
    plot_real_imag_components,
    plot_rgb_histogram,
)

# ---------------------------------------------------------------------------
# Paths & Page Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

st.set_page_config(
    page_title="IMAGE FREQUENCY ANALYSIS | DSC4019",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Dark Navy & Purple Gradient Styling
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Main App Background */
.stApp {
    background: radial-gradient(circle at 12% 10%, rgba(124, 58, 237, 0.18), transparent 36%),
                radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.12), transparent 32%),
                linear-gradient(155deg, #060a19 0%, #0b1026 48%, #150e2d 100%);
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a1026 0%, #111635 55%, #19123a 100%);
    border-right: 1px solid rgba(139, 92, 246, 0.28);
}

section[data-testid="stSidebar"] .stRadio > div {
    gap: 0.25rem;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 10px;
    padding: 0.42rem 0.72rem;
    transition: all 0.18s ease;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {
    background: rgba(139, 92, 246, 0.16);
    border-color: rgba(167, 139, 250, 0.45);
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(125deg, rgba(17, 24, 56, 0.92) 0%, rgba(46, 16, 101, 0.85) 55%, rgba(15, 23, 66, 0.92) 100%);
    border: 1px solid rgba(167, 139, 250, 0.35);
    border-radius: 18px;
    padding: 1.75rem 2.1rem;
    margin-bottom: 1.35rem;
    box-shadow: 0 14px 40px rgba(3, 6, 20, 0.55);
}

.hero-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #c4b5fd;
    background: rgba(139, 92, 246, 0.22);
    border: 1px solid rgba(167, 139, 250, 0.45);
    border-radius: 999px;
    padding: 0.25rem 0.75rem;
    margin-bottom: 0.65rem;
}

.hero-title {
    font-size: 2.15rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    background: linear-gradient(90deg, #f8fafc 0%, #c4b5fd 52%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    font-size: 1.02rem;
    color: #cbd5e1;
    margin: 0.35rem 0 0 0;
}

/* KPI Metric Cards */
.kpi-card {
    background: linear-gradient(145deg, rgba(19, 27, 58, 0.88), rgba(29, 20, 62, 0.78));
    border: 1px solid rgba(139, 92, 246, 0.28);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    text-align: left;
    box-shadow: 0 6px 20px rgba(4, 8, 22, 0.4);
    margin-bottom: 0.6rem;
}

.kpi-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    font-weight: 600;
}

.kpi-value {
    font-size: 1.48rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 0.18rem 0;
}

.kpi-note {
    font-size: 0.76rem;
    color: #a78bfa;
}

/* Glass Info Card */
.info-card {
    background: rgba(16, 23, 52, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-left: 4px solid #8b5cf6;
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 0.9rem;
}

.info-card h4 {
    color: #ddd6fe;
    margin: 0 0 0.45rem 0;
    font-size: 1.02rem;
    font-weight: 700;
}

.info-card p, .info-card li {
    color: #cbd5e1;
    font-size: 0.91rem;
    line-height: 1.55;
}

/* Workflow pills */
.workflow-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
    margin: 0.6rem 0 0.9rem 0;
}

.wf-step {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.25), rgba(56, 189, 248, 0.18));
    border: 1px solid rgba(167, 139, 250, 0.42);
    border-radius: 10px;
    padding: 0.45rem 0.78rem;
    font-size: 0.8rem;
    font-weight: 600;
    color: #f1f5f9;
}

.wf-arrow {
    color: #a78bfa;
    font-weight: 800;
}

/* Streamlit Buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(95deg, #6d28d9 0%, #7c3aed 50%, #4f46e5 100%);
    color: #ffffff;
    border: 1px solid rgba(196, 181, 253, 0.35);
    border-radius: 10px;
    font-weight: 600;
    transition: transform 0.12s ease, box-shadow 0.18s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(124, 58, 237, 0.45);
    border-color: #c4b5fd;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #94a3b8;
    font-weight: 600;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #c4b5fd !important;
}

/* Section Title */
.section-header {
    font-size: 1.52rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 0.1rem 0 0.2rem 0;
}
.section-desc {
    font-size: 0.94rem;
    color: #94a3b8;
    margin-bottom: 1rem;
}

/* Active image chip */
.active-chip {
    background: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.35);
    border-radius: 10px;
    padding: 0.52rem 0.72rem;
    font-size: 0.78rem;
    color: #a7f3d0;
    margin-top: 0.4rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# UI Helper Functions
# ---------------------------------------------------------------------------
def kpi_card(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{note_html}'
        f'</div>'
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-desc">{subtitle}</div>', unsafe_allow_html=True)


def download_image_controls(image: np.ndarray, prefix: str, key_suffix: str) -> None:
    """Reusable PNG + JPEG download buttons plus optional save to outputs/."""
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        st.download_button(
            label="⬇ Download PNG",
            data=array_to_image_bytes(image, fmt="PNG"),
            file_name=f"{prefix}.png",
            mime="image/png",
            width="stretch",
            key=f"dl_png_{key_suffix}",
        )
    with c2:
        st.download_button(
            label="⬇ Download JPEG",
            data=array_to_image_bytes(image, fmt="JPEG", quality=92),
            file_name=f"{prefix}.jpg",
            mime="image/jpeg",
            width="stretch",
            key=f"dl_jpg_{key_suffix}",
        )
    with c3:
        if st.button("💾 Save to outputs/", width="stretch", key=f"save_{key_suffix}"):
            saved_path = save_output_image(image, OUTPUT_DIR, f"{prefix}.png", fmt="PNG")
            st.success(f"Saved: `outputs/{os.path.basename(saved_path)}`")


def download_fig_button(fig: plt.Figure, filename: str, label: str, key: str) -> None:
    data = figure_to_bytes(fig, fmt="PNG", dpi=150)
    st.download_button(
        label=label,
        data=data,
        file_name=filename,
        mime="image/png",
        key=key,
    )


def render_matplotlib(fig: plt.Figure, dl_name: Optional[str] = None, dl_key: Optional[str] = None) -> None:
    st.pyplot(fig, width="stretch")
    if dl_name and dl_key:
        download_fig_button(fig, dl_name, "⬇ Download Visualization (PNG)", dl_key)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def cached_sample_catalog() -> Dict[str, str]:
    return generate_sample_images(DATASET_DIR)


@st.cache_data(show_spinner=False)
def cached_fft_analysis(img_bytes_key: str, image: np.ndarray) -> Dict[str, Any]:
    _ = img_bytes_key
    return compute_fft_2d(image)


def ensure_default_image_loaded() -> None:
    """Auto-load a real benchmark image if no image has been uploaded yet."""
    if "active_image" in st.session_state and st.session_state["active_image"] is not None:
        return
    samples = cached_sample_catalog()
    preferred = samples.get("Multi-Frequency Grating (FFT Demo)") or next(iter(samples.values()), None)
    if preferred:
        img, meta = load_image_from_path(preferred)
        st.session_state["active_image"] = img
        st.session_state["active_meta"] = meta
        st.session_state["image_source"] = "Built-in Sample"


def get_active_image() -> tuple[np.ndarray, Dict[str, Any]]:
    ensure_default_image_loaded()
    return st.session_state["active_image"], st.session_state["active_meta"]


def image_cache_key(meta: Dict[str, Any]) -> str:
    return f"{meta.get('filename')}_{meta.get('width')}x{meta.get('height')}_{meta.get('file_size_bytes')}"


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
PAGES = [
    "1. Home Dashboard",
    "2. Image Upload",
    "3. Preprocessing",
    "4. Fourier Transform Analysis",
    "5. Frequency Filters",
    "6. Image Enhancement",
    "7. Segmentation & Edge Detection",
    "8. Feature Extraction",
    "9. Image Compression",
    "10. Performance Evaluation",
    "11. About Project",
]

with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.4rem 0 0.8rem 0;">
            <div style="font-size:0.72rem;color:#c4b5fd;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;">
                DSC4019 • Mini Project
            </div>
            <div style="font-size:1.18rem;font-weight:800;color:#f8fafc;margin-top:0.15rem;">
                🔬 Image Frequency Analysis
            </div>
            <div style="font-size:0.78rem;color:#94a3b8;">
                Intelligent DIP Studio
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ensure_default_image_loaded()
    selected_page = st.radio("Navigation", PAGES, index=0, label_visibility="collapsed")

    st.markdown("---")
    meta_sb = st.session_state.get("active_meta")
    if meta_sb:
        st.markdown(
            f"""
            <div class="active-chip">
                <strong>Active Image</strong><br/>
                {meta_sb['filename']}<br/>
                {meta_sb['width']} × {meta_sb['height']} px • {meta_sb['format']} • {format_bytes(meta_sb['file_size_bytes'])}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Source: {st.session_state.get('image_source', 'Sample')}")


# ---------------------------------------------------------------------------
# Top Persistent Banner on Home Page, Compact Header Elsewhere
# ---------------------------------------------------------------------------
def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">DSC4019 • Digital Image Processing Mini Project</div>
            <h1 class="hero-title">IMAGE FREQUENCY ANALYSIS</h1>
            <p class="hero-sub">
                AI-Based Intelligent Image Processing &amp; Analysis System — Spatial &amp; Frequency-Domain Workbench
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# PAGE 1: HOME DASHBOARD
# ===========================================================================
def page_home() -> None:
    render_hero()
    img, meta = get_active_image()

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("Processing Modules", "8 Core", "11 interactive views"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Core Engine", "2D FFT & DFT", "NumPy + OpenCV verified"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Frequency Filters", "7 Filters", "Ideal • Butterworth • Gaussian • BP"), unsafe_allow_html=True)
    with c4:
        st.markdown(
            kpi_card("Active Image", f"{meta['width']}×{meta['height']}", f"{meta['format']} • {format_bytes(meta['file_size_bytes'])}"),
            unsafe_allow_html=True,
        )

    # Objective + Spatial vs Frequency Overview
    col_l, col_r = st.columns([1.15, 0.85], gap="large")
    with col_l:
        st.markdown(
            """
            <div class="info-card">
                <h4>🎯 Project Objective</h4>
                <p>
                    Develop an interactive, real-algorithm Digital Image Processing dashboard that analyzes images
                    across both the <strong>spatial domain</strong> and the <strong>frequency domain</strong>.
                    With <strong>Fourier Transform (2D DFT / FFT)</strong> at its core, the system demonstrates
                    frequency-domain filtering, image enhancement, segmentation &amp; edge detection,
                    statistical/GLCM/shape feature extraction, and genuine 8×8 DCT image compression with
                    quantitative evaluation metrics (MSE, PSNR, SSIM, compression ratio).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <h4>⚡ Spatial Domain vs. Frequency Domain</h4>
                <p>
                    <strong>Spatial Domain</strong> operates directly on pixel coordinates <em>f(x, y)</em> —
                    modifying intensities via point transforms (brightness, contrast, thresholding) or local
                    neighborhood convolution kernels (Gaussian blur, median, Sobel, sharpening).
                </p>
                <p style="margin-bottom:0;">
                    <strong>Frequency Domain</strong> transforms the image via the 2D Fourier Transform into
                    <em>F(u, v)</em>, representing the image as a weighted sum of sinusoidal waves.
                    <strong>Low frequencies</strong> (center after FFT shift) encode global brightness and smooth shapes;
                    <strong>high frequencies</strong> (outer regions) encode sharp edges, fine textures, and noise.
                    Filtering becomes simple pointwise multiplication: <code>G(u, v) = H(u, v) · F(u, v)</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_r:
        fft_quick = cached_fft_analysis(image_cache_key(meta), img)
        fig_home = plot_fft_overview(
            fft_quick["gray"], fft_quick["log_magnitude"], fft_quick["phase"], colormap="magma"
        )
        st.markdown("**Live Preview — Active Image & Frequency Spectrum**")
        render_matplotlib(fig_home)
        st.caption(
            f"Energy share → Low: **{fft_quick['energy_low_pct']:.1f}%** | "
            f"Mid: **{fft_quick['energy_mid_pct']:.1f}%** | "
            f"High: **{fft_quick['energy_high_pct']:.1f}%**"
        )

    # Workflow Diagram
    st.markdown("### 🔄 Processing Workflow")
    st.markdown(
        """
        <div class="workflow-row">
            <span class="wf-step">1. Acquire &amp; Validate</span><span class="wf-arrow">➜</span>
            <span class="wf-step">2. Preprocess</span><span class="wf-arrow">➜</span>
            <span class="wf-step">3. 2D FFT / DFT</span><span class="wf-arrow">➜</span>
            <span class="wf-step">4. Frequency Filtering</span><span class="wf-arrow">➜</span>
            <span class="wf-step">5. Enhance &amp; Segment</span><span class="wf-arrow">➜</span>
            <span class="wf-step">6. GLCM / Shape Features</span><span class="wf-arrow">➜</span>
            <span class="wf-step">7. 8×8 DCT Compression</span><span class="wf-arrow">➜</span>
            <span class="wf-step">8. MSE / PSNR / SSIM</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Key Algorithms & Tech Stack
    t1, t2 = st.columns(2)
    with t1:
        st.markdown(
            """
            <div class="info-card">
                <h4>🧠 Key Algorithms Implemented</h4>
                <ul>
                    <li><strong>Frequency Core:</strong> 2D FFT (NumPy), 2D DFT (OpenCV), FFT Shift, Log Magnitude, Phase, Real/Imaginary, Inverse Reconstruction</li>
                    <li><strong>Spectral Filtering:</strong> Ideal, Butterworth &amp; Gaussian Low-Pass / High-Pass + Band-Pass</li>
                    <li><strong>Spatial Processing:</strong> CLAHE, Unsharp Mask, Non-Local Means, Bilateral, Gaussian, Median</li>
                    <li><strong>Segmentation &amp; Edges:</strong> Binary, Adaptive, Otsu, Canny, Sobel, Erosion, Dilation, Opening, Closing</li>
                    <li><strong>Analysis &amp; Coding:</strong> GLCM Texture, Hu Moments, 8×8 Block DCT Compression + Zig-Zag + Entropy Coding</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            """
            <div class="info-card">
                <h4>🛠 Technology Stack</h4>
                <ul>
                    <li><strong>Language:</strong> Python 3</li>
                    <li><strong>Frontend &amp; Dashboard:</strong> Streamlit</li>
                    <li><strong>Image Processing:</strong> OpenCV, Scikit-image, Pillow</li>
                    <li><strong>Numerical &amp; Spectral Math:</strong> NumPy, SciPy</li>
                    <li><strong>Data &amp; Visuals:</strong> Pandas, Matplotlib</li>
                    <li><strong>Exports:</strong> PNG/JPEG Images, High-DPI Spectrum Plots, CSV Features, TXT Reports</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 2: MODULE 1 — IMAGE ACQUISITION / UPLOAD
# ===========================================================================
def page_upload() -> None:
    page_header(
        "Module 1 — Image Acquisition & Validation",
        "Upload a JPG, JPEG, PNG, or BMP image — or pick a built-in benchmark image. Every module shares this active image.",
    )

    col_up, col_sample = st.columns([1.25, 1.0], gap="large")
    with col_up:
        uploaded = st.file_uploader(
            "Upload your image (JPG, JPEG, PNG, BMP)",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Images are validated for integrity, format, and minimum dimensions (8×8 px).",
        )
        if uploaded is not None:
            try:
                with st.spinner("Validating and decoding uploaded image..."):
                    img_loaded, meta_loaded = validate_and_load_image(uploaded)
                st.session_state["active_image"] = img_loaded
                st.session_state["active_meta"] = meta_loaded
                st.session_state["image_source"] = "User Upload"
                st.success(f"Validated **{meta_loaded['filename']}** ({meta_loaded['width']}×{meta_loaded['height']} px, {meta_loaded['format']}).")
            except ImageValidationError as err:
                st.error(f"Validation failed: {err}")

    with col_sample:
        samples = cached_sample_catalog()
        if samples:
            choice = st.selectbox("Or load a built-in sample dataset image:", list(samples.keys()))
            if st.button("Load Selected Sample Image", width="stretch"):
                img_s, meta_s = load_image_from_path(samples[choice])
                st.session_state["active_image"] = img_s
                st.session_state["active_meta"] = meta_s
                st.session_state["image_source"] = f"Sample: {choice}"
                st.rerun()

    img, meta = get_active_image()
    st.markdown("---")

    # Metadata cards
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.markdown(kpi_card("Dimensions", f"{meta['width']} × {meta['height']}", "Width × Height (px)"), unsafe_allow_html=True)
    m2.markdown(kpi_card("File Size", format_bytes(meta["file_size_bytes"]), f"Raw: {format_bytes(meta['raw_array_bytes'])}"), unsafe_allow_html=True)
    m3.markdown(kpi_card("Channels", str(meta["channels"]), f"Original Mode: {meta['mode']}"), unsafe_allow_html=True)
    m4.markdown(kpi_card("Format", meta["format"], f"dtype: {meta['dtype']}"), unsafe_allow_html=True)
    m5.markdown(kpi_card("Aspect Ratio", f"{meta['aspect_ratio']:.3f}", f"{meta['total_pixels']:,} pixels"), unsafe_allow_html=True)

    c_img, c_hist = st.columns([1, 1], gap="large")
    with c_img:
        st.markdown("**Active Image Preview**")
        st.image(img, caption=f"{meta['filename']} — {meta['width']}×{meta['height']} px", width="stretch")
        download_image_controls(img, f"original_{os.path.splitext(meta['filename'])[0]}", "upload_orig")
    with c_hist:
        st.markdown("**RGB Intensity Histogram**")
        fig_h = plot_rgb_histogram(img, title=f"RGB Histogram — {meta['filename']}")
        render_matplotlib(fig_h, dl_name="rgb_histogram.png", dl_key="dl_upload_hist")


# ===========================================================================
# PAGE 3: MODULE 2 — IMAGE PREPROCESSING
# ===========================================================================
def page_preprocessing() -> None:
    page_header(
        "Module 2 — Image Preprocessing",
        "Apply spatial preprocessing operations and compare before-and-after images and histograms in real time.",
    )
    img, meta = get_active_image()

    operation = st.selectbox(
        "Choose Preprocessing Operation",
        [
            "RGB to Grayscale Conversion",
            "RGB to HSV Color Space",
            "Image Resizing",
            "Histogram Equalization",
            "Contrast Enhancement",
            "Brightness Adjustment",
            "Gaussian Blur",
            "Median Filtering",
            "Image Sharpening",
        ],
    )

    t0 = time.perf_counter()
    extra_note = ""
    hsv_channels = None

    if operation == "RGB to Grayscale Conversion":
        processed = rgb_to_grayscale(img)
        extra_note = "Converted using ITU-R BT.601 luminance weights (0.299 R + 0.587 G + 0.114 B)."
    elif operation == "RGB to HSV Color Space":
        hsv, h_ch, s_ch, v_ch = rgb_to_hsv(img)
        processed = hsv
        hsv_channels = (h_ch, s_ch, v_ch)
        extra_note = "Separates chromaticity (Hue, Saturation) from intensity (Value)."
    elif operation == "Image Resizing":
        c1, c2, c3 = st.columns(3)
        new_w = c1.slider("Target Width (px)", 64, max(1024, meta["width"] * 2), min(384, meta["width"]))
        new_h = c2.slider("Target Height (px)", 64, max(1024, meta["height"] * 2), min(384, meta["height"]))
        interp = c3.selectbox("Interpolation Method", ["linear", "cubic", "area", "lanczos", "nearest"])
        processed = resize_image(img, new_w, new_h, method=interp)
        extra_note = f"Resized from {meta['width']}×{meta['height']} to {new_w}×{new_h} using {interp} interpolation."
    elif operation == "Histogram Equalization":
        processed = histogram_equalization(img)
        extra_note = "Applied global histogram equalization on luminance channel (YCrCb) to preserve natural colors."
    elif operation == "Contrast Enhancement":
        c1, c2 = st.columns(2)
        method = c1.selectbox("Method", ["CLAHE", "Linear Scaling"])
        if method == "CLAHE":
            clip = c2.slider("CLAHE Clip Limit", 0.5, 8.0, 2.5, 0.1)
            processed = enhance_contrast(img, method="clahe", clip_limit=clip)
            extra_note = f"Local LAB luminance contrast enhancement (clipLimit={clip:.1f})."
        else:
            alpha = c2.slider("Contrast Gain (α)", 0.3, 3.0, 1.4, 0.05)
            processed = enhance_contrast(img, method="linear", alpha=alpha)
            extra_note = f"Linear scaling around mean intensity with gain α={alpha:.2f}."
    elif operation == "Brightness Adjustment":
        beta = st.slider("Brightness Shift (β)", -120, 120, 35, 1)
        processed = adjust_brightness(img, beta=beta)
        extra_note = f"Linear pixel intensity shift of β = {beta:+d}."
    elif operation == "Gaussian Blur":
        c1, c2 = st.columns(2)
        k = c1.slider("Kernel Size (odd)", 3, 25, 7, 2)
        sigma = c2.slider("Sigma (0 = auto)", 0.0, 10.0, 0.0, 0.2)
        processed = apply_gaussian_blur(img, kernel_size=k, sigma=sigma)
        extra_note = f"Isotropic {k}×{k} Gaussian smoothing kernel (σ={sigma:.1f})."
    elif operation == "Median Filtering":
        k = st.slider("Kernel Size (odd)", 3, 19, 5, 2)
        processed = apply_median_filter(img, kernel_size=k)
        extra_note = f"Non-linear {k}×{k} median filter — preserves edges while removing impulse noise."
    else:
        c1, c2 = st.columns(2)
        method = c1.selectbox("Sharpening Method", ["unsharp", "kernel"])
        strength = c2.slider("Strength", 0.2, 3.5, 1.4, 0.1)
        processed = sharpen_image(img, strength=strength, method=method)
        extra_note = f"Applied {method} sharpening with strength {strength:.1f}."

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    st.caption(f"⏱ {extra_note} • Processed in **{elapsed_ms:.2f} ms**")

    # Before vs After Comparison
    col_b, col_a = st.columns(2, gap="medium")
    with col_b:
        st.image(img, caption=f"Before ({img.shape[1]}×{img.shape[0]})", width="stretch")
    with col_a:
        st.image(processed, caption=f"After: {operation} ({processed.shape[1]}×{processed.shape[0]})", width="stretch")

    if hsv_channels is not None:
        h_ch, s_ch, v_ch = hsv_channels
        fig_hsv = plot_image_grid(
            [(h_ch, "Hue (H: 0–179)", "hsv"), (s_ch, "Saturation (S: 0–255)", "magma"), (v_ch, "Value / Brightness (V)", "gray")],
            cols=3,
            figsize_per_col=4.2,
            figsize_per_row=3.6,
            suptitle="HSV Channel Decomposition",
        )
        render_matplotlib(fig_hsv, dl_name="hsv_channels.png", dl_key="dl_hsv")

    # Side-by-side histogram comparison (skip for HSV raw tuple)
    if operation != "RGB to HSV Color Space":
        h1, h2 = st.columns(2)
        with h1:
            render_matplotlib(plot_grayscale_histogram(ensure_grayscale(img), "Before — Luminance Histogram"))
        with h2:
            render_matplotlib(plot_grayscale_histogram(ensure_grayscale(processed), "After — Luminance Histogram"))

    # Quality metrics when dimensions match
    if operation not in ("Image Resizing", "RGB to HSV Color Space"):
        mse = calculate_mse(img, processed)
        psnr = calculate_psnr(img, processed)
        ssim_v = calculate_ssim(img, processed)
        k1, k2, k3 = st.columns(3)
        k1.markdown(kpi_card("MSE", f"{mse:.2f}"), unsafe_allow_html=True)
        k2.markdown(kpi_card("PSNR", "∞" if not np.isfinite(psnr) else f"{psnr:.2f} dB"), unsafe_allow_html=True)
        k3.markdown(kpi_card("SSIM", f"{ssim_v:.4f}"), unsafe_allow_html=True)

    download_image_controls(processed, f"preprocessed_{operation.lower().replace(' ', '_')}", "preproc_dl")


# ===========================================================================
# PAGE 4: MODULE 3 — FOURIER TRANSFORM & FREQUENCY ANALYSIS (CORE MODULE)
# ===========================================================================
def page_fourier() -> None:
    page_header(
        "Module 3 — Fourier Transform & Frequency Analysis (Core Module)",
        "Explore 2D FFT (NumPy) and 2D DFT (OpenCV), centered spectra, phase importance, real/imaginary components, 3D surfaces, and frequency-band reconstructions.",
    )
    img, meta = get_active_image()

    with st.spinner("Computing 2D FFT (NumPy) and 2D DFT (OpenCV)..."):
        fft_res = cached_fft_analysis(image_cache_key(meta), img)
        dft_res = compute_dft_opencv(img)
        cmp_res = compare_fft_and_dft(fft_res, dft_res)

    # Key Spectral Metrics
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_card("DC Mean", f"{fft_res['dc_mean_intensity']:.1f}", f"F(0,0)={fft_res['dc_raw']:.0f}"), unsafe_allow_html=True)
    k2.markdown(kpi_card("Low-Freq Energy", f"{fft_res['energy_low_pct']:.1f}%", "Smooth structure"), unsafe_allow_html=True)
    k3.markdown(kpi_card("High-Freq Energy", f"{fft_res['energy_high_pct']:.2f}%", "Edges & fine detail"), unsafe_allow_html=True)
    k4.markdown(kpi_card("Spectral Entropy", f"{fft_res['spectral_entropy']:.2f} bits", "Frequency complexity"), unsafe_allow_html=True)
    k5.markdown(kpi_card("FFT vs DFT Diff", f"{cmp_res['relative_l2_error']:.2e}", "Relative L2 error"), unsafe_allow_html=True)

    tab_main, tab_comp, tab_phase, tab_3d, tab_inspect = st.tabs(
        [
            "📊 Magnitude & Phase Spectrum",
            "⚖ Real & Imaginary + DFT Check",
            "🧬 Phase vs Magnitude & Band Explorer",
            "🌄 3D Surface & Radial Profile",
            "🎯 Interactive Point Inspector",
        ]
    )

    with tab_main:
        colormap = st.selectbox(
            "Magnitude Spectrum Colormap",
            ["magma", "inferno", "viridis", "plasma", "cividis", "gray"],
            index=0,
        )
        fig_ov = plot_fft_overview(
            fft_res["gray"], fft_res["log_magnitude"], fft_res["phase"], colormap=colormap
        )
        render_matplotlib(fig_ov, dl_name="fft_spectrum_overview.png", dl_key="dl_fft_overview")

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            mag_norm = (fft_res["magnitude"] / (np.max(fft_res["magnitude"]) + 1e-9)) * 255.0
            log_norm = (fft_res["log_magnitude"] / (np.max(fft_res["log_magnitude"]) + 1e-9)) * 255.0
            fig_raw_log = plot_image_grid(
                [
                    (np.clip(mag_norm, 0, 255).astype(np.uint8), "Raw Magnitude |F(u,v)| (dominated by DC)", colormap),
                    (np.clip(log_norm, 0, 255).astype(np.uint8), "Log Magnitude log(1 + |F(u,v)|)", colormap),
                ],
                cols=2,
                figsize_per_col=4.6,
                figsize_per_row=3.9,
            )
            render_matplotlib(fig_raw_log)
        with col_m2:
            fig_band = plot_energy_bands_bar(
                fft_res["energy_low_pct"], fft_res["energy_mid_pct"], fft_res["energy_high_pct"]
            )
            render_matplotlib(fig_band, dl_name="frequency_energy_bands.png", dl_key="dl_fft_bands")

        st.markdown(
            """
            <div class="info-card">
                <h4>📖 Interpreting Low-Frequency vs. High-Frequency Components</h4>
                <p>
                    After applying <code>fftshift</code>, the <strong>DC component (u = 0, v = 0)</strong> sits at the center
                    of the spectrum and equals the image's average brightness × total pixels.
                </p>
                <ul>
                    <li><strong>Low Frequencies (Center):</strong> Represent slow intensity variations, global illumination, sky/background gradients, and broad object silhouettes. Most natural images pack >95% of their energy here!</li>
                    <li><strong>Mid Frequencies (Middle Ring):</strong> Capture repeating textures, fabric weaves, foliage, and medium-scale patterns.</li>
                    <li><strong>High Frequencies (Outer Corners):</strong> Capture rapid pixel transitions — sharp edges, fine lines, corners, text, and random sensor noise.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_comp:
        fig_ri = plot_real_imag_components(fft_res["real"], fft_res["imaginary"])
        render_matplotlib(fig_ri, dl_name="fft_real_imaginary.png", dl_key="dl_fft_ri")

        st.markdown("#### Mathematical Verification: NumPy 2D FFT vs OpenCV 2D DFT")
        ver_df = pd.DataFrame(
            [
                {
                    "Implementation": "NumPy np.fft.fft2",
                    "Execution Time (ms)": round(cmp_res["fft_time_ms"], 2),
                    "Max |ΔMagnitude|": f"{cmp_res['max_abs_diff']:.4e}",
                    "Relative L2 Error": f"{cmp_res['relative_l2_error']:.4e}",
                    "Reconstruction PSNR": f"{calculate_psnr(fft_res['gray'], reconstruct_from_fft(fft_res['fft_shifted'])):.2f} dB",
                },
                {
                    "Implementation": "OpenCV cv2.dft",
                    "Execution Time (ms)": round(cmp_res["dft_time_ms"], 2),
                    "Max |ΔMagnitude|": "Reference",
                    "Relative L2 Error": "Reference",
                    "Reconstruction PSNR": f"{calculate_psnr(dft_res['gray'], dft_res['reconstructed']):.2f} dB",
                },
            ]
        )
        st.dataframe(ver_df, width="stretch", hide_index=True)
        st.success(
            "Both 2D DFT implementations agree up to floating-point precision (float32 OpenCV vs float64 NumPy), "
            "and their inverse transforms faithfully reconstruct the spatial image."
        )

    with tab_phase:
        mag_only = reconstruct_magnitude_only(fft_res["fft_shifted"])
        phase_only = reconstruct_phase_only(fft_res["fft_shifted"])
        fig_mp = plot_image_grid(
            [
                (fft_res["gray"], "Original Grayscale", "gray"),
                (mag_only, "Magnitude-Only (Phase = 0)", "gray"),
                (phase_only, "Phase-Only (|F| = 1)", "gray"),
            ],
            cols=3,
            figsize_per_col=4.3,
            figsize_per_row=3.9,
            suptitle="Why Phase Matters More Than Magnitude for Structure",
        )
        render_matplotlib(fig_mp, dl_name="phase_vs_magnitude.png", dl_key="dl_phase_mag")
        st.info(
            "**Classic DIP Insight:** Magnitude encodes *how much* of each frequency is present, "
            "whereas **Phase** encodes *where* edges and objects are located in space."
        )

        st.markdown("#### Interactive Frequency Ring Reconstructor")
        rows, cols = fft_res["gray"].shape
        max_r = int(np.sqrt((rows / 2) ** 2 + (cols / 2) ** 2))
        r_inner, r_outer = st.slider(
            "Select Radial Frequency Band [D_inner, D_outer] (pixels from center)",
            0, max_r, (0, max(15, max_r // 6)),
        )
        ring_mask, ring_img = reconstruct_frequency_band(fft_res["fft_shifted"], r_inner, r_outer)
        fig_ring = plot_image_grid(
            [
                (ring_mask, f"Selected Frequency Ring ({r_inner}–{r_outer} px)", "viridis"),
                (ring_img, "Spatial Contribution of Selected Band", "gray"),
            ],
            cols=2,
            figsize_per_col=4.8,
            figsize_per_row=4.0,
        )
        render_matplotlib(fig_ring, dl_name="frequency_band_reconstruction.png", dl_key="dl_ring")

    with tab_3d:
        c_3d, c_rad = st.columns([1.15, 0.85])
        with c_3d:
            fig_3d = plot_3d_spectrum_surface(fft_res["log_magnitude"], max_dim=88)
            render_matplotlib(fig_3d, dl_name="fft_3d_surface.png", dl_key="dl_fft_3d")
        with c_rad:
            fig_rad = plot_radial_power_spectrum(fft_res["radial_radii"], fft_res["radial_profile"])
            render_matplotlib(fig_rad, dl_name="radial_power_spectrum.png", dl_key="dl_fft_rad")
            st.markdown(
                f"""
                <div class="info-card">
                    <h4>Spectral Summary</h4>
                    <p>
                        <strong>Spectral Centroid:</strong> {fft_res['spectral_centroid']:.2f} px<br/>
                        <strong>Dominant Non-DC Peak:</strong> radius {fft_res['dominant_radius']:.1f} px
                        at coordinate <code>{fft_res['dominant_peak_rc']}</code><br/>
                        <strong>DC Coefficient:</strong> {fft_res['dc_raw']:,.1f}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_inspect:
        rows, cols = fft_res["gray"].shape
        c1, c2 = st.columns(2)
        sel_r = c1.slider("Spectrum Row (y)", 0, rows - 1, rows // 2)
        sel_c = c2.slider("Spectrum Column (x)", 0, cols - 1, cols // 2)
        info = inspect_frequency_point(fft_res["fft_shifted"], sel_r, sel_c)

        fig_pt, ax = plt.subplots(figsize=(6.0, 4.6))
        fig_pt.patch.set_facecolor("#0b1026")
        ax.imshow(fft_res["log_magnitude"], cmap="magma")
        ax.scatter([info["col"]], [info["row"]], s=140, facecolors="none", edgecolors="#38bdf8", linewidths=2.2)
        ax.axhline(info["row"], color="#38bdf8", alpha=0.35, linestyle="--", linewidth=0.9)
        ax.axvline(info["col"], color="#38bdf8", alpha=0.35, linestyle="--", linewidth=0.9)
        ax.set_title(f"Selected Frequency (u={info['u']}, v={info['v']})", color="#e2e8f0", fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

        ci1, ci2 = st.columns([1.05, 0.95])
        with ci1:
            render_matplotlib(fig_pt)
        with ci2:
            st.markdown(
                f"""
                <div class="info-card">
                    <h4>Inspected Coefficient F({info['u']}, {info['v']})</h4>
                    <ul>
                        <li><strong>Band:</strong> {info['band']}</li>
                        <li><strong>Radial Distance D(u, v):</strong> {info['radius']} px ({info['normalized_freq']*100:.1f}% of max)</li>
                        <li><strong>Real Part:</strong> <code>{info['real']:,.3f}</code></li>
                        <li><strong>Imaginary Part:</strong> <code>{info['imaginary']:,.3f}</code></li>
                        <li><strong>Magnitude |F|:</strong> <code>{info['magnitude']:,.3f}</code></li>
                        <li><strong>Log Magnitude:</strong> <code>{info['log_magnitude']:.4f}</code></li>
                        <li><strong>Phase Angle ∠F:</strong> <code>{info['phase_deg']:.2f}°</code> ({info['phase_rad']:.4f} rad)</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ===========================================================================
# PAGE 5: MODULE 4 — FREQUENCY-DOMAIN FILTERING
# ===========================================================================
def page_filters() -> None:
    page_header(
        "Module 4 — Frequency-Domain Filtering",
        "Design interactive Low-Pass, High-Pass, and Band-Pass frequency masks, inspect the filtered spectrum, and compare Ideal vs. Butterworth vs. Gaussian responses.",
    )
    img, _ = get_active_image()
    h, w = img.shape[:2]
    max_cutoff = max(40, int(min(h, w) * 0.65))

    ctrl1, ctrl2, ctrl3 = st.columns([1.3, 1.0, 0.85])
    with ctrl1:
        filter_name = st.selectbox("Select Frequency Filter", FILTER_LIST, index=2)
    with ctrl2:
        if filter_name == "Band-Pass Filter":
            low_c, high_c = st.slider(
                "Pass-Band Cutoff Range [D_low, D_high]",
                2, max_cutoff, (12, max(24, max_cutoff // 2)),
            )
            cutoff = float(low_c)
            high_cutoff = float(high_c)
        else:
            cutoff = float(
                st.slider("Cutoff Frequency D₀ (pixels)", 2, max_cutoff, min(42, max_cutoff // 2))
            )
            high_cutoff = cutoff + 30.0
    with ctrl3:
        preserve_color = st.checkbox("Process in RGB Color", value=False)
        rescale_hp = st.checkbox("Contrast-stretch HP/BP output", value=True)

    order = 2
    bp_subtype = "gaussian"
    if "Butterworth" in filter_name:
        order = st.slider("Butterworth Filter Order (n)", 1, 10, 2)
    elif filter_name == "Band-Pass Filter":
        ca, cb = st.columns(2)
        bp_subtype = ca.selectbox("Band-Pass Envelope", ["gaussian", "butterworth", "ideal"])
        if bp_subtype == "butterworth":
            order = cb.slider("Butterworth Order (n)", 1, 8, 2)

    with st.spinner(f"Applying {filter_name}..."):
        result = apply_frequency_filter(
            img,
            filter_name=filter_name,
            cutoff=cutoff,
            high_cutoff=high_cutoff,
            order=order,
            bandpass_subtype=bp_subtype,
            preserve_color=preserve_color,
            rescale_highpass=rescale_hp,
        )

    # 4-panel required pipeline
    fig_pipe = plot_filter_pipeline(
        result["original"],
        result["mask"],
        result["filtered_spectrum_log"],
        result["reconstructed"],
        filter_name,
        result["cutoff_label"],
    )
    render_matplotlib(fig_pipe, dl_name=f"filter_pipeline_{filter_name.lower().replace(' ', '_')}.png", dl_key="dl_flt_pipe")

    # Metrics
    mse = calculate_mse(result["original"], result["reconstructed"])
    psnr = calculate_psnr(result["original"], result["reconstructed"])
    ssim_v = calculate_ssim(result["original"], result["reconstructed"])
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_card("Energy Retained", f"{result['energy_retained_pct']:.2f}%", "Parseval share"), unsafe_allow_html=True)
    k2.markdown(kpi_card("PSNR", "∞" if not np.isfinite(psnr) else f"{psnr:.2f} dB", f"MSE: {mse:.2f}"), unsafe_allow_html=True)
    k3.markdown(kpi_card("SSIM", f"{ssim_v:.4f}", "Structural similarity"), unsafe_allow_html=True)
    k4.markdown(kpi_card("Time", f"{result['processing_time_ms']:.2f} ms", result["cutoff_label"]), unsafe_allow_html=True)

    # Explanation + Transfer Curve Comparison
    col_exp, col_cur = st.columns([1.0, 1.15], gap="large")
    with col_exp:
        info = result["info"]
        st.markdown(
            f"""
            <div class="info-card">
                <h4>📘 {filter_name} — Effect &amp; Intuition</h4>
                <p>{info['effect']}</p>
                <p style="margin-bottom:0;"><strong>Best Use Case:</strong> {info['use_case']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(info["formula"])

    with col_cur:
        mode = "bandpass" if filter_name == "Band-Pass Filter" else ("highpass" if "High-Pass" in filter_name else "lowpass")
        dists, curves = compute_radial_transfer_curves(
            max_cutoff, cutoff=cutoff, high_cutoff=high_cutoff, order=order, mode=mode
        )
        fig_tf = plot_filter_transfer_comparison(dists, curves, cutoff=cutoff)
        render_matplotlib(fig_tf, dl_name="filter_transfer_curves.png", dl_key="dl_tf_curves")

    download_image_controls(result["reconstructed"], f"filtered_{filter_name.lower().replace(' ', '_')}", "flt_dl")


# ===========================================================================
# PAGE 6: MODULE 5 — IMAGE ENHANCEMENT
# ===========================================================================
def page_enhancement() -> None:
    page_header(
        "Module 5 — Image Enhancement",
        "Test noise removal, smoothing, sharpening, contrast improvement, histogram equalization, and edge enhancement — with optional synthetic noise injection.",
    )
    img, _ = get_active_image()

    with st.expander("Optional: Inject Synthetic Noise to Test Denoising Performance", expanded=False):
        inject = st.checkbox("Add noise before enhancement", value=False)
        nc1, nc2 = st.columns(2)
        noise_type = nc1.selectbox("Noise Type", ["gaussian", "salt_pepper"])
        noise_amt = nc2.slider("Noise Amount", 0.01, 0.25, 0.05, 0.01)

    working = add_synthetic_noise(img, noise_type=noise_type, amount=noise_amt) if inject else img

    mode = st.selectbox(
        "Enhancement Task",
        [
            "Noise Removal (Denoising)",
            "Smoothing",
            "Sharpening",
            "Contrast Improvement",
            "Histogram Equalization",
            "Edge Enhancement",
        ],
    )

    t0 = time.perf_counter()
    if mode == "Noise Removal (Denoising)":
        c1, c2 = st.columns(2)
        method = c1.selectbox("Denoising Algorithm", ["nlm", "bilateral", "median", "gaussian"])
        strength = c2.slider("Filter Strength", 2, 25, 10)
        enhanced = remove_noise(working, method=method, strength=strength)
    elif mode == "Smoothing":
        c1, c2 = st.columns(2)
        method = c1.selectbox("Smoothing Filter", ["gaussian", "box", "bilateral"])
        k = c2.slider("Kernel Size (odd)", 3, 21, 7, 2)
        enhanced = smooth_image(working, kernel_size=k, method=method)
    elif mode == "Sharpening":
        c1, c2 = st.columns(2)
        method = c1.selectbox("Sharpening Method", ["unsharp", "laplacian"])
        s = c2.slider("Sharpening Strength", 0.2, 3.5, 1.5, 0.1)
        enhanced = sharpen_enhancement(working, strength=s, method=method)
    elif mode == "Contrast Improvement":
        c1, c2 = st.columns(2)
        method = c1.selectbox("Method", ["clahe", "gamma", "stretch"])
        if method == "gamma":
            p = c2.slider("Gamma (γ)", 0.3, 3.0, 1.35, 0.05)
        elif method == "stretch":
            p = c2.slider("Percentile Clip (%)", 0.5, 10.0, 2.0, 0.5)
        else:
            p = c2.slider("CLAHE Clip Limit", 0.5, 8.0, 2.5, 0.1)
        enhanced = improve_contrast(working, method=method, param=p)
    elif mode == "Histogram Equalization":
        adaptive = st.checkbox("Use Adaptive Equalization (CLAHE)", value=False)
        clip = st.slider("CLAHE Clip Limit", 0.5, 8.0, 2.5, 0.1) if adaptive else 2.0
        enhanced = equalize_histogram(working, adaptive=adaptive, clip_limit=clip)
    else:
        c1, c2 = st.columns(2)
        method = c1.selectbox("Edge Method", ["sobel_overlay", "high_boost"])
        s = c2.slider("Edge Strength", 0.2, 3.0, 1.2, 0.1)
        enhanced = enhance_edges(working, strength=s, method=method)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Visual comparison
    cols = st.columns(3 if inject else 2)
    if inject:
        cols[0].image(img, caption="Clean Original", width="stretch")
        cols[1].image(working, caption=f"Noisy Input ({noise_type})", width="stretch")
        cols[2].image(enhanced, caption=f"Enhanced ({mode})", width="stretch")
    else:
        cols[0].image(img, caption="Original Image", width="stretch")
        cols[1].image(enhanced, caption=f"Enhanced ({mode})", width="stretch")

    # Metrics vs clean original
    mse_e = calculate_mse(img, enhanced)
    psnr_e = calculate_psnr(img, enhanced)
    ssim_e = calculate_ssim(img, enhanced)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_card("PSNR vs Clean", "∞" if not np.isfinite(psnr_e) else f"{psnr_e:.2f} dB"), unsafe_allow_html=True)
    k2.markdown(kpi_card("MSE", f"{mse_e:.2f}"), unsafe_allow_html=True)
    k3.markdown(kpi_card("SSIM", f"{ssim_e:.4f}"), unsafe_allow_html=True)
    k4.markdown(kpi_card("Time", f"{elapsed_ms:.2f} ms"), unsafe_allow_html=True)

    if inject:
        noisy_psnr = calculate_psnr(img, working)
        delta = psnr_e - noisy_psnr
        st.success(f"Denoising change vs noisy input: PSNR {noisy_psnr:.2f} dB → **{psnr_e:.2f} dB** ({delta:+.2f} dB).")

    download_image_controls(enhanced, f"enhanced_{mode.lower().split()[0]}", "enh_dl")


# ===========================================================================
# PAGE 7: MODULE 6 — SEGMENTATION & EDGE DETECTION
# ===========================================================================
def page_segmentation() -> None:
    page_header(
        "Module 6 — Image Segmentation & Edge Detection",
        "Compare thresholding algorithms, Canny & Sobel edge detectors, and morphological transformations side by side.",
    )
    img, _ = get_active_image()
    gray = ensure_grayscale(img)

    t_thresh, t_edge, t_morph, t_all = st.tabs(
        ["Thresholding", "Edge Detection (Canny & Sobel)", "Morphological Operations", "All-in-One Comparison"]
    )

    with t_thresh:
        c1, c2, c3 = st.columns(3)
        b_thresh = c1.slider("Binary Threshold", 0, 255, 127)
        a_block = c2.slider("Adaptive Block Size (odd)", 3, 51, 15, 2)
        a_c = c3.slider("Adaptive Constant C", -15, 20, 4)
        inv = st.checkbox("Invert Threshold Masks", value=False)
        bin_mask = binary_threshold(gray, threshold=b_thresh, inverse=inv)
        adapt_mask = adaptive_threshold(gray, method="gaussian", block_size=a_block, c=a_c, inverse=inv)
        otsu_mask, otsu_val = otsu_threshold(gray, blur_before=True, inverse=inv)

        fig_th = plot_image_grid(
            [
                (gray, "Grayscale Input", "gray"),
                (bin_mask, f"Binary Threshold (T={b_thresh})", "gray"),
                (adapt_mask, f"Adaptive Gaussian (B={a_block}, C={a_c})", "gray"),
                (otsu_mask, f"Otsu Auto Threshold (T*={otsu_val:.1f})", "gray"),
            ],
            cols=2,
            figsize_per_col=4.8,
            figsize_per_row=3.9,
        )
        render_matplotlib(fig_th, dl_name="segmentation_thresholding.png", dl_key="dl_seg_th")
        download_image_controls(otsu_mask, "otsu_segmentation", "seg_otsu")

    with t_edge:
        ec1, ec2, ec3 = st.columns(3)
        canny_lo = ec1.slider("Canny Low Threshold", 0, 250, 70)
        canny_hi = ec2.slider("Canny High Threshold", 10, 300, 160)
        sobel_k = ec3.selectbox("Sobel Kernel Size", [3, 5, 7], index=0)

        canny = canny_edge_detection(gray, low_threshold=canny_lo, high_threshold=canny_hi)
        sob_mag, sob_x, sob_y = sobel_edge_detection(gray, ksize=sobel_k)

        fig_ed = plot_image_grid(
            [
                (gray, "Grayscale Input", "gray"),
                (canny, f"Canny Edges ({canny_lo}–{canny_hi})", "gray"),
                (sob_mag, f"Sobel Magnitude (k={sobel_k})", "magma"),
                (sob_x, "Sobel Horizontal Gradient |Gx|", "gray"),
                (sob_y, "Sobel Vertical Gradient |Gy|", "gray"),
            ],
            cols=3,
            figsize_per_col=4.2,
            figsize_per_row=3.6,
        )
        render_matplotlib(fig_ed, dl_name="edge_detection_comparison.png", dl_key="dl_seg_ed")
        download_image_controls(canny, "canny_edges", "seg_canny")

    with t_morph:
        mc1, mc2, mc3 = st.columns(3)
        k_size = mc1.slider("Structuring Element Size", 3, 21, 5, 2)
        se_shape = mc2.selectbox("Element Shape", ["rect", "ellipse", "cross"])
        iters = mc3.slider("Iterations", 1, 6, 1)

        base_mask, otsu_t = otsu_threshold(gray, blur_before=True)
        eroded = morphological_operation(base_mask, "erosion", k_size, se_shape, iters)
        dilated = morphological_operation(base_mask, "dilation", k_size, se_shape, iters)
        opened = morphological_operation(base_mask, "opening", k_size, se_shape, iters)
        closed = morphological_operation(base_mask, "closing", k_size, se_shape, iters)

        fig_mo = plot_image_grid(
            [
                (base_mask, f"Base Otsu Mask (T*={otsu_t:.0f})", "gray"),
                (eroded, f"Erosion ({k_size}×{k_size})", "gray"),
                (dilated, f"Dilation ({k_size}×{k_size})", "gray"),
                (opened, "Opening (Erode → Dilate)", "gray"),
                (closed, "Closing (Dilate → Erode)", "gray"),
            ],
            cols=3,
            figsize_per_col=4.2,
            figsize_per_row=3.6,
        )
        render_matplotlib(fig_mo, dl_name="morphological_operations.png", dl_key="dl_seg_mo")
        download_image_controls(opened, "morph_opening", "seg_mo")

    with t_all:
        b_m = binary_threshold(gray, 127)
        a_m = adaptive_threshold(gray, block_size=15, c=4)
        o_m, _ = otsu_threshold(gray)
        c_m = canny_edge_detection(gray, 70, 160)
        s_m, _, _ = sobel_edge_detection(gray, 3)
        e_m = morphological_operation(o_m, "erosion", 5)
        d_m = morphological_operation(o_m, "dilation", 5)
        op_m = morphological_operation(o_m, "opening", 5)
        cl_m = morphological_operation(o_m, "closing", 5)
        fig_all = plot_image_grid(
            [
                (b_m, "Binary Threshold", "gray"),
                (a_m, "Adaptive Threshold", "gray"),
                (o_m, "Otsu Threshold", "gray"),
                (c_m, "Canny Edges", "gray"),
                (s_m, "Sobel Edges", "magma"),
                (e_m, "Erosion", "gray"),
                (d_m, "Dilation", "gray"),
                (op_m, "Opening", "gray"),
                (cl_m, "Closing", "gray"),
            ],
            cols=3,
            figsize_per_col=4.0,
            figsize_per_row=3.3,
            suptitle="Complete Segmentation & Morphology Overview",
        )
        render_matplotlib(fig_all, dl_name="all_segmentation_grid.png", dl_key="dl_seg_all")


# ===========================================================================
# PAGE 8: MODULE 7 — FEATURE EXTRACTION
# ===========================================================================
def page_features() -> None:
    page_header(
        "Module 7 — Feature Extraction",
        "Extract color histograms, statistical moments, GLCM texture properties, frequency-domain descriptors, and shape features into a downloadable CSV table.",
    )
    img, meta = get_active_image()

    c1, c2, c3 = st.columns(3)
    glcm_dist = c1.slider("GLCM Pixel Distance", 1, 8, 1)
    glcm_levels = c2.selectbox("GLCM Quantization Levels", [16, 32, 64], index=1)
    min_area = c3.slider("Min Contour Area (px)", 20, 1000, 80, 10)

    with st.spinner("Extracting intensity, GLCM texture, spectral, and shape features..."):
        feat_df, extra = extract_all_features(
            img, glcm_distance=glcm_dist, glcm_levels=glcm_levels, min_region_area=min_area
        )

    glcm_p = extra["glcm_props"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_card("Contrast", f"{glcm_p['contrast']:.3f}", "GLCM"), unsafe_allow_html=True)
    k2.markdown(kpi_card("Homogeneity", f"{glcm_p['homogeneity']:.3f}", "GLCM"), unsafe_allow_html=True)
    k3.markdown(kpi_card("Energy", f"{glcm_p['energy']:.3f}", "GLCM"), unsafe_allow_html=True)
    k4.markdown(kpi_card("Correlation", f"{glcm_p['correlation']:.3f}", "GLCM"), unsafe_allow_html=True)
    k5.markdown(kpi_card("Mean / Std", f"{extra['intensity']['gray_mean']:.1f} / {extra['intensity']['gray_std']:.1f}", "Intensity"), unsafe_allow_html=True)

    v1, v2, v3 = st.columns([1.2, 0.9, 0.9])
    with v1:
        render_matplotlib(plot_rgb_histogram(img, "Colour Histogram"), dl_name="feature_color_histogram.png", dl_key="dl_feat_h")
    with v2:
        render_matplotlib(plot_glcm_heatmap(extra["glcm_matrix"], f"GLCM Matrix ({glcm_levels} levels, d={glcm_dist})"), dl_name="glcm_heatmap.png", dl_key="dl_feat_g")
    with v3:
        st.image(extra["contour_overlay"], caption=f"Detected Contours ({int(extra['shape_stats']['region_count'])} regions)", width="stretch")

    st.markdown("#### GLCM Texture Properties by Orientation")
    st.dataframe(extra["glcm_angle_df"], width="stretch", hide_index=True)

    st.markdown("#### Complete Extracted Feature Table (Pandas DataFrame)")
    category_filter = st.multiselect(
        "Filter by Category",
        options=sorted(feat_df["Category"].unique().tolist()),
        default=sorted(feat_df["Category"].unique().tolist()),
    )
    filtered_df = feat_df[feat_df["Category"].isin(category_filter)]
    st.dataframe(filtered_df, width="stretch", hide_index=True, height=390)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Export Features as CSV",
        data=csv_bytes,
        file_name=f"features_{os.path.splitext(meta['filename'])[0]}.csv",
        mime="text/csv",
    )


# ===========================================================================
# PAGE 9: MODULE 8 — IMAGE COMPRESSION (8×8 DCT)
# ===========================================================================
def page_compression() -> None:
    page_header(
        "Module 8 — Block-Based 8×8 DCT Image Compression",
        "Genuine JPEG-style 8×8 Discrete Cosine Transform compression with adjustable quantization quality, zig-zag + zlib bitstream coding, and rate-distortion analysis.",
    )
    img, meta = get_active_image()

    c1, c2 = st.columns([1.4, 0.8])
    quality = c1.slider("Compression Quality Factor (1 = highest compression, 100 = highest fidelity)", 1, 100, 45)
    mode = c2.selectbox("Compression Mode", ["color", "grayscale"])

    with st.spinner("Running 8×8 DCT transform, quantization, entropy coding & reconstruction..."):
        res = dct_compress_8x8(img, quality=quality, mode=mode)

    # Metrics Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_card("Original Size", format_bytes(res["original_raw_bytes"]), f"PNG: {format_bytes(res['original_png_bytes'])}"), unsafe_allow_html=True)
    k2.markdown(kpi_card("DCT Encoded Size", format_bytes(res["compressed_bytes"]), f"JPEG ref: {format_bytes(res['jpeg_bytes'])}"), unsafe_allow_html=True)
    k3.markdown(kpi_card("Compression Ratio", f"{res['compression_ratio']:.2f}:1", f"Saved {res['space_saving_pct']:.1f}%"), unsafe_allow_html=True)
    k4.markdown(kpi_card("PSNR / MSE", "∞" if not np.isfinite(res["psnr"]) else f"{res['psnr']:.2f} dB", f"MSE: {res['mse']:.2f}"), unsafe_allow_html=True)
    k5.markdown(kpi_card("SSIM / Zero Coeffs", f"{res['ssim']:.4f}", f"{res['zero_coeff_pct']:.1f}% zeros"), unsafe_allow_html=True)

    # Visual Comparison Panel
    fig_cmp = plot_image_grid(
        [
            (res["original"], "Original Image", "gray" if mode == "grayscale" else None),
            (res["reconstructed"], f"8×8 DCT Reconstructed (Q={quality})", "gray" if mode == "grayscale" else None),
            (res["error_map"], "Amplified Residual Error (×6)", "inferno"),
        ],
        cols=3,
        figsize_per_col=4.3,
        figsize_per_row=3.9,
        suptitle=f"8×8 DCT Compression Comparison — {res['compression_ratio']:.2f}:1 Ratio",
    )
    render_matplotlib(fig_cmp, dl_name=f"dct_compression_Q{quality}.png", dl_key="dl_comp_vis")

    download_image_controls(res["reconstructed"], f"dct_compressed_Q{quality}", "comp_img")

    # Rate-Distortion Curve
    st.markdown("#### Rate–Distortion Analysis (Quality Sweep)")
    if st.checkbox("Compute live sweep across Q = [10, 20, 35, 50, 70, 85, 95]", value=True):
        with st.spinner("Running quality sweep..."):
            sweep_df = sweep_compression_qualities(img, mode=mode)
        render_matplotlib(plot_compression_curve(sweep_df), dl_name="dct_rate_distortion_curve.png", dl_key="dl_comp_rd")
        st.dataframe(sweep_df, width="stretch", hide_index=True)

    with st.expander("Inspect Sample 8×8 Block DCT, Quantization Matrix & Quantized Coefficients"):
        b1, b2, b3 = st.columns(3)
        with b1:
            st.caption(f"Scaled Quantization Matrix (Q={quality})")
            st.dataframe(pd.DataFrame(res["quant_matrix"].astype(int)), height=295)
        with b2:
            st.caption("Sample 8×8 DCT Coefficients")
            st.dataframe(pd.DataFrame(np.round(res["sample_dct_block"], 1)), height=295)
        with b3:
            st.caption("Quantized Coefficients (note zeros!)")
            st.dataframe(pd.DataFrame(res["sample_quant_block"]), height=295)


# ===========================================================================
# PAGE 10: PERFORMANCE EVALUATION DASHBOARD
# ===========================================================================
def page_evaluation() -> None:
    page_header(
        "Performance Evaluation Dashboard",
        "Benchmark frequency filters, spatial enhancement methods, and 8×8 DCT compression on your active image using MSE, PSNR, SSIM, compression ratio, and execution time.",
    )
    img, meta = get_active_image()

    c1, c2, c3 = st.columns(3)
    cutoff = c1.slider("Benchmark Filter Cutoff D₀", 10, max(60, min(img.shape[:2]) // 2), 38)
    dct_q = c2.slider("Benchmark DCT Quality", 10, 95, 50)
    run_btn = c3.button("▶ Run Full Benchmark", width="stretch")

    cache_tag = f"{image_cache_key(meta)}_{cutoff}_{dct_q}"
    if run_btn or st.session_state.get("bench_tag") != cache_tag:
        prog = st.progress(0, text="Benchmarking frequency filters, enhancement, and compression...")
        prog.progress(25, text="Executing frequency-domain and spatial algorithms...")
        bench_df = benchmark_all_algorithms(img, cutoff=cutoff, dct_quality=dct_q)
        prog.progress(75, text="Computing spectral & compression summaries...")
        fft_sum = cached_fft_analysis(image_cache_key(meta), img)
        dct_sum = dct_compress_8x8(img, quality=dct_q, mode="grayscale")
        prog.progress(100, text="Evaluation complete!")
        time.sleep(0.15)
        prog.empty()

        st.session_state["bench_df"] = bench_df
        st.session_state["bench_tag"] = cache_tag
        st.session_state["bench_fft"] = fft_sum
        st.session_state["bench_dct"] = dct_sum

    bench_df: pd.DataFrame = st.session_state["bench_df"]
    dct_sum = st.session_state["bench_dct"]
    fft_sum = st.session_state["bench_fft"]

    # Summary KPIs
    best_row = bench_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["PSNR (dB)"]).sort_values("PSNR (dB)", ascending=False).iloc[0]
    fastest_row = bench_df.sort_values("Processing Time (ms)", ascending=True).iloc[0]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_card("Algorithms Tested", str(len(bench_df)), "Live measured"), unsafe_allow_html=True)
    k2.markdown(kpi_card("Highest PSNR", f"{best_row['PSNR (dB)']:.2f} dB", best_row["Algorithm"][:24]), unsafe_allow_html=True)
    k3.markdown(kpi_card("Fastest Algorithm", f"{fastest_row['Processing Time (ms)']:.1f} ms", fastest_row["Algorithm"][:24]), unsafe_allow_html=True)
    k4.markdown(kpi_card("DCT Ratio", f"{dct_sum['compression_ratio']:.2f}:1", f"Q={dct_q}"), unsafe_allow_html=True)
    k5.markdown(kpi_card("Image Dimensions", f"{meta['width']}×{meta['height']}", meta["format"]), unsafe_allow_html=True)

    # Table
    st.markdown("#### Quantitative Comparison Table")
    display_df = bench_df.copy()
    display_df["PSNR (dB)"] = display_df["PSNR (dB)"].apply(lambda v: "∞" if not np.isfinite(v) else f"{v:.2f}")
    st.dataframe(display_df, width="stretch", hide_index=True)

    # Visual Charts
    g1, g2 = st.columns(2)
    with g1:
        render_matplotlib(
            plot_metric_bar(
                bench_df["Algorithm"].tolist(),
                bench_df["PSNR (dB)"].tolist(),
                "PSNR Comparison (higher = closer to original)",
                "PSNR (dB)",
                color="#38bdf8",
            ),
            dl_name="eval_psnr_comparison.png",
            dl_key="dl_eval_psnr",
        )
    with g2:
        render_matplotlib(
            plot_metric_bar(
                bench_df["Algorithm"].tolist(),
                bench_df["SSIM"].tolist(),
                "SSIM Structural Similarity Comparison (max 1.0)",
                "SSIM",
                color="#a78bfa",
            ),
            dl_name="eval_ssim_comparison.png",
            dl_key="dl_eval_ssim",
        )

    g3, g4 = st.columns(2)
    with g3:
        render_matplotlib(
            plot_metric_bar(
                bench_df["Algorithm"].tolist(),
                bench_df["MSE"].tolist(),
                "Mean Squared Error (lower = less distortion)",
                "MSE",
                color="#f472b6",
            ),
            dl_name="eval_mse_comparison.png",
            dl_key="dl_eval_mse",
        )
    with g4:
        render_matplotlib(
            plot_metric_bar(
                bench_df["Algorithm"].tolist(),
                bench_df["Processing Time (ms)"].tolist(),
                "Processing Time Comparison (ms)",
                "Milliseconds (ms)",
                color="#34d399",
            ),
            dl_name="eval_time_comparison.png",
            dl_key="dl_eval_time",
        )

    # Export Reports
    st.markdown("#### Export Evaluation Results")
    e1, e2 = st.columns(2)
    report_txt = build_evaluation_report(meta, display_df, fft_sum, dct_sum)
    e1.download_button(
        "⬇ Download Evaluation Report (.txt)",
        data=report_txt.encode("utf-8"),
        file_name=f"evaluation_report_{os.path.splitext(meta['filename'])[0]}.txt",
        mime="text/plain",
        width="stretch",
    )
    e2.download_button(
        "⬇ Download Benchmark Table (.csv)",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name=f"benchmark_{os.path.splitext(meta['filename'])[0]}.csv",
        mime="text/csv",
        width="stretch",
    )


# ===========================================================================
# PAGE 11: ABOUT PROJECT
# ===========================================================================
def page_about() -> None:
    page_header(
        "About Project",
        "Academic metadata, methodology, algorithms, applications, and limitations.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card("Project Title", "Image Frequency", "Analysis System"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Course Code", "DSC4019", "Academic Curriculum"), unsafe_allow_html=True)
    c3.markdown(kpi_card("Course Name", "DIP", "Digital Image Processing"), unsafe_allow_html=True)
    c4.markdown(kpi_card("Project Type", "Mini Project", "Interactive Web App"), unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            """
            <div class="info-card">
                <h4>🎯 Objectives</h4>
                <ul>
                    <li>Demonstrate real 2D DFT / FFT spectral decomposition and inverse reconstruction.</li>
                    <li>Compare Ideal, Butterworth, and Gaussian frequency masks interactively.</li>
                    <li>Unify spatial enhancement, segmentation, morphology, GLCM texture, and 8×8 DCT compression into one cohesive dashboard.</li>
                    <li>Quantify every transformation using MSE, PSNR, SSIM, compression ratio, and runtime.</li>
                </ul>
            </div>
            <div class="info-card">
                <h4>🔬 Methodology</h4>
                <ol>
                    <li><strong>Acquisition &amp; Validation:</strong> Decode and verify JPG/JPEG/PNG/BMP images into standardized RGB arrays.</li>
                    <li><strong>Spatial Preprocessing:</strong> Color-space conversion, equalization, denoising, and sharpening.</li>
                    <li><strong>Spectral Transform:</strong> Compute centered 2D FFT/DFT; inspect magnitude, phase, real, imaginary, and energy bands.</li>
                    <li><strong>Frequency Filtering &amp; Reconstruction:</strong> Multiply by transfer mask <em>H(u, v)</em> and invert via IFFT2.</li>
                    <li><strong>Analysis &amp; Compression:</strong> Extract statistical/GLCM/shape features and execute 8×8 block DCT coding.</li>
                    <li><strong>Benchmarking:</strong> Generate comparative metrics and downloadable reports.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="info-card">
                <h4>🌍 Real-World Applications</h4>
                <ul>
                    <li><strong>Medical Imaging:</strong> MRI/CT artifact removal, denoising, and contrast enhancement.</li>
                    <li><strong>Remote Sensing &amp; Satellite Vision:</strong> Periodic noise notch/band filtering and texture classification.</li>
                    <li><strong>Media Compression:</strong> JPEG/HEVC-style block DCT transform coding.</li>
                    <li><strong>Industrial Inspection:</strong> Defect/edge detection using Canny, Sobel, and high-pass filtering.</li>
                    <li><strong>Biometrics &amp; Forensics:</strong> Fingerprint ridge band-pass filtering and spectral tampering analysis.</li>
                </ul>
            </div>
            <div class="info-card">
                <h4>⚠️ Limitations</h4>
                <ul>
                    <li>Global 2D FFT assumes stationary frequencies and lacks spatial localization (unlike Wavelet/Gabor transforms).</li>
                    <li>Block-based 8×8 DCT can exhibit visible blocking artifacts at very low quality factors (Q &lt; 20).</li>
                    <li>Python loops over very large images (&gt;4K) increase DCT processing latency.</li>
                    <li>Uses lossless zlib entropy coding rather than custom Huffman tables inside a full `.jpg` bitstream.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
PAGE_DISPATCH = {
    PAGES[0]: page_home,
    PAGES[1]: page_upload,
    PAGES[2]: page_preprocessing,
    PAGES[3]: page_fourier,
    PAGES[4]: page_filters,
    PAGES[5]: page_enhancement,
    PAGES[6]: page_segmentation,
    PAGES[7]: page_features,
    PAGES[8]: page_compression,
    PAGES[9]: page_evaluation,
    PAGES[10]: page_about,
}

PAGE_DISPATCH[selected_page]()
