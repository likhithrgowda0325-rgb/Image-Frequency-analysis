"""
Matplotlib visualization builders styled with a cohesive dark navy & purple theme.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

# Dark navy & purple palette matching the Streamlit UI
BG_DARK = "#0b1026"
AX_DARK = "#121936"
TEXT_PRIMARY = "#e2e8f0"
TEXT_MUTED = "#94a3b8"
ACCENT_PURPLE = "#8b5cf6"
ACCENT_VIOLET = "#c084fc"
ACCENT_CYAN = "#38bdf8"
ACCENT_PINK = "#f472b6"
ACCENT_GREEN = "#34d399"
ACCENT_AMBER = "#fbbf24"
GRID_COLOR = "#243056"


def _apply_dark_style(fig: plt.Figure, axes: Sequence[plt.Axes]) -> None:
    fig.patch.set_facecolor(BG_DARK)
    for ax in axes:
        ax.set_facecolor(AX_DARK)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
        ax.xaxis.label.set_color(TEXT_PRIMARY)
        ax.yaxis.label.set_color(TEXT_PRIMARY)
        ax.title.set_color(TEXT_PRIMARY)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COLOR)


def _flatten_axes(axes) -> List[plt.Axes]:
    if isinstance(axes, np.ndarray):
        return list(axes.ravel())
    if isinstance(axes, (list, tuple)):
        return list(axes)
    return [axes]


def plot_image_grid(
    items: Sequence[Tuple[np.ndarray, str, Optional[str]]],
    cols: int = 2,
    figsize_per_col: float = 4.6,
    figsize_per_row: float = 4.0,
    suptitle: Optional[str] = None,
) -> plt.Figure:
    """
    Plot a grid of images with titles and optional colormaps.
    Each item is (image, title, cmap_or_None).
    """
    n = len(items)
    cols = max(1, min(cols, n))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(cols * figsize_per_col, rows * figsize_per_row), squeeze=False
    )
    ax_list = _flatten_axes(axes)
    _apply_dark_style(fig, ax_list)

    for idx, ax in enumerate(ax_list):
        if idx < n:
            img, title, cmap = items[idx]
            if img.ndim == 2:
                ax.imshow(img, cmap=cmap or "gray")
            else:
                ax.imshow(img)
            ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle, color=TEXT_PRIMARY, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_rgb_histogram(image_rgb: np.ndarray, title: str = "RGB Colour Histogram") -> plt.Figure:
    """Plot R, G, B channel intensity histograms on a styled dark figure."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    _apply_dark_style(fig, [ax])

    if image_rgb.ndim == 2:
        hist = cv2.calcHist([image_rgb], [0], None, [256], [0, 256]).ravel()
        ax.plot(hist, color=ACCENT_CYAN, linewidth=1.8, label="Intensity")
        ax.fill_between(range(256), hist, color=ACCENT_CYAN, alpha=0.2)
    else:
        colors = [("#f87171", "Red"), ("#34d399", "Green"), ("#60a5fa", "Blue")]
        for ch, (color, label) in enumerate(colors):
            hist = cv2.calcHist([image_rgb], [ch], None, [256], [0, 256]).ravel()
            ax.plot(hist, color=color, linewidth=1.8, label=label)
            ax.fill_between(range(256), hist, color=color, alpha=0.14)

    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Pixel Intensity (0 – 255)")
    ax.set_ylabel("Pixel Count")
    ax.set_xlim(0, 255)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)
    legend = ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=9)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)
    fig.tight_layout()
    return fig


def plot_grayscale_histogram(gray: np.ndarray, title: str = "Intensity Distribution") -> plt.Figure:
    """Plot a grayscale histogram with mean marker."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    _apply_dark_style(fig, [ax])
    hist = cv2.calcHist([gray.astype(np.uint8)], [0], None, [256], [0, 256]).ravel()
    ax.bar(range(256), hist, color=ACCENT_PURPLE, alpha=0.75, width=1.0)
    mean_val = float(np.mean(gray))
    ax.axvline(mean_val, color=ACCENT_CYAN, linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.1f}")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, 255)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)
    legend = ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.5)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)
    fig.tight_layout()
    return fig


def plot_fft_overview(
    original_gray: np.ndarray,
    log_magnitude: np.ndarray,
    phase: np.ndarray,
    colormap: str = "magma",
) -> plt.Figure:
    """Side-by-side spatial image, log magnitude spectrum, and phase spectrum."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    _apply_dark_style(fig, axes)

    axes[0].imshow(original_gray, cmap="gray")
    axes[0].set_title("Spatial Domain (Grayscale)", fontsize=10.5, fontweight="bold", pad=8)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    im1 = axes[1].imshow(log_magnitude, cmap=colormap)
    axes[1].set_title("Log Magnitude Spectrum (FFT Shift)", fontsize=10.5, fontweight="bold", pad=8)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb1.ax.tick_params(colors=TEXT_MUTED, labelsize=7.5)

    im2 = axes[2].imshow(phase, cmap="twilight")
    axes[2].set_title("Phase Spectrum ∠F(u, v)", fontsize=10.5, fontweight="bold", pad=8)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cb2.ax.tick_params(colors=TEXT_MUTED, labelsize=7.5)

    fig.tight_layout()
    return fig


def plot_real_imag_components(
    real_part: np.ndarray, imag_part: np.ndarray
) -> plt.Figure:
    """Visualize symmetric log-scaled Real and Imaginary components of shifted FFT."""
    # Symmetric log scaling preserves sign while revealing wide dynamic range
    real_vis = np.sign(real_part) * np.log1p(np.abs(real_part))
    imag_vis = np.sign(imag_part) * np.log1p(np.abs(imag_part))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    _apply_dark_style(fig, axes)

    im0 = axes[0].imshow(real_vis, cmap="coolwarm")
    axes[0].set_title("Real Component Re[F(u, v)] (symlog)", fontsize=10.5, fontweight="bold", pad=8)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cb0.ax.tick_params(colors=TEXT_MUTED, labelsize=7.5)

    im1 = axes[1].imshow(imag_vis, cmap="PRGn")
    axes[1].set_title("Imaginary Component Im[F(u, v)] (symlog)", fontsize=10.5, fontweight="bold", pad=8)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb1.ax.tick_params(colors=TEXT_MUTED, labelsize=7.5)

    fig.tight_layout()
    return fig


def plot_3d_spectrum_surface(log_magnitude: np.ndarray, max_dim: int = 88) -> plt.Figure:
    """Render a 3D surface plot of the centered log-magnitude spectrum."""
    small = cv2.resize(
        log_magnitude.astype(np.float32), (max_dim, max_dim), interpolation=cv2.INTER_AREA
    )
    y, x = np.mgrid[0:max_dim, 0:max_dim]
    cx, cy = max_dim / 2.0, max_dim / 2.0

    fig = plt.figure(figsize=(8.0, 5.2))
    fig.patch.set_facecolor(BG_DARK)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG_DARK)

    surf = ax.plot_surface(
        x - cx, y - cy, small, cmap="plasma", linewidth=0, antialiased=True, alpha=0.95
    )
    ax.set_title("3D Log Magnitude Surface", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("u (freq)", color=TEXT_PRIMARY, labelpad=6)
    ax.set_ylabel("v (freq)", color=TEXT_PRIMARY, labelpad=6)
    ax.set_zlabel("log(1+|F|)", color=TEXT_PRIMARY, labelpad=6)
    ax.tick_params(colors=TEXT_MUTED, labelsize=7.5)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor(GRID_COLOR)
    cb = fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.08)
    cb.ax.tick_params(colors=TEXT_MUTED, labelsize=7.5)
    fig.tight_layout()
    return fig


def plot_radial_power_spectrum(radii: np.ndarray, profile: np.ndarray) -> plt.Figure:
    """Azimuthally averaged log power spectrum vs radial spatial frequency."""
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    _apply_dark_style(fig, [ax])
    y_log = np.log1p(np.maximum(profile, 0))
    ax.plot(radii, y_log, color=ACCENT_CYAN, linewidth=2.1, label="Radial Mean Power")
    ax.fill_between(radii, y_log, color=ACCENT_PURPLE, alpha=0.25)
    ax.set_title("Radial Spatial Frequency Energy Profile", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Radial Distance D(u, v) from DC Center (pixels)")
    ax.set_ylabel("log(1 + Mean Magnitude²)")
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)
    legend = ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.5)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)
    fig.tight_layout()
    return fig


def plot_energy_bands_bar(low_pct: float, mid_pct: float, high_pct: float) -> plt.Figure:
    """Bar chart showing energy distribution across low, mid, and high frequency bands."""
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    _apply_dark_style(fig, [ax])
    labels = ["Low Freq\n(Structure)", "Mid Freq\n(Textures)", "High Freq\n(Edges / Noise)"]
    values = [low_pct, mid_pct, high_pct]
    colors = [ACCENT_PURPLE, ACCENT_CYAN, ACCENT_PINK]
    bars = ax.bar(labels, values, color=colors, edgecolor=TEXT_PRIMARY, linewidth=0.5, width=0.56)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            color=TEXT_PRIMARY,
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(0, max(values) * 1.2 + 5)
    ax.set_ylabel("Energy Share (%)")
    ax.set_title("Parseval Frequency Energy Distribution", fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)
    fig.tight_layout()
    return fig


def plot_filter_pipeline(
    original: np.ndarray,
    mask: np.ndarray,
    filtered_log_mag: np.ndarray,
    reconstructed: np.ndarray,
    filter_name: str,
    cutoff_label: str,
) -> plt.Figure:
    """Four-panel frequency filtering pipeline: Original, Mask, Filtered Spectrum, Output."""
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.1))
    _apply_dark_style(fig, axes)

    panels = [
        (original, "1. Original Image", "gray" if original.ndim == 2 else None),
        (mask, f"2. Mask ({cutoff_label})", "viridis"),
        (filtered_log_mag, "3. Filtered Spectrum", "magma"),
        (reconstructed, "4. Reconstructed Image", "gray" if reconstructed.ndim == 2 else None),
    ]
    for ax, (img, title, cmap) in zip(axes, panels):
        if img.ndim == 2:
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"{filter_name} — Frequency Domain Pipeline", color=TEXT_PRIMARY, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_filter_transfer_comparison(
    distances: np.ndarray, curves: Dict[str, np.ndarray], cutoff: float
) -> plt.Figure:
    """Plot 1D radial transfer function H(D) comparing Ideal, Butterworth, and Gaussian."""
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    _apply_dark_style(fig, [ax])
    palette = [ACCENT_CYAN, ACCENT_VIOLET, ACCENT_PINK, ACCENT_GREEN, ACCENT_AMBER]
    for idx, (label, vals) in enumerate(curves.items()):
        ax.plot(distances, vals, linewidth=2.2, label=label, color=palette[idx % len(palette)])
    ax.axvline(cutoff, color="#cbd5e1", linestyle=":", linewidth=1.3, label=f"Cutoff D₀ = {cutoff:.0f}")
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel("Radial Distance D(u, v) from Center")
    ax.set_ylabel("Transfer Gain H(u, v)")
    ax.set_title("Filter Radial Frequency Response H(D)", fontsize=11, fontweight="bold", pad=8)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)
    legend = ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=8.5, loc="best")
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)
    fig.tight_layout()
    return fig


def plot_glcm_heatmap(glcm_matrix: np.ndarray, title: str = "GLCM Co-occurrence Matrix") -> plt.Figure:
    """Visualize a normalized GLCM matrix (averaged over angles)."""
    fig, ax = plt.subplots(figsize=(5.0, 4.3))
    _apply_dark_style(fig, [ax])
    vis = np.log1p(glcm_matrix * 1000.0)
    im = ax.imshow(vis, cmap="magma", origin="upper")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Quantized Intensity j")
    ax.set_ylabel("Quantized Intensity i")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors=TEXT_MUTED, labelsize=7.5)
    fig.tight_layout()
    return fig


def plot_compression_curve(sweep_df: pd.DataFrame) -> plt.Figure:
    """Dual-axis Rate-Distortion curve showing PSNR & SSIM vs Compression Ratio."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0))
    _apply_dark_style(fig, axes)

    axes[0].plot(
        sweep_df["Quality"], sweep_df["PSNR (dB)"], marker="o", color=ACCENT_CYAN, linewidth=2.2, label="PSNR (dB)"
    )
    axes[0].set_xlabel("DCT Quality Factor (1 – 100)")
    axes[0].set_ylabel("PSNR (dB)", color=ACCENT_CYAN)
    axes[0].set_title("Reconstruction Quality vs Quality Factor", fontsize=10.8, fontweight="bold", pad=8)
    axes[0].grid(color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)

    ax_r = axes[0].twinx()
    ax_r.set_facecolor(AX_DARK)
    ax_r.plot(
        sweep_df["Quality"], sweep_df["SSIM"], marker="s", color=ACCENT_VIOLET, linewidth=2.0, linestyle="--", label="SSIM"
    )
    ax_r.set_ylabel("SSIM (0 – 1)", color=ACCENT_VIOLET)
    ax_r.tick_params(colors=ACCENT_VIOLET, labelsize=8.5)
    ax_r.spines["right"].set_edgecolor(ACCENT_VIOLET)
    ax_r.spines["top"].set_edgecolor(GRID_COLOR)
    ax_r.spines["left"].set_edgecolor(GRID_COLOR)
    ax_r.spines["bottom"].set_edgecolor(GRID_COLOR)

    axes[1].plot(
        sweep_df["Compression Ratio"],
        sweep_df["PSNR (dB)"],
        marker="D",
        color=ACCENT_PINK,
        linewidth=2.2,
    )
    for _, row in sweep_df.iterrows():
        axes[1].annotate(
            f"Q{int(row['Quality'])}",
            (row["Compression Ratio"], row["PSNR (dB)"]),
            textcoords="offset points",
            xytext=(5, 6),
            fontsize=8,
            color=TEXT_PRIMARY,
        )
    axes[1].set_xlabel("Compression Ratio (Original / Encoded)")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("Rate–Distortion Curve (8×8 DCT)", fontsize=10.8, fontweight="bold", pad=8)
    axes[1].grid(color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)

    fig.tight_layout()
    return fig


def plot_metric_bar(
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    ylabel: str,
    color: str = ACCENT_PURPLE,
    horizontal: bool = True,
) -> plt.Figure:
    """Clean dark-themed bar chart for performance evaluation comparisons."""
    fig, ax = plt.subplots(figsize=(7.6, max(3.6, len(labels) * 0.42)))
    _apply_dark_style(fig, [ax])

    clean_vals = [0.0 if (v is None or not np.isfinite(v)) else float(v) for v in values]
    palette = [color, ACCENT_CYAN, ACCENT_VIOLET, ACCENT_PINK, ACCENT_GREEN, ACCENT_AMBER]
    bar_colors = [palette[i % len(palette)] for i in range(len(labels))]

    if horizontal:
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, clean_vals, color=bar_colors, height=0.62, edgecolor=TEXT_PRIMARY, linewidth=0.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(ylabel)
        max_v = max(clean_vals) if clean_vals else 1.0
        ax.set_xlim(0, max_v * 1.2 + 1e-6)
        for bar, orig_v in zip(bars, values):
            txt = "∞" if (orig_v is not None and not np.isfinite(orig_v)) else f"{orig_v:.2f}"
            ax.text(
                bar.get_width() + max_v * 0.02,
                bar.get_y() + bar.get_height() / 2,
                txt,
                va="center",
                color=TEXT_PRIMARY,
                fontsize=8.5,
                fontweight="bold",
            )
        ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)
    else:
        bars = ax.bar(labels, clean_vals, color=bar_colors, width=0.58)
        ax.set_ylabel(ylabel)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=8.5)
        ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig
