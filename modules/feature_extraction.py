"""
Module 7: Feature Extraction (Color Histograms, Intensity Statistics, GLCM Texture,
Frequency-Domain Signatures, and Shape Features) exported as Pandas DataFrames.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops

from modules.frequency_analysis import compute_fft_2d
from modules.segmentation import otsu_threshold
from utils.image_utils import ensure_grayscale, ensure_rgb


def _shannon_entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = float(np.sum(hist))
    if total <= 0:
        return 0.0
    p = hist / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def extract_intensity_stats(image: np.ndarray) -> Dict[str, Any]:
    """Compute statistical moments and entropy for grayscale and RGB channels."""
    rgb = ensure_rgb(image)
    gray = ensure_grayscale(rgb)

    stats: Dict[str, Any] = {
        "gray_mean": float(np.mean(gray)),
        "gray_std": float(np.std(gray)),
        "gray_variance": float(np.var(gray)),
        "gray_min": float(np.min(gray)),
        "gray_max": float(np.max(gray)),
        "gray_median": float(np.median(gray)),
        "gray_skewness": float(skew(gray.ravel().astype(np.float64))),
        "gray_kurtosis": float(kurtosis(gray.ravel().astype(np.float64))),
        "gray_entropy": _shannon_entropy(gray),
    }

    histograms: Dict[str, np.ndarray] = {}
    for ch_idx, name in enumerate(("Red", "Green", "Blue")):
        ch = rgb[:, :, ch_idx]
        stats[f"{name.lower()}_mean"] = float(np.mean(ch))
        stats[f"{name.lower()}_std"] = float(np.std(ch))
        histograms[name] = cv2.calcHist([ch], [0], None, [256], [0, 256]).ravel()

    histograms["Gray"] = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    stats["histograms"] = histograms
    return stats


def extract_glcm_features(
    image: np.ndarray,
    distance: int = 1,
    levels: int = 32,
) -> Tuple[Dict[str, float], np.ndarray, pd.DataFrame]:
    """
    Compute Gray-Level Co-occurrence Matrix (GLCM) texture properties across
    four canonical orientations (0°, 45°, 90°, 135°).
    """
    gray = ensure_grayscale(image)
    levels = int(np.clip(levels, 8, 64))
    # Quantize 0-255 into [0, levels-1]
    quant = np.floor(gray.astype(np.float64) * (levels / 256.0)).astype(np.uint8)
    quant = np.clip(quant, 0, levels - 1)

    angles = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
    angle_labels = ["0°", "45°", "90°", "135°"]

    glcm = graycomatrix(
        quant,
        distances=[max(1, int(distance))],
        angles=angles,
        levels=levels,
        symmetric=True,
        normed=True,
    )

    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    angle_rows: List[Dict[str, Any]] = []
    mean_props: Dict[str, float] = {}
    for prop in props:
        vals = graycoprops(glcm, prop)[0]
        mean_props[prop] = float(np.mean(vals))

    for idx, label in enumerate(angle_labels):
        row: Dict[str, Any] = {"Orientation": label}
        for prop in props:
            row[prop.capitalize() if prop != "ASM" else "ASM"] = round(
                float(graycoprops(glcm, prop)[0, idx]), 5
            )
        angle_rows.append(row)

    angle_df = pd.DataFrame(angle_rows)
    glcm_mean_matrix = np.mean(glcm[:, :, 0, :], axis=-1)
    return mean_props, glcm_mean_matrix, angle_df


def extract_shape_features(image: np.ndarray, min_area: int = 50) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Segment foreground regions using Otsu thresholding and extract geometric
    shape descriptors (count, area, perimeter, circularity, aspect ratio, solidity, Hu moments).
    """
    rgb = ensure_rgb(image)
    mask, otsu_t = otsu_threshold(rgb, blur_before=True)
    # If background happens to dominate as white, invert to isolate smaller objects
    if float(np.mean(mask > 0)) > 0.72:
        mask = cv2.bitwise_not(mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= float(min_area)]

    overlay = rgb.copy()
    cv2.drawContours(overlay, valid, -1, (192, 132, 252), 2)

    if valid:
        largest = max(valid, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perim = float(cv2.arcLength(largest, True))
        circularity = float(4.0 * np.pi * area / (perim ** 2 + 1e-12))
        x, y, w, h = cv2.boundingRect(largest)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (56, 189, 248), 2)
        aspect_ratio = float(w / (h + 1e-9))
        hull = cv2.convexHull(largest)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / (hull_area + 1e-9))
        total_fg_area = float(sum(cv2.contourArea(c) for c in valid))
        hu = cv2.HuMoments(cv2.moments(largest)).ravel()
        hu1, hu2 = float(hu[0]), float(hu[1])
    else:
        area = perim = circularity = aspect_ratio = solidity = total_fg_area = 0.0
        hu1 = hu2 = 0.0

    img_area = float(rgb.shape[0] * rgb.shape[1])
    shape_stats = {
        "otsu_threshold": float(otsu_t),
        "region_count": float(len(valid)),
        "total_fg_area_px": total_fg_area,
        "fg_coverage_pct": 100.0 * total_fg_area / (img_area + 1e-9),
        "largest_area_px": area,
        "largest_perimeter_px": perim,
        "largest_circularity": circularity,
        "largest_aspect_ratio": aspect_ratio,
        "largest_solidity": solidity,
        "hu_moment_1": hu1,
        "hu_moment_2": hu2,
    }
    return shape_stats, overlay


def extract_all_features(
    image: np.ndarray, glcm_distance: int = 1, glcm_levels: int = 32, min_region_area: int = 50
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run full feature extraction pipeline and organize all extracted features
    into a clean Pandas DataFrame ready for display and CSV export.
    """
    intensity = extract_intensity_stats(image)
    glcm_props, glcm_matrix, glcm_angle_df = extract_glcm_features(
        image, distance=glcm_distance, levels=glcm_levels
    )
    shape_stats, contour_overlay = extract_shape_features(image, min_area=min_region_area)
    fft_res = compute_fft_2d(image)

    rows = [
        # Intensity statistics
        ("Intensity", "Grayscale Mean", intensity["gray_mean"], "Average luminance (0–255)"),
        ("Intensity", "Grayscale Std Dev", intensity["gray_std"], "Global contrast / spread"),
        ("Intensity", "Grayscale Variance", intensity["gray_variance"], "Squared intensity spread"),
        ("Intensity", "Grayscale Median", intensity["gray_median"], "Middle pixel intensity"),
        ("Intensity", "Grayscale Min / Max Range", intensity["gray_max"] - intensity["gray_min"], "Dynamic range"),
        ("Intensity", "Skewness", intensity["gray_skewness"], "Asymmetry of histogram"),
        ("Intensity", "Kurtosis", intensity["gray_kurtosis"], "Peakedness / tail weight"),
        ("Intensity", "Shannon Entropy (bits)", intensity["gray_entropy"], "Information content"),
        ("Colour", "Red Mean", intensity["red_mean"], "Average red intensity"),
        ("Colour", "Red Std Dev", intensity["red_std"], "Red channel variation"),
        ("Colour", "Green Mean", intensity["green_mean"], "Average green intensity"),
        ("Colour", "Green Std Dev", intensity["green_std"], "Green channel variation"),
        ("Colour", "Blue Mean", intensity["blue_mean"], "Average blue intensity"),
        ("Colour", "Blue Std Dev", intensity["blue_std"], "Blue channel variation"),
        # GLCM Texture
        ("Texture (GLCM)", "Contrast", glcm_props["contrast"], "Local intensity variation"),
        ("Texture (GLCM)", "Dissimilarity", glcm_props["dissimilarity"], "Absolute neighbor difference"),
        ("Texture (GLCM)", "Homogeneity", glcm_props["homogeneity"], "Closeness to GLCM diagonal"),
        ("Texture (GLCM)", "Energy", glcm_props["energy"], "Uniformity (sqrt of ASM)"),
        ("Texture (GLCM)", "Correlation", glcm_props["correlation"], "Linear gray-tone dependency"),
        ("Texture (GLCM)", "ASM", glcm_props["ASM"], "Angular Second Moment"),
        # Frequency-Domain Features
        ("Frequency (FFT)", "DC Mean Intensity", fft_res["dc_mean_intensity"], "Zero-frequency average"),
        ("Frequency (FFT)", "Low-Freq Energy (%)", fft_res["energy_low_pct"], "Smooth structural energy"),
        ("Frequency (FFT)", "Mid-Freq Energy (%)", fft_res["energy_mid_pct"], "Texture energy share"),
        ("Frequency (FFT)", "High-Freq Energy (%)", fft_res["energy_high_pct"], "Edges & fine detail share"),
        ("Frequency (FFT)", "Spectral Centroid (px)", fft_res["spectral_centroid"], "Weighted mean frequency radius"),
        ("Frequency (FFT)", "Spectral Entropy (bits)", fft_res["spectral_entropy"], "Spectral flatness measure"),
        ("Frequency (FFT)", "Dominant Peak Radius (px)", fft_res["dominant_radius"], "Strongest non-DC frequency"),
        # Shape Features
        ("Shape", "Detected Regions", shape_stats["region_count"], f"Contours ≥ {min_region_area} px"),
        ("Shape", "Otsu Threshold Used", shape_stats["otsu_threshold"], "Automatic foreground cutoff"),
        ("Shape", "Foreground Coverage (%)", shape_stats["fg_coverage_pct"], "Segmented area ratio"),
        ("Shape", "Largest Region Area (px²)", shape_stats["largest_area_px"], "Primary contour area"),
        ("Shape", "Largest Perimeter (px)", shape_stats["largest_perimeter_px"], "Primary contour length"),
        ("Shape", "Circularity", shape_stats["largest_circularity"], "4π·Area / Perimeter²"),
        ("Shape", "Aspect Ratio (W/H)", shape_stats["largest_aspect_ratio"], "Bounding box ratio"),
        ("Shape", "Solidity", shape_stats["largest_solidity"], "Area / Convex Hull Area"),
        ("Shape", "Hu Moment 1", shape_stats["hu_moment_1"], "Scale/rotation invariant moment"),
        ("Shape", "Hu Moment 2", shape_stats["hu_moment_2"], "Second invariant shape moment"),
    ]

    df = pd.DataFrame(rows, columns=["Category", "Feature", "Value", "Description"])
    df["Value"] = df["Value"].round(5)

    extra = {
        "intensity": intensity,
        "glcm_props": glcm_props,
        "glcm_matrix": glcm_matrix,
        "glcm_angle_df": glcm_angle_df,
        "shape_stats": shape_stats,
        "contour_overlay": contour_overlay,
        "fft_summary": {
            "energy_low_pct": fft_res["energy_low_pct"],
            "energy_mid_pct": fft_res["energy_mid_pct"],
            "energy_high_pct": fft_res["energy_high_pct"],
        },
    }
    return df, extra
