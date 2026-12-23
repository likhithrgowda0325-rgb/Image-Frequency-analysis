"""
Performance Evaluation module: MSE, PSNR, SSIM, Compression Ratio,
Processing Time, Dimensions, Multi-Algorithm Benchmarking, and Report Generation.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim_metric

from modules.compression import dct_compress_8x8
from modules.enhancement import equalize_histogram, improve_contrast, remove_noise, sharpen_enhancement
from modules.frequency_filters import apply_frequency_filter
from utils.image_utils import ensure_grayscale, format_bytes


def calculate_mse(original: np.ndarray, processed: np.ndarray) -> float:
    """Mean Squared Error between two aligned images."""
    a, b = _align_pair(original, processed)
    return float(np.mean(np.square(a.astype(np.float64) - b.astype(np.float64))))


def calculate_psnr(original: np.ndarray, processed: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB). Returns inf when images are identical."""
    mse = calculate_mse(original, processed)
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def calculate_ssim(original: np.ndarray, processed: np.ndarray) -> float:
    """Structural Similarity Index (SSIM) in [-1, 1], with 1 indicating identical structure."""
    a, b = _align_pair(original, processed)
    min_dim = min(a.shape[0], a.shape[1])
    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    win_size = max(3, win_size)
    if a.ndim == 3:
        return float(ssim_metric(a, b, data_range=255, channel_axis=-1, win_size=win_size))
    return float(ssim_metric(a, b, data_range=255, win_size=win_size))


def _align_pair(original: np.ndarray, processed: np.ndarray):
    """Ensure identical spatial dimensions and channel count for fair metric computation."""
    a = original.copy()
    b = processed.copy()
    if a.shape[:2] != b.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
    if a.ndim == 3 and b.ndim == 2:
        a = ensure_grayscale(a)
    elif a.ndim == 2 and b.ndim == 3:
        b = ensure_grayscale(b)
    return a.astype(np.uint8), b.astype(np.uint8)


def evaluate_pair(
    original: np.ndarray,
    processed: np.ndarray,
    algorithm_name: str,
    category: str = "General",
    processing_time_ms: float = 0.0,
    compression_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute full evaluation dictionary for a single original-vs-processed pair."""
    mse = calculate_mse(original, processed)
    psnr = float("inf") if mse <= 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))
    ssim_val = calculate_ssim(original, processed)
    h, w = original.shape[:2]
    return {
        "Algorithm": algorithm_name,
        "Category": category,
        "MSE": round(mse, 4),
        "PSNR (dB)": round(psnr, 2) if np.isfinite(psnr) else float("inf"),
        "SSIM": round(ssim_val, 4),
        "Compression Ratio": round(compression_ratio, 2) if compression_ratio is not None else 1.0,
        "Processing Time (ms)": round(float(processing_time_ms), 2),
        "Dimensions": f"{w}×{h}",
    }


def benchmark_all_algorithms(
    image: np.ndarray,
    cutoff: float = 40.0,
    dct_quality: int = 50,
    butterworth_order: int = 2,
) -> pd.DataFrame:
    """
    Execute real benchmarks across frequency-domain filters, spatial enhancement,
    and 8x8 DCT compression on the active uploaded image.
    """
    gray = ensure_grayscale(image)
    records: List[Dict[str, Any]] = []

    # 1. Frequency-Domain Filters
    for fname in [
        "Ideal Low-Pass Filter",
        "Butterworth Low-Pass Filter",
        "Gaussian Low-Pass Filter",
        "Ideal High-Pass Filter",
        "Butterworth High-Pass Filter",
        "Gaussian High-Pass Filter",
    ]:
        res = apply_frequency_filter(
            gray,
            filter_name=fname,
            cutoff=cutoff,
            order=butterworth_order,
            preserve_color=False,
            rescale_highpass=False,
        )
        records.append(
            evaluate_pair(
                gray,
                res["reconstructed"],
                algorithm_name=f"{fname} (D₀={int(cutoff)})",
                category="Frequency Filter",
                processing_time_ms=res["processing_time_ms"],
            )
        )

    # 2. Spatial Enhancement Methods
    enh_tests = [
        ("Gaussian Blur (5×5)", lambda im: cv2.GaussianBlur(im, (5, 5), 0)),
        ("Median Filter (5×5)", lambda im: cv2.medianBlur(im, 5)),
        ("Bilateral Denoise", lambda im: remove_noise(im, method="bilateral", strength=8)),
        ("Unsharp Sharpening", lambda im: sharpen_enhancement(im, strength=1.2, method="unsharp")),
        ("Histogram Equalization", lambda im: equalize_histogram(im, adaptive=False)),
        ("CLAHE Contrast", lambda im: improve_contrast(im, method="clahe", param=2.0)),
    ]
    for label, fn in enh_tests:
        t0 = time.perf_counter()
        out = fn(gray)
        ms = (time.perf_counter() - t0) * 1000.0
        records.append(
            evaluate_pair(
                gray, out, algorithm_name=label, category="Spatial Enhancement", processing_time_ms=ms
            )
        )

    # 3. 8x8 DCT Compression
    for q in [20, int(dct_quality), 85]:
        if q in [20, 85] and q == int(dct_quality):
            continue
        comp = dct_compress_8x8(gray, quality=q, mode="grayscale")
        records.append(
            evaluate_pair(
                gray,
                comp["reconstructed"],
                algorithm_name=f"8×8 DCT Compression (Q={q})",
                category="Compression",
                processing_time_ms=comp["processing_time_ms"],
                compression_ratio=comp["compression_ratio"],
            )
        )

    return pd.DataFrame(records)


def build_evaluation_report(
    metadata: Dict[str, Any],
    benchmark_df: pd.DataFrame,
    fft_summary: Dict[str, float],
    dct_summary: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a downloadable structured Markdown/text evaluation report."""
    lines = [
        "============================================================",
        "IMAGE FREQUENCY ANALYSIS — PERFORMANCE EVALUATION REPORT",
        "DSC4019: Digital Image Processing Mini Project",
        "============================================================",
        "",
        "1. IMAGE METADATA",
        f"   File Name     : {metadata.get('filename', 'N/A')}",
        f"   Format        : {metadata.get('format', 'N/A')}",
        f"   Dimensions    : {metadata.get('width', 0)} x {metadata.get('height', 0)} px",
        f"   Channels      : {metadata.get('channels', 0)} (Mode: {metadata.get('mode', 'N/A')})",
        f"   File Size     : {format_bytes(metadata.get('file_size_bytes', 0))}",
        "",
        "2. FREQUENCY-DOMAIN ENERGY SUMMARY",
        f"   Low-Frequency Energy   : {fft_summary.get('energy_low_pct', 0):.2f}%",
        f"   Mid-Frequency Energy   : {fft_summary.get('energy_mid_pct', 0):.2f}%",
        f"   High-Frequency Energy  : {fft_summary.get('energy_high_pct', 0):.2f}%",
        f"   Spectral Centroid      : {fft_summary.get('spectral_centroid', 0):.2f} px",
        f"   Spectral Entropy       : {fft_summary.get('spectral_entropy', 0):.3f} bits",
        "",
    ]

    if dct_summary is not None:
        psnr_str = "∞" if not np.isfinite(dct_summary["psnr"]) else f"{dct_summary['psnr']:.2f} dB"
        lines.extend(
            [
                "3. 8×8 DCT COMPRESSION SUMMARY",
                f"   Quality Factor         : Q = {dct_summary['quality']}",
                f"   Raw Size               : {format_bytes(dct_summary['original_raw_bytes'])}",
                f"   Compressed Size        : {format_bytes(dct_summary['compressed_bytes'])}",
                f"   Compression Ratio      : {dct_summary['compression_ratio']:.2f}:1",
                f"   Space Saving           : {dct_summary['space_saving_pct']:.2f}%",
                f"   PSNR / MSE / SSIM      : {psnr_str} / {dct_summary['mse']:.3f} / {dct_summary['ssim']:.4f}",
                "",
            ]
        )

    lines.extend(["4. ALGORITHM BENCHMARK TABLE", ""])
    lines.append(benchmark_df.to_string(index=False))
    lines.append("")
    return "\n".join(lines)
