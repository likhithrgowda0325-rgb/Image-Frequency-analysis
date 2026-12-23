"""
Module 3: Core Fourier Transform and Frequency-Domain Analysis.

Implements both:
1. NumPy 2D Fast Fourier Transform (np.fft.fft2 + np.fft.fftshift)
2. OpenCV 2D Discrete Fourier Transform (cv2.dft)

Provides magnitude, log-magnitude, phase, real, imaginary, radial power spectrum,
Parseval energy band breakdown, coordinate inspector, and inverse reconstruction.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from utils.image_utils import clip_to_uint8, ensure_grayscale


def compute_frequency_energy_bands(
    magnitude_shifted: np.ndarray,
    low_ratio: float = 0.15,
    mid_ratio: float = 0.45,
) -> Tuple[float, float, float]:
    """
    Compute percentage of total spectral energy (|F(u,v)|^2) in Low, Mid, and
    High radial frequency bands (by Parseval's theorem).
    """
    rows, cols = magnitude_shifted.shape
    crow, ccol = rows / 2.0, cols / 2.0
    max_r = float(np.sqrt(crow ** 2 + ccol ** 2))
    y, x = np.ogrid[:rows, :cols]
    dist = np.sqrt((y - crow) ** 2 + (x - ccol) ** 2)

    power = np.square(magnitude_shifted.astype(np.float64))
    total_energy = float(np.sum(power))
    if total_energy <= 1e-12:
        return 0.0, 0.0, 0.0

    r_low = low_ratio * max_r
    r_mid = mid_ratio * max_r

    low_energy = float(np.sum(power[dist <= r_low]))
    mid_energy = float(np.sum(power[(dist > r_low) & (dist <= r_mid)]))
    high_energy = float(np.sum(power[dist > r_mid]))

    return (
        100.0 * low_energy / total_energy,
        100.0 * mid_energy / total_energy,
        100.0 * high_energy / total_energy,
    )


def compute_radial_frequency_profile(magnitude_shifted: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute azimuthally averaged power spectrum P(r) as a function of radial
    spatial frequency distance r = D(u, v) from the DC center.
    """
    rows, cols = magnitude_shifted.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.indices((rows, cols))
    r = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2).astype(np.int32)

    power = np.square(magnitude_shifted.astype(np.float64))
    max_bin = min(crow, ccol)
    tbin = np.bincount(r.ravel(), power.ravel())
    nr = np.bincount(r.ravel())
    valid = nr[:max_bin] > 0
    radii = np.arange(max_bin)[valid]
    profile = tbin[:max_bin][valid] / nr[:max_bin][valid]
    return radii, profile


def compute_fft_2d(image: np.ndarray) -> Dict[str, Any]:
    """
    Perform 2D Fast Fourier Transform using NumPy (np.fft.fft2) and shift zero
    frequency (DC) component to the center (np.fft.fftshift).
    """
    t0 = time.perf_counter()
    gray = ensure_grayscale(image)
    gray_f = gray.astype(np.float64)

    # Forward 2D FFT
    fft_raw = np.fft.fft2(gray_f)
    fft_shifted = np.fft.fftshift(fft_raw)

    # Spectral quantities
    real_part = np.real(fft_shifted)
    imag_part = np.imag(fft_shifted)
    magnitude = np.abs(fft_shifted)
    log_magnitude = np.log1p(magnitude)
    phase = np.angle(fft_shifted)
    power_spectrum = np.square(magnitude)

    # DC value represents N * M * mean(image)
    rows, cols = gray.shape
    dc_raw = float(magnitude[rows // 2, cols // 2])
    dc_mean_intensity = dc_raw / (rows * cols)

    energy_low, energy_mid, energy_high = compute_frequency_energy_bands(magnitude)
    radii, radial_profile = compute_radial_frequency_profile(magnitude)

    # Spectral entropy (measure of frequency flatness / complexity)
    total_power = float(np.sum(power_spectrum))
    if total_power > 1e-12:
        p_norm = power_spectrum / total_power
        p_pos = p_norm[p_norm > 0]
        spectral_entropy = float(-np.sum(p_pos * np.log2(p_pos)))
    else:
        spectral_entropy = 0.0

    # Spectral centroid (weighted mean radial frequency)
    y, x = np.ogrid[:rows, :cols]
    dist = np.sqrt((y - rows / 2.0) ** 2 + (x - cols / 2.0) ** 2)
    spectral_centroid = float(np.sum(dist * magnitude) / (np.sum(magnitude) + 1e-12))

    # Dominant non-DC frequency peak
    mag_no_dc = magnitude.copy()
    mag_no_dc[max(0, rows // 2 - 2):min(rows, rows // 2 + 3),
              max(0, cols // 2 - 2):min(cols, cols // 2 + 3)] = 0.0
    peak_idx = np.unravel_index(int(np.argmax(mag_no_dc)), mag_no_dc.shape)
    dominant_radius = float(np.sqrt((peak_idx[0] - rows // 2) ** 2 + (peak_idx[1] - cols // 2) ** 2))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "method": "NumPy FFT2",
        "gray": gray,
        "fft_raw": fft_raw,
        "fft_shifted": fft_shifted,
        "real": real_part,
        "imaginary": imag_part,
        "magnitude": magnitude,
        "log_magnitude": log_magnitude,
        "phase": phase,
        "power_spectrum": power_spectrum,
        "dc_raw": dc_raw,
        "dc_mean_intensity": dc_mean_intensity,
        "energy_low_pct": energy_low,
        "energy_mid_pct": energy_mid,
        "energy_high_pct": energy_high,
        "radial_radii": radii,
        "radial_profile": radial_profile,
        "spectral_entropy": spectral_entropy,
        "spectral_centroid": spectral_centroid,
        "dominant_peak_rc": (int(peak_idx[0]), int(peak_idx[1])),
        "dominant_radius": dominant_radius,
        "processing_time_ms": elapsed_ms,
    }


def compute_dft_opencv(image: np.ndarray) -> Dict[str, Any]:
    """
    Perform 2D Discrete Fourier Transform using OpenCV (cv2.dft with complex output).
    Note: cv2.dft uses the exact same mathematical definition as np.fft.fft2:
        F(u, v) = sum_x sum_y f(x, y) * exp(-j 2 pi (ux/M + vy/N))
    """
    t0 = time.perf_counter()
    gray = ensure_grayscale(image)
    gray_f32 = np.float32(gray)

    dft_raw = cv2.dft(gray_f32, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shifted = np.fft.fftshift(dft_raw, axes=(0, 1))

    real_part = dft_shifted[:, :, 0].astype(np.float64)
    imag_part = dft_shifted[:, :, 1].astype(np.float64)
    magnitude = cv2.magnitude(dft_shifted[:, :, 0], dft_shifted[:, :, 1]).astype(np.float64)
    log_magnitude = np.log1p(magnitude)
    phase = np.arctan2(imag_part, real_part)

    # Reconstruct via OpenCV inverse DFT for completeness
    dft_ishift = np.fft.ifftshift(dft_shifted, axes=(0, 1))
    inv_complex = cv2.idft(dft_ishift, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    reconstructed = clip_to_uint8(inv_complex)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": "OpenCV DFT",
        "gray": gray,
        "dft_shifted": dft_shifted,
        "real": real_part,
        "imaginary": imag_part,
        "magnitude": magnitude,
        "log_magnitude": log_magnitude,
        "phase": phase,
        "reconstructed": reconstructed,
        "processing_time_ms": elapsed_ms,
    }


def reconstruct_from_fft(fft_shifted: np.ndarray) -> np.ndarray:
    """Inverse shift and compute 2D Inverse FFT back to spatial domain."""
    f_ishift = np.fft.ifftshift(fft_shifted)
    img_back = np.fft.ifft2(f_ishift)
    return clip_to_uint8(np.real(img_back))


def reconstruct_magnitude_only(fft_shifted: np.ndarray) -> np.ndarray:
    """
    Reconstruct using ONLY magnitude (setting phase = 0).
    Demonstrates why phase carries structural geometry while magnitude carries energy.
    """
    mag = np.abs(fft_shifted)
    f_ishift = np.fft.ifftshift(mag.astype(np.complex128))
    img_back = np.real(np.fft.ifft2(f_ishift))
    log_back = np.log1p(np.abs(img_back))
    norm = (log_back - log_back.min()) / (log_back.max() - log_back.min() + 1e-12)
    return clip_to_uint8(norm * 255.0)


def reconstruct_phase_only(fft_shifted: np.ndarray) -> np.ndarray:
    """
    Reconstruct using ONLY phase (setting magnitude = 1 everywhere).
    Remarkably preserves object edges and recognizable contours!
    """
    phase = np.angle(fft_shifted)
    unit_phasor = np.exp(1j * phase)
    f_ishift = np.fft.ifftshift(unit_phasor)
    img_back = np.real(np.fft.ifft2(f_ishift))
    norm = (img_back - img_back.min()) / (img_back.max() - img_back.min() + 1e-12)
    return clip_to_uint8(norm * 255.0)


def reconstruct_frequency_band(
    fft_shifted: np.ndarray, inner_radius: float, outer_radius: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Isolate an annular frequency band [inner_radius, outer_radius] and reconstruct
    its spatial contribution to reveal what those frequencies represent.
    """
    rows, cols = fft_shifted.shape
    crow, ccol = rows / 2.0, cols / 2.0
    y, x = np.ogrid[:rows, :cols]
    dist = np.sqrt((y - crow) ** 2 + (x - ccol) ** 2)
    mask = ((dist >= inner_radius) & (dist <= outer_radius)).astype(np.float64)
    filtered = fft_shifted * mask
    img_back = np.real(np.fft.ifft2(np.fft.ifftshift(filtered)))
    # If DC is excluded, rescale signed oscillations cleanly to [0, 255]
    if inner_radius > 0:
        span = np.percentile(np.abs(img_back), 99.5) + 1e-9
        vis = 128.0 + (img_back / span) * 127.0
        reconstructed = clip_to_uint8(vis)
    else:
        reconstructed = clip_to_uint8(img_back)
    return mask, reconstructed


def inspect_frequency_point(fft_shifted: np.ndarray, row: int, col: int) -> Dict[str, Any]:
    """Return exact spectral properties at shifted FFT coordinate (row, col)."""
    rows, cols = fft_shifted.shape
    r = int(np.clip(row, 0, rows - 1))
    c = int(np.clip(col, 0, cols - 1))
    val = fft_shifted[r, c]
    u = c - cols // 2
    v = r - rows // 2
    radius = float(np.sqrt(u ** 2 + v ** 2))
    max_r = float(np.sqrt((rows / 2.0) ** 2 + (cols / 2.0) ** 2))
    rel_freq = radius / max_r if max_r > 0 else 0.0

    if rel_freq < 0.15:
        band = "Low Frequency (global illumination & smooth structure)"
    elif rel_freq < 0.45:
        band = "Mid Frequency (textures, repeating patterns & medium details)"
    else:
        band = "High Frequency (sharp edges, fine detail & noise)"

    mag = float(np.abs(val))
    return {
        "row": r,
        "col": c,
        "u": int(u),
        "v": int(v),
        "radius": round(radius, 2),
        "normalized_freq": round(rel_freq, 4),
        "band": band,
        "real": float(np.real(val)),
        "imaginary": float(np.imag(val)),
        "magnitude": mag,
        "log_magnitude": float(np.log1p(mag)),
        "phase_rad": float(np.angle(val)),
        "phase_deg": float(np.degrees(np.angle(val))),
    }


def compare_fft_and_dft(fft_res: Dict[str, Any], dft_res: Dict[str, Any]) -> Dict[str, float]:
    """Quantify numerical agreement between NumPy FFT2 and OpenCV DFT magnitudes."""
    mag_fft = fft_res["magnitude"]
    mag_dft = dft_res["magnitude"]
    abs_diff = np.abs(mag_fft - mag_dft)
    rel_err = float(np.linalg.norm(abs_diff) / (np.linalg.norm(mag_fft) + 1e-12))
    return {
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "relative_l2_error": rel_err,
        "fft_time_ms": float(fft_res["processing_time_ms"]),
        "dft_time_ms": float(dft_res["processing_time_ms"]),
    }
