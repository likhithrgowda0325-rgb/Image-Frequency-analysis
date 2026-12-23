"""
Module 4: Interactive Frequency-Domain Filtering.

Implements:
- Ideal Low-Pass Filter (ILPF)
- Butterworth Low-Pass Filter (BLPF)
- Gaussian Low-Pass Filter (GLPF)
- Ideal High-Pass Filter (IHPF)
- Butterworth High-Pass Filter (BHPF)
- Gaussian High-Pass Filter (GHPF)
- Band-Pass Filter (Ideal / Butterworth / Gaussian)
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np

from utils.image_utils import clip_to_uint8, ensure_grayscale

FILTER_LIST = [
    "Ideal Low-Pass Filter",
    "Butterworth Low-Pass Filter",
    "Gaussian Low-Pass Filter",
    "Ideal High-Pass Filter",
    "Butterworth High-Pass Filter",
    "Gaussian High-Pass Filter",
    "Band-Pass Filter",
]

FILTER_EXPLANATIONS: Dict[str, Dict[str, str]] = {
    "Ideal Low-Pass Filter": {
        "formula": r"H(u,v) = \begin{cases} 1 & D(u,v) \le D_0 \\ 0 & D(u,v) > D_0 \end{cases}",
        "effect": (
            "Abruptly retains all frequencies within radius D₀ and eliminates higher frequencies. "
            "Produces strong smoothing/blurring accompanied by noticeable ringing artifacts (Gibbs phenomenon) "
            "around sharp edges due to its sinc-shaped spatial impulse response."
        ),
        "use_case": "Educational benchmark demonstrating ideal frequency cutoffs and ringing.",
    },
    "Butterworth Low-Pass Filter": {
        "formula": r"H(u,v) = \frac{1}{1 + \left(D(u,v) / D_0\right)^{2n}}",
        "effect": (
            "Smoothly attenuates high frequencies according to filter order n. Low order (n = 1–2) yields "
            "natural blurring without ringing; very high orders approach the Ideal filter and reintroduce ringing."
        ),
        "use_case": "Tunable noise reduction and anti-aliasing where transition sharpness matters.",
    },
    "Gaussian Low-Pass Filter": {
        "formula": r"H(u,v) = \exp\!\left(-\frac{D(u,v)^2}{2 D_0^2}\right)",
        "effect": (
            "Applies a smooth bell-shaped roll-off in frequency. Because the inverse Fourier transform of a "
            "Gaussian is another Gaussian, it guarantees zero ringing artifacts in the reconstructed image."
        ),
        "use_case": "High-quality smoothing, denoising, and illumination estimation.",
    },
    "Ideal High-Pass Filter": {
        "formula": r"H(u,v) = \begin{cases} 0 & D(u,v) \le D_0 \\ 1 & D(u,v) > D_0 \end{cases}",
        "effect": (
            "Completely removes low-frequency background illumination (including the DC term) and preserves "
            "only rapid intensity changes (edges and fine noise). Exhibits strong ringing halos near boundaries."
        ),
        "use_case": "Demonstrating edge isolation and the cost of discontinuous spectral truncation.",
    },
    "Butterworth High-Pass Filter": {
        "formula": r"H(u,v) = \frac{1}{1 + \left(D_0 / D(u,v)\right)^{2n}}",
        "effect": (
            "Smoothly suppresses low frequencies while keeping edges and crisp textures intact. "
            "Produces much cleaner edge maps than IHPF when order n is small (1–3)."
        ),
        "use_case": "High-pass edge extraction and detail sharpening with minimal ringing.",
    },
    "Gaussian High-Pass Filter": {
        "formula": r"H(u,v) = 1 - \exp\!\left(-\frac{D(u,v)^2}{2 D_0^2}\right)",
        "effect": (
            "Ringing-free high-pass filter. Cleanly highlights edges, corners, and fine textures while "
            "smoothly suppressing slow luminance gradients."
        ),
        "use_case": "Medical/scientific edge emphasis and texture separation.",
    },
    "Band-Pass Filter": {
        "formula": r"H_{\text{BP}}(u,v) = H_{\text{LP}}(D_{\text{high}}) \cdot H_{\text{HP}}(D_{\text{low}})",
        "effect": (
            "Retains only spatial frequencies inside the annular ring [D_low, D_high], discarding both "
            "slow background illumination and ultra-high-frequency sensor noise."
        ),
        "use_case": "Isolating periodic textures, fingerprints, ridges, or specific spatial scales.",
    },
}


def _distance_matrix(shape: Tuple[int, int]) -> np.ndarray:
    """Compute Euclidean distance matrix D(u, v) from spectrum center."""
    rows, cols = shape
    crow, ccol = rows / 2.0, cols / 2.0
    y, x = np.ogrid[:rows, :cols]
    return np.sqrt((y - crow) ** 2 + (x - ccol) ** 2)


def ideal_lowpass(shape: Tuple[int, int], cutoff: float) -> np.ndarray:
    dist = _distance_matrix(shape)
    return (dist <= max(1.0, float(cutoff))).astype(np.float64)


def butterworth_lowpass(shape: Tuple[int, int], cutoff: float, order: int = 2) -> np.ndarray:
    dist = _distance_matrix(shape)
    d0 = max(1.0, float(cutoff))
    n = max(1, int(order))
    return 1.0 / (1.0 + np.power(dist / d0, 2 * n))


def gaussian_lowpass(shape: Tuple[int, int], cutoff: float) -> np.ndarray:
    dist = _distance_matrix(shape)
    d0 = max(1.0, float(cutoff))
    return np.exp(-(dist ** 2) / (2.0 * (d0 ** 2)))


def ideal_highpass(shape: Tuple[int, int], cutoff: float) -> np.ndarray:
    return 1.0 - ideal_lowpass(shape, cutoff)


def butterworth_highpass(shape: Tuple[int, int], cutoff: float, order: int = 2) -> np.ndarray:
    dist = _distance_matrix(shape)
    d0 = max(1.0, float(cutoff))
    n = max(1, int(order))
    # Safe handling at DC center where dist == 0
    ratio = np.divide(d0, dist, out=np.full_like(dist, 1e12, dtype=np.float64), where=dist > 0)
    mask = 1.0 / (1.0 + np.power(ratio, 2 * n))
    mask[dist == 0] = 0.0
    return mask


def gaussian_highpass(shape: Tuple[int, int], cutoff: float) -> np.ndarray:
    return 1.0 - gaussian_lowpass(shape, cutoff)


def bandpass_filter(
    shape: Tuple[int, int],
    low_cutoff: float,
    high_cutoff: float,
    subtype: str = "gaussian",
    order: int = 2,
) -> np.ndarray:
    """
    Construct a Band-Pass filter passing frequencies between low_cutoff and high_cutoff.
    """
    d_low = max(1.0, float(min(low_cutoff, high_cutoff - 1)))
    d_high = max(d_low + 1.0, float(max(low_cutoff, high_cutoff)))
    st = subtype.lower()
    if st == "ideal":
        return ideal_lowpass(shape, d_high) * ideal_highpass(shape, d_low)
    if st == "butterworth":
        return butterworth_lowpass(shape, d_high, order) * butterworth_highpass(shape, d_low, order)
    # Default: Gaussian band-pass (smooth, ringing-free)
    return gaussian_lowpass(shape, d_high) * gaussian_highpass(shape, d_low)


def build_filter_mask(
    shape: Tuple[int, int],
    filter_name: str,
    cutoff: float,
    high_cutoff: float = 90.0,
    order: int = 2,
    bandpass_subtype: str = "gaussian",
) -> np.ndarray:
    """Dispatch filter mask construction by human-readable filter name."""
    if filter_name == "Ideal Low-Pass Filter":
        return ideal_lowpass(shape, cutoff)
    if filter_name == "Butterworth Low-Pass Filter":
        return butterworth_lowpass(shape, cutoff, order)
    if filter_name == "Gaussian Low-Pass Filter":
        return gaussian_lowpass(shape, cutoff)
    if filter_name == "Ideal High-Pass Filter":
        return ideal_highpass(shape, cutoff)
    if filter_name == "Butterworth High-Pass Filter":
        return butterworth_highpass(shape, cutoff, order)
    if filter_name == "Gaussian High-Pass Filter":
        return gaussian_highpass(shape, cutoff)
    if filter_name == "Band-Pass Filter":
        return bandpass_filter(shape, cutoff, high_cutoff, subtype=bandpass_subtype, order=order)
    raise ValueError(f"Unknown frequency filter: {filter_name}")


def _filter_channel_2d(
    channel: np.ndarray, mask: np.ndarray, is_high_or_band: bool, rescale_highpass: bool
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Apply a 2D frequency mask to a single channel and return reconstructed uint8 + spectrum."""
    fft_shifted = np.fft.fftshift(np.fft.fft2(channel.astype(np.float64)))
    filtered_fft = fft_shifted * mask
    filtered_log = np.log1p(np.abs(filtered_fft))

    total_energy = float(np.sum(np.square(np.abs(fft_shifted))))
    kept_energy = float(np.sum(np.square(np.abs(filtered_fft))))
    energy_pct = 100.0 * kept_energy / (total_energy + 1e-12)

    img_back = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_fft)))
    if is_high_or_band and rescale_highpass:
        # High-pass/band-pass outputs are zero-centered; absolute magnitude or offset reveals edges clearly
        abs_back = np.abs(img_back)
        p99 = float(np.percentile(abs_back, 99.5)) + 1e-9
        reconstructed = clip_to_uint8((abs_back / p99) * 255.0)
    else:
        reconstructed = clip_to_uint8(img_back)

    return reconstructed, filtered_log, energy_pct, kept_energy


def apply_frequency_filter(
    image: np.ndarray,
    filter_name: str,
    cutoff: float = 40.0,
    high_cutoff: float = 95.0,
    order: int = 2,
    bandpass_subtype: str = "gaussian",
    preserve_color: bool = False,
    rescale_highpass: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete frequency-domain filtering pipeline:
      Spatial Image -> FFT2 -> FFT Shift -> Multiply H(u,v) -> IFFT Shift -> IFFT2 -> Reconstructed Image
    """
    t0 = time.perf_counter()
    is_high_or_band = ("High-Pass" in filter_name) or ("Band-Pass" in filter_name)

    if preserve_color and image.ndim == 3 and image.shape[2] == 3:
        shape = image.shape[:2]
        mask = build_filter_mask(
            shape, filter_name, cutoff, high_cutoff=high_cutoff, order=order, bandpass_subtype=bandpass_subtype
        )
        channels_out = []
        spectra = []
        energies = []
        for ch in range(3):
            rec_c, spec_c, e_pct, _ = _filter_channel_2d(
                image[:, :, ch], mask, is_high_or_band, rescale_highpass
            )
            channels_out.append(rec_c)
            spectra.append(spec_c)
            energies.append(e_pct)
        reconstructed = np.stack(channels_out, axis=-1)
        filtered_log = np.mean(spectra, axis=0)
        energy_retained = float(np.mean(energies))
        original = image.astype(np.uint8)
    else:
        original = ensure_grayscale(image)
        mask = build_filter_mask(
            original.shape, filter_name, cutoff, high_cutoff=high_cutoff, order=order, bandpass_subtype=bandpass_subtype
        )
        reconstructed, filtered_log, energy_retained, _ = _filter_channel_2d(
            original, mask, is_high_or_band, rescale_highpass
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cutoff_label = (
        f"D₁={cutoff:.0f}, D₂={high_cutoff:.0f}"
        if filter_name == "Band-Pass Filter"
        else f"D₀={cutoff:.0f}" + (f", n={order}" if "Butterworth" in filter_name else "")
    )
    return {
        "filter_name": filter_name,
        "original": original,
        "mask": mask,
        "filtered_spectrum_log": filtered_log,
        "reconstructed": reconstructed,
        "energy_retained_pct": energy_retained,
        "cutoff_label": cutoff_label,
        "info": FILTER_EXPLANATIONS[filter_name],
        "processing_time_ms": elapsed_ms,
    }


def compute_radial_transfer_curves(
    max_radius: int,
    cutoff: float,
    high_cutoff: float = 95.0,
    order: int = 2,
    mode: str = "lowpass",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute exact 1D radial transfer functions H(D) for comparison plots."""
    d = np.linspace(0, max(10, int(max_radius)), 400)
    d0 = max(1.0, float(cutoff))
    d_hi = max(d0 + 1.0, float(high_cutoff))
    n = max(1, int(order))

    if mode == "highpass":
        ratio = np.divide(d0, d, out=np.full_like(d, 1e12), where=d > 0)
        curves = {
            "Ideal HPF": (d > d0).astype(np.float64),
            f"Butterworth HPF (n={n})": np.where(d > 0, 1.0 / (1.0 + np.power(ratio, 2 * n)), 0.0),
            "Gaussian HPF": 1.0 - np.exp(-(d ** 2) / (2.0 * d0 ** 2)),
        }
    elif mode == "bandpass":
        ratio_lo = np.divide(d0, d, out=np.full_like(d, 1e12), where=d > 0)
        curves = {
            "Ideal BPF": ((d >= d0) & (d <= d_hi)).astype(np.float64),
            f"Butterworth BPF (n={n})": (
                (1.0 / (1.0 + np.power(d / d_hi, 2 * n)))
                * np.where(d > 0, 1.0 / (1.0 + np.power(ratio_lo, 2 * n)), 0.0)
            ),
            "Gaussian BPF": (
                np.exp(-(d ** 2) / (2.0 * d_hi ** 2))
                * (1.0 - np.exp(-(d ** 2) / (2.0 * d0 ** 2)))
            ),
        }
    else:
        curves = {
            "Ideal LPF": (d <= d0).astype(np.float64),
            f"Butterworth LPF (n={n})": 1.0 / (1.0 + np.power(d / d0, 2 * n)),
            "Gaussian LPF": np.exp(-(d ** 2) / (2.0 * d0 ** 2)),
        }
    return d, curves
