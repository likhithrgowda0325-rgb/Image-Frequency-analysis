"""
Module 5: Image Enhancement algorithms.

Includes noise removal, smoothing, sharpening, contrast improvement,
histogram equalization, edge enhancement, and optional controlled noise injection
so users can quantitatively verify denoising performance.
"""

from __future__ import annotations

import cv2
import numpy as np

from utils.image_utils import clip_to_uint8, ensure_grayscale, ensure_rgb


def add_synthetic_noise(
    image: np.ndarray, noise_type: str = "gaussian", amount: float = 0.04, seed: int = 42
) -> np.ndarray:
    """Inject reproducible Gaussian or Salt-and-Pepper noise for testing denoising."""
    rng = np.random.default_rng(seed)
    if noise_type.lower() == "salt_pepper":
        noisy = image.copy()
        prob = float(np.clip(amount, 0.001, 0.35))
        if noisy.ndim == 3:
            mask = rng.random(noisy.shape[:2])
            noisy[mask < prob / 2.0] = 0
            noisy[mask > 1.0 - prob / 2.0] = 255
        else:
            mask = rng.random(noisy.shape)
            noisy[mask < prob / 2.0] = 0
            noisy[mask > 1.0 - prob / 2.0] = 255
        return noisy

    # Additive zero-mean Gaussian noise
    sigma = float(np.clip(amount, 0.005, 0.5)) * 255.0
    noise = rng.normal(0.0, sigma, image.shape)
    return clip_to_uint8(image.astype(np.float64) + noise)


def remove_noise(
    image: np.ndarray, method: str = "nlm", strength: float = 10.0
) -> np.ndarray:
    """
    Denoise an image using one of four classical/modern spatial filters:
      - nlm: Fast Non-Local Means Denoising
      - bilateral: Edge-preserving bilateral filter
      - median: Median filter (best for impulse / salt-and-pepper noise)
      - gaussian: Gaussian smoothing
    """
    m = method.lower()
    s = max(1.0, float(strength))
    if m == "nlm":
        h_val = float(np.clip(s, 1.0, 35.0))
        if image.ndim == 3:
            return cv2.fastNlMeansDenoisingColored(ensure_rgb(image), None, h_val, h_val, 7, 21)
        return cv2.fastNlMeansDenoising(ensure_grayscale(image), None, h_val, 7, 21)
    if m == "bilateral":
        d = int(np.clip(round(s / 2.0) * 2 + 1, 5, 15))
        sigma = s * 4.5
        return cv2.bilateralFilter(image.astype(np.uint8), d, sigmaColor=sigma, sigmaSpace=sigma)
    if m == "median":
        k = int(np.clip(round(s / 3.0), 3, 11))
        if k % 2 == 0:
            k += 1
        return cv2.medianBlur(image.astype(np.uint8), k)
    # Gaussian fallback
    k = int(np.clip(round(s / 2.5), 3, 15))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(image.astype(np.uint8), (k, k), 0)


def smooth_image(
    image: np.ndarray, kernel_size: int = 5, method: str = "gaussian"
) -> np.ndarray:
    """Apply smoothing via Gaussian, Box (Average), or Bilateral filter."""
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    m = method.lower()
    if m == "box":
        return cv2.blur(image.astype(np.uint8), (k, k))
    if m == "bilateral":
        return cv2.bilateralFilter(image.astype(np.uint8), k, sigmaColor=k * 12, sigmaSpace=k * 12)
    return cv2.GaussianBlur(image.astype(np.uint8), (k, k), 0)


def sharpen_enhancement(
    image: np.ndarray, strength: float = 1.2, method: str = "unsharp"
) -> np.ndarray:
    """Sharpen image via Unsharp Masking or Laplacian enhancement."""
    s = float(strength)
    img_f = image.astype(np.float32)
    if method.lower() == "laplacian":
        lap = cv2.Laplacian(img_f, cv2.CV_32F, ksize=3)
        return clip_to_uint8(img_f - s * lap * 0.4)
    blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=1.6)
    return clip_to_uint8(img_f + s * (img_f - blur))


def improve_contrast(
    image: np.ndarray, method: str = "clahe", param: float = 1.3
) -> np.ndarray:
    """
    Improve image contrast using:
      - clahe: Contrast-Limited Adaptive Histogram Equalization (clip limit = param)
      - gamma: Power-law gamma correction (gamma = param)
      - stretch: Percentile linear contrast stretching
    """
    m = method.lower()
    if m == "gamma":
        gamma = max(0.15, float(param))
        lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255.0 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(image.astype(np.uint8), lut)
    if m == "stretch":
        arr = image.astype(np.float64)
        low_p = float(np.clip(param, 0.5, 10.0))
        if arr.ndim == 3:
            out = np.empty_like(arr)
            for c in range(3):
                p2, p98 = np.percentile(arr[:, :, c], (low_p, 100.0 - low_p))
                out[:, :, c] = (arr[:, :, c] - p2) / (p98 - p2 + 1e-9) * 255.0
            return clip_to_uint8(out)
        p2, p98 = np.percentile(arr, (low_p, 100.0 - low_p))
        return clip_to_uint8((arr - p2) / (p98 - p2 + 1e-9) * 255.0)

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=max(0.5, float(param)), tileGridSize=(8, 8))
    if image.ndim == 2:
        return clahe.apply(image.astype(np.uint8))
    lab = cv2.cvtColor(ensure_rgb(image), cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def equalize_histogram(image: np.ndarray, adaptive: bool = False, clip_limit: float = 2.0) -> np.ndarray:
    """Global or adaptive (CLAHE) histogram equalization."""
    if adaptive:
        return improve_contrast(image, method="clahe", param=clip_limit)
    if image.ndim == 2:
        return cv2.equalizeHist(image.astype(np.uint8))
    ycrcb = cv2.cvtColor(ensure_rgb(image), cv2.COLOR_RGB2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def enhance_edges(
    image: np.ndarray, strength: float = 1.0, method: str = "sobel_overlay"
) -> np.ndarray:
    """
    Emphasize structural edges using either Sobel gradient overlay or High-Boost filtering.
    """
    s = float(strength)
    if method.lower() == "high_boost":
        img_f = image.astype(np.float32)
        low = cv2.GaussianBlur(img_f, (9, 9), 2.2)
        high = img_f - low
        return clip_to_uint8(img_f + s * high)

    gray = ensure_grayscale(image).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx ** 2 + gy ** 2)
    edge_norm = edge_mag / (np.max(edge_mag) + 1e-9) * 255.0

    if image.ndim == 3:
        edge_rgb = np.stack([edge_norm] * 3, axis=-1)
        return clip_to_uint8(image.astype(np.float32) + s * edge_rgb * 0.45)
    return clip_to_uint8(gray + s * edge_norm * 0.45)
