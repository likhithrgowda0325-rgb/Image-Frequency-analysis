"""
Module 2: Image Preprocessing algorithms (color conversion, resize, histogram
equalization, contrast, brightness, Gaussian blur, median filtering, sharpening).
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from utils.image_utils import clip_to_uint8, ensure_grayscale, ensure_rgb


def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert RGB image to single-channel grayscale using ITU-R BT.601 weights."""
    return ensure_grayscale(image)


def rgb_to_hsv(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert an RGB image to HSV color space.

    Returns:
        (hsv_array, hue_channel, saturation_channel, value_channel)
    """
    rgb = ensure_rgb(image)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return hsv, hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]


def resize_image(
    image: np.ndarray, width: int, height: int, method: str = "linear"
) -> np.ndarray:
    """Resize image using the selected interpolation kernel."""
    interp_map = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    w = max(8, int(width))
    h = max(8, int(height))
    interp = interp_map.get(method.lower(), cv2.INTER_LINEAR)
    return cv2.resize(image, (w, h), interpolation=interp)


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """
    Global histogram equalization.
    For RGB images, operates on the Y (luminance) channel in YCrCb space so hue
    and saturation remain natural instead of shifting colors independently.
    """
    if image.ndim == 2:
        return cv2.equalizeHist(image.astype(np.uint8))
    rgb = ensure_rgb(image)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def enhance_contrast(
    image: np.ndarray,
    method: str = "linear",
    alpha: float = 1.35,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
) -> np.ndarray:
    """
    Contrast enhancement via linear scaling around mid-gray or CLAHE.
    """
    if method.lower() == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=max(0.5, float(clip_limit)),
            tileGridSize=(max(2, int(tile_grid)), max(2, int(tile_grid))),
        )
        if image.ndim == 2:
            return clahe.apply(image.astype(np.uint8))
        rgb = ensure_rgb(image)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # Linear contrast scaling anchored at mean intensity
    arr = image.astype(np.float64)
    mean_val = float(np.mean(arr))
    out = (arr - mean_val) * float(alpha) + mean_val
    return clip_to_uint8(out)


def adjust_brightness(image: np.ndarray, beta: float = 0.0) -> np.ndarray:
    """Shift pixel intensity linearly by beta in [-150, +150]."""
    out = image.astype(np.float64) + float(beta)
    return clip_to_uint8(out)


def apply_gaussian_blur(
    image: np.ndarray, kernel_size: int = 5, sigma: float = 0.0
) -> np.ndarray:
    """Apply isotropic Gaussian smoothing with an odd kernel size."""
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(image, (k, k), sigmaX=float(sigma))


def apply_median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply non-linear median filter (highly effective for salt-and-pepper noise)."""
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    return cv2.medianBlur(image.astype(np.uint8), k)


def sharpen_image(
    image: np.ndarray, strength: float = 1.2, method: str = "unsharp"
) -> np.ndarray:
    """
    Sharpen image using either Unsharp Masking or a 3x3 high-boost convolution kernel.
    """
    s = float(strength)
    if method.lower() == "kernel":
        kernel = np.array(
            [[0, -s, 0], [-s, 1 + 4 * s, -s], [0, -s, 0]], dtype=np.float32
        )
        filtered = cv2.filter2D(image.astype(np.float32), cv2.CV_32F, kernel)
        return clip_to_uint8(filtered)

    # Unsharp masking: I_sharp = I + strength * (I - GaussianBlur(I))
    img_f = image.astype(np.float32)
    blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=1.5)
    sharpened = img_f + s * (img_f - blurred)
    return clip_to_uint8(sharpened)
