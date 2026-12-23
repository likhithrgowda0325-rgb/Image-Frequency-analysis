"""
Module 6: Image Segmentation, Edge Detection, and Morphological Operations.

Implements:
- Binary thresholding
- Adaptive thresholding (Gaussian / Mean)
- Otsu's automatic thresholding
- Canny edge detection
- Sobel edge detection (Gx, Gy, magnitude)
- Morphological erosion, dilation, opening, closing
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from utils.image_utils import ensure_grayscale, normalize_to_uint8


def binary_threshold(
    image: np.ndarray, threshold: int = 127, inverse: bool = False
) -> np.ndarray:
    """Apply global binary thresholding."""
    gray = ensure_grayscale(image)
    flag = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, int(threshold), 255, flag)
    return mask


def adaptive_threshold(
    image: np.ndarray,
    method: str = "gaussian",
    block_size: int = 11,
    c: int = 2,
    inverse: bool = False,
) -> np.ndarray:
    """Apply local adaptive thresholding for uneven illumination."""
    gray = ensure_grayscale(image)
    b = max(3, int(block_size))
    if b % 2 == 0:
        b += 1
    adaptive_method = (
        cv2.ADAPTIVE_THRESH_MEAN_C
        if method.lower() == "mean"
        else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    )
    thresh_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(gray, 255, adaptive_method, thresh_type, b, int(c))


def otsu_threshold(
    image: np.ndarray, blur_before: bool = True, inverse: bool = False
) -> Tuple[np.ndarray, float]:
    """
    Automatic global thresholding using Otsu's inter-class variance maximization.

    Returns:
        (binary_mask, optimal_threshold)
    """
    gray = ensure_grayscale(image)
    work = cv2.GaussianBlur(gray, (5, 5), 0) if blur_before else gray
    flag = (cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
    thresh_val, mask = cv2.threshold(work, 0, 255, flag)
    return mask, float(thresh_val)


def canny_edge_detection(
    image: np.ndarray,
    low_threshold: int = 80,
    high_threshold: int = 160,
    blur_kernel: int = 5,
) -> np.ndarray:
    """Multi-stage Canny edge detector with optional Gaussian pre-smoothing."""
    gray = ensure_grayscale(image)
    if blur_kernel >= 3:
        k = int(blur_kernel)
        if k % 2 == 0:
            k += 1
        gray = cv2.GaussianBlur(gray, (k, k), 1.2)
    low = int(min(low_threshold, high_threshold - 1)) if high_threshold > 1 else 0
    high = int(max(low + 1, high_threshold))
    return cv2.Canny(gray, low, high)


def sobel_edge_detection(
    image: np.ndarray, ksize: int = 3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute horizontal (Gx), vertical (Gy), and combined gradient magnitude using Sobel.

    Returns:
        (magnitude_uint8, abs_gx_uint8, abs_gy_uint8)
    """
    gray = ensure_grayscale(image).astype(np.float64)
    k = int(ksize)
    if k not in (1, 3, 5, 7):
        k = 3
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return normalize_to_uint8(mag), normalize_to_uint8(np.abs(gx)), normalize_to_uint8(np.abs(gy))


def morphological_operation(
    image: np.ndarray,
    operation: str = "erosion",
    kernel_size: int = 5,
    shape: str = "rect",
    iterations: int = 1,
) -> np.ndarray:
    """
    Apply morphological erosion, dilation, opening, or closing to a binary/grayscale mask.
    """
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    shape_map = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    se = cv2.getStructuringElement(shape_map.get(shape.lower(), cv2.MORPH_RECT), (k, k))
    iters = max(1, int(iterations))
    op = operation.lower()

    if op == "erosion":
        return cv2.erode(image, se, iterations=iters)
    if op == "dilation":
        return cv2.dilate(image, se, iterations=iters)
    if op == "opening":
        return cv2.morphologyEx(image, cv2.MORPH_OPEN, se, iterations=iters)
    if op == "closing":
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, se, iterations=iters)
    raise ValueError(f"Unknown morphological operation: {operation}")
