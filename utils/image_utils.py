"""
Image I/O, validation, conversion, export, and sample dataset generation utilities.
"""

from __future__ import annotations

import io
import os
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

SUPPORTED_FORMATS = {"JPEG", "JPG", "PNG", "BMP"}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails validation checks."""


def validate_and_load_image(uploaded_file: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Validate an uploaded Streamlit file object and decode it into an RGB uint8 array.

    Returns:
        image_rgb: np.ndarray of shape (H, W, 3), dtype uint8
        metadata: dict containing filename, format, dimensions, channels, file size, mode
    """
    if uploaded_file is None:
        raise ImageValidationError("No file was uploaded.")

    filename = getattr(uploaded_file, "name", "uploaded_image.png")
    ext = os.path.splitext(filename)[1].lower()
    if ext and ext not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file extension '{ext}'. Please upload JPG, JPEG, PNG, or BMP."
        )

    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if not raw_bytes:
        raise ImageValidationError("The uploaded file is empty.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.verify()  # Verify integrity
        pil_img = Image.open(io.BytesIO(raw_bytes))  # Re-open after verify()
        pil_img.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc

    img_format = (pil_img.format or ext.lstrip(".").upper() or "UNKNOWN").upper()
    if img_format not in SUPPORTED_FORMATS:
        raise ImageValidationError(
            f"Unsupported image format '{img_format}'. Allowed formats: JPG, JPEG, PNG, BMP."
        )

    original_mode = pil_img.mode
    if pil_img.mode == "L":
        original_channels = 1
        rgb_img = pil_img.convert("RGB")
    elif pil_img.mode in ("RGBA", "LA"):
        original_channels = 4 if pil_img.mode == "RGBA" else 2
        # Composite onto dark neutral background instead of arbitrary alpha artifacts
        bg = Image.new("RGBA", pil_img.size, (15, 23, 42, 255))
        bg.paste(pil_img.convert("RGBA"), mask=pil_img.convert("RGBA").split()[3])
        rgb_img = bg.convert("RGB")
    else:
        original_channels = len(pil_img.getbands())
        rgb_img = pil_img.convert("RGB")

    image_np = np.array(rgb_img, dtype=np.uint8)
    height, width = image_np.shape[:2]

    if height < 8 or width < 8:
        raise ImageValidationError(
            f"Image is too small ({width}x{height}). Minimum supported size is 8x8 pixels."
        )

    metadata: Dict[str, Any] = {
        "filename": filename,
        "format": img_format,
        "width": int(width),
        "height": int(height),
        "channels": int(original_channels),
        "working_channels": 3,
        "mode": original_mode,
        "file_size_bytes": len(raw_bytes),
        "file_size_kb": round(len(raw_bytes) / 1024.0, 2),
        "raw_array_bytes": int(image_np.nbytes),
        "dtype": str(image_np.dtype),
        "aspect_ratio": round(width / height, 3),
        "total_pixels": int(width * height),
    }
    return image_np, metadata


def load_image_from_path(path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load and validate an image from a local file path."""
    if not os.path.exists(path):
        raise ImageValidationError(f"File not found: {path}")
    with open(path, "rb") as f:
        raw_bytes = f.read()

    class _LocalFile:
        def __init__(self, data: bytes, name: str):
            self._data = data
            self.name = name

        def getvalue(self) -> bytes:
            return self._data

    return validate_and_load_image(_LocalFile(raw_bytes, os.path.basename(path)))


def ensure_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 image to single-channel grayscale uint8 (or copy if already 2D)."""
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0].astype(np.uint8, copy=False)
    return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Ensure image is 3-channel RGB uint8 for consistent display and export."""
    arr = normalize_to_uint8(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    return arr


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Safely convert any numeric array to uint8 in [0, 255]."""
    if arr.dtype == np.uint8:
        return arr
    arr_f = np.asarray(arr, dtype=np.float64)
    arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=255.0, neginf=0.0)
    min_val = float(np.min(arr_f))
    max_val = float(np.max(arr_f))
    if max_val - min_val < 1e-12:
        return np.zeros(arr_f.shape, dtype=np.uint8)
    scaled = (arr_f - min_val) / (max_val - min_val) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def clip_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Clip array directly to [0, 255] without rescaling contrast."""
    arr_f = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(np.round(arr_f), 0, 255).astype(np.uint8)


def format_bytes(num_bytes: float) -> str:
    """Human-readable byte size formatting."""
    if num_bytes < 1024:
        return f"{num_bytes:.0f} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes / (1024 ** 2):.2f} MB"


def array_to_image_bytes(image: np.ndarray, fmt: str = "PNG", quality: int = 92) -> bytes:
    """Encode a numpy image array to PNG or JPEG bytes for download."""
    fmt_u = fmt.upper()
    if fmt_u == "JPG":
        fmt_u = "JPEG"
    img_u8 = clip_to_uint8(image) if image.dtype != np.uint8 else image
    if img_u8.ndim == 2:
        pil_img = Image.fromarray(img_u8, mode="L")
    else:
        pil_img = Image.fromarray(ensure_rgb(img_u8), mode="RGB")

    buf = io.BytesIO()
    if fmt_u == "JPEG":
        pil_img.convert("RGB").save(buf, format="JPEG", quality=int(quality), optimize=True)
    else:
        pil_img.save(buf, format="PNG")
    return buf.getvalue()


def figure_to_bytes(fig: Any, fmt: str = "PNG", dpi: int = 150) -> bytes:
    """Render a Matplotlib figure to image bytes for download."""
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format=fmt.lower(),
        dpi=dpi,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )
    return buf.getvalue()


def save_output_image(image: np.ndarray, output_dir: str, filename: str, fmt: str = "PNG") -> str:
    """Persist a processed image to the outputs directory and return its path."""
    os.makedirs(output_dir, exist_ok=True)
    safe_name = os.path.basename(filename)
    path = os.path.join(output_dir, safe_name)
    data = array_to_image_bytes(image, fmt=fmt)
    with open(path, "wb") as f:
        f.write(data)
    return path


def generate_sample_images(dataset_dir: str) -> Dict[str, str]:
    """
    Generate built-in sample images inside dataset_dir so users can immediately
    test Fourier analysis, filtering, segmentation, texture features, and DCT compression.
    Uses real scikit-image sample photographs plus a synthetic multi-frequency test pattern.
    """
    os.makedirs(dataset_dir, exist_ok=True)
    samples: Dict[str, str] = {}

    # 1. Real photograph (Cameraman — classic DIP benchmark image)
    cam_path = os.path.join(dataset_dir, "cameraman_benchmark.png")
    if not os.path.exists(cam_path):
        try:
            from skimage import data as skdata

            cam = skdata.camera()
            Image.fromarray(cam).convert("RGB").save(cam_path)
        except Exception:
            pass
    if os.path.exists(cam_path):
        samples["Cameraman (DIP Benchmark)"] = cam_path

    # 2. Color real photograph (Astronaut — great for RGB, HSV, GLCM, compression)
    astro_path = os.path.join(dataset_dir, "astronaut_color.png")
    if not os.path.exists(astro_path):
        try:
            from skimage import data as skdata

            astro = skdata.astronaut()
            Image.fromarray(astro).save(astro_path)
        except Exception:
            pass
    if os.path.exists(astro_path):
        samples["Astronaut (Color Scene)"] = astro_path

    # 3. Synthetic coins / objects photo (Coins — ideal for segmentation & shape features)
    coins_path = os.path.join(dataset_dir, "coins_segmentation.png")
    if not os.path.exists(coins_path):
        try:
            from skimage import data as skdata

            coins = skdata.coins()
            Image.fromarray(coins).convert("RGB").save(coins_path)
        except Exception:
            pass
    if os.path.exists(coins_path):
        samples["Coins (Segmentation & Texture)"] = coins_path

    # 4. Synthetic Multi-Frequency Pattern (shows crystal-clear FFT Dirac spikes!)
    freq_path = os.path.join(dataset_dir, "multi_frequency_pattern.png")
    if not os.path.exists(freq_path):
        n = 512
        y, x = np.mgrid[0:n, 0:n]
        # Low-frequency smooth wave + diagonal mid-freq + high-freq grid + crisp shapes
        low_wave = 0.35 * np.sin(2 * np.pi * x / 128.0)
        diag_wave = 0.28 * np.sin(2 * np.pi * (x * 12 + y * 8) / n)
        high_wave = 0.18 * np.cos(2 * np.pi * (x * 36 - y * 24) / n)
        # Subtle concentric radial chirp in corner
        r = np.sqrt((x - n * 0.5) ** 2 + (y - n * 0.5) ** 2)
        envelope = np.exp(-((r - 120) ** 2) / (2 * 60 ** 2))
        ring = 0.22 * envelope * np.cos(0.18 * r)
        signal = 0.5 + low_wave + diag_wave + high_wave + ring
        gray = np.clip(signal * 255.0, 0, 255).astype(np.uint8)
        # Add clean crisp geometric overlay for sharp high-frequency edges
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        cv2.circle(rgb, (256, 256), 54, (230, 180, 255), 3)
        cv2.rectangle(rgb, (64, 64), (160, 160), (96, 210, 255), 3)
        cv2.rectangle(rgb, (352, 352), (448, 448), (190, 130, 255), -1)
        Image.fromarray(rgb).save(freq_path)
    if os.path.exists(freq_path):
        samples["Multi-Frequency Grating (FFT Demo)"] = freq_path

    return samples
