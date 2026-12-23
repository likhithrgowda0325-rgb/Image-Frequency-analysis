"""
Module 8: Block-Based 8x8 Discrete Cosine Transform (DCT) Image Compression.

Implements the genuine JPEG-style pipeline:
1. Pad image to multiples of 8x8
2. Level-shift pixel intensities by -128
3. Forward 2D 8x8 DCT per block (cv2.dct)
4. Quantize coefficients using standard JPEG luminance/chrominance matrices scaled by quality
5. Real zig-zag serialization + zlib entropy coding to measure true compressed bitstream bytes
6. Dequantize, inverse 2D 8x8 DCT (cv2.idct), shift by +128, and crop back to original shape
7. Compute MSE, PSNR, SSIM, compression ratio, and space savings
"""

from __future__ import annotations

import io
import time
import zlib
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity as ssim_metric

from utils.image_utils import ensure_grayscale, ensure_rgb

# Standard ISO/IEC 10918-1 (JPEG) Luminance Quantization Matrix
JPEG_LUMA_Q = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
)

# Standard JPEG Chrominance Quantization Matrix
JPEG_CHROMA_Q = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float32,
)

# Precomputed 8x8 zig-zag scan indices
def _make_zigzag_indices(n: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    rows: List[int] = []
    cols: List[int] = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            r = min(s, n - 1)
            c = s - r
            while r >= 0 and c < n:
                rows.append(r)
                cols.append(c)
                r -= 1
                c += 1
        else:
            c = min(s, n - 1)
            r = s - c
            while c >= 0 and r < n:
                rows.append(r)
                cols.append(c)
                r += 1
                c -= 1
    return np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32)


_ZZ_R, _ZZ_C = _make_zigzag_indices(8)


def scale_quantization_matrix(base_q: np.ndarray, quality: int) -> np.ndarray:
    """Apply standard JPEG quality scaling formula to an 8x8 quantization matrix."""
    q = int(np.clip(quality, 1, 100))
    scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    scaled = np.floor((base_q * scale + 50.0) / 100.0)
    return np.clip(scaled, 1.0, 255.0).astype(np.float32)


def _compress_plane_8x8(
    plane: np.ndarray, q_matrix: np.ndarray
) -> Tuple[np.ndarray, bytes, int, int, np.ndarray, np.ndarray]:
    """
    Compress and reconstruct a single 2D uint8 plane via 8x8 block DCT.
    Returns (reconstructed, encoded_bytes, total_coeffs, nonzero_coeffs, sample_dct, sample_quant).
    """
    h, w = plane.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    padded = np.pad(plane.astype(np.float32), ((0, pad_h), (0, pad_w)), mode="edge") - 128.0
    ph, pw = padded.shape

    num_blocks = (ph // 8) * (pw // 8)
    quant_stream = np.empty((num_blocks, 64), dtype=np.int16)
    reconstructed = np.empty_like(padded)

    sample_r = (ph // 16) * 8
    sample_c = (pw // 16) * 8
    sample_dct = np.zeros((8, 8), dtype=np.float32)
    sample_quant = np.zeros((8, 8), dtype=np.int16)

    idx = 0
    for r in range(0, ph, 8):
        for c in range(0, pw, 8):
            block = padded[r:r + 8, c:c + 8]
            dct_blk = cv2.dct(block)
            q_blk = np.round(dct_blk / q_matrix).astype(np.int16)

            if r == sample_r and c == sample_c:
                sample_dct = dct_blk.copy()
                sample_quant = q_blk.copy()

            # Zig-zag order groups trailing zeros together for strong entropy coding
            quant_stream[idx] = q_blk[_ZZ_R, _ZZ_C]
            idx += 1

            # Dequantize + Inverse 2D DCT
            dequant_blk = q_blk.astype(np.float32) * q_matrix
            reconstructed[r:r + 8, c:c + 8] = cv2.idct(dequant_blk)

    rec_cropped = np.clip(np.round(reconstructed[:h, :w] + 128.0), 0, 255).astype(np.uint8)
    total_coeffs = int(quant_stream.size)
    nonzero_coeffs = int(np.count_nonzero(quant_stream))

    # Entropy-code the zig-zagged quantized coefficients using zlib (real compressed bytes!)
    encoded_bytes = zlib.compress(quant_stream.tobytes(), level=9)
    return rec_cropped, encoded_bytes, total_coeffs, nonzero_coeffs, sample_dct, sample_quant


def _jpeg_buffer_size(image_u8: np.ndarray, quality: int) -> int:
    """Measure real JPEG-encoded size for reference comparison."""
    buf = io.BytesIO()
    pil = Image.fromarray(image_u8, mode="L" if image_u8.ndim == 2 else "RGB")
    pil.save(buf, format="JPEG", quality=int(np.clip(quality, 1, 100)))
    return len(buf.getvalue())


def _png_buffer_size(image_u8: np.ndarray) -> int:
    buf = io.BytesIO()
    pil = Image.fromarray(image_u8, mode="L" if image_u8.ndim == 2 else "RGB")
    pil.save(buf, format="PNG")
    return len(buf.getvalue())


def dct_compress_8x8(
    image: np.ndarray, quality: int = 50, mode: str = "color"
) -> Dict[str, Any]:
    """
    Perform 8x8 block-based DCT compression in either YCrCb color or grayscale mode.
    """
    t0 = time.perf_counter()
    q = int(np.clip(quality, 1, 100))
    luma_q = scale_quantization_matrix(JPEG_LUMA_Q, q)
    chroma_q = scale_quantization_matrix(JPEG_CHROMA_Q, q)

    if mode.lower() == "color" and image.ndim == 3:
        original = ensure_rgb(image)
        ycrcb = cv2.cvtColor(original, cv2.COLOR_RGB2YCrCb)
        y_rec, y_bytes, t_y, nz_y, sample_dct, sample_quant = _compress_plane_8x8(ycrcb[:, :, 0], luma_q)
        cr_rec, cr_bytes, t_cr, nz_cr, _, _ = _compress_plane_8x8(ycrcb[:, :, 1], chroma_q)
        cb_rec, cb_bytes, t_cb, nz_cb, _, _ = _compress_plane_8x8(ycrcb[:, :, 2], chroma_q)

        rec_ycrcb = np.stack([y_rec, cr_rec, cb_rec], axis=-1)
        reconstructed = cv2.cvtColor(rec_ycrcb, cv2.COLOR_YCrCb2RGB)
        encoded_bytes = len(y_bytes) + len(cr_bytes) + len(cb_bytes) + 12  # +12B mini header
        total_coeffs = t_y + t_cr + t_cb
        nonzero_coeffs = nz_y + nz_cr + nz_cb
        ssim_val = float(ssim_metric(original, reconstructed, data_range=255, channel_axis=-1))
        abs_error = np.mean(np.abs(original.astype(np.float64) - reconstructed.astype(np.float64)), axis=-1)
    else:
        original = ensure_grayscale(image)
        reconstructed, y_bytes, total_coeffs, nonzero_coeffs, sample_dct, sample_quant = _compress_plane_8x8(
            original, luma_q
        )
        encoded_bytes = len(y_bytes) + 8
        ssim_val = float(ssim_metric(original, reconstructed, data_range=255))
        abs_error = np.abs(original.astype(np.float64) - reconstructed.astype(np.float64))

    diff = original.astype(np.float64) - reconstructed.astype(np.float64)
    mse = float(np.mean(np.square(diff)))
    psnr = float("inf") if mse <= 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))

    original_raw_bytes = int(original.nbytes)
    original_png_bytes = _png_buffer_size(original)
    jpeg_bytes = _jpeg_buffer_size(original, q)
    compression_ratio = float(original_raw_bytes / max(1, encoded_bytes))
    png_ratio = float(original_png_bytes / max(1, encoded_bytes))
    space_saving_pct = (1.0 - encoded_bytes / max(1, original_raw_bytes)) * 100.0
    zero_pct = (1.0 - nonzero_coeffs / max(1, total_coeffs)) * 100.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Amplified residual map for visual inspection of compression artifacts
    error_vis = np.clip(abs_error * 6.0, 0, 255).astype(np.uint8)

    return {
        "original": original,
        "reconstructed": reconstructed,
        "error_map": error_vis,
        "quality": q,
        "mode": mode,
        "original_raw_bytes": original_raw_bytes,
        "original_png_bytes": original_png_bytes,
        "compressed_bytes": encoded_bytes,
        "jpeg_bytes": jpeg_bytes,
        "compression_ratio": compression_ratio,
        "png_vs_dct_ratio": png_ratio,
        "space_saving_pct": space_saving_pct,
        "total_coeffs": total_coeffs,
        "nonzero_coeffs": nonzero_coeffs,
        "zero_coeff_pct": zero_pct,
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim_val,
        "quant_matrix": luma_q,
        "sample_dct_block": sample_dct,
        "sample_quant_block": sample_quant,
        "processing_time_ms": elapsed_ms,
    }


def sweep_compression_qualities(
    image: np.ndarray,
    qualities: Sequence[int] = (10, 20, 35, 50, 70, 85, 95),
    mode: str = "color",
) -> pd.DataFrame:
    """Evaluate 8x8 DCT compression across multiple quality settings for Rate-Distortion plots."""
    rows = []
    for q in qualities:
        res = dct_compress_8x8(image, quality=int(q), mode=mode)
        rows.append(
            {
                "Quality": int(q),
                "Encoded Size (KB)": round(res["compressed_bytes"] / 1024.0, 2),
                "Compression Ratio": round(res["compression_ratio"], 2),
                "Space Saving (%)": round(res["space_saving_pct"], 2),
                "Zero Coeffs (%)": round(res["zero_coeff_pct"], 2),
                "MSE": round(res["mse"], 3),
                "PSNR (dB)": round(res["psnr"], 2) if np.isfinite(res["psnr"]) else 99.9,
                "SSIM": round(res["ssim"], 4),
                "Time (ms)": round(res["processing_time_ms"], 1),
            }
        )
    return pd.DataFrame(rows)
