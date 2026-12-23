# IMAGE FREQUENCY ANALYSIS
**AI-Based Intelligent Image Processing and Analysis System**  
*Course Code: DSC4019 — Digital Image Processing (Mini Project)*

An interactive, modular web application built with **Streamlit, OpenCV, NumPy, SciPy, Scikit-image, Pandas, Matplotlib, and Pillow** for analyzing digital images in both the **spatial domain** and the **frequency domain**.

---

## Features & Modules

1. **Home Dashboard** — Overview, objectives, Spatial vs Frequency domain guide, workflow diagram, and technology stack.
2. **Image Upload (Acquisition)** — Upload and validate `JPG`, `JPEG`, `PNG`, and `BMP` images (plus 4 built-in benchmark images in `dataset/`). Displays dimensions, file size, channels, aspect ratio, and color histogram.
3. **Preprocessing** — RGB → Grayscale, RGB → HSV (H/S/V channels), resizing, histogram equalization, contrast enhancement (Linear & CLAHE), brightness adjustment, Gaussian blur, median filtering, and sharpening with before/after comparisons.
4. **Fourier Transform & Frequency Analysis (Core Module)** — Real **NumPy 2D FFT** (`np.fft.fft2` + `fftshift`) and **OpenCV 2D DFT** (`cv2.dft`) cross-validation, magnitude & log-magnitude spectra, phase spectrum, real/imaginary components, 3D surface plot, radial power profile, Parseval energy bands, magnitude-only vs phase-only reconstructions, and interactive frequency-coordinate inspector.
5. **Frequency-Domain Filtering** — Interactive **Ideal, Butterworth, and Gaussian Low-Pass & High-Pass** filters plus **Band-Pass** filter with cutoff sliders, filter order control, 4-panel pipeline visualization (Original, Mask, Filtered Spectrum, Reconstructed Output), and 1D radial transfer-function comparison curves.
6. **Image Enhancement** — Noise removal (Non-Local Means, Bilateral, Median, Gaussian), smoothing, sharpening, contrast improvement (CLAHE, Gamma, Stretch), histogram equalization, edge enhancement, and optional synthetic noise injection to verify denoising gains.
7. **Segmentation & Edge Detection** — Binary, Adaptive (Mean/Gaussian), and Otsu thresholding, Canny and Sobel (`Gx`, `Gy`, magnitude) edge detectors, and morphological Erosion, Dilation, Opening, and Closing.
8. **Feature Extraction** — Colour histograms, intensity moments & Shannon entropy, **GLCM** texture descriptors (Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM across 0°/45°/90°/135°), frequency-domain energy features, and contour shape descriptors. Exportable as **CSV**.
9. **Image Compression** — Real **8×8 block-based DCT** compression with standard JPEG luminance/chrominance quantization scaling, zig-zag scan + zlib entropy coding for genuine bitstream size measurement, residual error map, Rate–Distortion sweep curve, PSNR, MSE, SSIM, and compression ratio.
10. **Performance Evaluation** — Unified benchmark table and charts comparing MSE, PSNR, SSIM, compression ratio, processing time, and image dimensions across frequency filters, spatial enhancements, and DCT compression, with downloadable evaluation report.
11. **About Project** — Course metadata, objectives, methodology, algorithms, real-world applications, and limitations.

---

## Project Structure

```text
Image_Frequency_Analysis/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── modules/
│   ├── preprocessing.py
│   ├── frequency_analysis.py
│   ├── frequency_filters.py
│   ├── enhancement.py
│   ├── segmentation.py
│   ├── feature_extraction.py
│   ├── compression.py
│   └── evaluation.py
├── utils/
│   ├── image_utils.py
│   └── visualization.py
├── dataset/
└── outputs/
```

---

## Quick Start

### 1. Install Dependencies
```bash
cd Image_Frequency_Analysis
pip install -r requirements.txt
```

### 2. Run the Application
```bash
streamlit run app.py
```

The application opens automatically at `http://localhost:8501`.
If you are using the preconfigured Conda environment on this machine:
```bash
/opt/anaconda3-pbe/envs/anaconda-2026.07/bin/streamlit run app.py
```
