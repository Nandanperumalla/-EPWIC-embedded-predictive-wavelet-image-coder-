# EPWIC Full-Stack Web Application - Complete Project Codebase

This document contains the entire project development and source code for the EPWIC (Embedded Predictive Wavelet Image Coder) Web Application. It combines all the backend logic, server configuration, frontend assets, and documentation into a single reference file.

## Project Structure

- `README.md` & `HOW_TO_RUN.md` - Project documentation and setup instructions.
- `requirements.txt` - Python dependencies.
- `main.py` - Core mathematical logic for Haar wavelet decomposition, static probability modeling, and arithmetic coding demonstration.
- `server.py` - FastAPI backend server to handle image uploads and serve the web interface.
- `static/index.html` - Frontend layout with modern UI elements.
- `static/style.css` - Premium glassmorphism styling and responsive design.
- `static/script.js` - Frontend interactivity, image drag-and-drop handling, and API communication.

---

## 1. Documentation Files

### `README.md`
```markdown
# EPWIC Full-Stack Web Application

Project title: Demonstrate EPWIC: Embedded Predictive Wavelet Image Coder

This project has been transformed from a standalone Python script into a fully functional, premium web application with a modern glassmorphic interface and a FastAPI backend.

## How to run

1. Activate your virtual environment:
   ```bash
   source venv/bin/activate
   ```

2. Install requirements (if not already done):
   ```bash
   pip install -r requirements.txt
   ```

3. Start the FastAPI backend server:
   ```bash
   uvicorn server:app --host 0.0.0.0 --port 8000
   ```

4. Open your browser and navigate to **http://localhost:8000**

## Features

### Frontend (Web Interface)
- Premium dark-themed glassmorphism aesthetic.
- Drag-and-drop image upload.
- Dynamic visualization of original image and wavelet subbands (Level 1 and Level 2).
- Real-time display of progressive reconstructions and their associated PSNR/MSE metrics.
- One-click download options for final reconstructed images and metrics data.

### Backend & Core Logic
- Exposes a REST API (`/upload`) to handle image ingestion and invoke compression logic seamlessly.
- Grayscale image loading and formatting.
- 2-Level Haar wavelet decomposition.
- Wavelet coefficient array conversion, sign and magnitude separation, and bitplane extraction.
- Static probability modeling for each bitplane and arithmetic coding demonstration.
- Progressive image reconstruction via inverse wavelet transforms.
- Calculation of PSNR, MSE, and compression-ratio metrics.
```

### `HOW_TO_RUN.md`
```markdown
# How to Run EPWIC Image Compressor Web App

Follow these simple steps to run the EPWIC (Embedded Predictive Wavelet Image Coder) full-stack web application.

## Prerequisites

Make sure you have Python 3 installed on your machine. We recommend using a virtual environment to avoid conflicts with your system packages.

## Step 1: Set Up the Environment

1. Open your terminal and navigate to the project directory:
   ```bash
   cd /Users/nandanp/Desktop/EPWIC_Final_Code
   ```
2. Create a new virtual environment (you only need to do this the first time):
   ```bash
   python3 -m venv venv
   ```
3. Activate the virtual environment:
   ```bash
   source venv/bin/activate
   ```
   *(You should see `(venv)` appear at the beginning of your terminal prompt indicating that the virtual environment is active.)*

## Step 2: Install Dependencies

With the virtual environment activated, install the required packages using `pip`:

```bash
pip install -r requirements.txt
```

## Step 3: Start the Web Server

Instead of running a single script from the command line, you now launch the local web server:

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

## Step 4: Access the Web Application

1. Open your web browser (Chrome, Firefox, Safari, etc.).
2. Go to **http://localhost:8000**
3. Use the beautiful drag-and-drop interface to upload any image and see the wavelet decomposition and progressive reconstructions in real-time!

## Stopping the Server
When you are done, simply go back to your terminal and press `Ctrl+C` to stop the web server.

> [!NOTE]
> If you close your terminal or restart your computer, you will need to re-run `source venv/bin/activate` and the `uvicorn` command to start the app again.
```

---

## 2. Backend Files

### `requirements.txt`
```txt
numpy
opencv-python
pywavelets
matplotlib
fastapi
uvicorn
python-multipart
```

### `main.py`
```python
import os
import cv2
import pywt
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================
# EPWIC FINAL IMPLEMENTATION
# Demonstrate EPWIC: Embedded Predictive Wavelet Image Coder
#
# This is a simplified final project implementation inspired by
# EPWIC. It includes:
#   1. Image preprocessing
#   2. Wavelet transform
#   3. Bitplane coding
#   4. Static probability model
#   5. Arithmetic coding demonstration
#   6. Progressive reconstruction
#   7. PSNR and MSE evaluation
# ============================================================


OUTPUT_DIR = "outputs"


def create_output_folder():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


def load_grayscale_image(path, size=(256, 256)):
    """
    Loads image in grayscale and resizes it.
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(
            f"Image not found: {path}\n"
            "Please place your input image in the project folder as image.jpg"
        )

    img = cv2.resize(img, size)
    img = img.astype(np.float32)
    return img


def calculate_mse(original, reconstructed):
    """
    Mean Squared Error.
    """
    return np.mean((original - reconstructed) ** 2)


def calculate_psnr(original, reconstructed):
    """
    Peak Signal-to-Noise Ratio.
    """
    mse = calculate_mse(original, reconstructed)

    if mse == 0:
        return 99.0

    return 20 * np.log10(255.0 / np.sqrt(mse))


def wavelet_decompose(img, wavelet_name="haar", level=2):
    """
    Performs 2D wavelet decomposition.
    """
    coeffs = pywt.wavedec2(img, wavelet_name, level=level)
    coeff_array, coeff_slices = pywt.coeffs_to_array(coeffs)
    return coeffs, coeff_array, coeff_slices


def extract_bitplanes(coeff_array):
    """
    Converts wavelet coefficients into sign and magnitude,
    then extracts bitplanes from most significant bit to least significant bit.
    """
    coeff_int = np.round(coeff_array).astype(np.int32)

    sign = np.sign(coeff_int)
    magnitude = np.abs(coeff_int).astype(np.int32)

    max_value = np.max(magnitude)

    if max_value == 0:
        total_bits = 1
    else:
        total_bits = int(np.floor(np.log2(max_value))) + 1

    bitplanes = []

    for bit_position in range(total_bits - 1, -1, -1):
        plane = ((magnitude >> bit_position) & 1).astype(np.uint8)
        bitplanes.append({
            "bit_position": bit_position,
            "plane": plane
        })

    return sign, magnitude, bitplanes, total_bits


def probability_model(bitplanes):
    """
    Static probability model.
    Calculates P(0) and P(1) for each bitplane.
    """
    models = []

    for item in bitplanes:
        plane = item["plane"]
        bits = plane.flatten()

        p1 = np.mean(bits)
        p0 = 1.0 - p1

        # Avoid zero probability
        epsilon = 1e-9
        p0 = max(p0, epsilon)
        p1 = max(p1, epsilon)

        # Normalize again
        total = p0 + p1
        p0 = p0 / total
        p1 = p1 / total

        models.append({
            "bit_position": item["bit_position"],
            "p0": p0,
            "p1": p1,
            "zeros": int(np.sum(bits == 0)),
            "ones": int(np.sum(bits == 1)),
            "total_bits": len(bits)
        })

    return models


def arithmetic_encode_demo(bits, p0, p1):
    """
    Demonstration of arithmetic coding principle.

    Note:
    A real production arithmetic coder uses integer interval scaling.
    This float-based encoder is used to demonstrate the EPWIC coding stage.
    For long bitstreams, floating-point precision becomes limited, so this
    function is applied to sample blocks only.
    """
    low = 0.0
    high = 1.0

    for bit in bits:
        range_width = high - low
        split = low + range_width * p0

        if bit == 0:
            high = split
        else:
            low = split

        # Stop if interval becomes too small for floating point demo.
        if high - low < 1e-15:
            break

    return (low + high) / 2.0, high - low


def run_arithmetic_coding_demo(bitplanes, models, sample_size=1024):
    """
    Applies arithmetic coding demonstration to a limited number of bits
    from each bitplane.
    """
    encoded_info = []

    for item, model in zip(bitplanes, models):
        plane = item["plane"]
        bits = plane.flatten()[:sample_size]

        code_value, interval_width = arithmetic_encode_demo(
            bits,
            model["p0"],
            model["p1"]
        )

        encoded_info.append({
            "bit_position": item["bit_position"],
            "code_value": code_value,
            "interval_width": interval_width,
            "sample_bits_encoded": len(bits),
            "p0": model["p0"],
            "p1": model["p1"]
        })

    return encoded_info


def reconstruct_from_bitplanes(sign, selected_bitplanes, coeff_shape):
    """
    Reconstructs coefficient array from selected bitplanes.
    """
    reconstructed_magnitude = np.zeros(coeff_shape, dtype=np.int32)

    for item in selected_bitplanes:
        bit_position = item["bit_position"]
        plane = item["plane"].astype(np.int32)
        reconstructed_magnitude += plane << bit_position

    reconstructed_coeff_array = sign * reconstructed_magnitude
    return reconstructed_coeff_array


def inverse_wavelet_reconstruct(coeff_array, coeff_slices, wavelet_name="haar"):
    """
    Performs inverse wavelet reconstruction.
    """
    coeffs = pywt.array_to_coeffs(
        coeff_array,
        coeff_slices,
        output_format="wavedec2"
    )

    reconstructed = pywt.waverec2(coeffs, wavelet_name)
    reconstructed = np.clip(reconstructed, 0, 255)
    return reconstructed


def save_image(path, image):
    """
    Saves grayscale image.
    """
    cv2.imwrite(path, image.astype(np.uint8))


def estimate_raw_bitplane_size(bitplanes):
    """
    Raw embedded bitstream size before entropy coding.
    """
    total_bits = 0

    for item in bitplanes:
        total_bits += item["plane"].size

    return total_bits


def estimate_entropy_coded_size(models):
    """
    Estimates ideal entropy-coded size using:
        -log2(probability)
    This is a theoretical estimate for the arithmetic coding stage.
    """
    total_bits = 0.0

    for model in models:
        zeros = model["zeros"]
        ones = model["ones"]
        p0 = model["p0"]
        p1 = model["p1"]

        total_bits += zeros * (-np.log2(p0))
        total_bits += ones * (-np.log2(p1))

    return total_bits


def create_progressive_figure(original, reconstructions):
    """
    Creates a single figure showing original and progressive reconstructions.
    """
    total_images = 1 + len(reconstructions)

    plt.figure(figsize=(4 * total_images, 5))

    plt.subplot(1, total_images, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original")
    plt.axis("off")

    for index, item in enumerate(reconstructions):
        plt.subplot(1, total_images, index + 2)
        plt.imshow(item["image"], cmap="gray")
        plt.title(
            f'{item["stage_name"]}\n'
            f'PSNR: {item["psnr"]:.2f} dB'
        )
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "progressive_result.png"), dpi=200)
    plt.show()


def write_metrics(
    original_size_bits,
    raw_bitplane_bits,
    entropy_estimated_bits,
    reconstructions,
    models,
    encoded_info
):
    """
    Writes project metrics to outputs/metrics.txt.
    """
    metrics_path = os.path.join(OUTPUT_DIR, "metrics.txt")

    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("EPWIC Final Implementation Metrics\n")
        f.write("==================================\n\n")

        f.write("Original image size estimate:\n")
        f.write(f"{original_size_bits} bits\n\n")

        f.write("Raw bitplane stream size:\n")
        f.write(f"{raw_bitplane_bits} bits\n\n")

        f.write("Estimated entropy-coded size:\n")
        f.write(f"{entropy_estimated_bits:.2f} bits\n\n")

        if entropy_estimated_bits > 0:
            compression_ratio = original_size_bits / entropy_estimated_bits
            f.write("Estimated compression ratio:\n")
            f.write(f"{compression_ratio:.2f}:1\n\n")

        f.write("Progressive reconstruction results:\n")
        for item in reconstructions:
            f.write(
                f'{item["stage_name"]}: '
                f'MSE = {item["mse"]:.4f}, '
                f'PSNR = {item["psnr"]:.4f} dB\n'
            )

        f.write("\nProbability model per bitplane:\n")
        for model in models:
            f.write(
                f'Bitplane {model["bit_position"]}: '
                f'P(0)={model["p0"]:.6f}, '
                f'P(1)={model["p1"]:.6f}, '
                f'zeros={model["zeros"]}, '
                f'ones={model["ones"]}\n'
            )

        f.write("\nArithmetic coding demonstration:\n")
        for info in encoded_info:
            f.write(
                f'Bitplane {info["bit_position"]}: '
                f'code={info["code_value"]:.12f}, '
                f'interval_width={info["interval_width"]:.12e}, '
                f'sample_bits={info["sample_bits_encoded"]}\n'
            )


def run_compression(image_path="image.jpg"):
    create_output_folder()

    print("Loading image...")
    original = load_grayscale_image(image_path, size=(256, 256))
    save_image(os.path.join(OUTPUT_DIR, "original.png"), original)

    print("Performing wavelet decomposition...")
    coeffs, coeff_array, coeff_slices = wavelet_decompose(
        original,
        wavelet_name="haar",
        level=2
    )

    # ================================
    # Display Wavelet Subbands
    # ================================
    def normalize_for_display(x):
        x = np.abs(x)
        if np.max(x) == 0:
            return x
        return (x / np.max(x)) * 255

    # coeffs format:
    # coeffs[0] = LL2
    # coeffs[1] = (LH2, HL2, HH2)
    # coeffs[2] = (LH1, HL1, HH1)
    LL2 = coeffs[0]
    LH2, HL2, HH2 = coeffs[1]
    LH1, HL1, HH1 = coeffs[2]

    # Reconstruct LL1 for display purposes
    LL1 = pywt.idwt2((LL2, (LH2, HL2, HH2)), "haar")

    subbands = [
        ("Level 1: LL1", LL1),
        ("Level 1: LH1", LH1),
        ("Level 1: HL1", HL1),
        ("Level 1: HH1", HH1),
        ("Level 2: LL2", LL2),
        ("Level 2: LH2", LH2),
        ("Level 2: HL2", HL2),
        ("Level 2: HH2", HH2),
    ]

    plt.figure(figsize=(14, 8))
    for i, (title, band) in enumerate(subbands):
        plt.subplot(2, 4, i + 1)
        plt.imshow(normalize_for_display(band), cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/wavelet_subbands.png", dpi=200)
    plt.show()

    print("Extracting bitplanes...")
    sign, magnitude, bitplanes, total_bits = extract_bitplanes(coeff_array)

    print(f"Total bitplanes extracted: {total_bits}")

    print("Building static probability model...")
    models = probability_model(bitplanes)

    print("Running arithmetic coding demonstration...")
    encoded_info = run_arithmetic_coding_demo(bitplanes, models)

    print("Performing progressive reconstruction...")

    # Reconstruction stages.
    # These values mean: use first N most significant bitplanes.
    possible_stages = [1, 2, 4, len(bitplanes)]
    stages = []

    for s in possible_stages:
        if s <= len(bitplanes) and s not in stages:
            stages.append(s)

    reconstructions = []

    for stage in stages:
        selected_bitplanes = bitplanes[:stage]

        reconstructed_coeff_array = reconstruct_from_bitplanes(
            sign,
            selected_bitplanes,
            coeff_array.shape
        )

        reconstructed_image = inverse_wavelet_reconstruct(
            reconstructed_coeff_array,
            coeff_slices,
            wavelet_name="haar"
        )

        mse_value = calculate_mse(original, reconstructed_image)
        psnr_value = calculate_psnr(original, reconstructed_image)

        if stage == len(bitplanes):
            stage_name = "Full bitplanes"
            filename = "reconstruction_full_bitplanes.png"
        else:
            stage_name = f"{stage} bitplanes"
            filename = f"reconstruction_{stage}_bitplanes.png"

        save_image(os.path.join(OUTPUT_DIR, filename), reconstructed_image)

        reconstructions.append({
            "stage": stage,
            "stage_name": stage_name,
            "image": reconstructed_image,
            "mse": mse_value,
            "psnr": psnr_value,
            "filename": filename
        })

        print(f"{stage_name}: MSE={mse_value:.4f}, PSNR={psnr_value:.2f} dB")

    original_size_bits = original.size * 8
    raw_bitplane_bits = estimate_raw_bitplane_size(bitplanes)
    entropy_estimated_bits = estimate_entropy_coded_size(models)

    print("Saving metrics...")
    write_metrics(
        original_size_bits,
        raw_bitplane_bits,
        entropy_estimated_bits,
        reconstructions,
        models,
        encoded_info
    )

    print("Creating progressive result figure...")
    create_progressive_figure(original, reconstructions)

    print("\nDONE.")
    print("Check the outputs folder for images and metrics.")
    print("Main output figure: outputs/progressive_result.png")
    print("Metrics file: outputs/metrics.txt")

    return {
        "original_size_bits": original_size_bits,
        "raw_bitplane_bits": raw_bitplane_bits,
        "entropy_estimated_bits": entropy_estimated_bits,
        "compression_ratio": original_size_bits / entropy_estimated_bits if entropy_estimated_bits > 0 else 0,
        "reconstructions": reconstructions
    }


if __name__ == "__main__":
    run_compression()
```

### `server.py`
```python
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
from main import run_compression

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("uploads", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("static", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    return FileResponse("static/index.html")

@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    file_location = f"uploads/{file.filename}"
    with open(file_location, "wb+") as file_object:
        shutil.copyfileobj(file.file, file_object)
    
    try:
        metrics = run_compression(image_path=file_location)
        
        # Make metrics JSON serializable
        safe_metrics = {
            "original_size_bits": int(metrics["original_size_bits"]),
            "raw_bitplane_bits": int(metrics["raw_bitplane_bits"]),
            "entropy_estimated_bits": float(metrics["entropy_estimated_bits"]),
            "compression_ratio": float(metrics["compression_ratio"]),
            "reconstructions": []
        }
        
        for r in metrics["reconstructions"]:
            safe_metrics["reconstructions"].append({
                "stage_name": r["stage_name"],
                "mse": float(r["mse"]),
                "psnr": float(r["psnr"]),
                "filename": r["filename"]
            })
            
        return {"status": "success", "metrics": safe_metrics}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/outputs/{filename}")
def get_output_file(filename: str):
    file_path = os.path.join("outputs", filename)
    if os.path.exists(file_path):
        return FileResponse(file_path)
    return {"status": "error", "message": "File not found"}
```

---

## 3. Frontend Files (Static)

### `static/index.html`
```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EPWIC Image Compressor</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="/static/style.css">
</head>
<body>
    <div class="app-container">
        <!-- Hero Section -->
        <header class="hero">
            <h1>EPWIC Image Compressor</h1>
            <p>Wavelet-based progressive image compression with a stunning aesthetic.</p>
        </header>

        <!-- Upload Section -->
        <section id="upload-section" class="glass-panel">
            <div id="drop-zone" class="drop-zone">
                <div class="upload-icon">📁</div>
                <p>Drag & Drop your image here or <span>browse</span></p>
                <input type="file" id="file-input" accept="image/*" hidden>
            </div>
            <div id="preview-container" class="hidden">
                <img id="image-preview" src="" alt="Preview">
                <br>
                <button id="compress-btn" class="primary-btn">Compress Image</button>
            </div>
        </section>

        <!-- Processing Section -->
        <section id="processing-section" class="glass-panel hidden">
            <div class="processing-content">
                <div class="loader"></div>
                <p>Performing Wavelet Decomposition and Arithmetic Coding...</p>
                <div class="progress-container">
                    <div class="progress-bar" id="progress-bar"></div>
                </div>
            </div>
        </section>

        <!-- Results Section -->
        <section id="results-section" class="glass-panel hidden">
            <h2>Compression Results</h2>
            
            <div class="results-grid">
                <div class="result-card">
                    <h3>Before / After Comparison</h3>
                    <p class="subtitle">Drag the slider to compare the Original with the Full Reconstruction</p>
                    
                    <div class="before-after-container mt-1">
                        <img id="ba-before" class="ba-before" src="" alt="Before">
                        <div id="ba-after-wrapper" class="ba-after-wrapper">
                            <img id="ba-after" class="ba-after" src="" alt="After">
                        </div>
                        <div id="ba-slider-line" class="ba-slider-line"></div>
                        <div id="ba-slider-button" class="ba-slider-button">
                            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="15 18 9 12 15 6"></polyline></svg>
                            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>
                        </div>
                        <input type="range" min="0" max="100" value="50" id="ba-slider" class="ba-slider">
                    </div>
                </div>

                <div class="result-card">
                    <h3>Wavelet Subbands</h3>
                    <p class="subtitle">Level 1 & Level 2 Decompositions</p>
                    <img id="res-subbands" class="mt-1" src="" alt="Subbands">
                </div>
            </div>

            <h3 class="mt-2">Progressive Reconstructions (Image Grid)</h3>
            <div class="reconstructions-grid" id="reconstructions-container">
                <!-- Dynamically populated -->
            </div>
        </section>

        <!-- Metrics Section -->
        <section id="metrics-section" class="glass-panel hidden">
            <h2>Compression Metrics</h2>
            <div class="metrics-grid">
                <div class="metric-card">
                    <h4>Compression Ratio</h4>
                    <p id="metric-ratio">0:1</p>
                </div>
                <div class="metric-card">
                    <h4>Original Size</h4>
                    <p id="metric-original">0 bits</p>
                </div>
                <div class="metric-card">
                    <h4>Entropy Coded Size</h4>
                    <p id="metric-entropy">0 bits</p>
                </div>
            </div>
            <div id="reconstruction-metrics" class="reconstruction-metrics mt-2">
                <!-- Dynamically populated PSNR/MSE -->
            </div>
        </section>

        <!-- Download Section -->
        <section id="download-section" class="glass-panel hidden">
            <div class="download-buttons">
                <a id="download-progressive" href="" download class="primary-btn">Download Final Image</a>
                <a id="download-metrics" href="/outputs/metrics.txt" download class="secondary-btn">Download Metrics File</a>
            </div>
        </section>
    </div>

    <script src="/static/script.js"></script>
</body>
</html>
```

### `static/style.css`
```css
:root {
    --bg-color: #0f172a;
    --glass-bg: rgba(30, 41, 59, 0.7);
    --glass-border: rgba(255, 255, 255, 0.1);
    --primary-color: #3b82f6;
    --primary-hover: #2563eb;
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
}

* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

body {
    font-family: 'Inter', sans-serif;
    background: linear-gradient(135deg, #020617 0%, #0f172a 100%);
    color: var(--text-main);
    min-height: 100vh;
    padding: 2rem;
}

.app-container {
    max-width: 1000px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 2rem;
}

.hero {
    text-align: center;
    padding: 2rem 0;
}

.hero h1 {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(to right, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}

.hero p {
    color: var(--text-muted);
    font-size: 1.1rem;
}

.subtitle {
    color: var(--text-muted);
    font-size: 0.85rem;
    margin-top: 0.25rem;
}

.glass-panel {
    background: var(--glass-bg);
    backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 1rem;
    padding: 2rem;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.3);
    transition: transform 0.3s ease;
}

.hidden {
    display: none !important;
}

/* Upload Section */
.drop-zone {
    border: 2px dashed var(--glass-border);
    border-radius: 0.75rem;
    padding: 4rem 2rem;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s ease;
}

.drop-zone:hover, .drop-zone.dragover {
    border-color: var(--primary-color);
    background: rgba(59, 130, 246, 0.05);
}

.upload-icon {
    font-size: 3.5rem;
    margin-bottom: 1rem;
}

.drop-zone span {
    color: var(--primary-color);
    text-decoration: underline;
}

#preview-container {
    margin-top: 1.5rem;
    text-align: center;
}

#image-preview {
    max-width: 100%;
    max-height: 400px;
    border-radius: 0.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px rgba(0,0,0,0.5);
}

/* Buttons */
.primary-btn, .secondary-btn {
    padding: 0.85rem 1.75rem;
    border: none;
    border-radius: 0.5rem;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.2s ease;
    text-decoration: none;
    display: inline-block;
}

.primary-btn {
    background: var(--primary-color);
    color: white;
    box-shadow: 0 4px 14px rgba(59, 130, 246, 0.4);
}

.primary-btn:hover {
    background: var(--primary-hover);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.6);
}

.secondary-btn {
    background: rgba(255, 255, 255, 0.1);
    color: white;
    border: 1px solid var(--glass-border);
}

.secondary-btn:hover {
    background: rgba(255, 255, 255, 0.2);
}

/* Processing */
.processing-content {
    text-align: center;
    max-width: 400px;
    margin: 0 auto;
}

.loader {
    width: 48px;
    height: 48px;
    border: 5px solid var(--glass-border);
    border-bottom-color: var(--primary-color);
    border-radius: 50%;
    display: inline-block;
    box-sizing: border-box;
    animation: rotation 1s linear infinite;
    margin-bottom: 1.5rem;
}

@keyframes rotation {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

.progress-container {
    width: 100%;
    height: 8px;
    background: rgba(255, 255, 255, 0.1);
    border-radius: 4px;
    overflow: hidden;
    margin-top: 1.5rem;
}

.progress-bar {
    width: 0%;
    height: 100%;
    background: linear-gradient(90deg, #3b82f6, #8b5cf6);
    transition: width 0.3s ease;
}

/* Results */
.results-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 2rem;
    margin-top: 1.5rem;
}

@media (max-width: 768px) {
    .results-grid {
        grid-template-columns: 1fr;
    }
}

.reconstructions-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1.5rem;
    margin-top: 1rem;
}

.result-card {
    background: rgba(0, 0, 0, 0.2);
    padding: 1.5rem;
    border-radius: 1rem;
    border: 1px solid var(--glass-border);
}

.result-card img {
    width: 100%;
    border-radius: 0.5rem;
    margin-top: 0.5rem;
    display: block;
}

.result-card h3, .result-card h4 {
    font-size: 1.1rem;
    color: var(--text-main);
}

.mt-1 { margin-top: 1rem; }
.mt-2 { margin-top: 2rem; }

/* Before / After Slider */
.before-after-container {
    position: relative;
    width: 100%;
    overflow: hidden;
    border-radius: 0.5rem;
    box-shadow: 0 10px 25px rgba(0,0,0,0.3);
    user-select: none;
}

.ba-before, .ba-after {
    width: 100%;
    display: block;
    object-fit: cover;
    pointer-events: none;
}

.ba-after-wrapper {
    position: absolute;
    top: 0;
    left: 0;
    width: 50%;
    height: 100%;
    overflow: hidden;
}

.ba-after {
    width: 200%; /* Important: Counteracts the 50% wrapper width */
    max-width: none;
}

.ba-slider {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    opacity: 0;
    cursor: col-resize;
    z-index: 10;
}

.ba-slider-line {
    position: absolute;
    top: 0;
    left: 50%;
    width: 4px;
    height: 100%;
    background: white;
    pointer-events: none;
    z-index: 5;
    box-shadow: 0 0 10px rgba(0,0,0,0.5);
}

.ba-slider-button {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 40px;
    height: 40px;
    background: white;
    border-radius: 50%;
    pointer-events: none;
    z-index: 5;
    display: flex;
    justify-content: center;
    align-items: center;
    box-shadow: 0 4px 10px rgba(0,0,0,0.5);
    color: #333;
}

.ba-slider-button svg {
    width: 16px;
    height: 16px;
    margin: -4px;
}

/* Metrics */
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1.5rem;
    margin-top: 1.5rem;
}

.metric-card {
    background: rgba(255, 255, 255, 0.03);
    padding: 1.5rem;
    border-radius: 1rem;
    text-align: center;
    border: 1px solid var(--glass-border);
}

.metric-card p {
    font-size: 1.75rem;
    font-weight: 800;
    color: var(--primary-color);
    margin-top: 0.5rem;
}

@media (max-width: 600px) {
    .metrics-grid {
        grid-template-columns: 1fr;
    }
}

.reconstruction-metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem;
}

.rec-metric-item {
    background: rgba(255, 255, 255, 0.03);
    padding: 1.25rem;
    border-radius: 1rem;
    border: 1px solid var(--glass-border);
}

.rec-metric-item h4 {
    color: var(--primary-color);
    margin-bottom: 0.5rem;
}

/* Download */
.download-buttons {
    display: flex;
    justify-content: center;
    gap: 1rem;
    flex-wrap: wrap;
}
```

### `static/script.js`
```javascript
document.addEventListener("DOMContentLoaded", () => {
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const previewContainer = document.getElementById("preview-container");
    const imagePreview = document.getElementById("image-preview");
    const compressBtn = document.getElementById("compress-btn");
    
    const uploadSection = document.getElementById("upload-section");
    const processingSection = document.getElementById("processing-section");
    const resultsSection = document.getElementById("results-section");
    const metricsSection = document.getElementById("metrics-section");
    const downloadSection = document.getElementById("download-section");

    const progressBar = document.getElementById("progress-bar");

    // Before/After Slider Elements
    const baSlider = document.getElementById("ba-slider");
    const baAfterWrapper = document.getElementById("ba-after-wrapper");
    const baSliderLine = document.getElementById("ba-slider-line");
    const baSliderButton = document.getElementById("ba-slider-button");
    const baAfterImg = document.getElementById("ba-after");

    let selectedFile = null;

    // --- Drag & Drop Handlers ---
    dropZone.addEventListener("click", () => fileInput.click());
    
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });
    
    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("dragover");
    });
    
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length) {
            handleFile(e.target.files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.startsWith("image/")) return alert("Please upload an image.");
        selectedFile = file;
        const url = URL.createObjectURL(file);
        imagePreview.src = url;
        dropZone.classList.add("hidden");
        previewContainer.classList.remove("hidden");
    }

    // --- Compress Button Logic ---
    compressBtn.addEventListener("click", async () => {
        if (!selectedFile) return;

        uploadSection.classList.add("hidden");
        processingSection.classList.remove("hidden");

        // Start Fake Progress Bar
        let progress = 0;
        progressBar.style.width = '0%';
        const interval = setInterval(() => {
            progress += (90 - progress) * 0.1; // Ease towards 90%
            progressBar.style.width = `${progress}%`;
        }, 200);

        const formData = new FormData();
        formData.append("file", selectedFile);

        try {
            const response = await fetch("/upload", {
                method: "POST",
                body: formData
            });

            const data = await response.json();
            clearInterval(interval);
            
            if (data.status === "success") {
                progressBar.style.width = '100%';
                setTimeout(() => {
                    displayResults(data.metrics);
                }, 400); // Wait for progress bar to hit 100 visually
            } else {
                alert("Error: " + data.message);
                resetUI();
            }
        } catch (error) {
            clearInterval(interval);
            alert("Upload failed: " + error.message);
            resetUI();
        }
    });

    // --- Before/After Slider Logic ---
    baSlider.addEventListener("input", (e) => {
        const val = e.target.value;
        baAfterWrapper.style.width = `${val}%`;
        baSliderLine.style.left = `${val}%`;
        baSliderButton.style.left = `${val}%`;
    });

    // We need to keep the aspect ratio of the after image correct
    // by making sure its width matches the container width exactly
    function resizeAfterImage() {
        const containerWidth = document.querySelector('.before-after-container').offsetWidth;
        baAfterImg.style.width = `${containerWidth}px`;
    }
    window.addEventListener('resize', resizeAfterImage);

    // --- Display Results ---
    function displayResults(metrics) {
        processingSection.classList.add("hidden");
        resultsSection.classList.remove("hidden");
        metricsSection.classList.remove("hidden");
        downloadSection.classList.remove("hidden");

        const ts = new Date().getTime();
        
        // Setup Before/After Slider Images
        const originalUrl = `/outputs/original.png?t=${ts}`;
        // Find the full reconstruction filename
        let fullRec = metrics.reconstructions.find(r => r.stage_name === "Full bitplanes");
        if (!fullRec) fullRec = metrics.reconstructions[metrics.reconstructions.length - 1];
        
        const afterUrl = `/outputs/${fullRec.filename}?t=${ts}`;

        document.getElementById("ba-before").src = originalUrl;
        baAfterImg.src = afterUrl;

        // Ensure proper sizing after images load
        document.getElementById("ba-before").onload = resizeAfterImage;

        // Wavelet Subbands
        document.getElementById("res-subbands").src = `/outputs/wavelet_subbands.png?t=${ts}`;

        // Reconstructions Grid & Metrics
        const reconContainer = document.getElementById("reconstructions-container");
        const reconMetricsContainer = document.getElementById("reconstruction-metrics");
        reconContainer.innerHTML = "";
        reconMetricsContainer.innerHTML = "";

        metrics.reconstructions.forEach(rec => {
            // Add image to grid
            const div = document.createElement("div");
            div.className = "result-card";
            div.innerHTML = `
                <h4>${rec.stage_name}</h4>
                <img src="/outputs/${rec.filename}?t=${ts}" alt="${rec.stage_name}">
            `;
            reconContainer.appendChild(div);

            // Add metrics
            const mDiv = document.createElement("div");
            mDiv.className = "rec-metric-item";
            mDiv.innerHTML = `
                <h4>${rec.stage_name}</h4>
                <p>PSNR: <strong>${rec.psnr.toFixed(2)} dB</strong></p>
                <p>MSE: <strong>${rec.mse.toFixed(2)}</strong></p>
            `;
            reconMetricsContainer.appendChild(mDiv);
        });

        // Set top level metrics
        document.getElementById("metric-ratio").textContent = metrics.compression_ratio.toFixed(2) + ":1";
        document.getElementById("metric-original").textContent = metrics.original_size_bits.toLocaleString() + " bits";
        document.getElementById("metric-entropy").textContent = metrics.entropy_estimated_bits.toLocaleString(undefined, {maximumFractionDigits: 0}) + " bits";

        // Downloads
        document.getElementById("download-progressive").href = afterUrl;
    }

    function resetUI() {
        processingSection.classList.add("hidden");
        uploadSection.classList.remove("hidden");
        dropZone.classList.remove("hidden");
        previewContainer.classList.add("hidden");
        selectedFile = null;
        fileInput.value = "";
    }
});
```
