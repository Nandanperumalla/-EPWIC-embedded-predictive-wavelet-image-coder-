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
