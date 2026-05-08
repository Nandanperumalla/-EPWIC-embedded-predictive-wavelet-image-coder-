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
