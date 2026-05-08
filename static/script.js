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

        // Helper function to convert bits to human-readable format
        function formatSize(bits) {
            const bytes = bits / 8;
            const kb = bytes / 1024;
            const mb = kb / 1024;
            
            if (mb >= 1) {
                return mb.toFixed(2) + " MB";
            } else if (kb >= 1) {
                return kb.toFixed(2) + " KB";
            } else {
                return bytes.toFixed(0) + " B";
            }
        }
        
        // Set top level metrics
        document.getElementById("metric-ratio").textContent = metrics.compression_ratio.toFixed(2) + ":1";
        document.getElementById("metric-original").textContent = formatSize(metrics.original_size_bits);
        document.getElementById("metric-entropy").textContent = formatSize(metrics.entropy_estimated_bits);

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
