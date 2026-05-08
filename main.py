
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
