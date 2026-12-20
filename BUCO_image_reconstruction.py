
import cv2
import numpy as np
import math
import time

# ==========================================
# BOUNDED UNIVERSAL CAUSAL ORTHOGONALITY
# IMAGE RECONSTRUCTION
# George Wagenknecht
# ==========================================

P = 0.5
LIMIT = 100
EPS = 1e-12

IMAGE_PATH = "image.jpg"

ITERATIONS = 500
TOLERANCE = 0.00001

RANDOM_MASK_SIZE = 0.20
PIXEL_TOLERANCE = 5

DEMO_MODE = True

OUTPUT_PATH = "reconstructed.png"


# ==========================================
# INTRINSIC BOUNDED REPRESENTATION
# ==========================================

def encode(image):

    return (
        1.0
        + image.astype(np.float64)
        * (LIMIT - 1) / 255.0
    )


def decode(image):

    return np.rint(
        (image - 1.0)
        * 255.0 / (LIMIT - 1)
    ).astype(np.uint8)


# ==========================================
# CONVEX BOUNDED ASSOCIATION
# ==========================================

def associate(values, weights):

    values = np.asarray(
        values, dtype=np.float64
    )

    weights = np.asarray(
        weights, dtype=np.float64
    )

    total = np.sum(weights)

    if total <= EPS:

        return np.mean(values, axis=0)

    weights = weights / total

    return np.sum(
        values * weights[:, None],
        axis=0
    )


# ==========================================
# ORTHOGONAL EVIDENCE
# ==========================================

def orthogonal_evidence(A, y):

    A = np.asarray(A, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    coefficients = np.linalg.pinv(A) @ y

    supported = A @ coefficients

    residual = y - supported

    energy = float(np.sum(y ** 2))

    supported_energy = float(
        np.sum(supported ** 2)
    )

    residual_energy = float(
        np.sum(residual ** 2)
    )

    orthogonality = float(
        np.sum(supported * residual)
    )

    energy_error = abs(
        energy
        - supported_energy
        - residual_energy
    )

    eta = (
        supported_energy
        / max(energy, EPS)
    )

    return {
        "eta": eta,
        "residual": residual_energy,
        "orthogonality": orthogonality,
        "energy_error": energy_error
    }


# ==========================================
# MASK GENERATION
# ==========================================

def create_mask(image):

    h, w = image.shape[:2]

    mask = np.zeros(
        (h, w), dtype=bool
    )

    if DEMO_MODE:

        rw = max(1, int(w * RANDOM_MASK_SIZE))
        rh = max(1, int(h * RANDOM_MASK_SIZE))

        x = (w - rw) // 2
        y = (h - rh) // 2

    else:

        x, y, rw, rh = cv2.selectROI(
            "Select missing region",
            image,
            showCrosshair=True,
            fromCenter=False
        )

        cv2.destroyWindow(
            "Select missing region"
        )

    mask[y:y+rh, x:x+rw] = True

    return mask


# ==========================================
# SPATIAL ASSOCIATION KERNELS
# ==========================================

HORIZONTAL = np.array([
    [0, 0, 0],
    [1, 0, 1],
    [0, 0, 0]
], dtype=np.float64) / 2

VERTICAL = np.array([
    [0, 1, 0],
    [0, 0, 0],
    [0, 1, 0]
], dtype=np.float64) / 2

DIAGONAL_A = np.array([
    [1, 0, 0],
    [0, 0, 0],
    [0, 0, 1]
], dtype=np.float64) / 2

DIAGONAL_B = np.array([
    [0, 0, 1],
    [0, 0, 0],
    [1, 0, 0]
], dtype=np.float64) / 2

LOCAL = np.array([
    [1, 1, 1],
    [1, 0, 1],
    [1, 1, 1]
], dtype=np.float64) / 8

POLYNOMIAL = np.array([
    [1, 4, 6, 4, 1],
    [4,16,24,16, 4],
    [6,24, 0,24, 6],
    [4,16,24,16, 4],
    [1, 4, 6, 4, 1]
], dtype=np.float64)

POLYNOMIAL /= np.sum(POLYNOMIAL)

KERNELS = {
    "Horizontal": HORIZONTAL,
    "Vertical": VERTICAL,
    "Diagonal A": DIAGONAL_A,
    "Diagonal B": DIAGONAL_B,
    "Local": LOCAL,
    "Bernstein": POLYNOMIAL
}


# ==========================================
# BOUNDED INITIALISATION
# ==========================================

def initialise(image, mask):

    known = (~mask).astype(np.float64)

    result = image.copy()

    result[mask] = np.mean(
        image[~mask], axis=0
    )

    for radius in (3, 7, 15, 31, 63):

        denominator = cv2.blur(
            known,
            (radius, radius)
        )

        valid = mask & (denominator > EPS)

        for c in range(3):

            numerator = cv2.blur(
                image[:, :, c] * known,
                (radius, radius)
            )

            result[:, :, c][valid] = (
                numerator[valid]
                / denominator[valid]
            )

    return result


# ==========================================
# DIRECTIONAL RECONSTRUCTION
# ==========================================

def directional_predictions(image):

    predictions = []

    for kernel in KERNELS.values():

        prediction = cv2.filter2D(
            image,
            -1,
            kernel,
            borderType=cv2.BORDER_REFLECT
        )

        predictions.append(prediction)

    return np.stack(
        predictions, axis=0
    )


# ==========================================
# LOCAL EVIDENCE WEIGHTING
# ==========================================

def evidence_weights(
    predictions,
    reference,
    known
):

    weights = []

    known = known.astype(np.float64)

    denominator = cv2.blur(
        known, (15, 15)
    )

    for prediction in predictions:

        error = np.mean(
            (prediction - reference) ** 2,
            axis=2
        )

        error *= known

        local_error = cv2.blur(
            error, (15, 15)
        )

        local_error = (
            local_error
            / np.maximum(denominator, EPS)
        )

        weight = 1.0 / (
            1.0 + local_error
        )

        weights.append(weight)

    weights = np.stack(
        weights, axis=0
    )

    weights /= np.sum(
        weights,
        axis=0,
        keepdims=True
    )

    return weights


# ==========================================
# ORTHOGONAL ASSOCIATION DIAGNOSTICS
# ==========================================

def measure_associations(
    predictions,
    reference,
    known
):

    indices = np.flatnonzero(
        known.ravel()
    )

    if len(indices) > 10000:

        indices = indices[
            np.linspace(
                0,
                len(indices) - 1,
                10000
            ).astype(int)
        ]

    A = np.column_stack([
        prediction.reshape(-1, 3)[indices].ravel()
        for prediction in predictions
    ])

    y = reference.reshape(
        -1, 3
    )[indices].ravel()

    return orthogonal_evidence(A, y)


# ==========================================
# IMAGE ACCURACY
# ==========================================

def accuracy_metrics(
    original,
    reconstructed,
    mask
):

    actual = original[mask].astype(
        np.float64
    )

    predicted = reconstructed[mask].astype(
        np.float64
    )

    error = actual - predicted

    mse = float(np.mean(error ** 2))

    mae = float(np.mean(np.abs(error)))

    exact = np.mean(
        np.all(error == 0, axis=1)
    ) * 100

    approximate = np.mean(
        np.all(
            np.abs(error) <= PIXEL_TOLERANCE,
            axis=1
        )
    ) * 100

    psnr = (
        float("inf")
        if mse <= EPS
        else 10 * math.log10(
            255.0 ** 2 / mse
        )
    )

    return {
        "mse": mse,
        "mae": mae,
        "exact": exact,
        "approximate": approximate,
        "psnr": psnr
    }


# ==========================================
# BOUNDED UCO IMAGE RECONSTRUCTOR
# ==========================================

class BUCOImage:

    def reconstruct(
        self,
        damaged,
        mask,
        original=None
    ):

        assert P == 0.5

        if not np.any(mask):
            raise ValueError("Mask is empty.")

        if np.all(mask):
            raise ValueError("No known evidence.")

        reference = encode(damaged)

        known = ~mask

        image = initialise(
            reference, mask
        )

        started = time.perf_counter()

        for iteration in range(
            1, ITERATIONS + 1
        ):

            previous = image.copy()

            predictions = directional_predictions(
                image
            )

            weights = evidence_weights(
                predictions,
                reference,
                known
            )

            # Intrinsically bounded convex mixture.

            supported = np.sum(
                predictions * weights[..., None],
                axis=0
            )

            # Fixed probability association.

            reconstructed = (
                (1.0 - P) * image
                + P * supported
            )

            # Preserve original known information.

            image[mask] = reconstructed[mask]

            image[known] = reference[known]

            change = float(np.mean(
                np.abs(
                    image[mask] - previous[mask]
                )
            ))

            if (
                iteration == 1
                or iteration % 10 == 0
                or change < TOLERANCE
            ):

                metrics = measure_associations(
                    predictions,
                    reference,
                    known
                )

                message = (
                    f"Iteration={iteration:04d} | "
                    f"Change={change:.8f} | "
                    f"Eta={metrics['eta']:.8f} | "
                    f"Orth={metrics['orthogonality']:.3e} | "
                    f"Residual={metrics['residual']:.3e}"
                )

                if original is not None:

                    accuracy = accuracy_metrics(
                        original,
                        decode(image),
                        mask
                    )

                    message += (
                        f" | Exact={accuracy['exact']:.2f}%"
                        f" | Approx={accuracy['approximate']:.2f}%"
                        f" | PSNR={accuracy['psnr']:.2f}dB"
                    )

                print(message)

                cv2.imshow(
                    "BUCO Reconstruction",
                    decode(image)
                )

                if cv2.waitKey(1) & 0xFF == 27:
                    break

            if change < TOLERANCE:

                print("Convergence reached.")
                break

        elapsed = (
            time.perf_counter() - started
        )

        print(f"\nElapsed: {elapsed:.3f}s")

        print(
            "Minimum state:",
            float(np.min(image))
        )

        print(
            "Maximum state:",
            float(np.max(image))
        )

        print(
            "Domain valid:",
            bool(
                np.all(image >= 1.0 - EPS)
                and np.all(image <= LIMIT + EPS)
            )
        )

        return decode(image)


# ==========================================
# MAIN
# ==========================================

def main():

    image = cv2.imread(IMAGE_PATH)

    if image is None:

        print(
            f"Cannot open {IMAGE_PATH}"
        )

        return

    print("=" * 70)
    print("BOUNDED UCO IMAGE RECONSTRUCTION")
    print("George Wagenknecht")
    print("=" * 70)

    print("Image shape:", image.shape)
    print("Numerical domain:", 1, LIMIT)
    print("Fixed P:", P)
    print("Iterations:", ITERATIONS)

    mask = create_mask(image)

    if not np.any(mask):

        print("No region selected.")
        return

    damaged = image.copy()

    damaged[mask] = 0

    print(
        "Missing pixels:",
        np.count_nonzero(mask)
    )

    print(
        f"Missing area: "
        f"{np.mean(mask) * 100:.2f}%"
    )

    cv2.imshow("Original", image)
    cv2.imshow("Damaged", damaged)

    model = BUCOImage()

    reconstructed = model.reconstruct(
        damaged,
        mask,
        original=image
    )

    metrics = accuracy_metrics(
        image,
        reconstructed,
        mask
    )

    print("\n" + "=" * 70)
    print("FINAL RECONSTRUCTION METRICS")
    print("=" * 70)

    print(
        f"Exact pixel accuracy: "
        f"{metrics['exact']:.4f}%"
    )

    print(
        f"Approximate pixel accuracy: "
        f"{metrics['approximate']:.4f}%"
    )

    print(
        f"Mean squared error: "
        f"{metrics['mse']:.6f}"
    )

    print(
        f"Mean absolute error: "
        f"{metrics['mae']:.6f}"
    )

    print(
        f"PSNR: "
        f"{metrics['psnr']:.4f} dB"
    )

    error_map = cv2.absdiff(
        image,
        reconstructed
    )

    cv2.imwrite(
        OUTPUT_PATH,
        reconstructed
    )

    cv2.imwrite(
        "damaged.png",
        damaged
    )

    cv2.imwrite(
        "error_map.png",
        error_map
    )

    cv2.imwrite(
        "mask.png",
        mask.astype(np.uint8) * 255
    )

    comparison = np.hstack([
        image,
        damaged,
        reconstructed
    ])

    cv2.imwrite(
        "comparison.png",
        comparison
    )

    cv2.imshow(
        "Final Comparison",
        comparison
    )

    cv2.imshow(
        "Reconstruction Error",
        error_map
    )

    print("\nSaved:", OUTPUT_PATH)
    print("Press any key to exit.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
