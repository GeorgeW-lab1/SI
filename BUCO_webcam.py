
import cv2
import numpy as np
import time
import math

# ==========================================
# BOUNDED UNIVERSAL CAUSAL ORTHOGONALITY
# LIVE USB WEBCAM RECONSTRUCTION
# George Wagenknecht
# ==========================================

CAMERA = 0

WIDTH = 640
HEIGHT = 480

P = 0.5
LIMIT = 100
EPS = 1e-12

ITERATIONS = 30
PIXEL_TOLERANCE = 5
MASK_SIZE = 0.20

rng = np.random.default_rng()


# ==========================================
# BOUNDED INTENSITY DOMAIN
# ==========================================

def encode(frame):

    return (
        1.0
        + frame.astype(np.float32)
        * (LIMIT - 1) / 255.0
    )


def decode(frame):

    return np.rint(
        (frame - 1.0)
        * 255.0 / (LIMIT - 1)
    ).astype(np.uint8)


# ==========================================
# SPATIAL ASSOCIATIONS
# ==========================================

KERNELS = np.array([

    # Horizontal
    [
        [0, 0, 0],
        [1, 0, 1],
        [0, 0, 0]
    ],

    # Vertical
    [
        [0, 1, 0],
        [0, 0, 0],
        [0, 1, 0]
    ],

    # Diagonal A
    [
        [1, 0, 0],
        [0, 0, 0],
        [0, 0, 1]
    ],

    # Diagonal B
    [
        [0, 0, 1],
        [0, 0, 0],
        [1, 0, 0]
    ],

    # Local spatial
    [
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1]
    ]

], dtype=np.float32)

KERNELS /= KERNELS.sum(
    axis=(1, 2),
    keepdims=True
)


# ==========================================
# MASK
# ==========================================

def create_mask(shape, rectangle):

    mask = np.zeros(
        shape[:2],
        dtype=bool
    )

    x, y, w, h = rectangle

    mask[y:y+h, x:x+w] = True

    return mask


# ==========================================
# BOUNDED INITIALISATION
# ==========================================

def initialise(image, mask):

    known = (~mask).astype(np.float32)

    result = image.copy()

    result[mask] = np.mean(
        image[~mask],
        axis=0
    )

    for size in (127, 63, 31, 15, 7, 3):

        denominator = cv2.blur(
            known,
            (size, size)
        )

        numerator = cv2.blur(
            image * known[..., None],
            (size, size)
        )

        valid = mask & (
            denominator > EPS
        )

        result[valid] = (
            numerator[valid]
            / denominator[valid, None]
        )

    return result


# ==========================================
# ORTHOGONAL EVIDENCE
# ==========================================

def orthogonal_metrics(
    predictions,
    reference,
    known
):

    indices = np.flatnonzero(
        known.ravel()
    )

    if len(indices) > 2000:

        indices = indices[
            np.linspace(
                0,
                len(indices) - 1,
                2000
            ).astype(int)
        ]

    A = np.column_stack([

        prediction.reshape(
            -1, 3
        )[indices].ravel()

        for prediction in predictions

    ]).astype(np.float64)

    y = reference.reshape(
        -1, 3
    )[indices].ravel().astype(np.float64)

    coefficients = np.linalg.pinv(A) @ y

    supported = A @ coefficients

    residual = y - supported

    energy = float(y @ y)

    supported_energy = float(
        supported @ supported
    )

    residual_energy = float(
        residual @ residual
    )

    return {
        "eta": supported_energy / max(
            energy, EPS
        ),

        "orthogonality": float(
            supported @ residual
        ),

        "residual": residual_energy,

        "energy_error": abs(
            energy
            - supported_energy
            - residual_energy
        )
    }


# ==========================================
# BUCO RECONSTRUCTION
# ==========================================

class BUCO:

    def reconstruct(
        self,
        damaged,
        mask,
        iterations
    ):

        assert P == 0.5

        reference = encode(damaged)

        known = ~mask

        image = initialise(
            reference,
            mask
        )

        known_float = known.astype(
            np.float32
        )

        denominator = cv2.blur(
            known_float,
            (15, 15)
        )

        change = 0.0

        for iteration in range(iterations):

            predictions = np.stack([

                cv2.filter2D(
                    image,
                    -1,
                    kernel,
                    borderType=cv2.BORDER_REFLECT
                )

                for kernel in KERNELS

            ])

            weights = []

            for prediction in predictions:

                error = np.mean(
                    (prediction - reference) ** 2,
                    axis=2
                )

                error *= known_float

                error = cv2.blur(
                    error,
                    (15, 15)
                )

                error /= np.maximum(
                    denominator,
                    EPS
                )

                weights.append(
                    1.0 / (1.0 + error)
                )

            weights = np.stack(weights)

            weights /= np.sum(
                weights,
                axis=0,
                keepdims=True
            )

            # Convex bounded association

            supported = np.sum(
                predictions * weights[..., None],
                axis=0
            )

            previous = image[mask].copy()

            image[mask] = (
                (1.0 - P) * image[mask]
                + P * supported[mask]
            )

            image[known] = reference[known]

            change = float(np.mean(
                np.abs(
                    previous - image[mask]
                )
            ))

            if change < 0.00001:
                break

        metrics = orthogonal_metrics(
            predictions,
            reference,
            known
        )

        metrics["change"] = change

        metrics["domain_min"] = float(
            image.min()
        )

        metrics["domain_max"] = float(
            image.max()
        )

        metrics["domain_valid"] = bool(
            np.all(image >= 1.0 - 1e-4)
            and np.all(image <= LIMIT + 1e-4)
        )

        return decode(image), metrics


# ==========================================
# RECONSTRUCTION ACCURACY
# ==========================================

def accuracy(original, reconstructed, mask):

    actual = original[mask].astype(
        np.float32
    )

    predicted = reconstructed[mask].astype(
        np.float32
    )

    error = actual - predicted

    mse = float(
        np.mean(error ** 2)
    )

    mae = float(
        np.mean(np.abs(error))
    )

    exact = float(np.mean(
        np.all(error == 0, axis=1)
    ) * 100)

    approximate = float(np.mean(
        np.all(
            np.abs(error) <= PIXEL_TOLERANCE,
            axis=1
        )
    ) * 100)

    similarity = 100.0 * (
        1.0 - mae / 255.0
    )

    psnr = (
        float("inf")
        if mse <= EPS
        else 10.0 * math.log10(
            255.0 ** 2 / mse
        )
    )

    return {
        "exact": exact,
        "approximate": approximate,
        "similarity": similarity,
        "mse": mse,
        "mae": mae,
        "psnr": psnr
    }


# ==========================================
# DISPLAY
# ==========================================

def label(frame, text):

    output = frame.copy()

    cv2.rectangle(
        output,
        (0, 0),
        (output.shape[1], 30),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        text,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return output


# ==========================================
# USB WEBCAM
# ==========================================

def main():

    iterations = ITERATIONS

    cap = cv2.VideoCapture(
        CAMERA,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        cap.release()

        cap = cv2.VideoCapture(CAMERA)

    if not cap.isOpened():

        print("USB webcam not detected.")
        return

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        HEIGHT
    )

    cap.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    )

    model = BUCO()

    rectangle = None

    frame_number = 0

    print("=" * 70)
    print("LIVE BUCO USB WEBCAM")
    print("George Wagenknecht")
    print("=" * 70)

    print("P =", P)
    print("Bounded domain: 1-100")
    print("R = Select region")
    print("M = Random region")
    print("S = Save")
    print("+/- = Iterations")
    print("Q = Quit")

    try:

        while True:

            started = time.perf_counter()

            success, original = cap.read()

            if not success:

                print("Frame capture failed.")
                break

            original = cv2.resize(
                original,
                (WIDTH, HEIGHT)
            )

            h, w = original.shape[:2]

            if rectangle is None:

                rw = int(w * MASK_SIZE)
                rh = int(h * MASK_SIZE)

                rectangle = (
                    (w - rw) // 2,
                    (h - rh) // 2,
                    rw,
                    rh
                )

            mask = create_mask(
                original.shape,
                rectangle
            )

            damaged = original.copy()

            damaged[mask] = 0

            # Reconstruction receives only
            # damaged image and mask.

            reconstructed, uco = model.reconstruct(
                damaged,
                mask,
                iterations
            )

            # Original is used only after
            # reconstruction for testing.

            metrics = accuracy(
                original,
                reconstructed,
                mask
            )

            elapsed = (
                time.perf_counter()
                - started
            )

            fps = 1.0 / max(
                elapsed,
                EPS
            )

            frame_number += 1

            print(
                f"Frame={frame_number:06d} | "
                f"FPS={fps:.2f} | "
                f"Exact={metrics['exact']:.2f}% | "
                f"Approx={metrics['approximate']:.2f}% | "
                f"Similarity={metrics['similarity']:.2f}% | "
                f"PSNR={metrics['psnr']:.2f}dB | "
                f"Eta={uco['eta']:.8f} | "
                f"Orth={uco['orthogonality']:.3e} | "
                f"Residual={uco['residual']:.3e} | "
                f"Bounded={uco['domain_valid']}"
            )

            error_map = cv2.absdiff(
                original,
                reconstructed
            )

            error_map = cv2.convertScaleAbs(
                error_map,
                alpha=3.0
            )

            original_view = label(
                original,
                "ORIGINAL USB WEBCAM"
            )

            damaged_view = label(
                damaged,
                "MISSING REGION"
            )

            reconstructed_view = label(
                reconstructed,
                f"BUCO | PSNR {metrics['psnr']:.2f} dB"
            )

            error_view = label(
                error_map,
                f"ERROR | MAE {metrics['mae']:.2f}"
            )

            top = np.hstack([
                original_view,
                damaged_view
            ])

            bottom = np.hstack([
                reconstructed_view,
                error_view
            ])

            display = np.vstack([
                top,
                bottom
            ])

            cv2.imshow(
                "BUCO Live Reconstruction",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord("r"):

                roi = cv2.selectROI(
                    "Select missing area",
                    original,
                    showCrosshair=True
                )

                cv2.destroyWindow(
                    "Select missing area"
                )

                if roi[2] > 0 and roi[3] > 0:

                    if roi[2] * roi[3] < w * h:

                        rectangle = tuple(
                            map(int, roi)
                        )

            elif key == ord("m"):

                rw = int(w * MASK_SIZE)
                rh = int(h * MASK_SIZE)

                rectangle = (
                    int(rng.integers(
                        0, w - rw + 1
                    )),

                    int(rng.integers(
                        0, h - rh + 1
                    )),

                    rw,
                    rh
                )

            elif key in (ord("+"), ord("=")):

                iterations += 5

                print(
                    "Iterations:",
                    iterations
                )

            elif key == ord("-"):

                iterations = max(
                    1,
                    iterations - 5
                )

                print(
                    "Iterations:",
                    iterations
                )

            elif key == ord("s"):

                cv2.imwrite(
                    "webcam_original.png",
                    original
                )

                cv2.imwrite(
                    "webcam_damaged.png",
                    damaged
                )

                cv2.imwrite(
                    "webcam_reconstructed.png",
                    reconstructed
                )

                cv2.imwrite(
                    "webcam_comparison.png",
                    display
                )

                print("Frames saved.")

    finally:

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
