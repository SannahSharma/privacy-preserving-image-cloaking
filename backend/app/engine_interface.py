"""
ENGINE CONTRACT
===============

This is the ONLY file that changes when the engine's internals change.
Nothing in main.py or schemas.py needs to know what cloak_image() actually
looks like — they only ever see apply_cloak()'s output.

STATUS: LIVE — unified backend engine with ResNet-50, MobileNetV3 and ViT support.
"""

import io

from PIL import Image
import numpy as np
from skimage.metrics import structural_similarity as ssim_metric

try:
    from torchvision.models import ResNet50_Weights

    _IMAGENET_CATEGORIES = ResNet50_Weights.DEFAULT.meta["categories"]

except ImportError:
    # Fallback labels when torchvision is unavailable.
    _IMAGENET_CATEGORIES = [f"class_{i}" for i in range(1000)]


from app.cloak_engine import cloak_image as _cloak_image, load_image

ENGINE_MODE = "live"


# ============================================================
# SUPPORTED MODELS
# ============================================================

SUPPORTED_MODELS = [
    {
        "name": "resnet50",
        "display_name": "ResNet-50",
        "supports_face_mode": False,
        "implemented": True,
    },
    {
        "name": "mobilenetv3",
        "display_name": "MobileNetV3",
        "supports_face_mode": False,
        "implemented": True,
    },
    {
        "name": "vit",
        "display_name": "Vision Transformer",
        "supports_face_mode": False,
        "implemented": True,
    },
]

_IMPLEMENTED_MODELS = {m["name"] for m in SUPPORTED_MODELS if m["implemented"]}


# ============================================================
# IMAGE LABEL HELPER
# ============================================================


def _label_for(class_idx: int) -> str:

    try:
        return _IMAGENET_CATEGORIES[class_idx]

    except (IndexError, TypeError):

        return f"class_{class_idx}"


# ============================================================
# ACTIVATION MAP
# ============================================================


def _grid_to_points(
    grid: list[list[float]],
) -> list[dict]:
    """
    The real engine returns a 7x7 grid of floats.

    The frontend expects a flat list of:
        {x, y, intensity}

    points in 0-1 coordinate space.
    """

    rows = len(grid)

    cols = len(grid[0]) if rows else 0

    points = []

    for r, row in enumerate(grid):

        for c, val in enumerate(row):

            points.append(
                {
                    "x": round(
                        (c + 0.5) / cols,
                        3,
                    ),
                    "y": round(
                        (r + 0.5) / rows,
                        3,
                    ),
                    "intensity": round(
                        float(val),
                        3,
                    ),
                }
            )

    return points


# ============================================================
# SSIM
# ============================================================


def _compute_ssim(
    original: Image.Image,
    cloaked: Image.Image,
) -> float:
    """
    Compute Structural Similarity (SSIM)
    between the original and cloaked image.
    """

    try:

        original_arr = np.array(original.convert("L"))

        cloaked_arr = np.array(cloaked.convert("L"))

        # SSIM needs an odd window no larger than the smallest side.
        win = min(7, min(original_arr.shape))
        if win % 2 == 0:
            win -= 1
        if win < 3:
            return 1.0 if np.array_equal(original_arr, cloaked_arr) else 0.0

        return round(
            float(
                ssim_metric(
                    original_arr,
                    cloaked_arr,
                    data_range=255,
                    win_size=win,
                )
            ),
            4,
        )

    except Exception:

        return 0.0


# ============================================================
# MAIN ENGINE CONTRACT
# ============================================================


def apply_cloak(
    image_bytes: bytes,
    strength: float,
    model_name: str,
    method: str = "fgsm",
    protection_mode: str = "standard",
) -> dict:
    """
    Main interface between FastAPI and the cloaking engine.

    The engine itself can change internally, but main.py only
    receives the normalized dictionary returned here.
    """

    # --------------------------------------------------------
    # Validate model
    # --------------------------------------------------------

    if model_name not in _IMPLEMENTED_MODELS:

        raise NotImplementedError(
            f"'{model_name}' is not implemented yet by "
            f"the cloaking engine — only "
            f"{sorted(_IMPLEMENTED_MODELS)} "
            f"are currently supported."
        )

    # --------------------------------------------------------
    # Convert uploaded bytes -> PIL image
    # --------------------------------------------------------

    # exif_transpose: phone photos are stored sideways with a rotation tag.
    image = load_image(Image.open(io.BytesIO(image_bytes)))

    # --------------------------------------------------------
    # Run actual cloaking engine
    # --------------------------------------------------------

    result = _cloak_image(
        image,
        strength=strength,
        method=method,
        model_name=model_name,
        protection_mode=protection_mode,
    )

    cloaked_image = result["cloaked_image"]

    # --------------------------------------------------------
    # Convert cloaked image -> bytes
    # --------------------------------------------------------

    out_buf = io.BytesIO()

    cloaked_image.save(
        out_buf,
        format="PNG",
    )

    cloaked_bytes = out_buf.getvalue()

    # --------------------------------------------------------
    # Build normalized response
    # --------------------------------------------------------

    response = {
        "cloaked_image_bytes": cloaked_bytes,
        # Top-5; index [0] is the top-1 prediction the frontend displays.
        "original_predictions": [
            {"label": _label_for(c), "confidence": min(1.0, max(0.0, float(p)))}
            for c, p in result["original_top5"]
        ],
        "cloaked_predictions": [
            {"label": _label_for(c), "confidence": min(1.0, max(0.0, float(p)))}
            for c, p in result["cloaked_top5"]
        ],
        "activation_map": _grid_to_points(result["activation_map"]),
        "ssim_score": _compute_ssim(
            image,
            cloaked_image,
        ),
        "misclassified": result["misclassified"],
        "epsilon": result["epsilon"],
        "confidence_drop": result["confidence_drop"],
        "original_class_confidence_after": result["original_class_confidence_after"],
        # ----------------------------------------------------
        # Adaptive Targeted Attack
        # ----------------------------------------------------
        "adaptive_success": result.get(
            "adaptive_success",
            False,
        ),
        "adaptive_attempts": result.get(
            "adaptive_attempts",
            0,
        ),
        "adaptive_target": result.get(
            "adaptive_target",
            None,
        ),
        "adaptive_iterations": result.get(
            "adaptive_iterations",
            0,
        ),
    }

    return response
