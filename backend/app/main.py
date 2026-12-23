"""
FastAPI backend — Person B's track.

Endpoints:
    POST /cloak
        Main endpoint: image + strength + model -> cloaked result

    POST /evaluate/transferability
        Generate an attack using a source model and evaluate the
        same cloaked image on a different target model.

    GET /health
        Liveness check, also reports whether engine is mock/live

    GET /models
        Lists supported target models for the frontend dropdown

CORS is wide open (allow_origins=["*"]) since the frontend isn't deployed
yet and its origin isn't known. Tighten this to the real Vercel URL once
Person C deploys.
"""

import base64
import io
import time
import traceback

import numpy as np
from PIL import Image

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import (
    CloakResponse,
    HealthResponse,
    ModelsResponse,
)

from app.engine_interface import (
    apply_cloak,
    ENGINE_MODE,
    SUPPORTED_MODELS,
)

from app.evaluation import evaluate_transferability
from app.cloak_engine import load_image
from app import storage

# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="Image Cloaking API",
    version="0.1.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# CONSTANTS
# ============================================================

_VALID_MODEL_NAMES = {m["name"] for m in SUPPORTED_MODELS}

_VALID_METHODS = {
    "fgsm",
    "pgd",
    "adaptive",
}

_VALID_PROTECTION_MODES = {
    "standard",
    "strong",
}

_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

_ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}

# Very large photos make the attack slow on CPU (it runs at full resolution).
_MAX_PIXELS = 40_000_000


def _open_upload(image_bytes: bytes) -> Image.Image:
    """Decode and validate an upload by its actual content, not its MIME type."""
    try:
        probe = Image.open(io.BytesIO(image_bytes))
        fmt = probe.format
        probe.verify()
    except Exception as e:
        raise HTTPException(status_code=422, detail="invalid or corrupted image file") from e

    if fmt not in _ALLOWED_FORMATS:
        raise HTTPException(status_code=415, detail="image must be png, jpg, or webp")

    image = Image.open(io.BytesIO(image_bytes))
    if image.width * image.height > _MAX_PIXELS:
        raise HTTPException(status_code=413, detail="image resolution too large (max 40 megapixels)")

    return load_image(image)


# ============================================================
# HEALTH
# ============================================================


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health():
    return {
        "status": "ok",
        "engine_mode": ENGINE_MODE,
    }


# ============================================================
# MODELS
# ============================================================


@app.get(
    "/models",
    response_model=ModelsResponse,
)
def models():
    return {
        "models": SUPPORTED_MODELS,
    }


# ============================================================
# CLOAK IMAGE
# ============================================================


@app.post(
    "/cloak",
    response_model=CloakResponse,
)
async def cloak(
    image: UploadFile = File(...),
    strength: float = Form(...),
    model_name: str = Form("resnet50"),
    method: str = Form("fgsm"),
    protection_mode: str = Form("standard"),
):

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if model_name not in _VALID_MODEL_NAMES:
        raise HTTPException(
            status_code=422,
            detail=(f"model_name must be one of " f"{sorted(_VALID_MODEL_NAMES)}"),
        )

    if method not in _VALID_METHODS:
        raise HTTPException(
            status_code=422,
            detail=(f"method must be one of " f"{sorted(_VALID_METHODS)}"),
        )

    if not (0.0 <= strength <= 1.0):
        raise HTTPException(
            status_code=422,
            detail="strength must be between 0.0 and 1.0",
        )

    if protection_mode not in _VALID_PROTECTION_MODES:
        raise HTTPException(
            status_code=422,
            detail=(
                "protection_mode must be one of " f"{sorted(_VALID_PROTECTION_MODES)}"
            ),
        )


    # --------------------------------------------------------
    # Read image
    # --------------------------------------------------------

    image_bytes = await image.read()

    if len(image_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="image too large (max 10MB)",
        )

    original_pil = _open_upload(image_bytes)

    # --------------------------------------------------------
    # Call cloaking engine
    # --------------------------------------------------------

    start = time.perf_counter()

    try:
        # The attack is CPU-heavy: run it in a worker thread so the server
        # (e.g. /health) stays responsive while an image is processed.
        result = await run_in_threadpool(
            apply_cloak,
            image_bytes=image_bytes,
            strength=strength,
            model_name=model_name,
            method=method,
            protection_mode=protection_mode,
        )

    except NotImplementedError as e:
        raise HTTPException(
            status_code=501,
            detail=str(e),
        )

    except HTTPException:
        raise

    except Exception as e:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="cloaking engine failed to process image",
        ) from e

    elapsed_ms = (time.perf_counter() - start) * 1000

    # --------------------------------------------------------
    # Pixel-level difference analysis
    # --------------------------------------------------------

    try:
        cloaked_pil = Image.open(io.BytesIO(result["cloaked_image_bytes"])).convert(
            "RGB"
        )

        # Make sure both images have the same dimensions
        if cloaked_pil.size != original_pil.size:
            cloaked_pil = cloaked_pil.resize(original_pil.size)

        original_array = np.asarray(
            original_pil,
            dtype=np.int16,
        )

        cloaked_array = np.asarray(
            cloaked_pil,
            dtype=np.int16,
        )

        # Absolute difference for every RGB channel
        pixel_diff = np.abs(original_array - cloaked_array)

        # Maximum difference across RGB channels
        # for each pixel
        pixel_diff_gray = pixel_diff.max(axis=2)

        # Percentage of pixels where at least one
        # RGB channel changed
        changed_pixels = np.any(
            pixel_diff > 0,
            axis=2,
        )

        changed_pixels_percent = float(changed_pixels.mean() * 100)

        # Average and maximum raw pixel difference
        # Range: 0-255
        mean_pixel_difference = float(pixel_diff.mean())

        max_pixel_difference = float(pixel_diff.max())

        # L-infinity perturbation normalized to 0-1
        linf_perturbation = float(pixel_diff.max() / 255.0)

        # L2 perturbation
        normalized_diff = pixel_diff.astype(np.float32) / 255.0

        l2_perturbation = float(np.linalg.norm(normalized_diff))

        # ----------------------------------------------------
        # Create amplified difference map
        # ----------------------------------------------------

        # The actual cloaked image is NOT modified here.
        # We only amplify the difference for visualization.

        amplified_difference = np.clip(
            pixel_diff_gray.astype(np.float32) * 10,
            0,
            255,
        ).astype(np.uint8)

        difference_image = Image.fromarray(
            amplified_difference,
            mode="L",
        )

        difference_buffer = io.BytesIO()

        difference_image.save(
            difference_buffer,
            format="PNG",
        )

        amplified_difference_base64 = base64.b64encode(
            difference_buffer.getvalue()
        ).decode("ascii")

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="failed to calculate pixel-level image differences",
        ) from e

    # --------------------------------------------------------
    # Optional Supabase storage
    # --------------------------------------------------------

    storage.save_temp_image(result["cloaked_image_bytes"])

    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {
        "cloaked_image_base64": base64.b64encode(result["cloaked_image_bytes"]).decode(
            "ascii"
        ),
        "model_used": model_name,
        "method_used": method,
        "protection_mode": protection_mode,
        "strength": strength,
        "epsilon": result["epsilon"],
        "misclassified": result["misclassified"],
        "confidence_drop": result["confidence_drop"],
        "original_class_confidence_after": (result["original_class_confidence_after"]),
        "original_predictions": (result["original_predictions"]),
        "cloaked_predictions": (result["cloaked_predictions"]),
        "activation_map": (result["activation_map"]),
        "ssim_score": (result["ssim_score"]),
        "processing_time_ms": round(
            elapsed_ms,
            2,
        ),
        # ----------------------------------------------------
        # Pixel-level evidence
        # ----------------------------------------------------
        "changed_pixels_percent": (changed_pixels_percent),
        "mean_pixel_difference": (mean_pixel_difference),
        "max_pixel_difference": (max_pixel_difference),
        "linf_perturbation": (linf_perturbation),
        "l2_perturbation": (l2_perturbation),
        "amplified_difference_base64": (amplified_difference_base64),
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


# ============================================================
# TRANSFERABILITY EVALUATION
# ============================================================


@app.post("/evaluate/transferability")
async def transferability(
    image: UploadFile = File(...),
    source_model: str = Form(...),
    target_model: str = Form(...),
    strength: float = Form(1.0),
    method: str = Form("fgsm"),
    protection_mode: str = Form("standard"),
):

    # --------------------------------------------------------
    # Validate source model
    # --------------------------------------------------------

    if source_model not in _VALID_MODEL_NAMES:
        raise HTTPException(
            status_code=422,
            detail=(f"source_model must be one of " f"{sorted(_VALID_MODEL_NAMES)}"),
        )

    # --------------------------------------------------------
    # Validate target model
    # --------------------------------------------------------

    if target_model not in _VALID_MODEL_NAMES:
        raise HTTPException(
            status_code=422,
            detail=(f"target_model must be one of " f"{sorted(_VALID_MODEL_NAMES)}"),
        )

    # --------------------------------------------------------
    # Source and target must be different
    # --------------------------------------------------------

    if source_model == target_model:
        raise HTTPException(
            status_code=422,
            detail=("source_model and target_model " "must be different"),
        )

    # --------------------------------------------------------
    # Validate strength
    # --------------------------------------------------------

    if not (0.0 <= strength <= 1.0):
        raise HTTPException(
            status_code=422,
            detail="strength must be between 0.0 and 1.0",
        )

    # --------------------------------------------------------
    # Validate attack method
    # --------------------------------------------------------

    if method not in _VALID_METHODS:
        raise HTTPException(
            status_code=422,
            detail=(f"method must be one of " f"{sorted(_VALID_METHODS)}"),
        )

    # --------------------------------------------------------
    # Validate protection mode
    # --------------------------------------------------------

    if protection_mode not in _VALID_PROTECTION_MODES:
        raise HTTPException(
            status_code=422,
            detail=(
                "protection_mode must be one of " f"{sorted(_VALID_PROTECTION_MODES)}"
            ),
        )

    # --------------------------------------------------------
    # Validate image type
    # --------------------------------------------------------


    # --------------------------------------------------------
    # Read image
    # --------------------------------------------------------

    image_bytes = await image.read()

    if len(image_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="image too large (max 10MB)",
        )

    # --------------------------------------------------------
    # Convert bytes -> PIL image
    # --------------------------------------------------------

    pil_image = _open_upload(image_bytes)

    # --------------------------------------------------------
    # Run transferability evaluation
    # --------------------------------------------------------

    start = time.perf_counter()

    try:
        result = await run_in_threadpool(
            evaluate_transferability,
            image=pil_image,
            source_model=source_model,
            target_model=target_model,
            strength=strength,
            method=method,
            protection_mode=protection_mode,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e),
        )

    except Exception as e:

        # Print the real error in the Uvicorn terminal
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=("transferability evaluation failed: " f"{str(e)}"),
        ) from e

    elapsed_ms = (time.perf_counter() - start) * 1000

    # --------------------------------------------------------
    # Add processing time
    # --------------------------------------------------------

    result["processing_time_ms"] = round(
        elapsed_ms,
        2,
    )

    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return result
