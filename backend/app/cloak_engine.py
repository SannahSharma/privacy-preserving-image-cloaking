"""Adversarial cloaking engine used by the FastAPI backend.

Supported models:
    - ResNet-50
    - MobileNetV3-Large
    - ViT-B/16

Attack methods:
    - FGSM                 (single step, untargeted)
    - PGD                  (iterative, untargeted)
    - Adaptive Targeted PGD (targeted PGD on likely classes, then an
                             untargeted margin attack, with early stopping
                             and a bounded epsilon search)

How resolution is preserved
---------------------------
The attack is optimised directly on the FULL-RESOLUTION image. The model's
preprocessing (resize shorter side to 256 -> center crop 224 -> normalise) is
re-implemented with differentiable torch ops, so gradients flow back to every
pixel of the original image. This means the perturbation that is optimised is
exactly the perturbation that is saved, and the saved image is re-checked with
the real PIL/torchvision preprocessing before results are reported.

(The previous version optimised a 224x224 crop and then stretched the noise
over the whole image. The stretched noise no longer lined up with what the
model sees, so almost every attack stopped working after being saved.)

Epsilon is expressed in PIXEL units on a 0-1 scale (8/255 = 0.0314 means each
colour channel changes by at most 8 levels out of 255).
"""

import threading

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models, transforms

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

RESIZE_TO = 256
CROP_TO = 224

# Maximum L-infinity budget per protection mode (pixel units, 0-1 scale).
EPSILON_MAX = {
    "standard": 8 / 255,  # classic, visually near-invisible budget
    "strong": 16 / 255,  # stronger, may be faintly visible on flat areas
}

# Adaptive mode may grow the budget up to this hard ceiling if needed.
ADAPTIVE_EPSILON_CEILING = 16 / 255

_MODELS = {}
_ACTIVATIONS = {}

# One request at a time per process: models and the activation hooks are
# shared global state, and CPU attacks are already multi-threaded by torch.
_ENGINE_LOCK = threading.Lock()


# ============================================================
# MODEL LOADING
# ============================================================


def _build_model(model_name):
    if model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        layer = model.layer4
    elif model_name == "mobilenetv3":
        model = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.DEFAULT
        )
        layer = model.features[-1]
    elif model_name == "vit":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        layer = model.encoder.ln
    else:
        raise NotImplementedError(f"Unsupported model: {model_name}")

    model.eval()

    # We only need gradients w.r.t. the image, never the weights.
    for p in model.parameters():
        p.requires_grad_(False)

    def hook(_module, _inputs, output):
        _ACTIVATIONS[model_name] = output.detach()

    layer.register_forward_hook(hook)
    return model


def _get_model(model_name):
    if model_name not in _MODELS:
        _MODELS[model_name] = _build_model(model_name)
    return _MODELS[model_name]


# ============================================================
# PREPROCESSING
# ============================================================

# Reference (non-differentiable) pipeline, used for every "real" prediction.
_PREPROCESS = transforms.Compose(
    [
        transforms.Resize(RESIZE_TO),
        transforms.CenterCrop(CROP_TO),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN.flatten().tolist(), std=STD.flatten().tolist()),
    ]
)


def load_image(image: Image.Image) -> Image.Image:
    """Apply the EXIF orientation (phone photos) and convert to RGB."""
    try:
        image = ImageOps.exif_transpose(image)
    except Exception:
        pass
    return image.convert("RGB")


def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL RGB -> float tensor [1, 3, H, W] in 0-1."""
    arr = np.array(image, dtype=np.uint8)  # writable copy
    return torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Float tensor [1, 3, H, W] in 0-1 -> PIL RGB (rounded, not truncated)."""
    arr = (
        tensor.squeeze(0).clamp(0, 1).mul(255.0).round().byte().permute(1, 2, 0).numpy()
    )
    return Image.fromarray(arr, mode="RGB")


def _resize_shape(h, w):
    """Same output size rule as torchvision.transforms.Resize(256)."""
    if h <= w:
        return RESIZE_TO, int(RESIZE_TO * w / h)
    return int(RESIZE_TO * h / w), RESIZE_TO


def _differentiable_preprocess(pixels: torch.Tensor) -> torch.Tensor:
    """Differentiable twin of _PREPROCESS for a [1, 3, H, W] 0-1 tensor."""
    _, _, h, w = pixels.shape
    new_h, new_w = _resize_shape(h, w)
    x = F.interpolate(
        pixels,
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    top = int(round((new_h - CROP_TO) / 2.0))
    left = int(round((new_w - CROP_TO) / 2.0))
    x = x[:, :, top : top + CROP_TO, left : left + CROP_TO]
    return (x - MEAN) / STD


# ============================================================
# PREDICTION HELPERS
# ============================================================


def _predict(model, tensor):
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)
        confidence, predicted = probs.max(1)
    return predicted.item(), confidence.item()


def _get_top_classes(model, tensor, k=5):
    """Return top-k ImageNet class indices and probabilities."""
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)
    values, indices = torch.topk(probs, k=k, dim=1)
    return indices[0].tolist(), values[0].tolist()


def _probs_for_image(model, image: Image.Image) -> torch.Tensor:
    """Probabilities using the REAL preprocessing on a saved (uint8) image."""
    with torch.no_grad():
        return torch.softmax(model(_PREPROCESS(image).unsqueeze(0)), dim=1)[0]


# ============================================================
# LOSSES
# ============================================================


def _margin_loss(logits, label, kappa=5.0):
    """CW-style margin: (best other logit) - (true logit), capped at kappa.

    Maximising it pushes the image across the decision boundary and a little
    beyond it (kappa), which survives 8-bit rounding much better than CE.
    """
    true_logit = logits.gather(1, label.view(-1, 1)).squeeze(1)
    other = logits.clone()
    other.scatter_(1, label.view(-1, 1), float("-inf"))
    return torch.clamp(other.max(1).values - true_logit, max=kappa).sum()


# ============================================================
# CORE PIXEL-SPACE ATTACK
# ============================================================


def _pixel_attack(
    model,
    pixels,
    label,
    epsilon,
    alpha,
    steps,
    loss_type="ce",
    targeted=False,
    random_start=False,
    check_fn=None,
    check_every=5,
):
    """L-infinity PGD on the full-resolution image.

    pixels : [1, 3, H, W] tensor in 0-1 (the original image)
    label  : true class (untargeted) or target class (targeted)
    check_fn(adv_pixels) -> bool : optional early-stop test on the real image

    Returns (adv_pixels, steps_run, stopped_early).
    """
    if epsilon <= 0 or steps <= 0:
        return pixels.clone(), 0, False

    if random_start:
        delta = torch.empty_like(pixels).uniform_(-epsilon, epsilon)
        delta = (pixels + delta).clamp(0, 1) - pixels
    else:
        delta = torch.zeros_like(pixels)

    for step in range(steps):
        delta.requires_grad_(True)
        logits = model(_differentiable_preprocess(pixels + delta))

        if loss_type == "margin":
            loss = _margin_loss(logits, label)
        else:
            loss = F.cross_entropy(logits, label)

        (grad,) = torch.autograd.grad(loss, delta)
        direction = -1.0 if targeted else 1.0

        with torch.no_grad():
            delta = delta + direction * alpha * grad.sign()
            delta = delta.clamp(-epsilon, epsilon)
            delta = (pixels + delta).clamp(0, 1) - pixels  # keep valid pixels

        if check_fn is not None and ((step + 1) % check_every == 0 or step == steps - 1):
            if check_fn(pixels + delta):
                return (pixels + delta).detach(), step + 1, True

    return (pixels + delta).detach(), steps, False


# ============================================================
# ACTIVATION MAP
# ============================================================


def _activation_grid(model_name):
    act = _ACTIVATIONS.get(model_name)
    if act is None:
        return [[0.0] * 7 for _ in range(7)]

    if model_name == "vit":
        # [1, 197, 768] -> drop CLS -> 14x14 -> 7x7
        grid = act[:, 1:, :].norm(dim=-1).reshape(1, 1, 14, 14)
        grid = F.interpolate(grid, size=(7, 7), mode="bilinear", align_corners=False)[0, 0]
    elif act.ndim == 4:
        grid = act[0].mean(dim=0)
        if grid.shape != (7, 7):
            grid = F.interpolate(grid[None, None], size=(7, 7), mode="bilinear",
                                 align_corners=False)[0, 0]
    else:
        grid = act.mean(dim=-1).reshape(1, 1, -1)
        grid = F.interpolate(grid, size=49, mode="linear", align_corners=False).reshape(7, 7)

    grid_min, grid_max = grid.min(), grid.max()
    return ((grid - grid_min) / (grid_max - grid_min + 1e-8)).tolist()


# ============================================================
# ADAPTIVE TARGETED ATTACK
# ============================================================


def _adaptive_targeted_attack(model, image, pixels, x, original_class, epsilon):
    """Search for the smallest-effort perturbation that changes the top-1 class.

    For each epsilon in a short schedule (chosen budget, then larger, up to a
    hard ceiling):
      1. targeted PGD towards each of the 2 most likely other classes
      2. untargeted margin PGD with a random start
    Every few steps the candidate is rounded to 8-bit and re-classified with the
    real preprocessing; the first candidate that is misclassified is returned.
    """
    top_classes, _ = _get_top_classes(model, x, k=3)
    candidate_targets = [c for c in top_classes if c != original_class][:2]
    if not candidate_targets:
        candidate_targets = [(original_class + 1) % 1000]

    epsilon_schedule = [epsilon]
    for factor in (1.5, 2.0):
        e = min(epsilon * factor, ADAPTIVE_EPSILON_CEILING)
        if e > epsilon_schedule[-1] + 1e-9:
            epsilon_schedule.append(e)
    if epsilon <= 0:
        epsilon_schedule = [0.0]

    steps = 20
    attempts = 0
    true_label = torch.tensor([original_class], dtype=torch.long)

    best = {
        "adv_pixels": pixels.clone(),
        "orig_prob": 1.0,
        "target": candidate_targets[0],
        "epsilon": epsilon,
        "iterations": 0,
    }

    for eps in epsilon_schedule:
        alpha = max(eps / 8, 1 / 255) if eps > 0 else 0.0

        plans = [("targeted", t) for t in candidate_targets] + [("margin", None)]
        for kind, target in plans:
            attempts += 1
            state = {}

            def check(adv, _state=state):
                cand = _tensor_to_pil(adv)
                probs = _probs_for_image(model, cand)
                _state["image"], _state["probs"] = cand, probs
                return int(probs.argmax()) != original_class

            if kind == "targeted":
                adv, used, ok = _pixel_attack(
                    model, pixels, torch.tensor([target]), eps, alpha, steps,
                    loss_type="ce", targeted=True, check_fn=check,
                )
            else:
                adv, used, ok = _pixel_attack(
                    model, pixels, true_label, eps, alpha, steps,
                    loss_type="margin", random_start=True, check_fn=check,
                )

            probs = state.get("probs")
            if probs is None:  # eps == 0: nothing was run
                continue
            orig_prob = float(probs[original_class])

            if ok:
                return {
                    "cloaked_image": state["image"],
                    "adaptive_success": True,
                    "adaptive_attempts": attempts,
                    "adaptive_target": int(probs.argmax()),
                    "adaptive_iterations": used,
                    "epsilon_used": eps,
                }

            if orig_prob < best["orig_prob"]:
                best.update(adv_pixels=adv, orig_prob=orig_prob,
                            target=target if target is not None else int(probs.argmax()),
                            epsilon=eps, iterations=used)

    return {
        "cloaked_image": _tensor_to_pil(best["adv_pixels"]),
        "adaptive_success": False,
        "adaptive_attempts": attempts,
        "adaptive_target": best["target"],
        "adaptive_iterations": best["iterations"],
        "epsilon_used": best["epsilon"],
    }


# ============================================================
# MAIN CLOAK FUNCTION
# ============================================================


def cloak_image(
    image: Image.Image,
    strength: float,
    method: str = "fgsm",
    model_name: str = "resnet50",
    protection_mode: str = "standard",
):
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0.0 and 1.0")
    if method not in {"fgsm", "pgd", "adaptive"}:
        raise ValueError("method must be 'fgsm', 'pgd', or 'adaptive'")
    if protection_mode not in EPSILON_MAX:
        raise ValueError("protection_mode must be 'standard' or 'strong'")

    with _ENGINE_LOCK:
        model = _get_model(model_name)
        epsilon = strength * EPSILON_MAX[protection_mode]

        image = load_image(image)
        pixels = _pil_to_tensor(image)
        x = _PREPROCESS(image).unsqueeze(0)

        # ---------------- original prediction ----------------
        original_class, original_confidence = _predict(model, x)
        orig_idx, orig_vals = _get_top_classes(model, x, k=5)
        label = torch.tensor([original_class], dtype=torch.long)

        # ---------------- attack ----------------
        adaptive_meta = {}
        if method == "fgsm":
            adv = _pixel_attack(model, pixels, label, epsilon, alpha=epsilon, steps=1)[0]
            cloaked_image = _tensor_to_pil(adv)
        elif method == "pgd":
            adv = _pixel_attack(
                model, pixels, label, epsilon,
                alpha=max(epsilon / 4, 0.5 / 255), steps=10,
            )[0]
            cloaked_image = _tensor_to_pil(adv)
        else:
            res = _adaptive_targeted_attack(
                model, image, pixels, x, original_class, epsilon
            )
            cloaked_image = res["cloaked_image"]
            epsilon = res["epsilon_used"]
            adaptive_meta = {
                k: res[k]
                for k in ("adaptive_success", "adaptive_attempts",
                          "adaptive_target", "adaptive_iterations")
            }

        # ---------------- re-check the SAVED image ----------------
        # Runs the real preprocessing on the 8-bit image the user downloads.
        # This forward pass also refreshes the activation hook for the map.
        probs = _probs_for_image(model, cloaked_image)
        cloaked_confidence, cloaked_class = probs.max(0)
        cloaked_class = int(cloaked_class)
        cloaked_confidence = float(cloaked_confidence)
        original_class_conf_after = float(probs[original_class])

        top_vals, top_idx = torch.topk(probs, k=5)

        result = {
            "cloaked_image": cloaked_image,
            "original_class": original_class,
            "original_confidence": original_confidence,
            "cloaked_class": cloaked_class,
            "cloaked_confidence": cloaked_confidence,
            "original_top5": list(zip(orig_idx, orig_vals)),
            "cloaked_top5": list(zip(top_idx.tolist(), top_vals.tolist())),
            "original_class_confidence_after": original_class_conf_after,
            "confidence_drop": original_confidence - original_class_conf_after,
            "misclassified": original_class != cloaked_class,
            "epsilon": epsilon,
            "activation_map": _activation_grid(model_name),
        }
        result.update(adaptive_meta)
        return result
