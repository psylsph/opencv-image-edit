"""AI upscaling with Real-ESRGAN compact (ONNX Runtime), with a cv2.INTER_LANCZOS4 fallback.

The app used ``cv2.dnn_superres`` EDSR before, but OpenCV 5 removed the TensorFlow importer its ``.pb`` files need, so
it never ran (every request failed). ``"realesrgan"`` is the AI choice now; the old names (``"edsr"``, ``"espcn"``,
``"fsrcnn"``, ``"lapsrn"``) are kept as aliases so saved settings still work. The model is 4x; 2x runs it and scales the
result down (sharper than a 2x model of this size would be).

If the model is missing or unreadable, ``upscale()`` falls back to ``cv2.INTER_LANCZOS4`` so the pipeline stays usable
(and says so in ``notes`` when the caller passes a list).
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from app.exceptions import ModelNotFoundError
from app.models import realesrgan

logger = logging.getLogger(__name__)

FALLBACK_NOTE = (
    "Upscale: the AI model isn't installed or couldn't be read, so a plain resize was used "
    "(run scripts/download_models.py)."
)

SUPPORTED_ALGORITHMS = ("realesrgan",)
LEGACY_ALIASES = ("edsr", "espcn", "fsrcnn", "lapsrn")  # old cv2.dnn_superres names -> realesrgan
SUPPORTED_SCALES = (2, 3, 4)


class Upscaler:
    """Thin facade kept for callers (``model_cache`` clears it with the other models)."""

    @classmethod
    def available(cls, model_dir: Path | str | None = None) -> bool:
        d = Path(model_dir) if model_dir is not None else _default_model_dir()
        return (d / realesrgan.ONNX_NAME).exists() or (d / realesrgan.PTH_NAME).exists()

    @classmethod
    def clear_cache(cls) -> None:
        realesrgan.clear_cache()


def _default_model_dir() -> Path:
    from app.config import get_settings

    return Path(get_settings().model_dir)


def upscale(
    img: np.ndarray,
    scale: int = 2,
    algorithm: str = "realesrgan",
    model_dir: Path | str | None = None,
    notes: list[str] | None = None,
) -> np.ndarray:
    """Upscale an image by the given factor.

    If the model file is missing or ``scale == 1``, falls back to
    ``cv2.INTER_LANCZOS4`` (a classic, dependency-free resampler).

    Args:
        img: ``uint8`` image — 2D grayscale, 3D BGR, or 3D BGRA.
        scale: 1, 2, 3, or 4. ``1`` is a no-op (returns a copy of the input).
        algorithm: ``"realesrgan"`` (or one of the old EDSR/ESPCN/FSRCNN/LapSRN names, which mean the same now).
        model_dir: Directory containing the Real-ESRGAN model. Defaults to
            ``settings.model_dir``.
        notes: if given, ``FALLBACK_NOTE`` is appended when the plain resize was used instead of the model.

    Returns:
        Upscaled image with spatial dims multiplied by ``scale``, same
        number of channels as the input (alpha is preserved for BGRA inputs).
    """
    # --- passthrough -------------------------------------------------------
    if scale == 1:
        return img.copy() if isinstance(img, np.ndarray) else img

    if algorithm in LEGACY_ALIASES:
        algorithm = "realesrgan"
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(
            f"unsupported algorithm: {algorithm!r}; choose from {SUPPORTED_ALGORITHMS}"
        )
    if scale not in SUPPORTED_SCALES:
        raise ValueError(f"unsupported scale: {scale}; choose from {SUPPORTED_SCALES}")
    model_dir = Path(model_dir) if model_dir is not None else _default_model_dir()

    # --- normalize input to 3D BGR (DnnSuperResImpl rejects 2D / 4D) --------
    alpha = None
    if img.ndim == 2:
        input_was_2d = True
        img_3d = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        # Preserve the alpha channel: upscale it with the same factor via
        # LANCZOS4 and reattach afterwards. Without this, background removal
        # (BGRA) + AI upscale silently dropped transparency.
        input_was_2d = False
        alpha = img[:, :, 3]
        img_3d = img[:, :, :3]
    else:
        input_was_2d = False
        img_3d = img[:, :, :3]  # drop alpha if present

    # --- run model OR fall back to LANCZOS4 --------------------------------
    h, w = img_3d.shape[:2]
    try:
        out = realesrgan.upscale_x4(img_3d, model_dir)
        if scale != realesrgan.SCALE:
            out = cv2.resize(out, (w * scale, h * scale), interpolation=cv2.INTER_AREA)
    except ModelNotFoundError as exc:
        logger.info("AI upscale unavailable, using LANCZOS4: %s", exc.message)
        if notes is not None:
            notes.append(FALLBACK_NOTE)
        out = cv2.resize(img_3d, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)

    # --- reattach upscaled alpha if the input had one -----------------------
    if alpha is not None:
        alpha_up = cv2.resize(
            alpha,
            (out.shape[1], out.shape[0]),
            interpolation=cv2.INTER_LANCZOS4,
        )
        out = np.dstack([out, alpha_up])

    # --- restore 2D output if the input was grayscale ----------------------
    if input_was_2d:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    return out
