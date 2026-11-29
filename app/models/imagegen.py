"""Image generation from a text prompt and optional reference images: FLUX.2 [klein] 4B through diffusers.

Only present in images built on a host with a suitable GPU (``scripts/detect_gpu.py`` -> ``IMAGEGEN_BACKEND`` build
arg; the Dockerfile installs torch + diffusers only then). Everything here imports torch lazily, so the rest of the app
and the tests run without it.

- **Weights** (~16 GB: transformer 7.8, Qwen3 text encoder 8.1, VAE 0.2) download into ``MODEL_DIR/imagegen`` in a
  background thread when the app starts, pinned to ``imagegen_revision``; ``status()`` reports progress. A local
  directory in ``imagegen_model`` is used as is.
- **Placement** on a 12 GB card: the transformer and VAE stay on the GPU; the text encoder stays in RAM and is streamed
  to the GPU block by block for each prompt (diffusers group offloading), so the two never need VRAM at once. With
  24 GB or more everything sits on the GPU.
- No content filtering is added: prompts and references go to the model as given. Private tool.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.exceptions import AppError, ModelNotFoundError, ProcessingError, ValidationError

logger = logging.getLogger(__name__)

# Files the diffusers pipeline needs (the repo also has a 7.8 GB single-file checkpoint for ComfyUI and sample images).
_ALLOW = [
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "transformer/*",
    "vae/*",
]
MAX_REFERENCES = 4
MAX_PIXELS = 2_100_000  # ~1440x1440; the model is trained up to about 2 MP at this size
MIN_SIDE = 256
REF_MAX_SIDE = (
    1024  # references are shrunk to this before encoding (more costs VRAM and time, adds little)
)
FULL_GPU_GIB = 22.0  # above this the text encoder stays on the GPU too

_download_lock = threading.Lock()
_download: dict[str, Any] = {"state": "idle", "error": None, "path": None, "total": None}
_engine_lock = threading.Lock()
_engine: ImageGenerator | None = None
_gpu_probe: dict | None = None


def _settings():
    from app.config import get_settings

    return get_settings()


def included() -> bool:
    """Whether this image was built with image generation (a GPU was found at build time)."""
    return _settings().imagegen_backend in ("rocm", "cuda")


def pick_device(props: list) -> int:
    """Index of the card to use: the discrete GPU with the most memory.

    ROCm also lists the CPU's integrated Radeon, and reports system RAM as its memory (15 GB next to the RX 7700 XT's
    12 on the dev box), so the most memory alone would pick the slow one.
    """
    discrete = [i for i, p in enumerate(props) if not getattr(p, "is_integrated", 0)]
    return max(discrete or range(len(props)), key=lambda i: props[i].total_memory)


def _torch_env() -> None:
    """Environment the ROCm runtime reads when torch loads; must run before the first ``import torch``.

    MIOpen compiles the VAE's convolution kernels on first use (~3 minutes) into a cache under $HOME, which is lost with
    the container. Kept in the model volume instead, the first image after a restart takes seconds, not minutes.
    """
    cache = _settings().model_dir / ".cache" / "miopen"
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        return  # read-only model dir: MIOpen falls back to its default
    os.environ.setdefault("MIOPEN_USER_DB_PATH", str(cache))
    os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", str(cache))


ATTENTION_CHUNK = 1024  # query rows per attention call on ROCm (see chunked_attention)


def chunked_sdpa(sdpa: Callable, chunk: int = ATTENTION_CHUNK) -> Callable:
    """``scaled_dot_product_attention`` that handles the queries ``chunk`` rows at a time.

    Exact: softmax runs per query row, so splitting the queries changes nothing but the memory, which drops from the
    whole (queries x keys) score matrix (~2 GB for a 1024x1024 image: 4,608 tokens, 24 heads) to a slice of it.
    Needed on ROCm for RDNA3 (gfx110x): PyTorch's fused kernels for it (AOTriton) are "experimental"; on the RX 7700
    XT the flash kernel gave pure noise at 1024x1024 and the memory-efficient one bands of corrupted rows, while plain
    attention doesn't fit beside the 7.2 GB transformer on a 12 GB card. Causal (text encoder) and short calls pass
    through unchanged.
    """

    def attention(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw
    ):
        n = query.shape[-2]
        if is_causal or n <= chunk:
            return sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                **kw,
            )
        import torch

        parts = []
        for i in range(0, n, chunk):
            mask = attn_mask
            if attn_mask is not None and attn_mask.dim() >= 2 and attn_mask.shape[-2] == n:
                mask = attn_mask[..., i : i + chunk, :]
            parts.append(
                sdpa(
                    query[..., i : i + chunk, :],
                    key,
                    value,
                    attn_mask=mask,
                    dropout_p=dropout_p,
                    scale=scale,
                    **kw,
                )
            )
        return torch.cat(parts, dim=-2)

    return attention


def probe_gpu() -> dict:
    """What torch sees at run time: ``{"available", "name", "vram_gib", "index", "reason"}`` (cached)."""
    global _gpu_probe
    if _gpu_probe is not None:
        return _gpu_probe
    info: dict[str, Any] = {
        "available": False,
        "name": None,
        "vram_gib": None,
        "index": None,
        "reason": None,
    }
    if not included():
        info["reason"] = "this image was built without a GPU (no image generation)"
    else:
        try:
            _torch_env()
            import torch

            if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
                info["reason"] = (
                    "the GPU isn't reachable from the container (devices not passed through?)"
                )
            else:
                idx = pick_device(
                    [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
                )
                props = torch.cuda.get_device_properties(idx)
                info.update(
                    available=True,
                    name=props.name,
                    vram_gib=round(props.total_memory / 1024**3, 1),
                    index=idx,
                )
        except Exception as exc:  # torch missing or a broken driver: report, don't crash the app
            info["reason"] = f"torch can't use the GPU: {exc}"
    _gpu_probe = info
    return info


def _cache_dir() -> Path:
    return _settings().model_dir / "imagegen"


def _local_model_dir() -> Path | None:
    p = Path(_settings().imagegen_model).expanduser()
    return p if p.is_dir() else None


def _downloaded_bytes() -> int:
    root = _cache_dir()
    if not root.exists():
        return 0
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and not f.is_symlink())


def _snapshot(local_only: bool) -> Path:
    from huggingface_hub import snapshot_download

    s = _settings()
    return Path(
        snapshot_download(
            s.imagegen_model,
            revision=s.imagegen_revision,
            cache_dir=str(_cache_dir()),
            allow_patterns=_ALLOW,
            local_files_only=local_only,
        )
    )


def _total_bytes() -> int | None:
    try:
        from huggingface_hub import HfApi

        s = _settings()
        info = HfApi().model_info(
            s.imagegen_model, revision=s.imagegen_revision, files_metadata=True
        )
        from fnmatch import fnmatch

        return sum(
            f.size or 0 for f in info.siblings if any(fnmatch(f.rfilename, pat) for pat in _ALLOW)
        )
    except Exception:
        return None


def _download_worker() -> None:
    try:
        try:
            path = _snapshot(local_only=True)
        except Exception:
            with _download_lock:
                _download["total"] = _total_bytes()
            logger.info("imagegen: downloading %s", _settings().imagegen_model)
            path = _snapshot(local_only=False)
        with _download_lock:
            _download.update(state="ready", path=str(path), error=None)
        logger.info("imagegen: weights ready at %s", path)
    except Exception as exc:
        logger.exception("imagegen: weight download failed")
        with _download_lock:
            _download.update(state="error", error=str(exc))


def start_download() -> None:
    """Fetch the weights in the background (no-op if not built in, no GPU, already running or done)."""
    if not included() or not probe_gpu()["available"]:
        return
    local = _local_model_dir()
    with _download_lock:
        if local is not None:
            _download.update(state="ready", path=str(local), error=None)
            return
        if _download["state"] in ("downloading", "ready"):
            return
        _download.update(state="downloading", error=None)
    threading.Thread(target=_download_worker, name="imagegen-download", daemon=True).start()


def status() -> dict:
    """For ``GET /api/v1/generate/status``: whether generation is built in, usable, and the weights' state."""
    gpu = probe_gpu()
    with _download_lock:
        dl = dict(_download)
    weights: dict[str, Any] = {"state": dl["state"], "error": dl["error"]}
    if dl["state"] == "downloading":
        weights["done_bytes"] = _downloaded_bytes()
        weights["total_bytes"] = dl["total"]
    s = _settings()
    return {
        "included": included(),
        "backend": s.imagegen_backend,
        "gpu": gpu,
        "model": s.imagegen_model,
        "weights": weights,
        "loaded": _engine is not None,
        "ready": bool(included() and gpu["available"] and dl["state"] == "ready"),
        "max_references": MAX_REFERENCES,
        "max_pixels": MAX_PIXELS,
    }


def output_size(
    width: int | None, height: int | None, ref_shape: tuple[int, int] | None
) -> tuple[int, int]:
    """The size to generate at: what was asked for, else the first reference's shape, else 1024², kept within
    ``MAX_PIXELS`` and ``max_image_dimension``, at least ``MIN_SIDE``, rounded to multiples of 16 (the latent grid)."""
    if width and height:
        w, h = float(width), float(height)
    elif ref_shape is not None:
        h, w = map(float, ref_shape)
        scale = (1024 * 1024 / (w * h)) ** 0.5  # a reference's shape at about 1 MP
        w, h = w * scale, h * scale
    else:
        w = h = 1024.0
    if w <= 0 or h <= 0:
        raise ValidationError("width and height must be positive")
    limit = _settings().max_image_dimension
    scale = min(1.0, (MAX_PIXELS / (w * h)) ** 0.5, limit / max(w, h))
    w, h = w * scale, h * scale
    if min(w, h) < MIN_SIDE:
        up = MIN_SIDE / min(w, h)
        w, h = w * up, h * up
        if max(w, h) > limit:
            raise ValidationError(f"aspect ratio too extreme (at most {limit}x{MIN_SIDE})")
    return max(MIN_SIDE, int(w) // 16 * 16), max(MIN_SIDE, int(h) // 16 * 16)


def _to_pil(bgr: np.ndarray):
    from PIL import Image

    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.shape[2] == 4:  # transparent areas over white, as a person would see them
        alpha = bgr[:, :, 3:4].astype(np.float32) / 255.0
        bgr = (bgr[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    h, w = bgr.shape[:2]
    scale = min(1.0, REF_MAX_SIDE / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class GpuMemoryError(AppError):
    """The card hasn't room for the model or this run (usually another program holds the VRAM)."""

    status_code = 503


def _gpu_memory_error(device_index: int, during: str) -> GpuMemoryError:
    """Release what the failed attempt allocated and say how full the card is."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    try:
        free, total = torch.cuda.mem_get_info(device_index)
        room = f", {free / 1024**3:.1f} of {total / 1024**3:.1f} GB free"
    except Exception:
        room = ""
    return GpuMemoryError(
        f"the GPU ran out of memory {during}{room}. Another program is probably holding it (a local LLM such as "
        "llama.cpp or ollama?); stop or unload it and try again. Smaller sizes and fewer references also help."
    )


class ImageGenerator:
    """The loaded pipeline, placed for the card's memory."""

    def __init__(self, path: Path, device_index: int, vram_gib: float) -> None:
        import torch
        from diffusers import Flux2KleinPipeline
        from diffusers.hooks import apply_group_offloading

        self.device = torch.device("cuda", device_index)
        self.chunk_attention = bool(torch.version.hip)  # see chunked_sdpa
        pipe = Flux2KleinPipeline.from_pretrained(str(path), dtype=torch.bfloat16)
        if vram_gib >= FULL_GPU_GIB:
            pipe.to(self.device)
            self.placement = "gpu"
        else:
            pipe.transformer.to(self.device)
            pipe.vae.to(self.device)
            # Decode in 512 px tiles: a whole 1024x1024 decode needs 2.3 GB more than the card has left. This VAE
            # only tiles above its sample_size (1024), so lower the threshold. No visible seams.
            pipe.vae.enable_tiling()
            pipe.vae.tile_sample_min_size = 512
            pipe.vae.tile_latent_min_size = 64
            # The text encoder is a transformers model (no enable_group_offload method): diffusers' hook does it.
            # Leaf level with a prefetch stream: on the RX 7700 XT the card peaks at 8.9 GB for a 1024x1024 image,
            # the process at ~10.7 GB RAM, ~14 s per image. Block level kept the blocks it had loaded and ran out of
            # memory at 11+ GB. The embeddings match the encoder run wholly on the GPU exactly.
            apply_group_offloading(
                pipe.text_encoder,
                onload_device=self.device,
                offload_device=torch.device("cpu"),
                offload_type="leaf_level",
                use_stream=True,
                low_cpu_mem_usage=True,  # pin per transfer, not a second pinned copy of the 7.5 GB encoder
            )
            self.placement = "text encoder streamed from RAM"
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def generate(
        self,
        prompt: str,
        references: list[np.ndarray],
        width: int,
        height: int,
        steps: int,
        seed: int,
        on_step: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        import torch

        def step_end(pipe, i, t, kwargs):
            if on_step is not None:
                on_step(i + 1)  # may raise RunCancelledError, which stops the run
            return kwargs

        import torch.nn.functional as nnf

        refs = [_to_pil(r) for r in references]
        sdpa = nnf.scaled_dot_product_attention
        if self.chunk_attention:  # only for this call; runs are one at a time (app.run_lock)
            nnf.scaled_dot_product_attention = chunked_sdpa(sdpa)
        try:
            out = self.pipe(
                prompt=prompt,
                image=refs or None,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=1.0,  # the step-distilled model is trained without CFG
                generator=torch.Generator(device=self.device).manual_seed(seed),
                callback_on_step_end=step_end,
            ).images[0]
        except torch.OutOfMemoryError as exc:
            raise _gpu_memory_error(self.device.index, "while generating") from exc
        finally:
            nnf.scaled_dot_product_attention = sdpa
        return cv2.cvtColor(np.asarray(out.convert("RGB")), cv2.COLOR_RGB2BGR)


def get_engine() -> ImageGenerator:
    """Load (once) and return the generator. Raises ModelNotFoundError while it isn't usable yet."""
    global _engine
    from app.model_cache import mark_model_used

    st = status()
    if not st["included"]:
        raise ModelNotFoundError(
            "image generation isn't in this build (no GPU was found when it was built)"
        )
    if not st["gpu"]["available"]:
        raise ModelNotFoundError(st["gpu"]["reason"] or "no GPU")
    if not st["ready"]:
        w = st["weights"]
        if w["state"] == "error":
            raise ModelNotFoundError(f"the image model couldn't be downloaded: {w['error']}")
        raise ModelNotFoundError("the image model is still downloading; try again when it's ready")
    mark_model_used()
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is None:
            gpu = st["gpu"]
            with _download_lock:
                path = Path(_download["path"])
            import torch

            try:
                _engine = ImageGenerator(path, gpu["index"], gpu["vram_gib"])
            except torch.OutOfMemoryError as exc:
                raise _gpu_memory_error(gpu["index"], "loading the image model") from exc
            except Exception as exc:
                logger.exception("imagegen: loading the model failed")
                gc.collect()
                torch.cuda.empty_cache()  # whatever reached the GPU before the failure
                raise ProcessingError(f"the image model couldn't be loaded: {exc}") from exc
            logger.info("imagegen: loaded on %s (%s)", gpu["name"], _engine.placement)
        return _engine


def generate(
    prompt: str,
    references: list[np.ndarray],
    width: int | None = None,
    height: int | None = None,
    steps: int = 4,
    seed: int | None = None,
    on_progress: Callable[[dict], None] | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate one image (BGR). Returns ``(image, info)`` with the size, steps and seed used."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValidationError("describe the picture you want (the prompt is empty)")
    if len(references) > MAX_REFERENCES:
        raise ValidationError(f"at most {MAX_REFERENCES} reference images")
    if not 1 <= steps <= 50:
        raise ValidationError("steps must be between 1 and 50")
    w, h = output_size(width, height, references[0].shape[:2] if references else None)
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 2**31 - 1))
    names = ["Loading the image model", "Generating"]

    def report(done: int, current: str | None, **extra) -> None:
        if on_progress is not None:
            on_progress({"steps": names, "done": done, "current": current, **extra})

    report(0, names[0])
    engine = get_engine()
    report(1, names[1], step=0, of=steps)
    img = engine.generate(
        prompt,
        references,
        w,
        h,
        steps,
        seed,
        on_step=lambda i: report(1, names[1], step=i, of=steps),
    )
    report(2, None)
    return img, {
        "width": w,
        "height": h,
        "steps": steps,
        "seed": seed,
        "references": len(references),
    }


def clear_imagegen_cache() -> None:
    """Unload the pipeline and give its GPU memory back (called by the idle unloader)."""
    global _engine
    with _engine_lock:
        if _engine is None:
            return
        _engine = None
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
