"""Image generation: a text prompt plus optional reference images -> a new photo (GPU builds only)."""

from __future__ import annotations

import asyncio
import base64
import re
import time
from threading import Event

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api._common import read_image_bytes
from app.api.process import _set_progress, _watch_disconnect
from app.exceptions import AppError, DecodeError
from app.models import imagegen
from app.monitoring import image_process_seconds, image_process_total
from app.pipeline.io import decode_to_bgr, encode_png
from app.run_lock import RunCancelledError, run_exclusive

router = APIRouter()

MAX_PROMPT_CHARS = 4000


@router.get("/api/v1/generate/status")
def generate_status() -> dict:
    """Whether this build has image generation (``included``), a usable GPU, and the weights' download state."""
    return imagegen.status()


@router.post("/api/v1/generate")
async def generate(
    request: Request,
    prompt: str = Form(...),
    references: list[UploadFile] = File(default=[]),
    width: int | None = Form(default=None),
    height: int | None = Form(default=None),
    steps: int = Form(default=4),
    seed: int | None = Form(default=None),
    job: str | None = Form(default=None),
) -> dict:
    """Generate an image from ``prompt``, guided by up to ``max_references`` reference images.

    Without ``width``/``height`` the output takes the first reference's shape (about 1 MP), or 1024x1024. Progress is
    polled at ``/api/v1/progress/{job}`` like ``/api/v1/process``; runs share the one-at-a-time lock with it.
    """
    if not imagegen.included():
        raise HTTPException(
            status_code=404, detail="image generation isn't in this build (no GPU at build time)"
        )
    if len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(
            status_code=422, detail=f"prompt is longer than {MAX_PROMPT_CHARS} characters"
        )
    if len(references) > imagegen.MAX_REFERENCES:
        raise HTTPException(
            status_code=422, detail=f"at most {imagegen.MAX_REFERENCES} reference images"
        )
    if job is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", job):
        raise HTTPException(status_code=422, detail="invalid job id")
    refs = []
    for up in references:
        try:
            refs.append(decode_to_bgr(await read_image_bytes(up)))
        except DecodeError as exc:
            raise HTTPException(status_code=400, detail=f"invalid reference image: {exc}") from exc

    cancel = Event()

    def report(info: dict) -> None:
        if cancel.is_set():
            raise RunCancelledError("the request was cancelled")
        if job:
            _set_progress(job, info)

    def queued() -> None:
        if job:
            _set_progress(job, {"steps": [], "done": 0, "current": None, "queued": True})

    def timed():
        t = time.perf_counter()
        out = imagegen.generate(
            prompt, refs, width=width, height=height, steps=steps, seed=seed, on_progress=report
        )
        return out, time.perf_counter() - t

    watcher = asyncio.create_task(_watch_disconnect(request, cancel))
    try:
        ((img, info), elapsed), _waited = await run_in_threadpool(
            run_exclusive, timed, cancel=cancel, on_queued=queued
        )
    except RunCancelledError as exc:
        image_process_total.labels(status="cancelled").inc()
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except AppError as exc:
        image_process_total.labels(status="generate_error").inc()
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    finally:
        cancel.set()
        watcher.cancel()
    image_process_total.labels(status="generated").inc()
    image_process_seconds.labels(status="generated").observe(elapsed)

    png = encode_png(img)
    return {
        "image": f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}",
        "elapsed_seconds": elapsed,
        **info,
    }
