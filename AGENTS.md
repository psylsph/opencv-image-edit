# AGENTS.md

Guidance for AI coding agents (and humans) working in this repo.

## Git workflow

- **Do all work directly on `master`.** Do not create feature branches or open
  PRs unless explicitly asked. Commit to `master` and push `master`.
- If a stray branch/PR exists, merge its content into `master` rather than
  leaving work on the branch.

## Running the app

- The app runs in Docker; code is baked into the image, so changes need a
  rebuild: `docker compose up -d --build` (add `--force-recreate` if the
  container is not replaced).
- Bump `app_version` in `app/config.py`, the `image:` tag in
  `docker-compose.yml` and the assertion in `tests/test_config.py` together.
- When `web/` assets change, bump `CACHE_VERSION` in `web/sw.js` (and the
  `?v=` query strings in `web/index.html`) so the PWA drops its cached copy.

## Image generation (GPU builds only)

- Included only when the build host has a suitable GPU: `scripts/detect_gpu.py` (stdlib) writes `IMAGEGEN_BACKEND`
  and `COMPOSE_FILE` into `.env`; the Dockerfile installs torch + `requirements-imagegen.txt` only for `rocm`/`cuda`.
  Build with `scripts/up.sh` (detect, then `docker compose up -d --build`). Never import torch at module level outside
  `app/models/imagegen.py`'s functions: the default image has no torch.
- FLUX.2 [klein] 4B via diffusers, pinned to a revision in `app/config.py`; weights (~16 GB) download into
  `MODEL_DIR/imagegen` at startup. On a 12 GB card the transformer + VAE stay on the GPU and the text encoder is
  streamed from RAM (group offload), hence the 16 GB `mem_limit` in the GPU compose overrides. Tests stub the engine.
- On ROCm don't switch on `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL`: its flash and memory-efficient attention kernels
  gave noise / corrupt bands on gfx1101. `chunked_sdpa` (exact) keeps attention within 12 GB instead. Judge changes by
  eye at 1024x1024 *and* with a reference image; 512x512 looked fine with the broken kernels.
- The dev box is an RX 7700 XT (12 GB, gfx1101, ROCm 7.2); local LLMs (llama.cpp, ollama) share that GPU, so
  out-of-memory there is reported as a readable 503, not a crash. ROCm also lists the CPU's iGPU (with system RAM as
  its memory): `pick_device` skips integrated GPUs.

## Tests

- `pytest` (install `requirements.txt` + `pytest httpx` in a venv).
- Format with `ruff format` before committing.

## Frontend

- `web/gl.js` is the on-device live preview (WebGL2). It mirrors `app/pipeline/grain.py` + `filters.py`; after
  changing either side run `python tools/parity/run.py` (needs numpy, opencv, Pillow and Chromium; it needs no GPU)
  and add a case for every new effect. The server is the reference. `apply_sepia()` applies its kernel to BGR, so its
  red/blue inputs are swapped versus the textbook matrix; the shader copies that on purpose.
- Shaders use `highp` only (iPhone GPUs run `mediump` as 16-bit). Target device is an iPhone 14 Pro (see `ROADMAP.md`).
- Mobile-first vanilla JS/CSS in `web/`, no build step. Keep tap targets
  ≥ 44px and check layout at phone width.

## Face swap models

- Face swap needs YuNet, ArcFace and HyperSwap 1c (GFPGAN, BiSeNet and 2DFAN4 are optional extras: sharpening, hair/skin/occlusion masks, precise landmarks; without them it still works, less well; see
  `scripts/download_models.py`). Judge engine changes with the identity measurement (ArcFace cosine of the result vs the
  donor) *and* by eye on real photos; the metric caught that the alignment layout mattered more than the model. The
  `model-cache` volume hides what the image build downloaded, so on an existing install copy new models into it:
  `docker cp <file> opencv-image-edit:/home/app/models/`. `GET /api/v1/faces/status` lists what's missing.
- `app/pipeline/face.py` is pure geometry and is tested without models; `app/models/face.py` is the neural part.
  Tests stub the engine, so no real faces are committed. Try changes on real photos before shipping (the mask edge once
  left a visible line at the chin).
- Face-swap weights (InSwapper, HyperSwap, ...) are non-commercial: keep this a private tool.
