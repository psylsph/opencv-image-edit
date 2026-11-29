# OpenCV Image Editor

Mobile-first AI image editor — background blur/removal, film grain, 4× AI upscale, color filters. One Docker container, no cloud, runs on a CPU.

![build status](https://img.shields.io/badge/build-passing-brightgreen) ![python](https://img.shields.io/badge/python-3.12-blue) ![license](https://img.shields.io/badge/license-MIT-green) ![image size](https://img.shields.io/badge/docker_image-~1.3GB-blue)

---

## 📸 Screenshots

| Desktop | Mobile |
| --- | --- |
| ![Desktop view](docs/screenshots/desktop.png) | ![Mobile view](docs/screenshots/mobile.png) |

---

## ✨ Features

### 🎨 Editing
- **Background** — blur, remove, or **replace with a colour or another photo** (zoom, position, soften edge, edge in/out), using U2NetP / BiRefNet matting (ONNX). Adjustable blur strength (1–50).
- **Face swap**: put a face (and optionally the hair) from another photo onto someone in your photo (YuNet + ArcFace + HyperSwap + GFPGAN + BiSeNet, server-side; models are a ~1 GB optional download, see AGENTS.md).
- **Remove tattoo**: tap or paint a tattoo and the backdrop is removed temporarily, the skin is rebuilt with AI object removal (LaMa) plus matching skin grain, then the backdrop is restored (adjustable amount; colour-based fallback if the model is missing).
- **Live preview on the phone** — grain, colour filters, sharpness, vignette, sepia and background blur/replace redraw instantly in the browser (WebGL2); the server does the AI steps and the final render.
- **Film grain** — luminance-aware, Rec.601-weighted noise that preserves subject detail.
- **AI upscale** — 2× / 4× with Real-ESRGAN compact (`realesr-general-x4v3`, ONNX Runtime, about 30 s for a 1536×1024 photo) with LANCZOS4 fallback.
- **Filters** — brightness, contrast, saturation, sharpness, sepia, grayscale, blur, vignette, unsharp mask, auto-enhance.
- **Blur Area** — tap or paint any region and blur it (or blur everything else).
- **Generate a picture** (GPU builds only): describe a picture and optionally give up to 4 reference photos (the current photo can be one); FLUX.2 [klein] 4B makes a new image that becomes the working photo, so every other tool can edit it. Only built in when the build host has a suitable GPU (AMD with ROCm or NVIDIA, ≥ 10 GB VRAM); see *Image generation* below.
- **Rotate / flip** — rotate left/right and flip the photo before editing.
- **Before/after comparison** — side-by-side and diff overlay.
- **Presets** — one-tap *Portrait*, *Landscape*, *Vintage*, *Minimal*.

### 🌐 Web UI
- Mobile-first PWA — installable on iOS/Android, works offline after first load.
- Dark theme, no build step, vanilla JS — total client payload < 30 KB.
- Server-side rendering of the comparison image so the download is one tap.

### 🛡️ Production
- Per-IP rate limiting (`slowapi`).
- Prometheus metrics on a separate port (`:9090`).
- Health endpoint, structured errors, request size accounting.
- Image size and dimension limits enforced server-side.
- Multi-stage Docker build — model files baked in at build time, no runtime download.

---

## 🚀 Getting Started

You need **Docker** (20.10+) and **~2 GB of free disk** for the image. That's it.

```bash
git clone <repo-url>
cd opencv-image-edit
docker compose up -d
```

Open **http://localhost:8010** in your browser (Compose publishes the container's 8000 on 8010; change the left side
of the mapping if you prefer another host port). The first request after boot takes ~3 s while the AI models warm up;
subsequent requests are sub-second.

> **Updating:** `docker compose pull && docker compose up -d`
> **With image generation:** build with `scripts/up.sh` instead (see below).
> **Stopping:** `docker compose down` (your settings and temp files live in Docker volumes and survive restarts).

### Image generation (only with a GPU)

Docker builds can't see the GPU, so a script decides on the host and tells compose:

```bash
scripts/up.sh                       # = python3 scripts/detect_gpu.py && docker compose up -d --build
python3 scripts/detect_gpu.py --print   # just report what it finds
python3 scripts/detect_gpu.py --force none   # build without generation even with a GPU
```

`detect_gpu.py` looks for an AMD card that ROCm can use (`/dev/kfd`, VRAM from sysfs) or an NVIDIA card (`nvidia-smi`
plus the NVIDIA Container Toolkit) with at least 10 GiB of VRAM, and writes `IMAGEGEN_BACKEND` (`rocm`, `cuda` or
`none`) and `COMPOSE_FILE` to `.env`. After that a plain `docker compose up -d --build` keeps building the same way.
With a GPU the image gains PyTorch + diffusers (several GB larger) and `docker-compose.<backend>.yml` passes the GPU into
the container; without one nothing changes. On first start the app downloads FLUX.2 [klein] 4B (~16 GB, Apache 2.0)
into the `model-cache` volume; the *Generate a picture* panel shows the progress. `GET /api/v1/generate/status`
says what was found. The app adds no content filter of its own. On an RX 7700 XT (12 GB) a 1024×1024 picture takes
~14 s (~40 s with a reference photo); a local LLM holding the GPU has to be unloaded first.

An optional LoRA can be fused into the transformer: set `IMAGEGEN_LORA` to a local `.safetensors` file or a Hugging
Face repo id (then also set `IMAGEGEN_LORA_FILE` to the file inside it; `IMAGEGEN_LORA_REVISION` defaults to `main`).
It downloads into the same model volume, is fused at `IMAGEGEN_LORA_SCALE` (default 1.0) before the model goes on
the GPU, and its state appears under `lora` in `/api/v1/generate/status`. A local path is read inside the container,
so copy the file into the volume first (e.g.
`docker cp adapter.safetensors opencv-image-edit:/home/app/models/imagegen/`) or use a repo id. Only 4B-compatible
LoRAs work; klein 9B and FLUX.1 LoRAs are not interchangeable with this model.

---

## 📖 Usage

1. **Pick an image.** Tap the upload area, choose a file, or use the camera. PNG, JPEG, WebP, and HEIC/HEIF are all accepted (max 10 MB, max 1536 px on the long edge).
2. **Pick a preset** — or skip and dial in the controls manually.
3. **Tap Process.** The result appears below in ~1 s. Use the before/after slider to compare.
4. **Download** the result as PNG. If background removal was on, the PNG is RGBA so the alpha channel survives.

### Presets

- **👤 Portrait** — soft background blur + light grain + 2× upscale + slight color punch.
- **🏞️ Landscape** — vivid colors + auto-enhance + 2× upscale (no grain).
- **🎬 Vintage** — strong grain + sepia + vignette, no upscale.
- **✨ Minimal** — background removal only, transparent PNG output.

All settings in a preset are exposed as sliders and toggles in the UI — you can tweak them after picking the preset.

---

## 🔧 Configuration

All settings are environment variables. Override them in `docker-compose.yml` or a `.env` file.

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Bind address. |
| `PORT` | `8000` | HTTP port (UI + API). |
| `DEBUG` | `false` | Enable FastAPI debug mode. |
| `LOG_LEVEL` | `INFO` | One of `DEBUG`/`INFO`/`WARNING`/`ERROR`/`CRITICAL`. |
| `MAX_IMAGE_SIZE_MB` | `10` | Reject uploads larger than this. |
| `MAX_IMAGE_DIMENSION` | `1536` | Downscale uploads whose long edge exceeds this. |
| `MODEL_DIR` | `./models` | Where the model weights live. |
| `RATE_LIMIT_REQUESTS` | `10` | Per-IP request budget. |
| `RATE_LIMIT_PERIOD` | `60` | Window for the rate limit, in seconds. |
| `ENABLE_METRICS` | `true` | Expose Prometheus metrics. |
| `METRICS_PORT` | `9090` | Port for the metrics endpoint. |

Copy `.env.example` to `.env` and edit — Docker Compose picks it up automatically.

---

## 🏗️ Architecture

The whole app is one FastAPI process plus a static PWA. The pipeline is a single OpenCV 5 graph — every stage reads BGR frames in and writes BGR frames out, so there is no round-trip through PIL, no `torch`, and no `rembg`. The only AI model that touches the image is the U2NetP matting network (ONNX Runtime), and the AI upscaler is Real-ESRGAN compact, built into an ONNX file from the official `.pth` on first use (OpenCV 5 dropped the TensorFlow importer the old EDSR models needed).

The pipeline orchestrator (`app/pipeline/__init__.py`) chains **preprocess → background → grain → upscale → filters → compare** as a single function call. Each stage can be enabled/disabled independently; the orchestrator is the only place that knows about ordering. This is what makes presets possible — a preset is just a `ProcessRequest` with some fields set.

The HTTP layer (`app/api/`) is intentionally thin: `health`, `presets`, and `process`. The static PWA lives in `web/` and is mounted at `/`. The whole thing is small enough that a single `python -m app.main` brings it up; Docker just standardises the environment and bakes in the model weights.

---

## 🛠️ Development

You need **Python 3.12+**.

```bash
# 1. Get the code
git clone <repo-url>
cd opencv-image-edit

# 2. Virtual env
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Dependencies
pip install -r requirements.txt

# 4. Download model weights (U2NetP, Real-ESRGAN, ...)
python scripts/download_models.py ./models

# 5. Run
python -m app.main
# → http://localhost:8000
```

The dev loop is `uvicorn app.main:app --reload` if you want hot reload; the included `python -m app.main` is the production entrypoint and reads the same env vars.

### Project layout

```
opencv-image-edit/
├── app/
│   ├── api/          # FastAPI routers (health, presets, process)
│   ├── pipeline/     # preprocess, background, grain, upscale, filters, compare
│   ├── config.py     # pydantic-settings
│   └── main.py       # FastAPI app + lifespan
├── web/              # Static PWA (HTML/CSS/JS/manifest/SW/icons)
├── scripts/          # download_models.py + tests
├── tests/            # pytest suite
├── docs/             # screenshots, design notes
├── Dockerfile        # multi-stage, ~1.3 GB final image
├── docker-compose.yml
└── requirements.txt
```

---

## 🧪 Testing

```bash
source .venv/bin/activate
pytest tests/ -q
```

The suite is ~80% coverage on the pipeline; the AI models are exercised in tests that explicitly require the matting model (and skip if it's not on disk). Use `pytest -m "not slow"` to skip the AI-dependent tests.

---

## 🐛 Troubleshooting

**`Bind for 0.0.0.0:8010 failed: port is already allocated`**
Something else is using port 8010. Either stop it, or change the left side of the port mapping in
`docker-compose.yml`:
```yaml
ports:
  - "8765:8000"
  - "9765:9090"
```

**First request takes 5–10 s**
That's the AI models warming up (U2NetP + Real-ESRGAN). Subsequent requests are sub-second. The warmup is also why the Docker healthcheck has a 30 s `start_period`.

**HEIC files from iPhone aren't loading**
Make sure `pillow-heif` is installed — it is in `requirements.txt`. If you built a custom image without it, rebuild with `docker compose build --no-cache`.

**`Image too large` on a 5 MB JPEG**
After the on-disk size check, we also downscale anything whose long edge exceeds `MAX_IMAGE_DIMENSION` (default 1536 px). Lower the dimension in `.env` for very large images.

**Models missing inside the container**
The Dockerfile downloads them at build time. If you started the container before the download finished, rebuild: `docker compose build --no-cache`.

**`pillow_heif.register_heif_opener()` error on startup**
You installed `opencv-image-edit` somewhere that doesn't have `pillow-heif` in the same venv. `pip install -r requirements.txt` in the same interpreter.

---

## 📜 License

MIT — see `LICENSE` (or just use it; the intent is permissive).

---

## 🙏 Credits

- **U2NetP** matting model — [danielgatis/rembg](https://github.com/danielgatis/rembg) (Apache 2.0).
- **Real-ESRGAN** compact super-resolution model — [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3).
- **OpenCV 5** — [opencv.org](https://opencv.org) (Apache 2.0).
- **FastAPI** — [fastapi.tiangolo.com](https://fastapi.tiangolo.com) (MIT).
- **ONNX Runtime** — [onnxruntime.ai](https://onnxruntime.ai) (MIT).
- **Prometheus** client — [prometheus.io](https://prometheus.io) (Apache 2.0).
