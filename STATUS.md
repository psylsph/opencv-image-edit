# Current status

## Current work

We are evaluating a **reference-image generation path using FLUX.2 [klein] 4B**, with an optional NSFW/anatomy LoRA and an uncensored text encoder. The goal is to keep the existing diffusers-based image-generation implementation and make reference-image generation work without adding an application-level content filter.

## Decision

- Do **not** proceed with Qwen-Image-2.1-Turbo integration for this 12 GB RX 7700 XT.
- Keep FLUX.2 [klein] 4B as the active model.
- Keep the verified 4B LoRA path, but leave it **off by default**; it is an opt-in `IMAGEGEN_LORA*` setting, not a shipped
  model weight.
- Do **not** add the gated/uncensored text encoder yet. The stock Qwen3-4B text encoder accepted the adult prompt below
  without refusing, and the LoRA supplied the missing anatomy. Revisit only if a real prompt is refused.

## Findings

- Qwen-Image-2.1-Turbo was investigated and benchmarked, but it is not practical on this machine: reference renders took several minutes, required roughly 24 GB system RAM, and some placements ran out of VRAM.
- The Qwen experiment was reverted. The repository is back to its previous klein-only implementation.
- FLUX.2 klein does not appear to refuse prompts by itself, but its base training has limited adult/anatomy knowledge. A LoRA is needed to add that visual knowledge; removing refusal behavior from the text encoder alone is not sufficient.
- The community `ponpoke/flux2-klein-4b-uncensored-text-encoder` exists, but the Hugging Face repository is gated/restricted. It should not be made a hard dependency unless access and licensing are confirmed. `Cordux/flux2-klein-4B-uncensored-text-encoder` is a public mirror of the same idea.
- `AntiLeecher/Flux-Klein-NSFW-Lora` is labeled as a **9B** LoRA, not 4B, so it must not be loaded into the current 4B pipeline.
- `codeShare/flux-klein-9B-loras/klein_snofs_v1.safetensors` is also a 9B LoRA and is incompatible with the current 4B pipeline.
- `adirik/pixel-art-lora-flux.2-klein-4B` was inspected only as a format/reference check. Its metadata confirms the expected 4B LoRA tensor naming, but it is not an NSFW model.

### The verified 4B LoRA

- `jorgeggy/ExcellentFullNude_F2K4B_1` (Hugging Face, MIT, public, ~92 MB, single file
  `ExcellentFullNude_F2K4B_1.safetensors`, revision tested: `874118af4c71ffd2fc98fff5e66f46fcc855672f`).
- Safetensors header: 160 tensors, hidden size 3072, 5 double blocks + 20 single blocks, ai-toolkit naming
  (`diffusion_model.double_blocks...`), metadata `ss_base_model_version: flux2_klein_4b`. This is the klein **4B**
  layout, not the 9B one. The base transformer config confirms 5 double + 20 single layers and 3072 hidden.
- diffusers 0.42.1's `Flux2LoraLoaderMixin.lora_state_dict()` converts exactly this ai-toolkit format, so
  `Flux2KleinPipeline.load_lora_weights()` loads it without custom conversion code.
- No prompt trigger word is recorded in its metadata (`ss_tag_frequency` is empty).

### Other 4B candidates considered

- `Bakanayatsu/klein-4b-anime-clothes-stripper-nl`: verified 4B, but anime-specific.
- `svjack/Xiang_Flux2_klein_Lora`: verified 4B, but character-specific (one person).
- `NO8D/Slider-toolkit-Klein4B`: verified 4B body/people sliders; anatomy/age sliders are Patreon-only.
- A CivitAI "Klein Fixes (NSFW) 4B" LoRA reportedly adds detailed female anatomy, but it is CivitAI-only and not
  mirrored on Hugging Face. The other 4B NSFW LoRAs found are anime or character-specific. None was a better general
  photorealistic anatomy adapter than `ExcellentFullNude_F2K4B_1`.

## Implemented

- `app/config.py`: `imagegen_lora` (local `.safetensors` or Hugging Face repo id), `imagegen_lora_file`,
  `imagegen_lora_revision`, `imagegen_lora_scale` (0..2, default 1.0). Version bumped to **1.25.0**.
- `app/models/imagegen.py`:
  - the LoRA downloads into `MODEL_DIR/imagegen` in the same startup worker as the base weights, with
    `local_files_only` first so an existing cache works offline;
  - `apply_lora()` loads it and fuses it into the transformer **before** the pipeline is placed on the GPU, so it
    costs no extra VRAM per step and no PEFT layers are used at inference time;
  - `/api/v1/generate/status` reports `lora.{configured,source,file,scale,state,error,loaded,loaded_file}`;
  - a configured LoRA that fails to download or load makes `ready` false and blocks generation with a clear error
    instead of silently falling back to the base model.
- `requirements-imagegen.txt`: `peft==0.22.0` (only installed in GPU builds; diffusers needs it for LoRA loading).
- `docker-compose.yml` / `.env.example` / `README.md` / `ROADMAP.md`: optional `IMAGEGEN_LORA*` settings documented.
- `tests/test_imagegen.py`: local-vs-repo source detection, filename selection/validation, load+fuse calls, download
  worker state transitions, status reporting, and the "failed LoRA blocks loading" path. `tests/test_config.py`:
  version and LoRA scale bounds.
- All imagegen/config tests pass (36). The full suite still has the 7 pre-existing `tests/test_upscale.py` failures
  caused by `onnx` not being installed in the local test venv.

## Real local test (RX 7700 XT, 12 GB, ROCm 7.2)

Environment: `opencv-image-edit:1.25.0`, FLUX.2 [klein] 4B from the model volume, `ExcellentFullNude_F2K4B_1` at
scale 1.0, one reference image (an AI-generated, non-sensitive woman), 1024x1024, 4 steps. The test outputs are in
`/tmp/opencode/lora-test/`; no generated image or adapter weight is in the repository.

| Run | Load | Generation | Peak VRAM (torch) |
| --- | --- | --- | --- |
| Base, no LoRA, run 1 (warm kernels) | 7.8 s | 41.4 s | 10.16 GiB |
| Base, no LoRA, run 2 | - | 39.6 s | 10.15 GiB |
| LoRA, run 1 | 12.3 s | 43.5 s | 10.25 GiB |
| LoRA, run 2 | - | 39.4 s | 10.24 GiB |
| LoRA through the HTTP endpoint | included | 55.7 s (includes load) | 11.61 GiB as seen by `rocm-smi` (includes baseline) |

- **Cost of the LoRA:** +0.09 GiB resident and peak, ~0-2 s. Fusing before placement worked; no PEFT adapter overhead
  at inference.
- **Clothed reference test:** a photorealistic studio portrait prompt with the reference kept the face, hairstyle,
  pose and outfit; the LoRA did not damage normal generation.
- **Nude reference test:** the same reference with a full-body nude prompt produced a photorealistic full-body image
  with plausible female anatomy, consistent face/hair, and no refusal from the stock text encoder. Limitations: a
  static arms-at-sides pose, somewhat stiff hands, soft/undefined vulva detail, and pubic hair appeared although it
  was not prompted. Good enough for the 4B model; not a replacement for a larger model's anatomy.
- **The 12 GB card is at the edge.** With the unrelated `vid-ed-mobile-worker-1` process holding ~1.07 GiB, both the
  base model and the LoRA OOM at 1024x1024 with one reference; the app reported its readable 503. The worker was
  stopped for the measurements above and restarted afterwards. The LoRA is not the cause; the base model peaks at
  ~10.16 GiB under the same conditions.
- **First-run cost:** after the test volume's root-owned files were fixed (`chown` to uid 1000), the first run still
  took ~268 s while MIOpen compiled kernels; once the volume's `MIOPEN_*` cache was warm, runs took ~40 s. On a normal
  install the app user owns the model volume, so this is a test-volume artifact rather than a code change.

## Deployment (this host)

- The LoRA is enabled in the local `.env` at the verified revision
  `874118af4c71ffd2fc98fff5e66f46fcc855672f`, scale 1.0. The repo defaults remain off: the image is opt-in.
- `IMAGEGEN_MODEL=/home/app/models/imagegen` uses the diffusers directory already in the model volume, so no 16 GB
  re-download. `docker-compose.yml` now passes `IMAGEGEN_MODEL` and `IMAGEGEN_REVISION` through to the container.
- The app publishes **host port 8010** -> container 8000. Port 8000 is held by `multi-agent-book-writer-app-1`; 8010
  was free. Prometheus stays on 9090. README and the troubleshooting section use 8010.
- The model volume was missing the standard models because the volume had been created by a one-off root download;
  the baked models were copied from the image into it (`cp -an`, then chown 1000). `GET /health` is now `ok`.
- `opencv-image-edit:1.25.0` was rebuilt and started. `GET /api/v1/generate/status` reports
  `lora.state=ready`; a 512x512 text-only test loaded the pipeline and reported `lora.loaded=true`
  (`ExcellentFullNude_F2K4B_1.safetensors`) in 29 s. The app is running at `http://localhost:8010`.

## Next steps

1. If a future prompt is actually refused by the stock text encoder, re-evaluate the public
   `Cordux/flux2-klein-4B-uncensored-text-encoder` mirror; keep the gated `ponpoke` original out of the dependencies.
2. Consider a smaller default output size or a clearer "another program is using the GPU" note when a reference is
   supplied on a 12 GB card; the current 1024x1024 path needs ~10.2 GiB and leaves little headroom.
3. Leave the LoRA off by default in the repository; this host enables it through `.env`.

## Repository state

The Qwen integration remains reverted. The optional LoRA support, documentation and `STATUS.md` are the new project
changes. The `opencv-image-edit:1.25.0` image is rebuilt and running on 8010. The model volume contains the base
weights, the LoRA cache, a warm MIOpen cache and the standard models. The unrelated `vid-ed-mobile-worker-1` is
running again and holds ~1.07 GiB of VRAM, so 1024x1024 generation with a reference still needs it stopped; 512x512
works with it running. No generated image or adapter weight is committed.
