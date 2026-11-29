"""Image generation: build-time GPU detection, output sizing and the endpoint (engine stubbed; no torch needed)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pydantic import ValidationError as SettingsError

from app.config import Settings
from app.exceptions import ModelNotFoundError, ProcessingError, ValidationError
from app.models import imagegen

_spec = importlib.util.spec_from_file_location(
    "detect_gpu", Path(__file__).resolve().parent.parent / "scripts" / "detect_gpu.py"
)
detect_gpu = importlib.util.module_from_spec(_spec)
sys.modules["detect_gpu"] = detect_gpu
_spec.loader.exec_module(detect_gpu)


# --- scripts/detect_gpu.py -------------------------------------------------------------------------------------------


def _fake_card(root: Path, n: int, vendor: str, vram_bytes: int | None) -> None:
    dev = root / f"sys/class/drm/card{n}/device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text(vendor + "\n")
    if vram_bytes is not None:
        (dev / "mem_info_vram_total").write_text(f"{vram_bytes}\n")


def test_amd_cards_read_from_sysfs(tmp_path: Path) -> None:
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev/kfd").touch()
    _fake_card(tmp_path, 0, "0x1002", 12868124672)  # RX 7700 XT
    _fake_card(tmp_path, 1, "0x1002", 536870912)  # integrated Radeon
    _fake_card(tmp_path, 2, "0x8086", 1 << 30)  # not AMD
    gpus = detect_gpu.find_amd_gpus(tmp_path)
    assert [round(g.vram_gib, 1) for g in gpus] == [12.0, 0.5]
    assert detect_gpu.choose(gpus, [], False).backend == "rocm"


def test_amd_needs_kfd(tmp_path: Path) -> None:
    _fake_card(tmp_path, 0, "0x1002", 16 << 30)
    assert (
        detect_gpu.find_amd_gpus(tmp_path) == []
    )  # amdgpu without ROCm's /dev/kfd: torch can't use it


def test_small_or_unreachable_gpus_leave_generation_out() -> None:
    small = [detect_gpu.Gpu("rocm", "iGPU", 0.5)]
    d = detect_gpu.choose(small, [], False)
    assert d.backend == "none" and "0.5 GiB" in d.reason
    nv = detect_gpu.parse_nvidia_smi("NVIDIA GeForce RTX 4090, 24564\n")
    assert detect_gpu.choose([], nv, nvidia_runtime=False).backend == "none"  # no container toolkit
    assert detect_gpu.choose([], nv, nvidia_runtime=True).backend == "cuda"
    assert detect_gpu.choose([], [], False).backend == "none"


def test_biggest_card_wins() -> None:
    amd = [detect_gpu.Gpu("rocm", "a", 12.0)]
    nv = [detect_gpu.Gpu("cuda", "b", 24.0)]
    assert detect_gpu.choose(amd, nv, True).gpu.name == "b"


def test_env_update_keeps_other_lines() -> None:
    old = "FOO=1\nIMAGEGEN_BACKEND=cuda\n# set by scripts/detect_gpu.py\nCOMPOSE_FILE=x\nBAR=2\n"
    new = detect_gpu.update_env_text(old, detect_gpu.env_values("none"))
    lines = new.splitlines()
    assert "FOO=1" in lines and "BAR=2" in lines
    assert "IMAGEGEN_BACKEND=none" in lines and "COMPOSE_FILE=docker-compose.yml" in lines
    assert sum(line.startswith("IMAGEGEN_BACKEND") for line in lines) == 1
    assert detect_gpu.update_env_text(new, detect_gpu.env_values("none")) == new  # idempotent
    rocm = detect_gpu.env_values("rocm")
    assert rocm["COMPOSE_FILE"] == "docker-compose.yml:docker-compose.rocm.yml"
    assert rocm["GPU_RENDER_GID"].isdigit() and rocm["GPU_VIDEO_GID"].isdigit()


def test_compose_override_files_exist() -> None:
    root = Path(__file__).resolve().parent.parent
    for backend in ("rocm", "cuda"):
        assert (root / f"docker-compose.{backend}.yml").exists()


# --- sizing ----------------------------------------------------------------------------------------------------------


def test_output_size_defaults_and_limits() -> None:
    assert imagegen.output_size(None, None, None) == (1024, 1024)
    w, h = imagegen.output_size(
        None, None, (4000, 3000)
    )  # a portrait reference (h, w): its shape at ~1 MP
    assert w < h and abs(w * h - 1024 * 1024) < 60_000 and w % 16 == 0 and h % 16 == 0
    w, h = imagegen.output_size(4000, 4000, None)  # too big: kept within MAX_PIXELS
    assert w * h <= imagegen.MAX_PIXELS and w == h
    w, h = imagegen.output_size(100, 50, None)  # too small: scaled up to MIN_SIDE
    assert min(w, h) >= imagegen.MIN_SIDE
    with pytest.raises(ValidationError):
        imagegen.output_size(5000, 10, None)  # aspect beyond what fits


# --- status / endpoint -----------------------------------------------------------------------------------------------


def test_settings_reject_unknown_backend() -> None:
    with pytest.raises(SettingsError):
        Settings(_env_file=None, imagegen_backend="vulkan")
    assert Settings(_env_file=None).imagegen_backend == "none"


@pytest.fixture
def not_built(monkeypatch):
    monkeypatch.setattr(imagegen, "included", lambda: False)
    monkeypatch.setattr(imagegen, "_gpu_probe", None)
    yield
    imagegen._gpu_probe = None


def test_status_without_gpu_build(test_client, not_built) -> None:
    r = test_client.get("/api/v1/generate/status")
    assert r.status_code == 200
    body = r.json()
    assert body["included"] is False and body["ready"] is False
    assert "without a GPU" in body["gpu"]["reason"]


def test_generate_404_without_gpu_build(test_client, not_built) -> None:
    r = test_client.post("/api/v1/generate", data={"prompt": "a cat"})
    assert r.status_code == 404


def _fake_settings(**overrides) -> SimpleNamespace:
    values = {
        "imagegen_lora": "",
        "imagegen_lora_file": "",
        "imagegen_lora_revision": "main",
        "imagegen_lora_scale": 1.0,
        "imagegen_model": "black-forest-labs/FLUX.2-klein-4B",
        "imagegen_revision": "test",
        "imagegen_backend": "rocm",
        "model_dir": Path("/tmp/models"),
        "max_image_dimension": 1536,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_settings_lora_scale_bounds() -> None:
    assert Settings(_env_file=None).imagegen_lora_scale == 1.0
    assert Settings(_env_file=None, imagegen_lora_scale=2.0).imagegen_lora_scale == 2.0
    with pytest.raises(SettingsError):
        Settings(_env_file=None, imagegen_lora_scale=2.1)


def test_lora_source_local_repo_and_missing(monkeypatch, tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.safetensors"
    adapter.write_bytes(b"x")
    monkeypatch.setattr(imagegen, "_settings", lambda: _fake_settings(imagegen_lora=str(adapter)))
    assert imagegen._lora_source() == (adapter, None)
    monkeypatch.setattr(imagegen, "_settings", lambda: _fake_settings(imagegen_lora="owner/repo"))
    assert imagegen._lora_source() == (None, "owner/repo")
    monkeypatch.setattr(imagegen, "_settings", lambda: _fake_settings())
    assert imagegen._lora_source() == (None, None)
    missing = tmp_path / "missing.safetensors"
    monkeypatch.setattr(imagegen, "_settings", lambda: _fake_settings(imagegen_lora=str(missing)))
    with pytest.raises(ProcessingError, match="doesn't exist"):
        imagegen._lora_source()


def test_lora_file_is_checked_or_guessed(monkeypatch) -> None:
    monkeypatch.setattr(imagegen, "_settings", lambda: _fake_settings(imagegen_lora="owner/repo"))
    monkeypatch.setattr(imagegen, "_list_lora_files", lambda repo, rev: ["a.safetensors"])
    assert imagegen._lora_filename("owner/repo", "main") == "a.safetensors"
    monkeypatch.setattr(
        imagegen, "_list_lora_files", lambda repo, rev: ["a.safetensors", "b.safetensors"]
    )
    with pytest.raises(ProcessingError, match="imagegen_lora_file"):
        imagegen._lora_filename("owner/repo", "main")
    monkeypatch.setattr(
        imagegen,
        "_settings",
        lambda: _fake_settings(imagegen_lora="owner/repo", imagegen_lora_file="b.safetensors"),
    )
    assert imagegen._lora_filename("owner/repo", "main") == "b.safetensors"
    monkeypatch.setattr(
        imagegen,
        "_settings",
        lambda: _fake_settings(imagegen_lora="owner/repo", imagegen_lora_file="c.safetensors"),
    )
    with pytest.raises(ProcessingError, match="isn't in"):
        imagegen._lora_filename("owner/repo", "main")


def test_apply_lora_loads_and_fuses(tmp_path: Path) -> None:
    calls = []

    class Pipe:
        def load_lora_weights(self, path):
            calls.append(("load", path))

        def fuse_lora(self, lora_scale):
            calls.append(("fuse", lora_scale))

    adapter = tmp_path / "adapter.safetensors"
    imagegen.apply_lora(Pipe(), adapter, 0.75)
    assert calls == [("load", str(adapter)), ("fuse", 0.75)]


def _blank_download() -> dict:
    return {
        "state": "downloading",
        "error": None,
        "path": None,
        "total": None,
        "lora_path": None,
        "lora_state": "downloading",
        "lora_error": None,
    }


def test_download_worker_marks_a_local_lora_ready(monkeypatch, tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.safetensors"
    adapter.write_bytes(b"x")
    download = _blank_download()
    monkeypatch.setattr(imagegen, "_download", download)
    monkeypatch.setattr(imagegen, "_settings", lambda: _fake_settings(imagegen_lora=str(adapter)))
    monkeypatch.setattr(imagegen, "_local_model_dir", lambda: tmp_path)
    monkeypatch.setattr(imagegen, "_resolve_lora", lambda local_only: adapter)
    imagegen._download_worker()
    assert download["state"] == "ready" and download["path"] == str(tmp_path)
    assert download["lora_state"] == "ready" and download["lora_path"] == str(adapter)


def test_download_worker_records_a_lora_error(monkeypatch, tmp_path: Path) -> None:
    download = _blank_download()
    tries = []

    def fail(local_only):
        tries.append(local_only)
        raise RuntimeError("no network")

    monkeypatch.setattr(imagegen, "_download", download)
    monkeypatch.setattr(imagegen, "_settings", lambda: _fake_settings(imagegen_lora="owner/repo"))
    monkeypatch.setattr(imagegen, "_local_model_dir", lambda: tmp_path)
    monkeypatch.setattr(imagegen, "_resolve_lora", fail)
    monkeypatch.setattr(imagegen.logger, "exception", lambda *a, **k: None)
    imagegen._download_worker()
    assert tries == [True, False]  # cache first, then the network
    assert download["state"] == "ready" and download["error"] is None
    assert download["lora_state"] == "error" and "no network" in download["lora_error"]


def test_status_reports_the_lora(monkeypatch) -> None:
    monkeypatch.setattr(imagegen, "_engine", None)
    monkeypatch.setattr(imagegen, "included", lambda: True)
    monkeypatch.setattr(
        imagegen,
        "probe_gpu",
        lambda: {"available": True, "name": "gpu", "vram_gib": 12.0, "index": 0, "reason": None},
    )
    monkeypatch.setattr(
        imagegen,
        "_settings",
        lambda: _fake_settings(
            imagegen_lora="owner/repo", imagegen_lora_file="a.safetensors", imagegen_lora_scale=0.8
        ),
    )
    monkeypatch.setattr(
        imagegen,
        "_download",
        {
            "state": "ready",
            "error": None,
            "path": "/models/imagegen",
            "total": None,
            "lora_path": "/models/imagegen/a.safetensors",
            "lora_state": "ready",
            "lora_error": None,
        },
    )
    st = imagegen.status()
    assert st["ready"] is True
    assert st["lora"] == {
        "configured": True,
        "source": "owner/repo",
        "file": "a.safetensors",
        "scale": 0.8,
        "state": "ready",
        "error": None,
        "loaded": False,
        "loaded_file": None,
    }


def test_a_failed_lora_is_not_ready_and_blocks_loading(monkeypatch) -> None:
    monkeypatch.setattr(imagegen, "included", lambda: True)
    monkeypatch.setattr(
        imagegen,
        "probe_gpu",
        lambda: {"available": True, "name": "gpu", "vram_gib": 12.0, "index": 0, "reason": None},
    )
    monkeypatch.setattr(
        imagegen,
        "_settings",
        lambda: _fake_settings(imagegen_lora="owner/repo", imagegen_lora_file="a.safetensors"),
    )
    monkeypatch.setattr(
        imagegen,
        "_download",
        {
            "state": "ready",
            "error": None,
            "path": "/models/imagegen",
            "total": None,
            "lora_path": None,
            "lora_state": "error",
            "lora_error": "bad file",
        },
    )
    st = imagegen.status()
    assert st["ready"] is False
    monkeypatch.setattr(imagegen, "status", lambda: st)
    with pytest.raises(ModelNotFoundError, match="LoRA"):
        imagegen.get_engine()


def test_a_lora_that_fails_to_load_is_recorded(monkeypatch, tmp_path: Path) -> None:
    class FakeCuda:
        @staticmethod
        def empty_cache() -> None:
            pass

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(OutOfMemoryError=RuntimeError, cuda=FakeCuda())
    )

    def fail(*args, **kwargs):
        raise ProcessingError("the LoRA adapter doesn't fit")

    monkeypatch.setattr(imagegen, "_engine", None)
    monkeypatch.setattr(imagegen, "ImageGenerator", fail)
    st = {
        "included": True,
        "gpu": {"available": True, "name": "gpu", "vram_gib": 12.0, "index": 0, "reason": None},
        "lora": {"configured": True, "state": "ready", "error": None, "scale": 1.0},
        "ready": True,
        "weights": {"state": "ready", "error": None},
    }
    monkeypatch.setattr(imagegen, "status", lambda: st)
    download = _blank_download()
    download.update(
        state="ready",
        path=str(tmp_path),
        lora_path=str(tmp_path / "adapter.safetensors"),
        lora_state="ready",
    )
    monkeypatch.setattr(imagegen, "_download", download)
    with pytest.raises(ProcessingError, match="couldn't be loaded"):
        imagegen.get_engine()
    assert download["lora_state"] == "error"
    assert "doesn't fit" in download["lora_error"]


class _StubEngine:
    def __init__(self) -> None:
        self.calls = []

    def generate(self, prompt, references, width, height, steps, seed, on_step=None):
        self.calls.append(
            {
                "prompt": prompt,
                "refs": [r.shape for r in references],
                "size": (width, height),
                "seed": seed,
            }
        )
        for i in range(steps):
            if on_step:
                on_step(i + 1)
        return np.full((height, width, 3), 128, np.uint8)


@pytest.fixture
def stub_engine(monkeypatch):
    eng = _StubEngine()
    monkeypatch.setattr(imagegen, "included", lambda: True)
    monkeypatch.setattr(imagegen, "get_engine", lambda: eng)
    return eng


def test_generate_with_references(test_client, stub_engine, sample_png_bytes) -> None:
    files = [("references", ("a.png", sample_png_bytes, "image/png"))] * 2
    r = test_client.post(
        "/api/v1/generate",
        data={
            "prompt": "  the cat from the first photo, watercolour  ",
            "steps": "3",
            "seed": "7",
            "job": "j1",
        },
        files=files,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["seed"] == 7 and body["steps"] == 3 and body["references"] == 2
    assert (body["width"], body["height"]) == (1024, 1024)  # square reference -> square output
    call = stub_engine.calls[0]
    assert call["prompt"] == "the cat from the first photo, watercolour" and len(call["refs"]) == 2
    png = np.frombuffer(__import__("base64").b64decode(body["image"].split(",", 1)[1]), np.uint8)
    assert cv2.imdecode(png, cv2.IMREAD_COLOR).shape == (1024, 1024, 3)
    prog = test_client.get("/api/v1/progress/j1").json()
    assert prog["done"] == 2 and prog["current"] is None  # finished


def test_generate_size_and_random_seed(test_client, stub_engine) -> None:
    r = test_client.post("/api/v1/generate", data={"prompt": "x", "width": "896", "height": "1184"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["width"], body["height"]) == (896, 1184)
    assert isinstance(body["seed"], int)


@pytest.mark.parametrize(
    "data,n_refs,code",
    [
        ({"prompt": "   "}, 0, 422),  # empty prompt
        ({"prompt": "x", "steps": "0"}, 0, 422),
        ({"prompt": "x"}, imagegen.MAX_REFERENCES + 1, 422),
        ({"prompt": "x" * 4001}, 0, 422),
        ({"prompt": "x", "job": "../bad"}, 0, 422),
    ],
)
def test_generate_rejects_bad_input(
    test_client, stub_engine, sample_png_bytes, data, n_refs, code
) -> None:
    files = [("references", ("a.png", sample_png_bytes, "image/png"))] * n_refs
    r = test_client.post("/api/v1/generate", data=data, files=files or None)
    assert r.status_code == code, r.text
    assert stub_engine.calls == []


def test_generate_bad_reference(test_client, stub_engine) -> None:
    r = test_client.post(
        "/api/v1/generate",
        data={"prompt": "x"},
        files=[("references", ("a.png", b"not an image", "image/png"))],
    )
    assert r.status_code == 400


def test_not_ready_is_503(test_client, monkeypatch) -> None:
    monkeypatch.setattr(imagegen, "included", lambda: True)
    monkeypatch.setattr(
        imagegen,
        "probe_gpu",
        lambda: {"available": True, "name": "gpu", "vram_gib": 12.0, "index": 0, "reason": None},
    )
    monkeypatch.setitem(imagegen._download, "state", "downloading")
    try:
        r = test_client.post("/api/v1/generate", data={"prompt": "x"})
        assert r.status_code == 503 and "downloading" in r.json()["detail"]
    finally:
        imagegen._download["state"] = "idle"


def test_idle_unload_without_torch() -> None:
    imagegen.clear_imagegen_cache()  # nothing loaded: a no-op, and must not need torch


def test_integrated_gpu_is_not_picked() -> None:
    from types import SimpleNamespace as P

    gib = 1024**3
    props = [P(total_memory=12 * gib, is_integrated=0), P(total_memory=15 * gib, is_integrated=1)]
    assert imagegen.pick_device(props) == 0  # the RX 7700 XT, not the iGPU sharing system RAM
    assert imagegen.pick_device(props[::-1]) == 1
    assert imagegen.pick_device([P(total_memory=gib, is_integrated=1)]) == 0  # only an iGPU: use it


def test_chunked_attention_is_exact() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as nnf

    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 3, 37, 8, generator=g) for _ in range(3))
    chunked = imagegen.chunked_sdpa(nnf.scaled_dot_product_attention, chunk=10)
    assert torch.allclose(chunked(q, k, v), nnf.scaled_dot_product_attention(q, k, v), atol=1e-6)
    assert torch.allclose(  # keyword call, as diffusers makes it
        chunked(query=q, key=k, value=v, scale=0.3),
        nnf.scaled_dot_product_attention(q, k, v, scale=0.3),
        atol=1e-6,
    )
    mask = torch.randn(1, 1, 37, 37, generator=g) > 0
    mask[..., 0] = True  # every row sees at least one key
    assert torch.allclose(
        chunked(q, k, v, attn_mask=mask),
        nnf.scaled_dot_product_attention(q, k, v, attn_mask=mask),
        atol=1e-6,
    )
    causal = chunked(q, k, v, is_causal=True)  # passed through whole
    assert torch.allclose(
        causal, nnf.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-6
    )
