"""Tests for app.pipeline.upscale (TDD).

Covers:
- Upscaler class: init, model caching, cache clearing
- upscale() function: shape contract, fallback behavior, dtype/channel preservation
- LANCZOS4 fallback when no model file is present
- Grayscale input handling (round-trips through BGR)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.pipeline.upscale import (
    SUPPORTED_ALGORITHMS,
    SUPPORTED_SCALES,
    Upscaler,
    upscale,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_upscaler_cache():
    """Make sure the Upscaler singleton cache is empty before every test."""
    Upscaler.clear_cache()
    yield
    Upscaler.clear_cache()


def _bgr(w: int = 100, h: int = 100) -> np.ndarray:
    """Deterministic BGR image (gradient) — no file I/O needed."""
    gx = np.linspace(0, 255, w, dtype=np.float32)
    gy = np.linspace(0, 255, h, dtype=np.float32)
    xv, yv = np.meshgrid(gx, gy)
    b = xv.astype(np.uint8)
    g = yv.astype(np.uint8)
    r = ((xv + yv) / 2.0).astype(np.uint8)
    return np.stack([b, g, r], axis=-1)


def _empty_model_dir(tmp_path: Path) -> Path:
    """A directory that contains no model files — forces the LANCZOS4 fallback."""
    d = tmp_path / "no_models"
    d.mkdir()
    return d


# ---------------------------------------------------------------------------
# Upscaler class
# ---------------------------------------------------------------------------


def test_upscaler_available_only_with_a_model(tmp_path):
    from app.models import realesrgan

    d = _empty_model_dir(tmp_path)
    assert not Upscaler.available(d)
    (d / realesrgan.PTH_NAME).write_bytes(b"x")
    assert Upscaler.available(d)


def test_upscaler_fallback_when_model_missing(tmp_path):
    """upscale() with no model file present uses LANCZOS4, output shape is correct."""
    img = _bgr(100, 80)  # (80, 100, 3)
    out = upscale(img, scale=2, model_dir=_empty_model_dir(tmp_path))
    assert out.shape == (160, 200, 3)
    assert out.dtype == np.uint8


def test_upscale_rejects_unsupported_algorithm(tmp_path):
    with pytest.raises(ValueError, match="unsupported algorithm"):
        upscale(_bgr(10, 10), 2, "not_a_real_algo", _empty_model_dir(tmp_path))


def test_upscale_rejects_unsupported_scale(tmp_path):
    with pytest.raises(ValueError, match="unsupported scale"):
        upscale(_bgr(10, 10), 5, "realesrgan", _empty_model_dir(tmp_path))


# ---------------------------------------------------------------------------
# upscale() function — fallback (LANCZOS4) behavior
# ---------------------------------------------------------------------------


def test_upscaler_fallback_2x():
    """100x100 BGR -> 200x200 BGR via LANCZOS4 fallback."""
    img = _bgr(100, 100)
    out = upscale(img, scale=2, model_dir=Path("/tmp/nonexistent_models_dir_xyz"))
    assert out.shape == (200, 200, 3)


def test_upscaler_fallback_4x():
    """100x100 BGR -> 400x400 BGR via LANCZOS4 fallback."""
    img = _bgr(100, 100)
    out = upscale(img, scale=4, model_dir=Path("/tmp/nonexistent_models_dir_xyz"))
    assert out.shape == (400, 400, 3)


def test_upscaler_fallback_1x():
    """scale=1 is a no-op passthrough (100x100 -> 100x100)."""
    img = _bgr(100, 100)
    out = upscale(img, scale=1, model_dir=Path("/tmp/nonexistent_models_dir_xyz"))
    assert out.shape == (100, 100, 3)
    # Passthrough returns the same data (or a copy).
    assert np.array_equal(out, img)


def test_upscaler_preserves_dtype():
    """Output dtype is uint8 regardless of input scale."""
    img = _bgr(64, 64)
    out = upscale(img, scale=3, model_dir=Path("/tmp/nonexistent_models_dir_xyz"))
    assert out.dtype == np.uint8


def test_upscaler_preserves_channels():
    """Input BGR (H, W, 3) -> output BGR (H*scale, W*scale, 3) — not 4-channel."""
    img = _bgr(80, 60)  # (60, 80, 3)
    out = upscale(img, scale=2, model_dir=Path("/tmp/nonexistent_models_dir_xyz"))
    assert out.ndim == 3
    assert out.shape[2] == 3
    assert out.shape == (120, 160, 3)


def test_upscaler_preserves_alpha():
    """Input BGRA (H, W, 4) -> output BGRA (H*scale, W*scale, 4) with alpha upscaled.

    Alpha preservation matters when background removal (which produces BGRA)
    is followed by AI upscale — silently dropping alpha was a documented bug.
    """
    img = _bgr(40, 40)
    alpha_src = np.full((40, 40), 200, dtype=np.uint8)
    bgra = np.dstack([img, alpha_src])  # (40, 40, 4)
    out = upscale(bgra, scale=2, model_dir=Path("/tmp/nonexistent_models_dir_xyz"))
    assert out.shape == (80, 80, 4)
    assert out.dtype == np.uint8
    # Alpha was upscaled with LANCZOS4 and stays close to the source value.
    out_alpha = out[:, :, 3]
    assert int(out_alpha.min()) >= 150
    assert int(out_alpha.max()) <= 255


def test_upscaler_handles_grayscale():
    """Input 2D grayscale -> output 2D grayscale (LANCZOS4 fallback path)."""
    gray = np.linspace(0, 255, 100 * 100, dtype=np.uint8).reshape(100, 100)
    out = upscale(gray, scale=2, model_dir=Path("/tmp/nonexistent_models_dir_xyz"))
    assert out.ndim == 2
    assert out.shape == (200, 200)
    assert out.dtype == np.uint8


def test_upscaler_scale_one_returns_copy_not_alias():
    """scale=1 returns a copy (so callers can mutate it without touching the input)."""
    img = _bgr(50, 50)
    out = upscale(img, scale=1, model_dir=Path("/tmp/nonexistent_models_dir_xyz"))
    assert out is not img
    assert np.array_equal(out, img)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


def test_supported_algorithms_and_old_names():
    """Real-ESRGAN is the AI upscaler; the old dnn_superres names still work (saved settings) and mean the same."""
    from app.pipeline.upscale import LEGACY_ALIASES

    assert SUPPORTED_ALGORITHMS == ("realesrgan",)
    assert set(LEGACY_ALIASES) == {"edsr", "espcn", "fsrcnn", "lapsrn"}


def test_supported_scales_contains_expected():
    """SUPPORTED_SCALES must include 2, 3, and 4."""
    assert 2 in SUPPORTED_SCALES
    assert 3 in SUPPORTED_SCALES
    assert 4 in SUPPORTED_SCALES


# ---------------------------------------------------------------------------
# Real-ESRGAN: weights file -> ONNX -> 4x (with generated weights, no model files committed)
# ---------------------------------------------------------------------------


def _fake_weights(zero: bool = False) -> dict[str, np.ndarray]:
    """A state dict with realesr-general-x4v3's layout (64 features, 32 convs, 4x)."""
    rng = np.random.default_rng(0)
    w = {}
    chans = [3] + [64] * 33 + [48]
    for k in range(34):
        i = 2 * k
        shape = (chans[k + 1], chans[k], 3, 3)
        w[f"body.{i}.weight"] = (np.zeros(shape) if zero else rng.normal(0, 0.02, shape)).astype(
            np.float32
        )
        w[f"body.{i}.bias"] = np.zeros(chans[k + 1], np.float32)
        if k < 33:
            w[f"body.{i + 1}.weight"] = np.full(64, 0.25, np.float32)
    return w


def _write_torch_zip(path: Path, tensors: dict[str, np.ndarray], extra=None) -> None:
    """Write ``tensors`` in PyTorch's zip checkpoint format (data.pkl + data/<key>) without torch."""
    import io
    import pickle
    import sys
    import types
    import zipfile

    fake_utils = types.ModuleType("torch._utils")
    fake_torch = types.ModuleType("torch")

    def _rebuild_tensor_v2(*a):  # never called at write time
        raise AssertionError

    class FloatStorage:
        pass

    _rebuild_tensor_v2.__module__, _rebuild_tensor_v2.__qualname__ = (
        "torch._utils",
        "_rebuild_tensor_v2",
    )
    FloatStorage.__module__, FloatStorage.__qualname__ = "torch", "FloatStorage"
    fake_utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    fake_torch.FloatStorage = FloatStorage
    fake_torch._utils = fake_utils

    class T:
        def __init__(self, key, arr):
            self.key, self.arr = key, arr

        def __reduce__(self):
            strides = tuple(s // 4 for s in self.arr.strides)
            return (
                _rebuild_tensor_v2,
                (("storage-ref", self.key, self.arr.size), 0, self.arr.shape, strides, False),
            )

    storages = {}

    class P(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, tuple) and obj and obj[0] == "storage-ref":
                return ("storage", FloatStorage, obj[1], "cpu", obj[2])
            return None

    objs = {}
    for n, (name, arr) in enumerate(tensors.items()):
        arr = np.ascontiguousarray(arr, np.float32)
        storages[str(n)] = arr.tobytes()
        objs[name] = T(str(n), arr)
    saved = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    sys.modules["torch"], sys.modules["torch._utils"] = fake_torch, fake_utils
    try:
        buf = io.BytesIO()
        P(buf, protocol=2).dump({"params": objs} if extra is None else {"params": objs, "x": extra})
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", buf.getvalue())
        for key, data in storages.items():
            z.writestr(f"archive/data/{key}", data)


def test_weights_file_reads_back_without_torch(tmp_path):
    from app.models import realesrgan

    w = _fake_weights()
    _write_torch_zip(tmp_path / "w.pth", w)
    got = realesrgan.load_pth(tmp_path / "w.pth")
    assert got.keys() == w.keys()
    for k in w:
        assert np.array_equal(got[k], w[k])


def test_weights_file_with_anything_but_tensors_is_refused(tmp_path):
    import pickle

    from app.models import realesrgan

    _write_torch_zip(tmp_path / "w.pth", {"a": np.zeros(2, np.float32)}, extra=Path("/etc"))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        realesrgan.load_pth(tmp_path / "w.pth")


def test_onnx_built_from_weights_is_4x_with_a_nearest_skip(tmp_path):
    """With every conv zeroed the network is just its skip connection: torch's nearest 4x upsample."""
    import cv2

    from app.models import realesrgan

    _write_torch_zip(tmp_path / realesrgan.PTH_NAME, _fake_weights(zero=True))
    img = _bgr(40, 30)
    out = realesrgan.upscale_x4(img, tmp_path)
    assert (tmp_path / realesrgan.ONNX_NAME).exists()  # built once, kept for next time
    assert np.array_equal(out, cv2.resize(img, (160, 120), interpolation=cv2.INTER_NEAREST))


def test_tiles_join_without_seams(tmp_path, monkeypatch):
    """A photo larger than one tile gives the same result as one pass (to rounding at the seams)."""
    from app.models import realesrgan

    _write_torch_zip(tmp_path / realesrgan.PTH_NAME, _fake_weights())
    img = _bgr(90, 70)
    whole = realesrgan.upscale_x4(img, tmp_path)
    monkeypatch.setattr(realesrgan, "_TILE", 32)
    tiled = realesrgan.upscale_x4(img, tmp_path)
    # The context is wider than the network's reach, so tiles match the whole pass (only float rounding differs).
    diff = np.abs(whole.astype(int) - tiled.astype(int))
    assert diff.max() <= 1 and diff.mean() < 0.01


def test_tile_context_covers_the_networks_reach():
    from app.models import realesrgan

    reach = realesrgan._NUM_CONV + 2  # one pixel per 3x3 conv: first, 32 in the body, last
    assert reach <= realesrgan._PAD


def test_unreadable_weights_fall_back_to_a_plain_resize_with_a_note(tmp_path, monkeypatch):
    """A cut-off download mustn't fail the edit; it's tried once, not on every request."""
    import cv2

    from app.models import realesrgan
    from app.pipeline.upscale import FALLBACK_NOTE

    (tmp_path / realesrgan.PTH_NAME).write_bytes(b"PK\x03\x04 cut off")
    calls = []
    real = realesrgan.load_pth
    monkeypatch.setattr(realesrgan, "load_pth", lambda p: calls.append(p) or real(p))
    img = _bgr(30, 20)
    for _ in range(2):
        notes: list[str] = []
        out = upscale(img, 2, "realesrgan", tmp_path, notes=notes)
        assert notes == [FALLBACK_NOTE]
        assert np.array_equal(out, cv2.resize(img, (60, 40), interpolation=cv2.INTER_LANCZOS4))
    assert len(calls) == 1
    assert not (tmp_path / realesrgan.ONNX_NAME).exists()


def test_no_note_when_the_model_ran(tmp_path):
    from app.models import realesrgan

    _write_torch_zip(tmp_path / realesrgan.PTH_NAME, _fake_weights(zero=True))
    notes: list[str] = []
    upscale(_bgr(20, 20), 4, "realesrgan", tmp_path, notes=notes)
    assert notes == []


def test_a_replaced_weights_file_rebuilds_the_onnx(tmp_path):
    import os

    import cv2

    from app.models import realesrgan

    pth = tmp_path / realesrgan.PTH_NAME
    _write_torch_zip(pth, _fake_weights(zero=True))
    img = _bgr(20, 20)
    nearest = cv2.resize(img, (80, 80), interpolation=cv2.INTER_NEAREST)
    assert np.array_equal(realesrgan.upscale_x4(img, tmp_path), nearest)
    brighter = _fake_weights(zero=True)
    brighter["body.66.bias"][:] = 0.1  # a different model copied in: +25 levels everywhere
    _write_torch_zip(pth, brighter)
    st = pth.stat()
    os.utime(pth, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    expected = np.clip(nearest.astype(int) + 26, 0, 255)
    assert np.abs(realesrgan.upscale_x4(img, tmp_path).astype(int) - expected).max() <= 1
    Upscaler.clear_cache()  # and a fresh process uses the rebuilt file
    assert np.abs(realesrgan.upscale_x4(img, tmp_path).astype(int) - expected).max() <= 1


def test_an_unreadable_onnx_is_rebuilt(tmp_path):
    from app.models import realesrgan

    _write_torch_zip(tmp_path / realesrgan.PTH_NAME, _fake_weights(zero=True))
    img = _bgr(20, 20)
    good = realesrgan.upscale_x4(img, tmp_path)
    onnx_path = tmp_path / realesrgan.ONNX_NAME
    onnx_path.write_bytes(onnx_path.read_bytes()[:1000])  # truncated
    Upscaler.clear_cache()
    assert np.array_equal(realesrgan.upscale_x4(img, tmp_path), good)
    assert onnx_path.stat().st_size > 1000


def test_read_only_model_dir_builds_once(tmp_path, monkeypatch):
    from app.models import realesrgan

    _write_torch_zip(tmp_path / realesrgan.PTH_NAME, _fake_weights(zero=True))

    def refuse(self, data):
        raise PermissionError("read-only")

    monkeypatch.setattr(Path, "write_bytes", refuse)
    builds = []
    real = realesrgan.build_onnx
    monkeypatch.setattr(realesrgan, "build_onnx", lambda w: builds.append(1) or real(w))
    img = _bgr(20, 20)
    a = realesrgan.upscale_x4(img, tmp_path)
    b = realesrgan.upscale_x4(img, tmp_path)
    assert np.array_equal(a, b)
    assert len(builds) == 1
    assert not (tmp_path / realesrgan.ONNX_NAME).exists()


def test_upscale_2x_runs_the_4x_model_and_scales_down(tmp_path):
    from app.models import realesrgan

    _write_torch_zip(tmp_path / realesrgan.PTH_NAME, _fake_weights())
    out = upscale(
        _bgr(50, 40), scale=2, algorithm="edsr", model_dir=tmp_path
    )  # old name still accepted
    assert out.shape == (80, 100, 3)
