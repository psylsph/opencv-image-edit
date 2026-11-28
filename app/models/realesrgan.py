"""Real-ESRGAN compact (``realesr-general-x4v3``, BSD-3) 4x super-resolution on ONNX Runtime.

The official weights are a PyTorch ``.pth`` (``scripts/download_models.py`` fetches it). Torch isn't in the image, so
the first use reads the tensors with a restricted unpickler (tensors only, nothing else is constructed) and writes the
network (SRVGGNetCompact: 34 conv + PReLU layers, PixelShuffle, plus a nearest-neighbour skip) as
``realesr_general_x4v3.onnx`` next to it. Later runs load the ONNX directly; it records which ``.pth`` it came from
(size and date), so copying in a new ``.pth`` rebuilds it, and an unreadable ONNX is rebuilt too. An unreadable ``.pth``
(a cut-off download) raises ModelNotFoundError, so upscaling falls back to a plain resize instead of failing.

Replaces EDSR: OpenCV 5 dropped the TensorFlow importer EDSR's ``.pb`` needed, and EDSR (43M parameters) took about
10 minutes per photo on the container's CPUs; this model (1.2M) takes about half a minute and is sharper on photos.
"""

from __future__ import annotations

import logging
import os
import pickle
import zipfile
from pathlib import Path
from threading import Lock

import numpy as np

from app.exceptions import ModelNotFoundError

logger = logging.getLogger(__name__)

PTH_NAME = "realesr-general-x4v3.pth"
ONNX_NAME = "realesr_general_x4v3.onnx"
SCALE = 4
_NUM_CONV = 32  # body: conv, prelu, 32 x (conv, prelu), conv  ->  modules 0..66
_TILE = 384  # input pixels per tile side (bounds memory: 64 channels x (tile + 2 pad)^2 floats per layer, ~55 MB)
_PAD = 36  # context around each tile; more than the network's 34 px reach, so tiles match one whole-image pass

# --- reading the .pth without torch ---------------------------------------------------------------------------

_DTYPES = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
}


class _Storage:
    def __init__(self, dtype):
        self.dtype = dtype


def _rebuild_tensor(storage, offset, size, stride, *_rest):
    arr, item = storage
    out = np.lib.stride_tricks.as_strided(
        arr[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)
    )
    return np.array(out)  # own copy, contiguous


class _StateDict(dict):
    """OrderedDict stand-in; torch also pickles a ``_metadata`` attribute on it."""


class _TensorUnpickler(pickle.Unpickler):
    """Only what a state dict of plain tensors needs; anything else in the file is refused."""

    def __init__(self, f, read_storage):
        super().__init__(f)
        self._read_storage = read_storage

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor
        if module == "torch" and name in _DTYPES:
            return _Storage(_DTYPES[name])
        if module == "collections" and name == "OrderedDict":
            return _StateDict
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a weights file")

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        _, storage_type, key, _location, _numel = pid
        return self._read_storage(key, storage_type.dtype)


def load_pth(path: Path) -> dict[str, np.ndarray]:
    """The tensors of a PyTorch zip checkpoint, as numpy arrays (``params`` unwrapped if present)."""
    with zipfile.ZipFile(path) as z:
        pkl = next(n for n in z.namelist() if n.endswith("/data.pkl") or n == "data.pkl")
        prefix = pkl[: -len("data.pkl")]

        def read_storage(key, dtype):
            arr = np.frombuffer(z.read(f"{prefix}data/{key}"), dtype=dtype)
            return arr, arr.itemsize

        with z.open(pkl) as f:
            obj = _TensorUnpickler(f, read_storage).load()
    if isinstance(obj, dict) and "params" in obj:
        obj = obj["params"]
    return {k: v.astype(np.float32) for k, v in obj.items()}


# --- the network as ONNX --------------------------------------------------------------------------------------


def build_onnx(weights: dict[str, np.ndarray]) -> bytes:
    """SRVGGNetCompact(num_feat=64, num_conv=32, upscale=4, PReLU) from its state dict. Input RGB [0, 1] NCHW."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    inits, nodes = [], []
    x = "input"
    n_modules = 2 * (_NUM_CONV + 1) + 1
    for i in range(n_modules):
        if i % 2 == 0:  # conv
            w, b = f"body.{i}.weight", f"body.{i}.bias"
            inits += [
                numpy_helper.from_array(weights[w], w),
                numpy_helper.from_array(weights[b], b),
            ]
            nodes.append(
                helper.make_node(
                    "Conv", [x, w, b], [f"conv{i}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
                )
            )
            x = f"conv{i}"
        else:  # prelu, one slope per channel
            s = f"body.{i}.weight"
            inits.append(numpy_helper.from_array(weights[s].reshape(-1, 1, 1), s))
            nodes.append(helper.make_node("PRelu", [x, s], [f"act{i}"]))
            x = f"act{i}"
    nodes.append(helper.make_node("DepthToSpace", [x], ["shuffled"], blocksize=SCALE, mode="CRD"))
    inits.append(numpy_helper.from_array(np.array([1, 1, SCALE, SCALE], np.float32), "skip_scales"))
    nodes.append(
        helper.make_node(
            "Resize",
            ["input", "", "skip_scales"],
            ["skip"],
            mode="nearest",
            nearest_mode="floor",
            coordinate_transformation_mode="asymmetric",  # what torch's nearest upsample does
        )
    )
    nodes.append(helper.make_node("Add", ["shuffled", "skip"], ["output"]))
    graph = helper.make_graph(
        nodes,
        "realesr_general_x4v3",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "h4", "w4"])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _signature(pth: Path) -> str | None:
    """Size and date of the weights file; the built ONNX records it, so a replaced ``.pth`` is rebuilt."""
    try:
        st = pth.stat()
    except OSError:
        return None
    return f"{st.st_size}:{st.st_mtime_ns}"


def _onnx_source(onnx_path: Path) -> str | None:
    """The ``.pth`` signature an ONNX file was built from (None if it has none or can't be read)."""
    try:
        import onnx

        model = onnx.load(str(onnx_path), load_external_data=False)
    except Exception:
        return None
    return next((p.value for p in model.metadata_props if p.key == "source"), None)


def _build(pth: Path, sig: str) -> bytes:
    """ONNX bytes from the weights, as ModelNotFoundError if the file is unreadable (a cut-off download, say)."""
    try:
        import onnx

        model = onnx.load_from_string(build_onnx(load_pth(pth)))
        onnx.helper.set_model_props(model, {"source": sig})
        return model.SerializeToString()
    except Exception as exc:
        raise ModelNotFoundError(
            f"upscale model {pth.name} is unreadable ({exc}); download it again"
        ) from exc


_sessions: dict[str, tuple[str, object]] = {}  # model dir -> (signature, session)
_broken: dict[
    str, str
] = {}  # signature of a .pth that failed to build -> why (not retried until it changes)
_lock = Lock()


def _new_session(src):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 0
    return ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])


def _load(model_dir: Path, sig: str | None):
    """A session for the model in ``model_dir``: the ONNX if it matches the ``.pth``, else built from the ``.pth``."""
    onnx_path, pth = model_dir / ONNX_NAME, model_dir / PTH_NAME
    if sig is None:  # no weights file: an ONNX on its own is still usable
        if not onnx_path.exists():
            raise ModelNotFoundError(f"upscale model not found: {pth}")
        try:
            return _new_session(str(onnx_path))
        except Exception as exc:
            raise ModelNotFoundError(f"upscale model {ONNX_NAME} is unreadable ({exc})") from exc
    if onnx_path.exists() and _onnx_source(onnx_path) == sig:
        try:
            return _new_session(str(onnx_path))
        except Exception:
            logger.warning("%s is unreadable; building it again from %s", ONNX_NAME, PTH_NAME)
    if sig in _broken:
        raise ModelNotFoundError(_broken[sig])
    logger.info("building %s from %s", ONNX_NAME, PTH_NAME)
    try:
        data = _build(pth, sig)
    except ModelNotFoundError as exc:
        logger.warning("%s", exc.message)
        _broken[sig] = exc.message
        raise
    tmp = onnx_path.with_name(f".{ONNX_NAME}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, onnx_path)
    except OSError:  # read-only model dir: the session below is built from the bytes and cached, so this runs once
        tmp.unlink(missing_ok=True)
        logger.info("model dir is read-only; keeping %s in memory", ONNX_NAME)
    return _new_session(data)


def get_session(model_dir: Path):
    from app.model_cache import mark_model_used

    mark_model_used()
    model_dir = Path(model_dir)
    sig = _signature(model_dir / PTH_NAME)
    key = str(model_dir)
    with _lock:
        cached = _sessions.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]
        session = _load(model_dir, sig)
        _sessions[key] = (sig, session)
        return session


def clear_cache() -> None:
    with _lock:
        _sessions.clear()
        _broken.clear()


def upscale_x4(img_bgr: np.ndarray, model_dir: Path) -> np.ndarray:
    """4x BGR uint8 -> BGR uint8, in overlapping tiles so memory stays bounded on large photos.

    Each tile carries ``_PAD`` pixels of context, more than the network's reach (34 stacked 3x3 convs see 34 px each
    way), so a tile's core is exactly what one whole-image pass gives and no seams show. Tiles go straight into the
    uint8 result; no full-size float copy of a 4x image is ever held.
    """
    session = get_session(model_dir)
    h, w = img_bgr.shape[:2]
    out = np.empty((h * SCALE, w * SCALE, 3), np.uint8)
    for y0 in range(0, h, _TILE):
        for x0 in range(0, w, _TILE):
            y1, x1 = min(y0 + _TILE, h), min(x0 + _TILE, w)
            py0, px0 = max(y0 - _PAD, 0), max(x0 - _PAD, 0)
            py1, px1 = min(y1 + _PAD, h), min(x1 + _PAD, w)
            tile = img_bgr[py0:py1, px0:px1, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
            tile *= 1.0 / 255.0
            res = session.run(None, {"input": np.ascontiguousarray(tile)})[0][0]
            oy, ox = (y0 - py0) * SCALE, (x0 - px0) * SCALE
            core = res[:, oy : oy + (y1 - y0) * SCALE, ox : ox + (x1 - x0) * SCALE]
            core *= 255.0
            core += 0.5
            np.clip(core, 0, 255, out=core)
            out[y0 * SCALE : y1 * SCALE, x0 * SCALE : x1 * SCALE] = core[::-1].transpose(1, 2, 0)
    return out
