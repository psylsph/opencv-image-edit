"""Real-ESRGAN compact (``realesr-general-x4v3``, BSD-3) 4x super-resolution on ONNX Runtime.

The official weights are a PyTorch ``.pth`` (``scripts/download_models.py`` fetches it). Torch isn't in the image, so
the first use reads the tensors with a restricted unpickler (tensors only, nothing else is constructed) and writes the
network (SRVGGNetCompact: 34 conv + PReLU layers, PixelShuffle, plus a nearest-neighbour skip) as
``realesr_general_x4v3.onnx`` next to it. Later runs load the ONNX directly.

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
_TILE = 256  # input pixels per tile side (bounds memory: 64 channels x tile^2 floats per layer)
_PAD = 16  # context around each tile so the seams don't show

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


def model_path(model_dir: Path) -> Path:
    """The ONNX file, built from the ``.pth`` the first time. Raises ModelNotFoundError if neither is there."""
    onnx_path = Path(model_dir) / ONNX_NAME
    if onnx_path.exists():
        return onnx_path
    pth = Path(model_dir) / PTH_NAME
    if not pth.exists():
        raise ModelNotFoundError(f"upscale model not found: {pth}")
    logger.info("building %s from %s", ONNX_NAME, PTH_NAME)
    data = build_onnx(load_pth(pth))
    tmp = onnx_path.with_name(f".{ONNX_NAME}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, onnx_path)
    except OSError:  # read-only model dir: keep it in memory for this process
        tmp.unlink(missing_ok=True)
        _built_in_memory[str(onnx_path)] = data
    return onnx_path


_built_in_memory: dict[str, bytes] = {}
_sessions: dict[str, object] = {}
_lock = Lock()


def get_session(model_dir: Path):
    import onnxruntime as ort

    from app.model_cache import mark_model_used

    mark_model_used()
    with _lock:
        path = model_path(model_dir)
        key = str(path)
        if key not in _sessions:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 0
            src = _built_in_memory.get(key, key)
            _sessions[key] = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
        return _sessions[key]


def clear_cache() -> None:
    with _lock:
        _sessions.clear()


def upscale_x4(img_bgr: np.ndarray, model_dir: Path) -> np.ndarray:
    """4x BGR uint8 -> BGR uint8, in overlapping tiles so memory stays bounded on large photos."""
    session = get_session(model_dir)
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    out = np.empty((h * SCALE, w * SCALE, 3), np.float32)
    for y0 in range(0, h, _TILE):
        for x0 in range(0, w, _TILE):
            y1, x1 = min(y0 + _TILE, h), min(x0 + _TILE, w)
            py0, px0 = max(y0 - _PAD, 0), max(x0 - _PAD, 0)
            py1, px1 = min(y1 + _PAD, h), min(x1 + _PAD, w)
            tile = rgb[py0:py1, px0:px1].transpose(2, 0, 1)[None]
            res = session.run(None, {"input": np.ascontiguousarray(tile)})[0][0].transpose(1, 2, 0)
            oy, ox = (y0 - py0) * SCALE, (x0 - px0) * SCALE
            out[y0 * SCALE : y1 * SCALE, x0 * SCALE : x1 * SCALE] = res[
                oy : oy + (y1 - y0) * SCALE, ox : ox + (x1 - x0) * SCALE
            ]
    return np.clip(out[:, :, ::-1] * 255.0 + 0.5, 0, 255).astype(np.uint8)
