#!/usr/bin/env python3
"""Decide on the build host whether the image gets image generation, and tell docker compose.

Docker builds can't see GPUs, so the decision is made here, before ``docker compose up --build``. The result goes into
``.env`` (which compose reads automatically), so the usual command keeps working:

    IMAGEGEN_BACKEND=rocm|cuda|none   build arg: which PyTorch the Dockerfile installs (none = no generation)
    COMPOSE_FILE=...                  adds docker-compose.<backend>.yml, which passes the GPU into the container
    GPU_VIDEO_GID / GPU_RENDER_GID    host groups that own /dev/kfd and /dev/dri (ROCm only)

Other lines in ``.env`` are left alone. Stdlib only.

    python scripts/detect_gpu.py            # detect and update .env
    python scripts/detect_gpu.py --print    # detect and only report
    python scripts/detect_gpu.py --force none   # build without generation even if a GPU is there
"""

from __future__ import annotations

import argparse
import contextlib
import grp
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# FLUX.2 [klein] 4B: the 7.8 GB transformer stays on the GPU, the 8 GB text encoder is streamed in per prompt.
MIN_VRAM_GIB = 10.0
REPO = Path(__file__).resolve().parent.parent
MANAGED_KEYS = ("IMAGEGEN_BACKEND", "COMPOSE_FILE", "GPU_VIDEO_GID", "GPU_RENDER_GID")


@dataclass
class Gpu:
    backend: str  # "rocm" | "cuda"
    name: str
    vram_gib: float


@dataclass
class Detection:
    backend: str  # "rocm" | "cuda" | "none"
    reason: str
    gpu: Gpu | None = None


def find_amd_gpus(sys_root: Path = Path("/")) -> list[Gpu]:
    """AMD cards the ROCm runtime can reach (needs ``/dev/kfd``), with their dedicated VRAM."""
    if not (sys_root / "dev/kfd").exists():
        return []
    gpus = []
    for dev in sorted((sys_root / "sys/class/drm").glob("card[0-9]*/device")):
        try:
            if (dev / "vendor").read_text().strip().lower() != "0x1002":
                continue
            vram = int((dev / "mem_info_vram_total").read_text().strip())
        except (OSError, ValueError):
            continue
        name = dev.parent.name
        with contextlib.suppress(OSError):
            name = (dev / "product_name").read_text().strip() or name
        gpus.append(Gpu("rocm", name, vram / 1024**3))
    return gpus


def parse_nvidia_smi(out: str) -> list[Gpu]:
    """``nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`` -> GPUs (memory is in MiB)."""
    gpus = []
    for line in out.strip().splitlines():
        name, _, mib = line.rpartition(",")
        try:
            gpus.append(Gpu("cuda", name.strip(), float(mib) / 1024))
        except ValueError:
            continue
    return gpus


def find_nvidia_gpus() -> list[Gpu]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia_smi(out)


def docker_has_nvidia_runtime() -> bool:
    """Compose can only hand an NVIDIA GPU to a container through the NVIDIA Container Toolkit."""
    try:
        out = subprocess.run(
            ["docker", "info", "--format", "{{json .Runtimes}}"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
        return "nvidia" in json.loads(out or "{}")
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


def choose(
    amd: list[Gpu], nvidia: list[Gpu], nvidia_runtime: bool, min_vram: float = MIN_VRAM_GIB
) -> Detection:
    """Pick the backend for the biggest suitable card, or say why there is none."""
    usable = [g for g in amd if g.vram_gib >= min_vram]
    usable += [g for g in nvidia if g.vram_gib >= min_vram and nvidia_runtime]
    if usable:
        best = max(usable, key=lambda g: g.vram_gib)
        return Detection(
            best.backend, f"{best.name} with {best.vram_gib:.1f} GiB VRAM ({best.backend})", best
        )
    seen = amd + nvidia
    if any(g.backend == "cuda" and g.vram_gib >= min_vram for g in seen):
        return Detection(
            "none", "NVIDIA GPU found but the NVIDIA Container Toolkit isn't installed"
        )
    if seen:
        biggest = max(seen, key=lambda g: g.vram_gib)
        return Detection(
            "none",
            f"largest GPU ({biggest.name}) has {biggest.vram_gib:.1f} GiB VRAM; image generation needs {min_vram:g}",
        )
    return Detection("none", "no ROCm (/dev/kfd) or NVIDIA (nvidia-smi) GPU found")


def detect(min_vram: float = MIN_VRAM_GIB) -> Detection:
    nvidia = find_nvidia_gpus()
    return choose(find_amd_gpus(), nvidia, bool(nvidia) and docker_has_nvidia_runtime(), min_vram)


def _gid(name: str, fallback: str) -> str:
    try:
        return str(grp.getgrnam(name).gr_gid)
    except KeyError:
        return fallback


def env_values(backend: str) -> dict[str, str]:
    files = ["docker-compose.yml"] + (
        [f"docker-compose.{backend}.yml"] if backend != "none" else []
    )
    values = {"IMAGEGEN_BACKEND": backend, "COMPOSE_FILE": ":".join(files)}
    if backend == "rocm":
        values["GPU_VIDEO_GID"] = _gid("video", "44")
        values["GPU_RENDER_GID"] = _gid("render", "992")
    return values


def update_env_text(text: str, values: dict[str, str]) -> str:
    """Replace the managed keys in an ``.env`` body, keep every other line as it was."""
    kept = [
        line
        for line in text.splitlines()
        if line.split("=", 1)[0].strip() not in MANAGED_KEYS
        and line.strip() != "# set by scripts/detect_gpu.py"
    ]
    while kept and not kept[-1].strip():
        kept.pop()
    block = ["# set by scripts/detect_gpu.py"] + [f"{k}={v}" for k, v in values.items()]
    return "\n".join(kept + ([""] if kept else []) + block) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--print", action="store_true", help="only report, don't touch .env")
    ap.add_argument(
        "--force", choices=["none", "rocm", "cuda"], help="skip detection and use this backend"
    )
    ap.add_argument("--min-vram-gb", type=float, default=MIN_VRAM_GIB)
    ap.add_argument("--env-file", type=Path, default=REPO / ".env")
    args = ap.parse_args(argv)

    found = Detection(args.force, "forced with --force") if args.force else detect(args.min_vram_gb)
    verdict = "included" if found.backend != "none" else "left out"
    print(f"image generation {verdict}: {found.reason}")
    if args.print:
        return 0
    old = args.env_file.read_text() if args.env_file.exists() else ""
    args.env_file.write_text(update_env_text(old, env_values(found.backend)))
    print(f"wrote IMAGEGEN_BACKEND={found.backend} to {args.env_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
