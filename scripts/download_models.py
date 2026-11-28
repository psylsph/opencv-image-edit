#!/usr/bin/env python3
"""Download the model files (ONNX, .pth) for opencv-image-edit.

Downloads U2NetP (matting), Real-ESRGAN compact (AI upscale), and MobileSAM (segmentation) to
a target directory. Idempotent — skips files that already exist and match the
expected SHA256.

Usage:
    python scripts/download_models.py [target_dir]
    python scripts/download_models.py /path/to/models

Environment:
    MODEL_DIR — default target directory (defaults to ./models)
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# Pinned model URLs and expected SHA256 hashes.
# Hashes are filled in after the first successful download.
MODELS: dict[str, dict] = {
    "u2netp.onnx": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        "sha256": "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
        "size_mb": 4.7,
    },
    "silueta.onnx": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/silueta.onnx",
        "sha256": "75da6c8d2f8096ec743d071951be73b4a8bc7b3e51d9a6625d63644f90ffeedb",
        "size_mb": 44.0,
    },
    "u2net.onnx": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
        "sha256": "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491",
        "size_mb": 176.0,
    },
    "isnet_general_use.onnx": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        "sha256": "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        "size_mb": 174.0,
    },
    "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "sha256": "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        "size_mb": 213.0,
    },
    "realesr-general-x4v3.pth": {
        # Real-ESRGAN compact general 4x (BSD-3). The app turns it into ONNX on first use (no torch needed).
        # Replaces EDSR_x2/x4.pb: OpenCV 5 can't load TensorFlow models.
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "sha256": "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        "size_mb": 4.9,
    },
    "mobile_sam_20230629.zip": {
        "url": "https://huggingface.co/vietanhdev/segment-anything-onnx-models/resolve/main/mobile_sam_20230629.zip",
        "sha256": "41aff2660b7531becfee21fb257c49933ddc892c554507bdb775bf504d443942",
        "size_mb": 35.0,
        "is_zip": True,
        # Only extract the encoder from this zip.
        "extract": {
            "mobile_sam.encoder.onnx": "mobile_sam.encoder.onnx",
        },
    },
    "mobile_sam_mask_decoder.onnx": {
        # NanoSAM MobileSAM mask decoder — pairs correctly with the
        # TinyViT encoder above. NOT the SAM-H decoder from the zip.
        "url": "https://huggingface.co/dragonSwing/nanosam/resolve/main/mobile_sam_mask_decoder.onnx",
        "sha256": "41e49a298099048186ce109a4518286b8972959898a02577414405efa5c3b247",
        "size_mb": 16.5,
    },
    "inpainting_lama_2025jan.onnx": {
        # LaMa (Large Mask Inpainting) — official OpenCV packaging.
        # Used for high-quality object removal (replaces TELEA/NS as default).
        "url": "https://huggingface.co/opencv/inpainting_lama/resolve/main/inpainting_lama_2025jan.onnx",
        "sha256": "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2",
        "size_mb": 88.3,
    },
    "AnimeGANv2_Hayao.onnx": {
        # AnimeGANv2 Hayao style transfer — classic anime look.
        "url": "https://huggingface.co/vumichien/AnimeGANv2_Hayao/resolve/main/AnimeGANv2_Hayao.onnx",
        "sha256": "5a84ca468f3c4fd891fe8c883a3a507ed3e463f4f059985735f6449dae7590b5",
        "size_mb": 8.6,
    },
    "AnimeGANv2_Shinkai.onnx": {
        # AnimeGANv2 Shinkai style transfer — vivid blues.
        "url": "https://huggingface.co/vumichien/AnimeGANv2_Shinkai/resolve/main/AnimeGANv2_Shinkai.onnx",
        "sha256": "4b57475c2bdc71348a52e6d495abc9e346242619fdb0e519a2957c7c7885c4bb",
        "size_mb": 8.6,
    },
    "AnimeGANv2_Paprika.onnx": {
        # AnimeGANv2 Paprika style transfer — bold saturated colours.
        "url": "https://huggingface.co/vumichien/AnimeGANv2_Paprika/resolve/main/AnimeGANv2_Paprika.onnx",
        "sha256": "b0a00eb337092b446e6df9d92f7a5de804880b093b229baf2e9e2ba4696b01a2",
        "size_mb": 8.6,
    },
    "AnimeGANv3_Hayao_36.onnx": {
        # AnimeGANv3 Hayao — Ghibli-style, soft hand-drawn 90s look.
        # Same I/O contract as v2 (NHWC RGB [-1,1], mult-of-8), dynamic size.
        "url": "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Hayao_36.onnx",
        "sha256": "95ba7b219073fd5b12f569bc38056ffd3019cf4caf15b1feb9f73d1286c9f69d",
        "size_mb": 4.2,
    },
    "AnimeGANv3_JP_face.onnx": {
        # AnimeGANv3 JP_face — stylised anime faces, cel-shaded cartoon feel.
        # Same I/O contract as v2 (NHWC RGB [-1,1], mult-of-8), dynamic size.
        "url": "https://huggingface.co/vumichien/AnimeGANv3_JP_face/resolve/main/AnimeGANv3_JP_face.onnx",
        "sha256": "1e5f85aa230c64df96278b26bf51bc75d4327156e2f8606e613fa1574d8a6fff",
        "size_mb": 6.1,
    },
    "fast_neural_style_rain_princess-9.onnx": {
        # Fast Neural Style 'Rain Princess' — oil-painting brushwork.
        "url": "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/rain-princess-9.onnx",
        "sha256": "4162912e6f75fedef6f810ae989b9e10d3d5d43308dab34b027c850cf255e152",
        "size_mb": 6.7,
    },
    "fast_neural_style_udnie-9.onnx": {
        # Fast Neural Style 'Udnie' — soft modern painterly look.
        "url": "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/udnie-9.onnx",
        "sha256": "8656b6ce7dec8f22ee13c2d557d6b67bd6f550dde88d0f2e7c9972aeb765cc0d",
        "size_mb": 6.7,
    },
    "fast_neural_style_pointilism-9.onnx": {
        # Fast Neural Style 'Pointillism' — dotted impressionist texture.
        "url": "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/pointilism-9.onnx",
        "sha256": "5ee2b8d4d6bc60a777f54e0fe96a1b717360a004b79d56c67390d4a975b14d98",
        "size_mb": 6.7,
    },
    "face_detection_yunet_2023mar.onnx": {
        # YuNet face detector (Apache-2.0)
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "size_mb": 0.2,
    },
    "arcface_w600k_r50.onnx": {
        # ArcFace identity embedder for face swap
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx",
        "sha256": "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1",
        "size_mb": 166.3,
    },
    "gfpgan_1.4.onnx": {
        # GFPGAN 1.4 face restorer (sharpens swapped faces)
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
        "sha256": "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
        "size_mb": 324.5,
    },
    "hyperswap_1c_256.onnx": {
        # HyperSwap 1c 256 px face swapper (FaceFusion). Check its licence before redistributing.
        "url": "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1c_256.onnx",
        "sha256": "5528c2d76fe9986c99d829278987ef9f3a630cb606db7628d02b57b330f406a5",
        "size_mb": 384.1,
    },
    "bisenet_resnet_34.onnx": {
        # BiSeNet ResNet34 face parser (hair / skin / features) for hair transplant
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx",
        "sha256": "4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96",
        "size_mb": 89.3,
    },
    "2dfan4.onnx": {
        # 2DFAN4 68-point face landmarks (FaceFusion): precise eyes/nose/mouth for face-swap alignment
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/2dfan4.onnx",
        "sha256": "678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285",
        "size_mb": 93.4,
    },
}


CHUNK_SIZE = 64 * 1024  # 64 KB


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, max_retries: int = 10) -> None:
    """Stream-download url to dest with resume + retry support."""
    print(f"  Downloading {url}")
    print(f"  -> {dest}")
    for attempt in range(1, max_retries + 1):
        # Resume from existing partial file
        existing = dest.stat().st_size if dest.exists() else 0
        headers = {"User-Agent": "opencv-image-edit/1.0"}
        if existing:
            headers["Range"] = f"bytes={existing}-"
            print(f"  Resuming from {existing / 1024 / 1024:.1f} MB")

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                # Get total size from headers
                if resp.status == 206:
                    # Partial content — total is existing + content range
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr:
                        total = int(cr.split("/")[-1])
                    else:
                        total = existing + int(resp.headers.get("Content-Length", 0))
                else:
                    # Server didn't support Range — start fresh
                    if existing:
                        existing = 0
                    total = int(resp.headers.get("Content-Length", 0))

                downloaded = existing
                mode = "ab" if existing and resp.status == 206 else "wb"
                if mode == "wb":
                    downloaded = 0
                with dest.open(mode) as f:
                    while True:
                        try:
                            chunk = resp.read(CHUNK_SIZE)
                        except TimeoutError:
                            print(
                                f"\n  Read timeout, flushing and retrying... ({attempt}/{max_retries})"
                            )
                            f.flush()
                            break
                        if not chunk:
                            return  # done!
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total and downloaded % (10 * 1024 * 1024) < CHUNK_SIZE:
                            pct = 100 * downloaded / total
                            mb = downloaded / 1024 / 1024
                            total_mb = total / 1024 / 1024
                            print(f"    {mb:6.1f} / {total_mb:6.1f} MB  ({pct:5.1f}%)")
                    else:
                        # Loop ended normally (chunk empty)
                        return
            # If we broke out of inner loop due to timeout, retry
            print(f"  Retry {attempt}/{max_retries}...")
            time.sleep(2 * attempt)
        except (urllib.error.URLError, ConnectionResetError, TimeoutError, OSError) as exc:
            print(f"\n  Error: {exc} — retry {attempt}/{max_retries}...")
            time.sleep(min(2 * attempt, 30))
    raise SystemExit(f"ERROR: failed to download {url} after {max_retries} retries")


def _verify(path: Path, expected_sha256: str) -> bool:
    if not path.exists():
        return False
    if expected_sha256 == "0" * 64:
        # TODO placeholder — accept whatever's there
        return True
    actual = _sha256(path)
    return actual == expected_sha256


def _process_zip_entry(name: str, meta: dict, target_dir: Path) -> None:
    """Handle an is_zip=True entry: download zip, verify, extract mapped files."""
    extract_map: dict[str, str] = meta["extract"]
    # All target files must exist with correct hash to consider done.
    all_present = True
    for target_name in extract_map.values():
        dest = target_dir / target_name
        if not dest.exists():
            all_present = False
            break
        if meta["sha256"] != "0" * 64:
            # We hash the zip itself, not the extracted files, for the entry-level check.
            # Per-file integrity is checked after extraction.
            pass
    # Quick exit: if all target files exist, do a full per-file hash check using
    # a sidecar .sha256 file we write next to each extracted file. We track hashes
    # in a small JSON sidecar so the registry can re-verify on subsequent runs.
    if all_present:
        sidecar = target_dir / f".{name}.sha256.json"
        if sidecar.exists():
            import json

            try:
                known = json.loads(sidecar.read_text())
                ok = True
                for src, tgt in extract_map.items():
                    expected = known.get(src)
                    if not expected:
                        ok = False
                        break
                    actual = _sha256(target_dir / tgt)
                    if actual != expected:
                        ok = False
                        break
                if ok:
                    print("  OK (already present and valid)")
                    return
            except Exception:
                # Corrupt sidecar — re-extract.
                pass
        else:
            # No sidecar; verify each extracted file's size > 0 to be safe,
            # then re-extract to refresh sidecar data. This avoids the silent
            # "trust existing" trap where a partial/corrupt extraction would
            # never be detected on subsequent runs.
            all_present = all(
                (target_dir / tgt_name).exists() and (target_dir / tgt_name).stat().st_size > 0
                for tgt_name in extract_map.values()
            )
            if not all_present:
                print("  Files missing or empty — re-extracting")
            else:
                print("  sidecar missing — re-extracting to refresh metadata")

    # Download zip to a temp file inside target_dir, then extract.
    tmp_zip = target_dir / f".{name}.tmp.zip"
    try:
        _download(meta["url"], tmp_zip)
        if meta["sha256"] != "0" * 64:
            actual = _sha256(tmp_zip)
            if actual != meta["sha256"]:
                tmp_zip.unlink()
                raise SystemExit(
                    f"ERROR: SHA256 mismatch for {name}: expected {meta['sha256']}, got {actual}"
                )
        # Extract mapped files
        import json

        per_file_hashes: dict[str, str] = {}
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            names_in_zip = set(zf.namelist())
            for src_name, tgt_name in extract_map.items():
                if src_name not in names_in_zip:
                    raise SystemExit(
                        f"ERROR: {name}: expected {src_name!r} in zip, got {sorted(names_in_zip)}"
                    )
                target_path = target_dir / tgt_name
                with zf.open(src_name) as src_f, target_path.open("wb") as out_f:
                    out_f.write(src_f.read())
                per_file_hashes[src_name] = _sha256(target_path)
                print(f"  extracted {src_name} -> {tgt_name}")
        # Write sidecar for future idempotent runs
        sidecar = target_dir / f".{name}.sha256.json"
        sidecar.write_text(json.dumps(per_file_hashes, indent=2, sort_keys=True))
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Download model files")
    parser.add_argument("target_dir", nargs="?", default=None, help="target directory")
    args = parser.parse_args()

    target_dir = (
        Path(args.target_dir).expanduser().resolve()
        if args.target_dir
        else Path(os.environ.get("MODEL_DIR", "./models")).expanduser().resolve()
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Target directory: {target_dir}")
    print()

    failed = []
    for name, meta in MODELS.items():
        print(f"[{name}] expected ~{meta['size_mb']} MB")
        try:
            if meta.get("is_zip"):
                _process_zip_entry(name, meta, target_dir)
                print("  OK")
            else:
                dest = target_dir / name
                if _verify(dest, meta["sha256"]):
                    print("  OK (already present and valid)")
                    continue
                _download(meta["url"], dest)
                if meta["sha256"] != "0" * 64:
                    actual = _sha256(dest)
                    if actual != meta["sha256"]:
                        dest.unlink()
                        raise SystemExit(
                            f"ERROR: SHA256 mismatch for {name}: "
                            f"expected {meta['sha256']}, got {actual}"
                        )
                print("  OK")
        except SystemExit:
            raise
        except Exception as exc:
            failed.append((name, str(exc)))
            print(f"  FAILED: {exc}")
        print()

    if failed:
        print(f"ERROR: {len(failed)} model(s) failed to download:")
        for name, err in failed:
            print(f"  - {name}: {err}")
        return 1
    print("All base models downloaded successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
