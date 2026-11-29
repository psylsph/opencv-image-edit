#!/usr/bin/env sh
# Build and (re)start the app, with image generation if this host has a suitable GPU.
# Extra arguments go to `docker compose up`, e.g. scripts/up.sh --force-recreate
set -e
cd "$(dirname "$0")/.."
python3 scripts/detect_gpu.py
exec docker compose up -d --build "$@"
