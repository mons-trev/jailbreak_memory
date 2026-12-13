#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv run --no-project --python 3.13 --with numpy==2.2.6 bash -ec '
  python -m unittest -q
  python score.py
  python tools/check_release.py
  python tools/build_taxonomy.py --help >/dev/null
'
cd ../membrane
uv sync --frozen --extra test --extra agentharm
.venv/bin/mbr model --help >/dev/null
# Keep the test extras installed in uv subprocesses and use a writable cache.
export UV_CACHE_DIR="$(uv cache dir)" UV_NO_SYNC=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 ANONYMIZED_TELEMETRY=False
.venv/bin/python -m pytest -q tests
