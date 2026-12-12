#!/bin/bash
# LIBERO-only installer: completes the official setup.py flow for the libero
# venv alone (the other three simulators are not needed on this machine; the
# official installer would stall downloading RoboTwin/cuRobo/robocasa50).
# Prerequisites (already done): python 3.10.19 venv at env/prefixes/libero,
# lock deps installed from the tuna mirror, robosuite wheel cached.
set -euo pipefail
ENVROOT=/home/aaa/kairos32-rocm-repro/tools/closed_loop_benchmarks/env
CACHE="$ENVROOT/cache/simulator-downloads"
ARCHIVE="$CACHE/LIBERO.tar.gz"
EXPECTED_SHA=05ffcf8349b2e7ef
PY="$ENVROOT/prefixes/libero/bin/python"

ACTUAL=$(sha256sum "$ARCHIVE" | cut -c1-16)
[ "$ACTUAL" = "$EXPECTED_SHA" ] || { echo "archive sha mismatch: $ACTUAL"; exit 1; }
echo "[1/4] archive sha OK ($ACTUAL)"

TARGET="$ENVROOT/sources/LIBERO"
if [ ! -d "$TARGET" ]; then
  STAGING="$ENVROOT/sources/LIBERO.staging"
  rm -rf "$STAGING"; mkdir -p "$STAGING"
  echo "[2/4] extracting (strip archive root)"
  tar -xzf "$ARCHIVE" -C "$STAGING" --strip-components=1
  # verify the file set recorded in sources.lock.json
  python3 - "$STAGING" <<'EOF'
import hashlib, json, sys
from pathlib import Path
lock = json.load(open('/home/aaa/kairos32-rocm-repro/upstream/kairos32-official/tools/closed_loop_benchmarks/simulators/sources.lock.json'))
files = lock['sources']['LIBERO']['files']
root = Path(sys.argv[1])
bad = []
for name, expected in files.items():
    p = root / name
    if not p.is_file():
        bad.append(f"missing {name}"); continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != expected:
        bad.append(f"changed {name}")
print(f"verified {len(files)} files, {len(bad)} bad")
if bad:
    print('\n'.join(bad[:10])); sys.exit(1)
EOF
  mv "$STAGING" "$TARGET"
fi
echo "[2/4] sources verified at $TARGET"

echo "[3/4] pip install -e LIBERO (no build isolation)"
"$PY" -m pip install -q --no-deps --no-build-isolation -e "$TARGET"

echo "[4/4] force-reinstall pinned robosuite wheel"
"$PY" -m pip install -q --no-deps --force-reinstall "$CACHE/robosuite-1.4.0-py3-none-any.whl"

"$PY" -c "
import importlib.metadata as m
assert m.version('robosuite') == '1.4.0', m.version('robosuite')
import mujoco
assert mujoco.__version__ == '2.3.7', mujoco.__version__
from libero.libero import benchmark
print('libero import OK, mujoco', mujoco.__version__, ', robosuite 1.4.0')
"
echo LIBERO-INSTALL-OK
