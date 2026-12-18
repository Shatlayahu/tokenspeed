#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
base=${TS_RUN_ROOT:-$HOME/hw4-prefill}
mkdir -p "$base"
base=$(cd "$base" && pwd)
target=$(mktemp -d "$base/scheduler.XXXXXX")
py="${TS_VENV_ROOT:-${VIRTUAL_ENV:?Activate tokenspeed}}/bin/python"
# Locate OpenSSL in the active Conda environment.
if [[ -n "${CONDA_PREFIX:-}" &&
      -f "$CONDA_PREFIX/include/openssl/ssl.h" &&
      -f "$CONDA_PREFIX/lib/libcrypto.so" ]]; then
    export OPENSSL_ROOT_DIR="$CONDA_PREFIX"
    export PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
    export CMAKE_ARGS="${CMAKE_ARGS:-} -DOPENSSL_ROOT_DIR=$CONDA_PREFIX -DOPENSSL_INCLUDE_DIR=$CONDA_PREFIX/include -DOPENSSL_CRYPTO_LIBRARY=$CONDA_PREFIX/lib/libcrypto.so -DOPENSSL_SSL_LIBRARY=$CONDA_PREFIX/lib/libssl.so"
fi

CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4} "$py" -m pip install --no-build-isolation --no-deps --no-cache-dir --target "$target" "$root/tokenspeed-scheduler"
# Isolate this build from editable Scheduler installations.
cat > "$target/sitecustomize.py" <<'SITE'
import sys

sys.meta_path[:] = [
    f for f in sys.meta_path
    if type(f).__module__ != "_editable_skbc_tokenspeed_scheduler"
]
SITE

PYTHONPATH="$target" "$py" - "$target" <<'PY'
from pathlib import Path
import sys
from tokenspeed_scheduler import tokenspeed_scheduler_ext as ext
p=Path(ext.__file__).resolve()
print('Scheduler:',p)
if not p.is_relative_to(Path(sys.argv[1]).resolve()) or b'HW4TailProbe' in p.read_bytes():
    raise RuntimeError('Unexpected Scheduler extension')
PY
printf '%s\n' "$target" > "$base/scheduler.path"
