#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")"
source /usr/local/Ascend/cann-9.0.0/set_env.sh
source "$HOME/venvs/tokenspeed/bin/activate"
set -u

mkdir -p .member_c/wheels .member_c/runtime
CMAKE_ARGS="-DPython_INCLUDE_DIR=/opt/miniconda3/envs/aics/include/python3.11 -DOPENSSL_ROOT_DIR=/opt/miniconda3/envs/aics" \
    python -m pip wheel --no-deps --no-build-isolation \
    ./tokenspeed-scheduler -w .member_c/wheels

python - <<'PY'
from pathlib import Path
from zipfile import ZipFile

root = Path.cwd() / ".member_c"
wheels = sorted((root / "wheels").glob("tokenspeed_scheduler-*.whl"))
if not wheels:
    raise RuntimeError("Scheduler wheel build produced no wheel")
with ZipFile(wheels[-1]) as archive:
    archive.extractall(root / "runtime")
(root / "runtime/sitecustomize.py").write_text(
    "import sys\n"
    "sys.meta_path[:] = [finder for finder in sys.meta_path "
    "if type(finder).__module__ != '_editable_skbc_tokenspeed_scheduler']\n"
)
PY

PYTHONPATH="$PWD/.member_c/runtime:$PWD/python:$PWD/tokenspeed-kernel/python:$PWD/tokenspeed-kernel-npu/python" \
    python - <<'PY'
from tokenspeed_scheduler import Scheduler

assert Scheduler.host_pool_cached_blocks
print("CKPT-3 Scheduler wheel ready")
PY
