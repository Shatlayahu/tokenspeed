#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/tokenspeed-ckpt3-c"
set +u
source /usr/local/Ascend/cann-9.0.0/set_env.sh
set -u
source "$HOME/venvs/tokenspeed/bin/activate"
export PYTHONPATH="$PWD/.member_c/runtime${PYTHONPATH:+:$PYTHONPATH}"
export TS_REPO_ROOT="$PWD"
export TS_VENV_ROOT="$HOME/venvs/tokenspeed"
export TS_MODEL_DIR="$HOME/models/Qwen3.5-0.8B"
export TS_SERVED_MODEL_NAME=qwen3.5-0.8b
export ASCEND_RT_VISIBLE_DEVICES=6,7
export TOKENSPEED_SKIP_GRPC_WARMUP=1
export TS_PORT=18083
OUT="$HOME/offloading_bench_c/sessions"
mkdir -p "$OUT"
PID=""

cleanup() {
    if [[ -n "$PID" ]]; then
        kill -TERM "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
        PID=""
    fi
}
trap cleanup EXIT INT TERM

if curl -fsS --max-time 2 "http://127.0.0.1:$TS_PORT/v1/models" >/dev/null 2>&1; then
    echo "Port $TS_PORT is already in use" >&2
    exit 1
fi

for MODE in OFF ON4; do
    if [[ "$MODE" == OFF ]]; then
        EXTRA=(--disable-kvstore)
    else
        EXTRA=(--kvstore-ratio 4)
    fi
    bash "$TS_REPO_ROOT/serve_member_c_qwen35_tp2.sh" --max-total-tokens 16384 "${EXTRA[@]}" >"$OUT/$MODE.log" 2>&1 &
    PID=$!
    READY=0
    for i in $(seq 1 180); do
        if ! kill -0 "$PID" 2>/dev/null; then
            tail -40 "$OUT/$MODE.log" >&2
            exit 1
        fi
        if curl -fsS --max-time 2 "http://127.0.0.1:$TS_PORT/v1/models" >/dev/null 2>&1; then
            READY=1
            break
        fi
        sleep 2
    done
    if [[ "$READY" != 1 ]]; then
        echo "Startup timeout: $MODE" >&2
        exit 1
    fi
    python verify_member_c_sessions.py --mode "$MODE" --port "$TS_PORT" --output "$OUT/$MODE.json"
    cleanup
    for i in $(seq 1 30); do
        if ! curl -fsS --max-time 2 "http://127.0.0.1:$TS_PORT/v1/models" >/dev/null 2>&1; then
            break
        fi
        sleep 2
    done
done

python - <<'PY'
import json
from pathlib import Path
base = Path.home() / "offloading_bench_c/sessions"
off = json.loads((base / "OFF.json").read_text())
on = json.loads((base / "ON4.json").read_text())
assert [r["session"] for r in off] == [r["session"] for r in on]
for index, (reference, restored) in enumerate(zip(off, on)):
    assert reference["first_word"] == restored["first_word"], (index, reference, restored)
print("Alternating sessions match the uncached reference: 7/7")
PY
