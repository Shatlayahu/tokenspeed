#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 {4b|9b|27b} GPU_MEMORY_UTILIZATION" >&2
    exit 2
fi
model_key="$1"
memory_utilization="$2"
out="$HOME/hw4/results/${model_key}_regression_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
echo "$out" > "$HOME/hw4/latest_${model_key}_regression_dir"
git -C "$HOME/hw4/tokenspeed" rev-parse HEAD > "$out/code_commit.txt"
git -C "$HOME/hw4/tokenspeed" status --short > "$out/code_status.txt"

export TS_REPO_ROOT="$HOME/hw4/tokenspeed"
export TS_PORT=8012
export TS_GPU_MEMORY_UTILIZATION="$memory_utilization"
export TS_MAX_MODEL_LEN=4096
export TS_MAX_TOTAL_TOKENS=16384
export TS_MAX_NUM_SEQS=2
export TS_KVSTORE_RATIO=4

server_pid=""
monitor_pid=""
cleanup() {
    if [[ -n "$monitor_pid" ]]; then
        kill -TERM "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
        monitor_pid=""
    fi
    if [[ -n "$server_pid" ]]; then
        kill -TERM "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=""
    fi
}
trap cleanup EXIT INT TERM

for mode in on off; do
    if curl -fsS --max-time 2 "http://127.0.0.1:$TS_PORT/v1/models" >/dev/null 2>&1; then
        echo "Port $TS_PORT already has a model server" >&2
        exit 1
    fi
    npu-smi info > "$out/$mode.before.npu"
    bash "$HOME/hw4/serve_qwen35_tp2.sh" "$model_key" "$mode" 6,7 > "$out/$mode.server.log" 2>&1 &
    server_pid=$!
    ready=0
    for _ in $(seq 1 120); do
        if ! kill -0 "$server_pid" 2>/dev/null; then
            echo "$mode server exited before readiness" >&2
            exit 1
        fi
        if curl -fsS --max-time 2 "http://127.0.0.1:$TS_PORT/v1/models" > "$out/$mode.models.json" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    if [[ "$ready" != 1 ]]; then
        echo "$mode server readiness timed out" >&2
        exit 1
    fi
    # The gateway can list the model before its tokenizer is registered.
    sleep 8
    (while kill -0 "$server_pid" 2>/dev/null; do date -u; npu-smi info; sleep 2; done) > "$out/$mode.npu.log" 2>&1 &
    monitor_pid=$!
    "$HOME/venvs/tokenspeed/bin/python" "$HOME/hw4/verify_model_regression.py" \
        --port "$TS_PORT" --model "qwen3.5-$model_key" --output "$out/$mode.requests.json"
    cleanup
    npu-smi info > "$out/$mode.after.npu"
    for _ in $(seq 1 30); do
        if ! curl -fsS --max-time 2 "http://127.0.0.1:$TS_PORT/v1/models" >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
done

"$HOME/venvs/tokenspeed/bin/python" - "$out" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
on = json.loads((out / "on.requests.json").read_text())
off = json.loads((out / "off.requests.json").read_text())
comparison = {
    "all_outputs_match": [a["output"] == b["output"] for a, b in zip(on, off)],
    "return_a_cached_tokens_on": on[-1]["cached_tokens"],
    "return_a_cached_tokens_off": off[-1]["cached_tokens"],
    "return_a_output": on[-1]["output"],
}
(out / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(comparison, ensure_ascii=False))
PY
echo "RESULT_DIR=$out"
