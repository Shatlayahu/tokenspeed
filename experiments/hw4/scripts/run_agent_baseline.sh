#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 MODEL_KEY GPU_MEMORY_UTILIZATION CACHE_MODE" >&2
    exit 2
fi
model_key="$1"
memory_utilization="$2"
cache_mode="$3"
max_num_seqs="${TS_MAX_NUM_SEQS:-4}"
agent_script="${TS_AGENT_REPLAY_SCRIPT:-$HOME/hw4/agent_replay.py}"
out="$HOME/hw4/results/agent_${model_key}_${cache_mode}_seq${max_num_seqs}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
echo "$out" > "$HOME/hw4/latest_agent_baseline_dir"
git -C "$HOME/hw4/tokenspeed" rev-parse HEAD > "$out/code_commit.txt"
git -C "$HOME/hw4/tokenspeed" status --short > "$out/code_status.txt"
sha256sum "$agent_script" "$HOME/hw4/serve_qwen35_tp2.sh" > "$out/script_hashes.txt"
printf 'model=%s\ncache_mode=%s\ngpu_memory_utilization=%s\ndevices=6,7\nmax_model_len=4096\nmax_total_tokens=16384\nmax_num_seqs=%s\nkvstore_ratio=4\ndisable_autotune=1\n' \
    "$model_key" "$cache_mode" "$memory_utilization" "$max_num_seqs" > "$out/config.txt"

export TS_REPO_ROOT="$HOME/hw4/tokenspeed"
export TS_PORT=8012
export TS_GPU_MEMORY_UTILIZATION="$memory_utilization"
export TS_MAX_MODEL_LEN=4096
export TS_MAX_TOTAL_TOKENS=16384
export TS_MAX_NUM_SEQS="$max_num_seqs"
export TS_DISABLE_AUTOTUNE=1
export TS_KVSTORE_RATIO=4

server_pid=""
monitor_pid=""
cleanup() {
    if [[ -n "$monitor_pid" ]]; then
        kill -TERM "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    if [[ -n "$server_pid" ]]; then
        kill -TERM "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    npu-smi info > "$out/npu.after.txt" 2>&1 || true
}
trap cleanup EXIT INT TERM

if curl -fsS --max-time 2 "http://127.0.0.1:$TS_PORT/v1/models" >/dev/null 2>&1; then
    echo "Port $TS_PORT already has a model server" >&2
    exit 1
fi
npu-smi info > "$out/npu.before.txt"
bash "$HOME/hw4/serve_qwen35_tp2.sh" "$model_key" "$cache_mode" 6,7 > "$out/server.log" 2>&1 &
server_pid=$!
ready=0
for _ in $(seq 1 150); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Server exited before readiness" >&2
        exit 1
    fi
    if curl -fsS --max-time 2 "http://127.0.0.1:$TS_PORT/v1/models" > "$out/models.json" 2>/dev/null; then
        ready=1
        break
    fi
    sleep 2
done
if [[ "$ready" != 1 ]]; then
    echo "Server readiness timed out" >&2
    exit 1
fi
sleep 8

(
    while kill -0 "$server_pid" 2>/dev/null; do
        date -u '+sample_utc=%Y-%m-%dT%H:%M:%SZ'
        npu-smi info
        ps -u "$USER" -o pid,%cpu,rss,args | grep -E 'tokenspeed::scheduler|smg_grpc_servicer' | head -12
        sleep 2
    done
) > "$out/resources.log" 2>&1 &
monitor_pid=$!

for arrival in low high; do
    "$HOME/venvs/tokenspeed/bin/python" - "$TS_PORT" <<'PY'
import sys
import time
import requests

url = f"http://127.0.0.1:{sys.argv[1]}/flush_cache"
for _ in range(30):
    response = requests.post(url, timeout=30)
    response.raise_for_status()
    data = response.json()
    if data.get("status") == "success" or data.get("success") is True:
        break
    time.sleep(1)
else:
    raise RuntimeError("flush_cache did not finish")
PY
    "$HOME/venvs/tokenspeed/bin/python" "$agent_script" \
        --base-url "http://127.0.0.1:$TS_PORT" \
        --model "qwen3.5-$model_key" --arrival "$arrival" \
        --output "$out/$arrival.json"
done
stability_rounds="${TS_STABILITY_ROUNDS:-0}"
if [[ "$stability_rounds" -gt 0 ]]; then
    mkdir -p "$out/stability"
    printf 'arrival=high\nrounds=%s\nrequests_per_round=9\nplanned_requests=%s\nflush_between_rounds=no\n' \
        "$stability_rounds" "$((stability_rounds * 9))" > "$out/stability/plan.txt"
    for round in $(seq 1 "$stability_rounds"); do
        printf -v suffix '%02d' "$round"
        if ! "$HOME/venvs/tokenspeed/bin/python" "$agent_script" \
            --base-url "http://127.0.0.1:$TS_PORT" \
            --model "qwen3.5-$model_key" --arrival high \
            --output "$out/stability/round_$suffix.json"; then
            echo "$suffix" >> "$out/stability/failed_rounds.txt"
        fi
    done
fi
echo "RESULT_DIR=$out"
