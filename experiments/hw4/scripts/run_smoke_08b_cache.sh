#!/usr/bin/env bash
set -euo pipefail

repo_root="$HOME/hw4/tokenspeed"
output_dir="$HOME/hw4/results/08b_cache_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$output_dir"
echo "$output_dir" > "$HOME/hw4/latest_cache_dir"
npu-smi info > "$output_dir/npu_before.txt"
git -C "$repo_root" status --short > "$output_dir/code_status.txt"
git -C "$repo_root" rev-parse HEAD > "$output_dir/code_commit.txt"

export TS_REPO_ROOT="$repo_root"
export TS_PORT=8012
export TS_GPU_MEMORY_UTILIZATION=0.18
export TS_MAX_MODEL_LEN=2048
export TS_MAX_NUM_SEQS=1
export TS_KVSTORE_RATIO=0.25

server_pid=""
cleanup() {
    if [[ -n "$server_pid" ]]; then
        kill -TERM "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    npu-smi info > "$output_dir/npu_after.txt" 2>&1 || true
}
trap cleanup EXIT INT TERM

"$HOME/venvs/tokenspeed/bin/python" - <<'PY'
import socket
s = socket.socket()
try:
    assert s.connect_ex(("127.0.0.1", 8012)) != 0, "Port 8012 is occupied"
finally:
    s.close()
PY

bash "$HOME/hw4/serve_qwen35_tp2.sh" 0.8b on 6,7 > "$output_dir/server.log" 2>&1 &
server_pid=$!
echo "$server_pid" > "$output_dir/server.pid"

ready=0
for _ in $(seq 1 100); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Server exited before readiness" >&2
        exit 1
    fi
    if curl -fsS --max-time 2 http://127.0.0.1:8012/v1/models > "$output_dir/models.json" 2>/dev/null; then
        ready=1
        break
    fi
    sleep 2
done
if [[ "$ready" != 1 ]]; then
    echo "Server readiness timed out" >&2
    exit 1
fi

"$HOME/venvs/tokenspeed/bin/python" - "$output_dir" <<'PY'
import json
import pathlib
import sys
import requests

out = pathlib.Path(sys.argv[1])
prompt = "/no_think\n" + ("The shared key is ORANGE. " * 80) + "\nReply with the shared key only:"
for turn in (1, 2):
    response = requests.post(
        "http://127.0.0.1:8012/v1/completions",
        json={"model": "qwen3.5-0.8b", "prompt": prompt, "temperature": 0, "max_tokens": 16},
        timeout=120,
    )
    (out / f"response_{turn}_status.txt").write_text(str(response.status_code) + "\n")
    (out / f"response_{turn}.json").write_text(response.text)
    response.raise_for_status()
    data = response.json()
    assert data.get("choices"), data
    print(json.dumps({"turn": turn, "output": data["choices"][0].get("text"), "usage": data.get("usage")}, ensure_ascii=False))
PY

echo "RESULT_DIR=$output_dir"
