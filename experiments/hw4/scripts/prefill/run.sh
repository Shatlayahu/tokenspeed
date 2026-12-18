#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
model_key=${1:-}
config=${2:-}
[[ $model_key =~ ^(4b|9b)$ && $config =~ ^[01][01]$ && $# -le 3 && (${3:-} == '' || ${3:-} == --check) ]] || { echo "Usage: bash run.sh {4b|9b} {00|10|01|11} [--check]"; exit 2; }
base=${TS_RUN_ROOT:-$HOME/hw4-prefill}
base=$(cd "$base" && pwd)
sched=$(cat "$base/scheduler.path")
venv=${TS_VENV_ROOT:-${VIRTUAL_ENV:?Activate tokenspeed}}
py="$venv/bin/python"
set +u
source "${TS_CANN_ENV:-/usr/local/Ascend/cann-9.0.0/set_env.sh}"
source "$venv/bin/activate"
set -u
cd "$root"
export TS_PORT=${TS_PORT:-8012} TS_DEVICES=${TS_DEVICES:-4,5}
export ASCEND_RT_VISIBLE_DEVICES="$TS_DEVICES" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HCCL_NPU_SOCKET_PORT_RANGE=auto TOKENSPEED_SKIP_GRPC_WARMUP=1
export TS_HW4_OUTPUT_O=${config:0:1} TS_RESTORE_MIN_TOKENS=0
export TS_WL_SESSIONS=8 TS_WL_CONCURRENCY=0 TS_WL_MAX_TOKENS=160 TS_WL_STAGGER_S=0.4 TS_WL_SEED=20261214
for k in ${!TS_@}; do
    case "$k" in TS_HW4_OUTPUT_O) ;; TS_HW4_*|TS_*_PROBE|TS_STEP_TIMING|TS_LOG_REPLAY_TIMING) export "$k=0";; esac
done
model_dir="${TS_MODEL_ROOT:-$HOME/models}/Qwen3.5-${model_key^^}"
test -f "$model_dir/config.json" || { echo "Missing model $model_dir"; exit 1; }
agent_script="$here/agent_replay_live.py"
out=$(mktemp -d "$base/${model_key}_${config}.XXXXXX")
echo "OUTPUT=$out"
tmp=$(mktemp -d "$out/python.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
"$py" "$here/prepare.py" "$root" "$tmp" "$out" "$config"
export PYTHONPATH="$tmp:$sched:$root/tokenspeed-kernel/python:$root/tokenspeed-kernel-npu/python${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_CACHE_DIR="$base/cache/$model_key/$config"
mkdir -p "$TRITON_CACHE_DIR"
"$py" - "$tmp" "$sched" "$root" <<'PY' | tee "$out/imports.log"
from pathlib import Path
import sys
import tokenspeed, tokenspeed_kernel
from tokenspeed_scheduler import tokenspeed_scheduler_ext as ext
for m,r in [(tokenspeed,sys.argv[1]),(ext,sys.argv[2]),(tokenspeed_kernel,sys.argv[3]+'/tokenspeed-kernel/python')]:
    p=Path(m.__file__).resolve()
    print(m.__name__,p)
    if not p.is_relative_to(Path(r).resolve()): raise RuntimeError('Wrong import path')
if b'HW4TailProbe' in Path(ext.__file__).read_bytes(): raise RuntimeError('Probe binary loaded')
PY
"$py" "$here/agent_replay_dynamic.py" --help >/dev/null
"$py" "$agent_script" --base-url "http://127.0.0.1:$TS_PORT" --model "qwen3.5-$model_key" --arrival high --output /dev/null --dry-run > "$out/plan.json"
"$py" -c 'import json,sys; j=json.load(open(sys.argv[1])); assert j["concurrency"]==len(j["plan"])==8 and sum(x["turns"] for x in j["plan"])==20' "$out/plan.json"
if [[ ${3:-} == --check ]]; then echo "CHECK OK $model_key $config"; exit 0; fi
git rev-parse HEAD > "$out/code_commit.txt"
git status --short > "$out/code_status.txt"
sha256sum "$here"/*.py "$here"/*.sh "$root/tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/gdn/_triton/chunk_o.py" > "$out/hashes.txt"
printf 'model=%s\nconfig=%s\ndevices=%s\ncache=%s\n' "$model_key" "$config" "$TS_DEVICES" "$TRITON_CACHE_DIR" > "$out/config.txt"
variants() { find "$TRITON_CACHE_DIR" -name '_causal_conv1d_fwd_kernel.json' | wc -l; }
before=$(variants)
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
trap 'cleanup; rm -rf -- "$tmp"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if curl -fsS --max-time 2 "http://127.0.0.1:$TS_PORT/v1/models" >/dev/null 2>&1; then
    echo "Port $TS_PORT already has a model server" >&2
    exit 1
fi
npu-smi info > "$out/npu.before.txt"
"$py" -m tokenspeed.cli serve "$model_dir" --served-model-name "qwen3.5-$model_key" \
    --host 127.0.0.1 --port "$TS_PORT" --device npu --world-size 2 --tensor-parallel-size 2 \
    --nprocs-per-node 2 --base-gpu-id 0 --gpu-id-step 1 --dtype bfloat16 \
    --attention-backend mha --sampling-backend greedy --disable-pdl --disable-prefill-graph \
    --language-model-only --max-model-len 4096 --max-num-seqs 8 --gpu-memory-utilization 0.55 \
    --max-total-tokens 65536 --disable-autotune --kvstore-ratio 4 > "$out/server.log" 2>&1 &
server_pid=$!
ready=0
for _ in $(seq 1 300); do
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
        ps -u "$USER" -o pid,%cpu,rss,args | grep -E 'tokenspeed::scheduler|smg_grpc_servicer' || true
        sleep 2
    done
) > "$out/resources.log" 2>&1 &
monitor_pid=$!

for arrival in low high; do
    "$py" - "$TS_PORT" <<'PY'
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
    "$py" "$agent_script" \
        --base-url "http://127.0.0.1:$TS_PORT" \
        --model "qwen3.5-$model_key" --arrival "$arrival" \
        --output "$out/$arrival.json"
done
stability_rounds=${TS_STABILITY_ROUNDS:-8}

if [[ "$stability_rounds" -gt 0 ]]; then
    mkdir -p "$out/dynamic"

    printf 'arrival=high\nrounds=%s\nrequests_per_round=8\nplanned_requests=%s\nflush_between_rounds=no\nhistory_growth=yes\n' \
        "$stability_rounds" "$((stability_rounds * 8))" \
        > "$out/dynamic/plan.txt"

    previous="$out/high.json"

    for round in $(seq 1 "$stability_rounds"); do
        printf -v suffix '%02d' "$round"

        echo "===== Dynamic round $round ====="

        current="$out/dynamic/round_$suffix.json"

        "$py" \
            "$here/agent_replay_dynamic.py" \
            --base-url "http://127.0.0.1:$TS_PORT" \
            --model "qwen3.5-$model_key" \
            --previous "$previous" \
            --round "$round" \
            --output "$current" || exit 1

        previous="$current"
    done
fi
after=$(variants)
echo "Conv variants $before -> $after" | tee "$out/compile.txt"
"$py" "$here/validate.py" "$out" "$config"
echo "RESULT_DIR=$out"
