#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: TS_REPO_ROOT=... TS_PORT=... TS_GPU_MEMORY_UTILIZATION=... $0 {0.8b|4b|9b|27b} {off|on} DEVICE_IDS" >&2
    exit 2
fi

model_key="$1"
cache_mode="$2"
device_ids="$3"
repo_root="${TS_REPO_ROOT:?Set TS_REPO_ROOT to the isolated HW4 TokenSpeed directory}"
port="${TS_PORT:?Set TS_PORT to a free service port}"
memory_utilization="${TS_GPU_MEMORY_UTILIZATION:?Set TS_GPU_MEMORY_UTILIZATION explicitly}"
venv_root="${TS_VENV_ROOT:-$HOME/venvs/tokenspeed}"
model_root="${TS_MODEL_ROOT:-$HOME/models}"

case "$model_key" in
    0.8b) model_name="Qwen3.5-0.8B" ;;
    4b) model_name="Qwen3.5-4B" ;;
    9b) model_name="Qwen3.5-9B" ;;
    27b) model_name="Qwen3.5-27B" ;;
    *) echo "Unsupported model: $model_key" >&2; exit 2 ;;
esac

case "$cache_mode" in
    off) cache_args=(--disable-kvstore) ;;
    on) cache_args=(--kvstore-ratio "${TS_KVSTORE_RATIO:-4}") ;;
    *) echo "Unsupported cache mode: $cache_mode" >&2; exit 2 ;;
esac

model_dir="$model_root/$model_name"
total_tokens_args=()
if [[ -n "${TS_MAX_TOTAL_TOKENS:-}" ]]; then
    total_tokens_args=(--max-total-tokens "$TS_MAX_TOTAL_TOKENS")
fi
autotune_args=()
if [[ "${TS_DISABLE_AUTOTUNE:-0}" == 1 ]]; then
    autotune_args=(--disable-autotune)
fi
test -f "$model_dir/config.json" || { echo "Missing model: $model_dir" >&2; exit 2; }
test -d "$repo_root/python" || { echo "Missing TokenSpeed source: $repo_root" >&2; exit 2; }
source /usr/local/Ascend/cann-9.0.0/set_env.sh
source "$venv_root/bin/activate"
export ASCEND_RT_VISIBLE_DEVICES="$device_ids"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$repo_root/.member_c/runtime:$repo_root/python:$repo_root/tokenspeed-kernel/python:$repo_root/tokenspeed-kernel-npu/python${PYTHONPATH:+:$PYTHONPATH}"

cd "$repo_root"
exec python -m tokenspeed.cli serve "$model_dir" \
    --served-model-name "qwen3.5-$model_key" \
    --host 127.0.0.1 --port "$port" \
    --device npu --world-size 2 --tensor-parallel-size 2 \
    --nprocs-per-node 2 --base-gpu-id 0 --gpu-id-step 1 \
    --dtype bfloat16 --attention-backend mha --sampling-backend greedy \
    --disable-prefill-graph --disable-pdl --enforce-eager \
    --language-model-only \
    --max-model-len "${TS_MAX_MODEL_LEN:-4096}" \
    --max-num-seqs "${TS_MAX_NUM_SEQS:-2}" \
    --gpu-memory-utilization "$memory_utilization" \
    "${total_tokens_args[@]}" \
    "${autotune_args[@]}" \
    "${cache_args[@]}"
