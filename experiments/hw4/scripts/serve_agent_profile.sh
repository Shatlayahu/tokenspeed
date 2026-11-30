#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: $0 {interactive|throughput} MODEL_KEY {off|on} DEVICE_IDS" >&2
    exit 2
fi
profile="$1"
case "$profile" in
    interactive) export TS_MAX_NUM_SEQS=1 ;;
    throughput) export TS_MAX_NUM_SEQS=4 ;;
    *) echo "Unsupported profile: $profile" >&2; exit 2 ;;
esac
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/serve_qwen35_tp2.sh" "$2" "$3" "$4"
