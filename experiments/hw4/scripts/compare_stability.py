"""Compare two saved 20-round Agent experiments with the strict quality rule."""

import argparse
import json
import math
import statistics
from pathlib import Path

from summarize_agent_results import evaluate_quality


def percentile(values, fraction):
    values = sorted(values)
    return values[math.ceil(len(values) * fraction) - 1]


def load_run(path):
    files = sorted((path / "stability").glob("round_*.json"))
    batches = [json.loads(file.read_text()) for file in files]
    requests = [request for batch in batches for session in batch["session_records"] for request in session["requests"]]
    sessions = [session for batch in batches for session in batch["session_records"]]
    wall = [batch["summary"]["wall_s"] for batch in batches]
    quality = [evaluate_quality(batch["session_records"]) for batch in batches]
    outputs = [request["output"] for request in requests]
    return {
        "path": str(path), "rounds": len(batches), "requests": len(requests),
        "quality_passed": sum(item["passed"] for item in quality),
        "quality_total": sum(item["total"] for item in quality),
        "input_tokens": sum(request["prompt_tokens"] for request in requests),
        "output_tokens": sum(request["completion_tokens"] for request in requests),
        "wall_sum_s": sum(wall), "round_p50_s": statistics.median(wall),
        "round_p95_s": percentile(wall, .95),
        "round_min_s": min(wall), "round_max_s": max(wall),
        "output_tokens_per_s": sum(request["completion_tokens"] for request in requests) / sum(wall),
        "input_tokens_per_s": sum(request["prompt_tokens"] for request in requests) / sum(wall),
        "ttft_p50_s": percentile([request["ttft_s"] for request in requests], .5),
        "ttft_p95_s": percentile([request["ttft_s"] for request in requests], .95),
        "tpot_p50_s": percentile([request["tpot_s"] for request in requests if request["tpot_s"] is not None], .5),
        "tpot_p95_s": percentile([request["tpot_s"] for request in requests if request["tpot_s"] is not None], .95),
        "request_p50_s": percentile([request["request_latency_s"] for request in requests], .5),
        "request_p95_s": percentile([request["request_latency_s"] for request in requests], .95),
        "session_p50_s": percentile([session["completion_s"] for session in sessions], .5),
        "session_p95_s": percentile([session["completion_s"] for session in sessions], .95),
        "outputs": outputs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline, optimized = load_run(args.baseline), load_run(args.optimized)
    if (baseline["rounds"], baseline["requests"]) != (optimized["rounds"], optimized["requests"]):
        raise ValueError("Mismatched workload size")
    exact = sum(a == b for a, b in zip(baseline["outputs"], optimized["outputs"]))
    result = {
        "baseline": {key: value for key, value in baseline.items() if key != "outputs"},
        "optimized": {key: value for key, value in optimized.items() if key != "outputs"},
        "exact_outputs": exact,
        "total_outputs": len(baseline["outputs"]),
        "output_throughput_ratio": optimized["output_tokens_per_s"] / baseline["output_tokens_per_s"],
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
