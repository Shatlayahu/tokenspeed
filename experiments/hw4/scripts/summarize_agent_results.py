"""Summarize saved Agent runs without hiding quality failures or small samples."""

import argparse
import json
import re
from pathlib import Path


KEYS = {"A": "ORANGE", "B": "PURPLE", "C": "SILVER"}


def evaluate_quality(sessions):
    passed = total = 0
    for session in sessions:
        key = KEYS[session["session"]]
        for request in session["requests"]:
            total += 1
            output = request["output"].upper()
            expected = [key] if request["turn"] == 1 else [key, "42"]
            passed += (all(item in output for item in expected)
                       and "THINKING PROCESS" not in output
                       and request.get("finish_reason") != "length")
    return {"passed": passed, "total": total}


CHIP = re.compile(r"^\|\s*[01]\s+([67])\s+\|(.+)$")


def hbm_samples(text):
    result = {6: [], 7: []}
    for line in text.splitlines():
        match = CHIP.match(line)
        if match:
            pairs = re.findall(r"(\d+)\s*/\s*(\d+)", match[2])
            if pairs:
                result[int(match[1])].append(int(pairs[-1][0]))
    return result


def describe(path):
    rows = []
    for arrival in ("low", "high"):
        file = path / f"{arrival}.json"
        if not file.exists():
            continue
        data = json.loads(file.read_text())
        summary = data["summary"]
        quality = evaluate_quality(data["session_records"])
        rows.append({
            "run": path.name,
            "arrival": arrival,
            "quality": f"{quality['passed']}/{quality['total']}",
            "stored_quality": f"{data['quality']['passed']}/{data['quality']['total']}",
            "requests": summary["requests"],
            "sessions": summary["sessions"],
            "wall_s": round(summary["wall_s"], 3),
            "input_tokens_per_s": round(summary["input_tokens_per_s"], 2),
            "output_tokens_per_s": round(summary["output_tokens_per_s"], 2),
            "ttft_p50_s": round(summary["ttft_p50_s"], 3),
            "ttft_p95_s": round(summary["ttft_p95_s"], 3),
            "tpot_p50_s": round(summary["tpot_p50_s"], 3),
            "tpot_p95_s": round(summary["tpot_p95_s"], 3),
            "request_p50_s": round(summary["request_p50_s"], 3),
            "request_p95_s": round(summary["request_p95_s"], 3),
            "session_p50_s": round(summary["session_p50_s"], 3),
            "session_p95_s": round(summary["session_p95_s"], 3),
            "tool_wait_sum_s": round(summary["simulated_tool_wait_sum_s"], 3),
        })
    samples = hbm_samples((path / "resources.log").read_text(errors="ignore")) if (path / "resources.log").exists() else {6: [], 7: []}
    resource = {str(chip): {"count": len(values), "min_mb": min(values) if values else None,
                            "max_mb": max(values) if values else None}
                for chip, values in samples.items()}
    return rows, {"run": path.name, "shared_chip_hbm": resource}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    resources = []
    for path in args.runs:
        records, resource = describe(path)
        rows.extend(records)
        resources.append(resource)
    args.output.write_text(json.dumps({"metrics": rows, "resources": resources}, ensure_ascii=False, indent=2) + "\n")
    for row in rows:
        print(row["run"], row["arrival"], row["quality"], row["wall_s"], row["output_tokens_per_s"])


if __name__ == "__main__":
    main()
