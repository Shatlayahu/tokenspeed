import argparse
import json
import time
from pathlib import Path

import requests


def prefix(tag: str, count: int) -> str:
    return f"/no_think\nExperiment {tag}.\n" + (
        f" context_{tag} alpha beta gamma delta" * count
    ) + "\nStored answer:"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    session = requests.Session()
    cases = [
        ("prime_A", prefix("A", 110)),
        ("pressure_B", prefix("B", 100)),
        ("pressure_C", prefix("C", 100)),
        ("return_A", prefix("A", 110) + " ORANGE.\nAnswer in one word:"),
    ]
    rows = []
    for label, prompt in cases:
        started = time.perf_counter()
        response = session.post(
            base + "/v1/completions",
            json={
                "model": args.model,
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": 16,
            },
            timeout=120,
        )
        latency = time.perf_counter() - started
        response.raise_for_status()
        data = response.json()
        row = {
            "label": label,
            "latency_s": latency,
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "completion_tokens": data["usage"]["completion_tokens"],
            "cached_tokens": (data["usage"].get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            ),
            "output": data["choices"][0]["text"],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
