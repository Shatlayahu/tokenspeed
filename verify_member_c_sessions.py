"""Compare alternating session outputs with and without Host L2 caching."""

import argparse
import json
import re
import time
from pathlib import Path

import requests

parser = argparse.ArgumentParser()
parser.add_argument("--mode", required=True, choices=("OFF", "ON4"))
parser.add_argument("--port", required=True, type=int)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()

session = requests.Session()
base_url = f"http://127.0.0.1:{args.port}"
response = session.post(f"{base_url}/flush_cache", timeout=120)
response.raise_for_status()
result = response.json()
if not (result.get("status") == "success" or result.get("success") is True):
    raise RuntimeError(f"Could not flush cache: {result}")


def prompt(name, answer):
    context = f"Record {name}: the answer is {answer}. " * 115
    return f"/no_think\n{context}\nWhat is the answer in record {name}? One word:"


answers = {"A": "ORANGE", "B": "PURPLE", "C": "SILVER"}
prompts = {
    "A": prompt("A", "ORANGE"),
    "B": prompt("B", "PURPLE"),
    "C": prompt("C", "SILVER"),
}
outputs = []
for name in ("A", "B", "C", "A", "B", "A", "B"):
    started = time.perf_counter()
    response = session.post(
        f"{base_url}/v1/completions",
        json={
            "model": "qwen3.5-0.8b",
            "prompt": prompts[name],
            "temperature": 0,
            "max_tokens": 16,
        },
        timeout=300,
    )
    response.raise_for_status()
    body = response.json()
    output = body["choices"][0]["text"]
    match = re.match(r"\s*([A-Za-z]+)", output)
    first_word = match.group(1).upper() if match else ""
    outputs.append(
        {
            "session": name,
            "output": output,
            "first_word": first_word,
            "usage": body["usage"],
            "latency_s": round(time.perf_counter() - started, 6),
        }
    )
    print(args.mode, name, repr(outputs[-1]["output"]), flush=True)

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(outputs, ensure_ascii=False, indent=2))
for row in outputs:
    if row["first_word"] != answers[row["session"]]:
        raise AssertionError(
            f"Wrong answer for session {row['session']}: {row['output']!r}"
        )
