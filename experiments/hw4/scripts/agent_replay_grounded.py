"""Replay fixed Agent sessions against an OpenAI-compatible completions API."""

import argparse
import concurrent.futures
import json
import math
import time
from pathlib import Path

import requests


SESSIONS = (
    ("A", "ORANGE", "17 + 25", "42"),
    ("B", "PURPLE", "19 + 23", "42"),
    ("C", "SILVER", "20 + 22", "42"),
)
TOOL_WAIT_S = 0.05


def percentile(values, quantile):
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def stream_request(base_url, model, messages, session_id, turn):
    started = time.perf_counter()
    first = last = None
    pieces = []
    usage = None
    finish_reason = None
    with requests.post(
        base_url + "/v1/chat/completions",
        json={
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        stream=True,
        timeout=180,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            event = json.loads(line[6:])
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                part = (choice.get("delta") or {}).get("content") or ""
                if part:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    pieces.append(part)
    ended = time.perf_counter()
    if usage is None or first is None:
        raise RuntimeError(f"Missing usage or streamed output: session={session_id} turn={turn}")
    output_tokens = usage["completion_tokens"]
    return {
        "session": session_id,
        "turn": turn,
        "messages": messages,
        "output": "".join(pieces),
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": output_tokens,
        "request_start_s": started,
        "request_end_s": ended,
        "request_latency_s": ended - started,
        "ttft_s": first - started,
        "tpot_s": (last - first) / (output_tokens - 1) if output_tokens > 1 else None,
        "chunk_count": len(pieces),
        "finish_reason": finish_reason,
    }


def run_session(base_url, model, session_spec):
    session_id, key, expression, tool_result = session_spec
    context = (f"Session {session_id} has key {key}. " * 16)
    system = {"role": "system", "content": (
        "Answer briefly in plain text. Keep the session key. When a calculator tool result is given, "
        "copy that literal result without recalculating. Include both the session key and the tool result "
        "in every calculator answer. Do not repeat the question or context."
    )}
    prompts = (
        [system, {"role": "user", "content": context + "\nWhat is the session key? /no_think"}],
        [system, {"role": "user", "content": context + "\nWhat is the session key? /no_think"},
         {"role": "assistant", "content": f"The session key is {key}."},
         {"role": "user", "content": f"Calculator tool call: {expression}. The tool returned {tool_result}. Copy this result; do not recalculate. Reply with the session key and the tool result. /no_think"}],
        [system, {"role": "user", "content": context + "\nWhat is the session key? /no_think"},
         {"role": "assistant", "content": f"The session key is {key}."},
         {"role": "user", "content": f"Calculator tool call: {expression}. The tool returned {tool_result}. Copy this result; do not recalculate. Reply with the session key and the tool result. /no_think"},
         {"role": "assistant", "content": f"The session key is {key}; the result is {tool_result}."},
         {"role": "user", "content": (f"Additional context: {key}, {tool_result}. " * 20)
          + "\nSummarize the session key and calculator result. /no_think"}],
    )
    started = time.perf_counter()
    records = []
    tool_events = []
    for turn, messages in enumerate(prompts, 1):
        if turn == 2:
            wait_start = time.perf_counter()
            time.sleep(TOOL_WAIT_S)
            tool_events.append({
                "tool": "calculator",
                "expression": expression,
                "fixed_result": tool_result,
                "wait_s": time.perf_counter() - wait_start,
                "simulated": True,
            })
        records.append(stream_request(base_url, model, messages, session_id, turn))
    ended = time.perf_counter()
    return {
        "session": session_id,
        "started_s": started,
        "ended_s": ended,
        "completion_s": ended - started,
        "requests": records,
        "tools": tool_events,
    }


def summarize(sessions, wall_s):
    requests_flat = [request for session in sessions for request in session["requests"]]
    ttft = [row["ttft_s"] for row in requests_flat]
    tpot = [row["tpot_s"] for row in requests_flat if row["tpot_s"] is not None]
    latency = [row["request_latency_s"] for row in requests_flat]
    session_time = [session["completion_s"] for session in sessions]
    total_prompt = sum(row["prompt_tokens"] for row in requests_flat)
    total_output = sum(row["completion_tokens"] for row in requests_flat)
    return {
        "requests": len(requests_flat),
        "sessions": len(sessions),
        "wall_s": wall_s,
        "input_tokens": total_prompt,
        "output_tokens": total_output,
        "input_tokens_per_s": total_prompt / wall_s,
        "output_tokens_per_s": total_output / wall_s,
        "model_request_wall_sum_s": sum(latency),
        "simulated_tool_wait_sum_s": sum(event["wait_s"] for session in sessions for event in session["tools"]),
        "ttft_p50_s": percentile(ttft, 0.5),
        "ttft_p95_s": percentile(ttft, 0.95),
        "tpot_p50_s": percentile(tpot, 0.5),
        "tpot_p95_s": percentile(tpot, 0.95),
        "request_p50_s": percentile(latency, 0.5),
        "request_p95_s": percentile(latency, 0.95),
        "session_p50_s": percentile(session_time, 0.5),
        "session_p95_s": percentile(session_time, 0.95),
        "p95_request_sample_n": len(requests_flat),
        "p95_session_sample_n": len(session_time),
    }


def evaluate_quality(sessions):
    checks = []
    specs = {session_id: (key, result) for session_id, key, _, result in SESSIONS}
    for session in sessions:
        key, result = specs[session["session"]]
        for request in session["requests"]:
            output = request["output"].upper()
            expected = [key] if request["turn"] == 1 else [key, result]
            checks.append({
                "session": session["session"], "turn": request["turn"],
                "expected_substrings": expected,
                "passed": (all(item in output for item in expected)
                           and "THINKING PROCESS" not in output
                           and request["finish_reason"] != "length"),
            })
    return {"passed": sum(row["passed"] for row in checks), "total": len(checks), "checks": checks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arrival", choices=("low", "high"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.arrival == "low":
        sessions = [run_session(args.base_url, args.model, spec) for spec in SESSIONS]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(SESSIONS)) as pool:
            futures = [pool.submit(run_session, args.base_url, args.model, spec) for spec in SESSIONS]
            sessions = [future.result() for future in futures]
    wall_s = time.perf_counter() - started
    result = {
        "model": args.model,
        "arrival": args.arrival,
        "workload": {
            "sessions": len(SESSIONS),
            "rounds_per_session": 3,
            "tool": "fixed calculator result, simulated 0.05-second wait after turn 1",
            "max_output_tokens_per_request": 48,
            "sampling": "greedy, temperature=0, EOS enabled, enable_thinking=false",
            "next_turn_history": "fixed transcript; generated output is recorded but not fed back",
        },
        "summary": summarize(sessions, wall_s),
        "quality": evaluate_quality(sessions),
        "session_records": sessions,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
