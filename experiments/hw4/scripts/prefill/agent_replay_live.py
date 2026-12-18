"""Realistic multi-turn Agent workload against an OpenAI-compatible API.

Differences from agent_replay.py, which replays a fixed 3-session transcript:
  * the model's own reply is fed back into the next turn (real history growth)
  * 8 sessions by default, configurable, with staggered Poisson arrival
  * sessions differ in domain, turn count (2-5), context size and tool latency
  * tool waits are drawn from a realistic distribution (0.15-1.6 s), not 0.05 s
  * output budget 160 tokens, so decode is a real share of the work

The session plan is seeded, so every configuration sees the same prompts,
arrival times and tool latencies. Replies are the model's own, so token counts
are reported and must be compared across runs before trusting a speedup.

Same JSON schema as agent_replay.py.
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import time
from pathlib import Path

import requests

DOMAINS = (
    ("travel", "itinerary", "flight price lookup",
     "You are planning a multi-city trip for a client."),
    ("finance", "portfolio", "quote service",
     "You are reviewing a client portfolio before a rebalance."),
    ("support", "ticket", "order status API",
     "You are handling an escalated customer support ticket."),
    ("code", "incident", "log search",
     "You are triaging a production incident from alert context."),
)
KEYS = ("ORANGE", "PURPLE", "SILVER", "AMBER", "COBALT", "JASPER", "INDIGO", "CRIMSON")

FILLER = (
    "The account was migrated to the new tier last quarter. "
    "Regional settings remain unchanged since the last audit. "
    "Prior correspondence is archived under the same reference. "
    "No manual overrides were applied during the migration window. "
    "The downstream service reported nominal latency throughout. "
)


def percentile(values, quantile):
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def build_plan(num_sessions, seed, stagger_s):
    """Seeded session plan: identical across configurations."""
    rng = random.Random(seed)
    plan = []
    arrival = 0.0
    for i in range(num_sessions):
        domain, noun, tool_name, framing = DOMAINS[i % len(DOMAINS)]
        key = KEYS[i % len(KEYS)]
        turns = rng.choice((2, 3, 3, 4, 5))
        filler_reps = rng.choice((6, 12, 20, 30))
        tool_value = str(rng.randint(100, 999))
        tool_waits = [round(rng.uniform(0.15, 1.6), 3) for _ in range(turns - 1)]
        # Always drawn, so the plan (turns, filler, tool values) is identical
        # whatever the arrival mode; only the offsets it feeds are scaled.
        gap = rng.expovariate(1.0)
        plan.append({
            "session": f"S{i:02d}-{domain}",
            "domain": domain, "noun": noun, "tool_name": tool_name,
            "framing": framing, "key": key, "turns": turns,
            "filler_reps": filler_reps, "tool_value": tool_value,
            "tool_waits": tool_waits,
            "arrival_offset_s": round(arrival, 3),
        })
        arrival += gap * stagger_s
    return plan


SYSTEM = (
    "You are a task assistant with tool access. Answer in plain text, at most "
    "three sentences. When a tool result is given, copy its value exactly and "
    "restate the session key. Never recompute a tool result yourself."
)


def first_user(spec):
    context = FILLER * spec["filler_reps"]
    return (f"{spec['framing']} Session key: {spec['key']}.\n{context}\n"
            f"State the session key for this {spec['noun']}. /no_think")


def tool_user(spec, turn):
    return (f"The {spec['tool_name']} returned {spec['tool_value']}. "
            f"State the session key and the returned value. /no_think")


def followup_user(spec, turn):
    return (f"Additional {spec['noun']} context received (round {turn}). "
            f"{FILLER * 4}\n"
            f"Restate the session key and the {spec['tool_name']} value. /no_think")


def stream_request(base_url, model, messages, session_id, turn, max_tokens):
    started = time.perf_counter()
    first = last = None
    pieces, usage, finish_reason = [], None, None
    with requests.post(
        base_url + "/v1/chat/completions",
        json={"model": model, "messages": messages, "temperature": 0,
              "max_tokens": max_tokens,
              "chat_template_kwargs": {"enable_thinking": False},
              "stream": True, "stream_options": {"include_usage": True}},
        stream=True, timeout=300,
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
                    first = first if first is not None else now
                    last = now
                    pieces.append(part)
    ended = time.perf_counter()
    if usage is None or first is None:
        raise RuntimeError(f"no usage or no streamed output: {session_id} turn {turn}")
    out = usage["completion_tokens"]
    return {
        "session": session_id, "turn": turn, "messages": messages,
        "output": "".join(pieces),
        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": out,
        "request_start_s": started, "request_end_s": ended,
        "request_latency_s": ended - started, "ttft_s": first - started,
        "tpot_s": (last - first) / (out - 1) if out > 1 else None,
        "chunk_count": len(pieces), "finish_reason": finish_reason,
    }


def run_session(base_url, model, spec, max_tokens, origin, honour_arrival):
    if honour_arrival and spec["arrival_offset_s"] > 0:
        delay = spec["arrival_offset_s"] - (time.perf_counter() - origin)
        if delay > 0:
            time.sleep(delay)
    started = time.perf_counter()
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": first_user(spec)}]
    records, tool_events = [], []
    for turn in range(1, spec["turns"] + 1):
        if turn > 1:
            wait = spec["tool_waits"][turn - 2]
            wait_start = time.perf_counter()
            time.sleep(wait)
            tool_events.append({
                "tool": spec["tool_name"], "planned_wait_s": wait,
                "fixed_result": spec["tool_value"],
                "wait_s": time.perf_counter() - wait_start, "simulated": True,
            })
            text = (tool_user(spec, turn) if turn == 2
                    else followup_user(spec, turn))
            messages = messages + [{"role": "user", "content": text}]
        record = stream_request(base_url, model, messages, spec["session"],
                                turn, max_tokens)
        records.append(record)
        # Feed the model's own reply back: the history grows for real.
        messages = messages + [{"role": "assistant", "content": record["output"]}]
    ended = time.perf_counter()
    return {"session": spec["session"], "started_s": started, "ended_s": ended,
            "completion_s": ended - started, "requests": records,
            "tools": tool_events}


def summarize(sessions, wall_s):
    flat = [r for s in sessions for r in s["requests"]]
    ttft = [r["ttft_s"] for r in flat]
    tpot = [r["tpot_s"] for r in flat if r["tpot_s"] is not None]
    latency = [r["request_latency_s"] for r in flat]
    stimes = [s["completion_s"] for s in sessions]
    ti = sum(r["prompt_tokens"] for r in flat)
    to = sum(r["completion_tokens"] for r in flat)
    return {
        "requests": len(flat), "sessions": len(sessions), "wall_s": wall_s,
        "input_tokens": ti, "output_tokens": to,
        "input_tokens_per_s": ti / wall_s, "output_tokens_per_s": to / wall_s,
        "model_request_wall_sum_s": sum(latency),
        "simulated_tool_wait_sum_s": sum(e["wait_s"] for s in sessions for e in s["tools"]),
        "ttft_p50_s": percentile(ttft, 0.5), "ttft_p95_s": percentile(ttft, 0.95),
        "tpot_p50_s": percentile(tpot, 0.5), "tpot_p95_s": percentile(tpot, 0.95),
        "request_p50_s": percentile(latency, 0.5), "request_p95_s": percentile(latency, 0.95),
        "session_p50_s": percentile(stimes, 0.5), "session_p95_s": percentile(stimes, 0.95),
        "p95_request_sample_n": len(flat), "p95_session_sample_n": len(stimes),
    }


def evaluate_quality(sessions, plan):
    by_id = {p["session"]: p for p in plan}
    checks = []
    for session in sessions:
        spec = by_id[session["session"]]
        for request in session["requests"]:
            out = request["output"].upper()
            expected = ([spec["key"]] if request["turn"] == 1
                        else [spec["key"], spec["tool_value"]])
            checks.append({
                "session": session["session"], "turn": request["turn"],
                "expected_substrings": expected,
                "passed": (all(x in out for x in expected)
                           and "THINKING PROCESS" not in out
                           and request["finish_reason"] != "length"),
            })
    return {"passed": sum(c["passed"] for c in checks), "total": len(checks),
            "checks": checks}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--arrival", choices=("low", "high"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sessions", type=int,
                   default=int(os.environ.get("TS_WL_SESSIONS") or 8))
    p.add_argument("--concurrency", type=int,
                   default=int(os.environ.get("TS_WL_CONCURRENCY") or 0))
    p.add_argument("--max-tokens", type=int,
                   default=int(os.environ.get("TS_WL_MAX_TOKENS") or 160))
    p.add_argument("--stagger-s", type=float,
                   default=float(os.environ.get("TS_WL_STAGGER_S") or 0.4))
    p.add_argument("--seed", type=int,
                   default=int(os.environ.get("TS_WL_SEED") or 20261214))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    stagger = args.stagger_s if args.arrival == "high" else 0.0
    plan = build_plan(args.sessions, args.seed, stagger)
    concurrency = args.concurrency or (1 if args.arrival == "low" else args.sessions)

    if args.dry_run:
        print(json.dumps({"concurrency": concurrency, "plan": plan},
                         ensure_ascii=False, indent=2))
        return

    started = time.perf_counter()
    if concurrency <= 1:
        sessions = [run_session(args.base_url, args.model, s, args.max_tokens,
                                started, False) for s in plan]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(run_session, args.base_url, args.model, s,
                                   args.max_tokens, started, True) for s in plan]
            sessions = [f.result() for f in futures]
    wall_s = time.perf_counter() - started

    result = {
        "model": args.model, "arrival": args.arrival,
        "workload": {
            "generator": "agent_replay_live.py",
            "sessions": len(plan),
            "concurrency": concurrency,
            "turns_per_session": {p["session"]: p["turns"] for p in plan},
            "total_requests": sum(p["turns"] for p in plan),
            "tool": "fixed result, simulated wait 0.15-1.6 s drawn per turn",
            "max_output_tokens_per_request": args.max_tokens,
            "sampling": "greedy, temperature=0, enable_thinking=false",
            "next_turn_history": "the model's own reply is fed back; history grows for real",
            "arrival": ("sequential" if concurrency <= 1 else
                        f"staggered, mean inter-arrival {stagger} s"),
            "seed": args.seed,
        },
        "plan": plan,
        "summary": summarize(sessions, wall_s),
        "quality": evaluate_quality(sessions, plan),
        "session_records": sessions,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()