import argparse
import concurrent.futures
import json
import random
import re
import time
from pathlib import Path

from agent_replay_live import (
    stream_request,
    summarize,
    KEYS,
)

def build_next(session, spec, round_id, seed):
    sid = session["session"]
    idx = int(sid[1:3])

    rng = random.Random(seed + idx)

    values = rng.sample(
        [x for x in range(100,1000)
         if str(x) != spec["tool_value"]],
        32
    )

    value = str(values[round_id-1])

    wait = random.Random(
        seed+round_id*1000+idx
    ).uniform(0.15,1.6)

    last = session["requests"][-1]

    messages = last["messages"] + [
        {"role":"assistant","content":last["output"]}
    ]

    actions = {
        "travel":"Check the updated flight price",
        "finance":"Check the latest portfolio quote",
        "support":"Check the updated order status code",
        "code":"Check the latest incident result code",
    }

    question = (
        f"Update {round_id}. {actions[spec['domain']]}. "
        f"The latest {spec['tool_name']} returned {value}. "
        "Ignore previous tool values. "
        "Reply with the session key and the latest value only. "
        "/no_think"
    )

    messages.append({"role":"user","content":question})

    return {
        "session":sid,
        "messages":messages,
        "turn":last["turn"]+1,
        "key":spec["key"],
        "value":value,
        "wait":round(wait,3),
    }

def run_one(item,args):
    started=time.perf_counter()

    time.sleep(item["wait"])
    waited=time.perf_counter()-started

    r=stream_request(
        args.base_url,
        args.model,
        item["messages"],
        item["session"],
        item["turn"],
        args.max_tokens
    )

    ended=time.perf_counter()

    return {
        "session":item["session"],
        "started_s":started,
        "ended_s":ended,
        "completion_s":ended-started,
        "requests":[r],
        "tools":[{
            "wait_s":waited,
            "planned_wait_s":item["wait"],
            "fixed_result":item["value"],
            "simulated":True,
        }]
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--model",default="qwen3.5-9b")
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--round",type=int,required=True)
    p.add_argument("--seed",type=int,default=20261214)
    p.add_argument("--max-tokens",type=int,default=160)
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()

    assert 1 <= args.round <= 32

    previous=json.loads(args.previous.read_text())

    assert previous["model"]==args.model
    assert previous.get("dynamic_round",0)==args.round-1

    specs={x["session"]:x for x in previous["plan"]}

    items=[
        build_next(s,specs[s["session"]],args.round,args.seed)
        for s in previous["session_records"]
    ]

    assert len(items)==8
    assert len({x["session"] for x in items})==8

    if args.dry_run:
        for x in items:
            print(
                x["session"],
                "turn=",x["turn"],
                "messages=",len(x["messages"]),
                "key=",x["key"],
                "new_value=",x["value"],
                "wait=",x["wait"]
            )
        print("\nExample:")
        print(items[0]["messages"][-1])
        print("\nDRY RUN PASSED")
        return

    assert args.output is not None

    started=time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=8
    ) as pool:
        sessions=list(pool.map(
            lambda x: run_one(x,args),items
        ))

    wall=time.perf_counter()-started

    checks=[]

    for x,s in zip(items,sessions):
        r=s["requests"][0]
        text=r["output"].upper()

        numbers=re.findall(r'\b\d+\b',text)
        keys=re.findall(
            r'\b(?:'+'|'.join(KEYS)+r')\b',text
        )

        passed=(
            keys==[x["key"]]
            and numbers==[x["value"]]
            and r["finish_reason"]=="stop"
        )

        checks.append({
            "session":x["session"],
            "turn":x["turn"],
            "expected_key":x["key"],
            "expected_value":x["value"],
            "passed":passed,
        })

    result={
        "model":args.model,
        "arrival":"high",
        "dynamic_round":args.round,
        "plan":previous["plan"],
        "workload":{
            "generator":"agent_replay_dynamic.py",
            "sessions":8,
            "concurrency":8,
            "seed":args.seed,
            "history":"append previous real model reply",
            "max_output_tokens_per_request":args.max_tokens,
        },
        "summary":summarize(sessions,wall),
        "session_records":sessions,
        "quality":{
            "passed":sum(x["passed"] for x in checks),
            "total":len(checks),
            "checks":checks,
        },
    }

    args.output.write_text(
        json.dumps(result,ensure_ascii=False,indent=2)
    )

    print(json.dumps(result["summary"]))
    print("Quality:",result["quality"]["passed"],"/ 8")

if __name__=="__main__":
    main()
