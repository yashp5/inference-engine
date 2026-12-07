import argparse
import json
import random
from math import isfinite
from pathlib import Path
from time import perf_counter_ns
from google.protobuf.json_format import MessageToDict
import logging, queue

import inference_pb2
from engine import Engine

logging.basicConfig(level=logging.INFO)

def admit(
    rid: str, prompt: str, max_tokens: int, temperature: float = 0.0
) -> inference_pb2.EngineRequest:
    return inference_pb2.EngineRequest(
        admit=inference_pb2.Admit(
            request_id=rid,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    )

def record() -> None:
    parser = argparse.ArgumentParser(description="Record an engine run as JSONL")
    _ = parser.add_argument("--policy", choices=["continuous", "static"], default="continuous")
    _ = parser.add_argument("-c", type=int, default=8, help="maximum outstanding requests")
    _ = parser.add_argument("-n",type=int, default=160, help="total requests to send")
    _ = parser.add_argument("--mix", default="16:0.8,256:0.2", help="token_limit:weight pairs")
    _ = parser.add_argument("-o", type=Path, required=True, help="output JSONL file")
    args = parser.parse_args()

    if args.c <= 0:
        parser.error("-c (concurrency) must be positive")
    if args.n < 0:
        parser.error("-n (request count) must be nonnegative")

    limits: list[int] = []
    weights: list[float] = []

    for entry in args.mix.split(","):
        try:
            token_text, weight_text = entry.split(":")
            limit = int(token_text)
            weight = float(weight_text)
        except ValueError:
            parser.error(f"invalid mix entry {entry!r}, expected token_limit:weight")

        if not 1 <= limit <= 2**31 - 1: # Admit.max_tokens is an int32
            parser.error("each token limit must fit in a positive int32")
        if not isfinite(weight) or weight <= 0:
            parser.error("each weight must be finite and positive")

        limits.append(limit)
        weights.append(weight)

    if not isfinite(sum(weights)):
        parser.error("the total mix weight must be finite")

    prompts = [
        "2+2=",
        "The capital of France is",
        "Explain how a queue works in one sentence.",
    ]
    rng = random.Random(1)
    sampled_limits = rng.choices(limits, weights=weights, k=args.n)
    workload = [
        admit(f"R{i+1}", prompts[i % len(prompts)],  limit) for i, limit in enumerate(sampled_limits)
    ]

    args.o.parent.mkdir(parents=True, exist_ok=True)
    with Engine(policy=args.policy, ignore_eos=True) as eng:
        with args.o.open("w", encoding="utf-8") as trace:
            def write_row(row):
                trace.write(json.dumps(row, ensure_ascii=False) + "\n")

            write_row({"header":{
                "version": 1,
                "source": "recorder-py",
                "policy": eng.policy,
                "nSlots": eng.n_slots,
                "perSeqCtx": eng.per_seq_ctx,
                "nBatch": eng.n_batch,
                "model": eng.model.desc(),
                "workload": f"{args.mix} c={args.c} n={args.n}",
            }})

            start_ns = perf_counter_ns()

            def emit(kind, payload):
                elapsed_us = (perf_counter_ns() - start_ns) // 1_000
                write_row({"tUs": str(elapsed_us), kind: payload})

            run_workload(eng, workload, args.c, emit)

def run_workload(eng, workload, concurrency, emit):
    if not workload:
        return

    inbox: queue.Queue[inference_pb2.EngineRequest | None] = queue.Queue()
    sent = 0
    completed = 0

    def submit(request):
        arrival = {
            "requestId": request.admit.request_id,
            "maxTokens": request.admit.max_tokens,
        }
        emit("gateway", {"arrived": arrival})
        inbox.put(request)

    for request in workload[:concurrency]:
        submit(request)
        sent += 1

    for event in eng.run(inbox):
        emit("engine", MessageToDict(event))

        if event.WhichOneof("payload") not in ("finished", "rejected"):
            continue

        completed += 1
        if sent < len(workload):
            submit(workload[sent])
            sent += 1

        if completed == len(workload):
            inbox.put(None)

if __name__ == "__main__":
    record()
