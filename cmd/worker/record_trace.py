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

# Original text, used only as prompt material. Prompts are token slices of it,
# so prompt length is set by --prompt-mix rather than by hand-written prompts.
PASSAGE = """\
Every evening the sorting office at the edge of the harbour town filled with \
the sound of paper. Letters arrived in sacks from the ferry, from the hill \
villages and from the long road that ran north along the cliffs. The sorters \
worked at a wall of pigeonholes, one for each street, and the rule they lived \
by was simple: nothing waits for a whole sack to be finished. As soon as a \
letter was read, it went into its hole, and as soon as a hole was full, a \
carrier took it out into the dark. The old postmaster liked to say that a \
sack is not a unit of work, only a unit of delivery, and that the town did \
not care how the letters had travelled, only how long each one had waited. \
Before he came, the office had worked the other way. A carrier would wait \
until every letter in a sack had been sorted, then all of them would leave \
together, and the fastest walker would stand at the door with nothing to do \
while the slowest finished the hill route. On quiet nights it hardly \
mattered. On market days, when the ferry brought three sacks at once, the \
queue at the counter reached the street, and people learned to post their \
letters a day early. The postmaster changed one thing. He let any carrier \
who came back early take the next bundle at once, whatever sack it had come \
from. The walkers stopped waiting for each other. The pigeonholes emptied \
faster than they filled, and the queue at the counter shrank to a handful \
of people even on the busiest days. Nobody walked any faster than before. \
The gain came entirely from never letting a free pair of hands stand idle \
while there was still work on the table. There were limits. The bag a \
carrier could hold was only so large, so a long route with many parcels \
took up most of a bag, and a carrier with a heavy load could not also take \
a stack of small letters. When the bags ran out, a new bundle had to wait \
at the head of the queue until someone returned. The sorters learned to \
watch the wall of bags as closely as the wall of pigeonholes, because an \
empty peg meant a free carrier and a full peg meant a letter that would \
wait. Years later, when the office was rebuilt with machines, the engineers \
asked the postmaster what the machines should optimise. He told them to \
count the minutes each letter spent waiting, and to ignore everything else.
"""


def parse_mix(parser: argparse.ArgumentParser, flag: str, text: str) -> tuple[list[int], list[float]]:
    """Parse value:weight pairs such as 16:0.8,256:0.2."""
    values: list[int] = []
    weights: list[float] = []
    for entry in text.split(","):
        try:
            value_text, weight_text = entry.split(":")
            value = int(value_text)
            weight = float(weight_text)
        except ValueError:
            parser.error(f"invalid {flag} entry {entry!r}, expected value:weight")
        if not 1 <= value <= 2**31 - 1:  # Admit.max_tokens is an int32
            parser.error(f"each {flag} value must fit in a positive int32")
        if not isfinite(weight) or weight <= 0:
            parser.error(f"each {flag} weight must be finite and positive")
        values.append(value)
        weights.append(weight)
    if not isfinite(sum(weights)):
        parser.error(f"the total {flag} weight must be finite")
    return values, weights


def make_prompt(eng: Engine, passage: list[int], length: int, max_tokens: int, rng: random.Random) -> str:
    """A slice of the passage that tokenizes (with BOS) to about `length`
    tokens and still fits the engine's per-sequence context with max_tokens,
    so _accept never rejects it."""
    budget = min(length, eng.per_seq_ctx - max_tokens, eng.n_batch, len(passage))
    if budget < 1:
        raise ValueError(f"no room for a prompt beside max_tokens={max_tokens}")
    start = rng.randrange(len(passage) - budget + 1)
    n = budget
    while True:
        text = b"".join(eng.piece(t) for t in passage[start : start + n]).decode("utf-8", errors="ignore")
        if n <= 1 or len(eng.tokenize(text)) + max_tokens <= eng.per_seq_ctx:
            return text
        n -= 1  # retokenizing can add a token or two (BOS, merges)


def record() -> None:
    parser = argparse.ArgumentParser(description="Record an engine run as JSONL")
    _ = parser.add_argument("--policy", choices=["continuous", "static"], default="continuous")
    _ = parser.add_argument("-c", type=int, default=8, help="maximum outstanding requests")
    _ = parser.add_argument("-n",type=int, default=160, help="total requests to send")
    _ = parser.add_argument("--mix", default="16:0.8,256:0.2", help="max_tokens:weight pairs")
    _ = parser.add_argument(
        "--prompt-mix",
        default="8:0.35,64:0.3,160:0.2,240:0.15",
        help="prompt_tokens:weight pairs; each prompt is a slice of PASSAGE that long",
    )
    _ = parser.add_argument("-o", type=Path, required=True, help="output JSONL file")
    args = parser.parse_args()

    if args.c <= 0:
        parser.error("-c (concurrency) must be positive")
    if args.n < 0:
        parser.error("-n (request count) must be nonnegative")

    limits, weights = parse_mix(parser, "--mix", args.mix)
    prompt_lengths, prompt_weights = parse_mix(parser, "--prompt-mix", args.prompt_mix)

    rng = random.Random(1)
    sampled_limits = rng.choices(limits, weights=weights, k=args.n)
    sampled_lengths = rng.choices(prompt_lengths, weights=prompt_weights, k=args.n)

    args.o.parent.mkdir(parents=True, exist_ok=True)
    with Engine(policy=args.policy, ignore_eos=True) as eng:
        passage = eng.tokenize(PASSAGE, add_bos=False)
        workload = [
            admit(f"R{i + 1}", make_prompt(eng, passage, length, limit, rng), limit)
            for i, (length, limit) in enumerate(zip(sampled_lengths, sampled_limits))
        ]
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
                "workload": f"max_tokens {args.mix} · prompt tokens {args.prompt_mix} · c={args.c} n={args.n}",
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
