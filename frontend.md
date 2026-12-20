# Frontend plan: Continuous Batching Visualizer (`web/viz/`)

## Context

The design doc ([Continuous Batching Visualizer: Design](https://claude.ai/artifact/4bRuoBXcfLpQP2KtL1AQHk)) specifies a replay viewer for engine sessions. It shows slots, the KV cache, the queue and a history strip, and compares static with continuous batching. Its Milestone 1 (Go trace tap, `SlotState`, `waiting_ids`, trace header) is **not built**: today the only event source is `Engine.run()` in `cmd/worker/engine.py`.

Decisions made for this plan:
- **Data source:** an interim Python recorder writes JSONL in the final trace format now. The viewer infers what today's events lack, and M1 fields override those guesses when they land, with no viewer rewrite.
- **Order:** learning site first. After the replay and KV views come the history strip, the static-vs-continuous comparison, then the simulator and a public deploy. Live mode is last.

Stack, per the design doc: Vite, React and TypeScript; ts-proto types; a pure reducer; Canvas 2D for the grid and history; DOM plus Framer Motion for cards. Toolchain present: Node 24, pnpm 9.15, protoc, buf 1.50.

---

## 1. Trace contract (what the viewer reads)

One JSON object per line, in protojson style. M1 should later define this as `message TraceEvent` in `proto/inference.proto`. Until then, `src/trace/schema.ts` hand-types the wrapper and imports `EngineEvent` from ts-proto output.

```jsonl
{"header":{"version":1,"source":"recorder-py","policy":"continuous","nSlots":8,"perSeqCtx":512,"nBatch":512,"model":"tinyllama-1.1b","workload":"16:0.8,256:0.2 c=8 n=160"}}
{"tUs":"1200","gateway":{"arrived":{"requestId":"r7","maxTokens":16}}}
{"tUs":"5400","engine":{"admitted":{"requestId":"r7","slotId":2}}}
{"tUs":"5400","engine":{"stats":{"step":"41","activeSlots":8,"batchTokens":30,"prefillTokens":23,"stepTimeUs":48000,"kvUsed":1203}}}
{"gap":{"dropped":"12"}}            // live only (F7)
```

Every parser must handle these protojson quirks. ts-proto's generated `fromJSON` already does, so use it rather than reading raw JSON:
- Keys are camelCase (`requestId`), int64 values arrive as strings (`step`, `tUs`), and enums arrive as names (`"FINISH_REASON_EOS"`).
- **Zero values are omitted.** A missing `slotId` means slot 0, and a missing `prefillTokens` means 0. This is the most likely first bug.

## 2. Reducer semantics (must mirror `engine.py` `Engine.run`, lines 159–309)

**Step grouping.** A step is every event after `StepStats(N-1)` up to and including `StepStats(N)`. Inside a group the order is fixed:
1. Phase-0 events: `Rejected` from `_accept` or a cancel, and `Finished(CANCELLED)`.
2. At most one `Admitted`.
3. `Token` or `Finished(EOS|LENGTH)` for each sampled slot.
4. `StepStats`.

Trailing events with no `StepStats` (an idle engine, or the end of the trace) form an open step. Static fill-wait loops emit no steps.

**Apply a whole step, not one event at a time.** `applyStep(state, group)` needs the group's `StepStats` while handling `Admitted`, because `stats.prefillTokens` is the admitted request's prompt length. Exactly one admission per step makes that unambiguous.

| Event | State change |
|---|---|
| `Admitted` | The slot takes the request. `prompt = admitted.promptTokens ?? stats.prefillTokens`. `nPast = prompt` |
| `Token` | `generated++`, append the text. `nPast = prompt + generated - 1` (closed form; the last sampled token is not in KV yet) |
| `Finished` | Record the completion (reason, tokens, admit and finish steps, TTFT). Flash, then clear the slot. EOS on the first sample means 0 tokens and no `Token` event |
| `Rejected` | The card leaves with an error (from the queue if it was waiting) |
| `StepStats` | Close the step and check invariants |

**Inferences for today's data.** An explicit M1 field always wins.

| Need | Inferred from today's events | M1 field that replaces it |
|---|---|---|
| Prompt length | `stats.prefillTokens` in the admission step | `Admitted.promptTokens` |
| KV rollback | `prefillTokens > 0` and no `Admitted` in the step | `KvPressure{kind: rollback}` |
| Eviction | `Finished(ERROR)` followed by `StepStats` in a step with no `Token` events | `KvPressure{kind: evict}` |
| Waiting order | Replay only: the next `stats.waiting` request IDs in future admission order (the queue is FIFO) | `StepStats.waitingIds` |
| Static open/sealed | Hidden until M1 | `StepStats.batchOpen` |
| Wall clock | `tUs` from the recorder; otherwise cumulative `stepTimeUs` | `tUs` |
| `nSlots` | `activeSlots + freeSlots` | `header.nSlots` |

**Invariants at every `StepStats`.** These are the main test oracle; mirror `cmd/worker/tests/test_engine.py`.
- `count(active) == activeSlots`, `nSlots - active == freeSlots`, and `Σ nPast(active) == kvUsed`.
- `batchTokens - prefillTokens == slots active at step start`.
- `Token.index == generated before it`, and `Finished.tokensGenerated == count(Token)` for that request.
- `prefillTokens > 0` if and only if the step contains an `Admitted` or a rollback.

## 3. Project layout

```
web/viz/
  package.json  vite.config.ts (+vitest)  tsconfig.json  index.html
  public/traces/      index.json, continuous-mixed-c8.jsonl, static-mixed-c8.jsonl
  fixtures/           small recorded traces + hand-written edge cases (for tests)
  src/
    gen/inference.ts  ts-proto output, committed (the repo already commits gen/ and *_pb2.py)
    trace/    schema.ts  parse.ts (line → TraceEvent)  load.ts (fetch + split)  group.ts (→ StepGroup[])
    model/    state.ts  reduce.ts (applyStep)  infer.ts  invariants.ts  timeline.ts (seek)  derive.ts  colors.ts
    playback/ clock.ts (rAF playhead)  store.ts (useSyncExternalStore)
    view/     App  Header  StepAnatomy  QueueColumn  SlotGrid (+drawGrid.ts)  SlotLabels  KvMeter
              CompletedList  History (+drawHistory.ts)  Lens  Compare
    sim/      (F6) engine.ts  workload.ts  cost.ts  rng.ts
    sources/  replay.ts  (F7) live.ts
```

**Gotcha:** the root `.gitignore` has a bare `lib/` (and `dist/`, `build/`). It matches at any depth, so never name a source folder `lib`.

**Rendering rule.** Every visual is a pure function of `(stepIndex, fraction ∈ [0,1))`. Nothing animates from its own state, so scrub, seek and speed changes can never desync.
- Canvases redraw in the rAF loop by reading the store directly.
- React re-renders the DOM panels only when the integer step changes.
- Framer Motion handles card moves via `layoutId={requestId}`. Disable it while scrubbing, at high speed, and under `prefers-reduced-motion`.

---

## 4. Milestones

Each milestone is usable on its own. Doc milestone numbers are in brackets.

### F0. Scaffold, types, interim recorder
- `pnpm create vite web/viz --template react-ts`, then add vitest, `ts-proto` (dev), and `framer-motion`.
- Makefile: add a `generate-ts` target that follows the pattern of the existing `generate` target. Also add `viz-dev`, `viz-build` and `viz-test`. The `generate-ts` command:
  `protoc --plugin=protoc-gen-ts_proto=web/viz/node_modules/.bin/protoc-gen-ts_proto --ts_proto_out=web/viz/src/gen --ts_proto_opt=outputEncodeMethods=false,outputClientImpl=false,forceLong=number,oneof=unions --proto_path=proto proto/inference.proto`
- **Recorder** `cmd/worker/record_trace.py`, modelled on `cmd/worker/drive.py`:
  - Drives `Engine(policy=…, ignore_eos=True)` in-process with a closed loop: start `c` admits, and on each `Finished` or `Rejected` put the next one, until `n`. Then put `None`.
  - Workload `max_tokens` mix uses the same syntax as `BENCH_MIX` (`16:0.8,256:0.2`), plus a few prompts of varied length.
  - Writes the header line, then a `gateway.arrived` line with `tUs` for each admit it enqueues. This gives real TTFT from arrival.
  - Writes `{"tUs", "engine": MessageToDict(ev)}` per event. Python's defaults (camelCase, int64 as strings, omitted zeros) match Go protojson, so one parser serves both.
- Record `continuous` and `static` runs at c=8, n=160, plus a small n=12 run of each for `fixtures/`.
- Hand-write edge fixtures: rollback, evict, cancel in slot, cancel while waiting, reject at accept, and EOS on the first sample.
- **Done when** `make generate-ts` produces `src/gen/inference.ts` and both traces load in a vitest test.

### F1. Parse, reducer, timeline (no UI)
- `parse.ts` uses the generated `EngineEvent.fromJSON`. `group.ts` builds `StepGroup[]`, and `reduce.ts`, `infer.ts` and `invariants.ts` implement §2.
- `timeline.ts` keeps the event array, a step index, and a `structuredClone` checkpoint every 50 steps. `seek(n)` takes the nearest checkpoint and applies at most 49 steps. A 160-request trace is about 1.5k steps and about 12k lines, so everything fits in memory.
- `derive.ts` makes one pass to build per-request spans `{slot, admitStep, finishStep, reason, ttft}` for history and metrics.
- **Done when** the invariants hold on every step of both recorded traces and all edge fixtures. A property test must also pass: `seek(n)` deep-equals applying steps 0..n, for random `n`.

### F2. Replay viewer, slots only [M2]
- Layout follows the doc's mock-up: header (play, pause, step, speed, scrub, policy), queue column on the left, slot rows in the centre (plain bars for now), and the completed list on the right.
- Assign colours in `colors.ts`. Each new request takes the first palette hue that no active or waiting request is using, and keeps it. With 8 slots and a palette of 10 or more hues, neighbours never collide.
- Queue cards come from the waiting list (§2 lookahead today) and slide up when the head is admitted. A `layoutId` move carries the card to the slot's DOM label.
- **Done when** you can single-step a recorded run and see each admission, finish and slot reuse, including "one admission per step".

### F3. KV cache and step anatomy [M3]
- In `drawGrid.ts`, each row is `perSeqCtx` cells long: prompt `[0,P)` solid, generated `[P,nPast)` tinted, the rest a grey grid with a tick every 64 cells. Handle `devicePixelRatio` and `ResizeObserver`.
- Draw these per-step effects as functions of `fraction`:
  - The prefill sweeps left to right across the prompt.
  - The decode outline sits on the newest cell of every active row.
  - A finish flashes by reason (EOS good, length neutral, cancelled grey, error critical), then the cells fade.
- Also add the hover `Lens` (8–10 px cells around the cursor), `KvMeter` (`kvUsed / (nSlots × perSeqCtx)`), and `StepAnatomy` (prefill + decode = `batchTokens`, beside `stepTimeUs`).
- KV pressure: on rollback the card bounces back to the queue head with a red outline; on eviction the row flashes red.
- **Done when** the rollback and evict fixtures animate correctly.
  - Caveat: the doc's "small `--engine-per-seq-ctx`" may never trigger `rc == 1`. `_accept` already enforces `prompt + max_tokens ≤ per_seq_ctx` and `n_ctx = n_slots × per_seq_ctx`, so the fixture is the reliable test. Flag this to the backend side.

### F4. History timeline [M4]
- In `drawHistory.ts`, draw slots × steps lanes with one bar per request span in its hue.
- Below them go `batchTokens` bars (prefill spikes) and a `stepTimeUs` line on the same canvas, so uPlot isn't needed.
- The playhead line scrolls with play, and a click seeks. Add a step/wall-clock toggle that defaults to steps.
- **Done when** the static trace shows visible holes and the continuous trace shows bars packed edge to edge.

### F5. Static vs continuous comparison [M5]
- `Compare` renders two full viewers side by side, synced by **wall clock** (`tUs`). Step counts differ between policies, and the time sync shows continuous finishing first.
- Metrics panel per trace:
  - Slot utilization: time-weighted mean of `activeSlots / nSlots`, weighted by step duration to match the bench's 100 ms sampling.
  - TTFT p50/p99, measured from `gateway.arrived` to the first `Token`.
- **Done when** the recorded c=8 mixed runs land near the bench figures from `bench/results/`. Expect the same direction and order of magnitude, not an exact match, because the recorder skips Go/HTTP.

  | Metric | Static | Continuous |
  |---|---|---|
  | Slot utilization (`stats.csv`) | 34.7% | 89.6% |
  | TTFT p50 (`runs.csv`) | 2,449 ms | 71 ms |

### F6. Simulator and public site [M7]
- `sim/engine.ts` ports the `Engine.run` step loop:
  - FIFO waiting list, free-slot deque, one admission per step with the `n_batch` guard.
  - Static fill-wait (20 ms) and seal rules.
  - Finish by length (ignore-EOS), with optional EOS probability, and a seeded PRNG.
- It emits the same `TraceEvent` objects, so the viewer cannot tell the source apart.
- Cost model: `stepTimeUs ≈ a + b·decodeRows + c·prefillTokens`. A least-squares fit on the recorded `StepStats` writes `sim/cost.json` from a node script.
- Deploy: `vite build` with `base: '/inference-engine/'` to GitHub Pages, bundling `public/traces/`. Simulated runs carry a visible "Simulated" badge.
- **Done when** simulator runs pass every invariant and are deterministic per seed. On the same workload, the simulator must also match the recorded traces' step count, utilization and TTFT p50 within about 15%.

### F7. Live mode [M6]
Needs M1's Go tap and `GET /v1/engine/trace?model=` (SSE), plus the `-traceCORSOrigin` flag.
- `sources/live.ts` reads an `EventSource`, runs each `data:` line through the same `parse.ts`, and appends to the timeline, which must support append.
- Play from a buffer at a chosen speed (default 0.1×), with a lag indicator and "jump to live".
- On a `gap` event, drop the open step and reset the state from the next `StepStats.slots` (`SlotState`) snapshot.
- Token text is absent unless the server runs with `-traceText`, so render cleanly without it.
- Select a source with URL params: `?trace=<file>` or `?live=<origin>&model=<name>`.

**Frontend: done.** `Timeline.append`, incremental spans, clock and hues, `LiveTrace` (resync groups, idle stretches capped at 1 s, trimmed past 30k steps), a live `Playback` on trace time, and `LiveViewer` (a minute-wide history window). For development, the Vite dev server serves `/v1/engine/trace?model=<recorded trace>` from `public/traces/`, with snapshot fields added and an optional `&gapEvery=<s>`: open `?live=http://localhost:5173&model=continuous-mixed-c8`.

**What the viewer expects from the backend** (proto fields are already in `inference.proto`):
- Each SSE `data:` line is one `TraceEvent` in protojson, as in §1. Every new connection starts with a `header`, including EventSource reconnects. A changed header starts the view over; the same header resyncs.
- Every `StepStats` carries `slots` (active slots only: `slotId`, `requestId`, `nPast`, `promptTokens`, `tokensGenerated`) and `waitingIds` (head first). A viewer that joins late, or after a `gap`, starts from the next one. `nPast` must equal `promptTokens + tokensGenerated - 1`, and the per-step invariants now check it.
- `Admitted.promptTokens` and `KvPressure{kind, requestId, slotId}` events, where the engine knows them. Inference covers their absence.
- `t_us` is monotonic microseconds from any origin; the viewer counts from the first event. `gateway.arrived` events give TTFT.
- The worker sends `EngineInfo` once per Engine stream, so the tap can write the header.
- A slow subscriber gets `{"gap":{"dropped":"N"}}` instead of blocking. CORS follows `-traceCORSOrigin`.

---

## 5. Verification

- `make generate-ts` gives a clean diff after a proto change. `make viz-test` (vitest) covers:
  - Parse quirks: omitted `slotId: 0`, int64 strings, enum names.
  - Invariants on all recorded and hand-written fixtures.
  - `seek` equivalence.
  - Simulator determinism and invariants.
- Record fresh traces:
  - `cd cmd/worker && venv/bin/python record_trace.py --policy continuous -c 8 -n 160 -o ../../web/viz/public/traces/continuous-mixed-c8.jsonl` (and the same with `--policy static`).
  - Then `make viz-dev` and step through the run in the browser.
- Visual checks per milestone are the "Done when" lines above. F5's numbers are checked against the table in F5.
- When M1 lands, re-record with the Go tap (`-traceFile` during `bench/loadtest`). The same tests must pass, and the inference paths become no-ops because explicit fields win.
