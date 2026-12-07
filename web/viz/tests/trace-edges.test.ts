import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { FinishReason } from "../src/gen/inference";
import { groupSteps } from "../src/trace/group";
import { parseTrace } from "../src/trace/parse";

function loadSteps(name: string) {
  const path = new URL(`../fixtures/edges/${name}.jsonl`, import.meta.url);
  const trace = parseTrace(readFileSync(path, "utf8"));
  return groupSteps(trace.events).map(({ events, stats }) => ({
    stats,
    payloads: events.flatMap(event => event.kind === "engine" ? [event.payload] : []),
  }));
}

test("rollback keeps the request waiting and preserves KV until decoding resumes", () => {
  const [before, rollback, backoff, retry] = loadSteps("rollback");
  expect(rollback.payloads.map(event => event.$case)).toEqual(["stats"]);
  expect(rollback.stats).toMatchObject({
    prefillTokens: 2, batchTokens: 3, waiting: 1, activeSlots: 1, kvUsed: before.stats?.kvUsed,
  });
  expect(backoff.stats).toMatchObject({ prefillTokens: 0, batchTokens: 1, waiting: 1 });
  expect(retry.payloads[0]).toMatchObject({ admitted: { requestId: "R2", slotId: 1 } });
  expect(retry.stats).toMatchObject({ prefillTokens: 2, waiting: 0 });
});

test("eviction drops the longer KV sequence without advancing the surviving slot", () => {
  const [, before, eviction, resume] = loadSteps("evict");
  expect(before.stats).toMatchObject({ activeSlots: 2, kvUsed: 7 });
  expect(eviction.payloads).toMatchObject([
    { finished: { requestId: "R1", reason: FinishReason.FINISH_REASON_ERROR, tokensGenerated: 2 } },
    { stats: { activeSlots: 1, prefillTokens: 0, batchTokens: 2, kvUsed: 2 } },
  ]);
  expect(resume.payloads[0]).toMatchObject({ token: { requestId: "R2", index: 1 } });
});

test("cancelling the only active slot leaves a terminal event after the last measured step", () => {
  const [started, cancelled] = loadSteps("cancel-in-slot");
  expect(started.stats).toMatchObject({ activeSlots: 1, kvUsed: 3 });
  expect(cancelled.payloads).toMatchObject([
    { finished: { requestId: "R1", reason: FinishReason.FINISH_REASON_CANCELLED, tokensGenerated: 1 } },
  ]);
  expect(cancelled.stats).toBeUndefined();
});

test("cancelling a queued request rejects it while the active request finishes", () => {
  const [started, next] = loadSteps("cancel-while-waiting");
  expect(started.stats).toMatchObject({ activeSlots: 1, freeSlots: 0, waiting: 1 });
  expect(next.payloads).toMatchObject([
    { rejected: { requestId: "R2", reason: "cancelled before admission" } },
    { token: { requestId: "R1", index: 1 } },
    { finished: { requestId: "R1", reason: FinishReason.FINISH_REASON_LENGTH } },
    { stats: { activeSlots: 0, freeSlots: 1, waiting: 0 } },
  ]);
});

test("an over-budget request is rejected before the first engine step", () => {
  const steps = loadSteps("reject-at-accept");
  expect(steps).toHaveLength(1);
  expect(steps[0].stats).toBeUndefined();
  expect(steps[0].payloads).toMatchObject([
    { rejected: { requestId: "R1", reason: "prompt 3 + max_tokens 512 exceeds per-sequence context 512" } },
  ]);
});

test("EOS on the first sample frees slot zero without emitting a token", () => {
  const [step] = loadSteps("eos-first-sample");
  expect(step.payloads).toMatchObject([
    { admitted: { requestId: "R1", slotId: 0 } },
    { finished: { requestId: "R1", reason: FinishReason.FINISH_REASON_EOS, tokensGenerated: 0 } },
    { stats: { step: 1, prefillTokens: 3, activeSlots: 0, freeSlots: 1, kvUsed: 0 } },
  ]);
});
