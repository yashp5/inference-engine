import { readFileSync, readdirSync } from "node:fs";
import { expect, test } from "vitest";
import { FinishReason } from "../src/gen/inference";
import { deriveRequestSpans } from "../src/model/derive";
import {
  assertStepInvariants,
  checkStepInvariants,
} from "../src/model/invariants";
import { applyStep } from "../src/model/reduce";
import { createInitialState, splitWaiting } from "../src/model/state";
import type { ReplayState } from "../src/model/state";
import { createTimeline } from "../src/model/timeline";
import { groupSteps } from "../src/trace/group";
import { parseTrace } from "../src/trace/parse";
import type { StepGroup } from "../src/trace/schema";

const fixtureDirectory = new URL("../fixtures/", import.meta.url);
const edgeDirectory = new URL("../fixtures/edges/", import.meta.url);
const catalogUrl = new URL("../public/traces/index.json", import.meta.url);
const catalog: { policy: string; file: string }[] = JSON.parse(
  readFileSync(catalogUrl, "utf8"),
);

const traceUrls = [
  // recorder-py traces plus go-*.jsonl recorded through the Go tap (-traceFile)
  ...readdirSync(fixtureDirectory)
    .filter(file => file.endsWith(".jsonl"))
    .map(file => new URL(file, fixtureDirectory)),
  ...readdirSync(edgeDirectory)
    .filter(file => file.endsWith(".jsonl"))
    .map(file => new URL(file, edgeDirectory)),
  ...catalog.map(entry => new URL(entry.file, catalogUrl)),
];

function load(url: URL): { groups: StepGroup[]; nSlots: number } {
  const { header, events } = parseTrace(readFileSync(url, "utf8"));
  return { groups: groupSteps(events), nSlots: header.nSlots };
}

function replayAll(groups: StepGroup[], nSlots: number): ReplayState[] {
  const states = [createInitialState(nSlots)];
  for (const group of groups) states.push(applyStep(states.at(-1)!, group));
  return states;
}

test.each(traceUrls.map(url => [url] as const))(
  "replays every step and preserves its stats: %s",
  url => {
    const { groups, nSlots } = load(url);
    const states = replayAll(groups, nSlots);
    groups.forEach((group, i) => {
      assertStepInvariants(states[i], states[i + 1], group);
      // The engine's queue is a FIFO prefix of the arrived requests.
      if (group.stats) {
        expect(splitWaiting(states[i + 1]).queued).toHaveLength(
          group.stats.waiting,
        );
      }
    });
  },
);

test("invariants report a corrupted step instead of passing it", () => {
  const { groups, nSlots } = load(new URL("rollback.jsonl", edgeDirectory));
  const prev = createInitialState(nSlots);
  const group = structuredClone(groups[0]);
  group.stats!.kvUsed += 1;
  const errors = checkStepInvariants(prev, applyStep(prev, group), group);
  expect(errors).toEqual([expect.stringContaining("kvUsed")]);
});

/** Deterministic sample: checkpoint edges plus pseudo-random steps. */
function sampleSteps(length: number, count = 200): number[] {
  const picks = new Set([0, 1, 49, 50, 51, 99, 100, length - 1, length]);
  let seed = 12345;
  while (picks.size < Math.min(count, length + 1)) {
    seed = (seed * 1103515245 + 12345) % 2 ** 31;
    picks.add(seed % (length + 1));
  }
  return [...picks].filter(n => n >= 0 && n <= length).sort((a, b) => a - b);
}

test.each(catalog.map(entry => [entry] as const))(
  "seeking through the %s public trace matches sequential replay",
  entry => {
    const { groups, nSlots } = load(new URL(entry.file, catalogUrl));
    const states = replayAll(groups, nSlots);
    const timeline = createTimeline(groups, nSlots);
    for (const n of sampleSteps(groups.length)) {
      expect(timeline.seek(n)).toEqual(states[n]);
    }
  },
);

test.each(catalog.map(entry => [entry] as const))(
  "request spans agree with the replayed completions: %s",
  entry => {
    const { groups, nSlots } = load(new URL(entry.file, catalogUrl));
    const final = replayAll(groups, nSlots).at(-1)!;
    const spans = new Map(
      deriveRequestSpans(groups).map(span => [span.requestId, span]),
    );

    expect(final.completed.length).toBeGreaterThan(0);
    for (const done of final.completed) {
      const span = spans.get(done.requestId);
      expect(span).toMatchObject({
        slotId: done.slotId,
        admitStep: done.admittedAtStep,
        finishStep: done.finishedAtStep,
        reason: done.reason,
      });
      if (done.reason !== FinishReason.FINISH_REASON_EOS || done.tokensGenerated > 0) {
        expect(span!.ttftUs).toBeGreaterThan(0);
      }
    }
  },
);
