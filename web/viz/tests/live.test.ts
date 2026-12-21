import { LIVE_SPEED } from "../src/view/LiveViewer";
import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import { liveReplay, rowsBetween } from "../src/dev/liveReplay";
import type { LiveReplay } from "../src/dev/liveReplay";
import { kvLength } from "../src/model/state";
import type { ReplayState } from "../src/model/state";
import { createPlayback } from "../src/playback/store";
import { resumeAfterIdle, syncToClock } from "../src/playback/sync";
import { IDLE_CAP_US, LiveTrace, liveUrl } from "../src/sources/live";
import { buildTrace } from "../src/trace/load";
import { parseTrace, parseTraceLine } from "../src/trace/parse";

function text(name: string): string {
  return readFileSync(new URL(`../public/traces/${name}.jsonl`, import.meta.url), "utf8");
}
const continuousText = text("continuous-mixed-c8");
const staticText = text("static-mixed-c8");
const continuous = liveReplay(continuousText);
const statik = liveReplay(staticText);

const headerLine = (replay: LiveReplay) => JSON.stringify({ header: replay.header });
/** The replay's data lines, as the dev server sends them in its first loop. */
const lines = (replay: LiveReplay) => rowsBetween(replay, -1, replay.durationUs);

function feed(live: LiveTrace, rows: readonly string[]) {
  for (const row of rows) live.ingest(row);
}

/** What a slot holds, as the engine sees it. */
function slots(state: ReplayState) {
  return state.slots.map((s) => s && { requestId: s.requestId, kv: kvLength(s), generated: s.generatedTokens });
}

function violations(live: LiveTrace): string[] {
  return [...(live.snapshot()?.timeline.violations.values() ?? [])].flat();
}

describe("dev replay", () => {
  test.each([
    ["continuous", continuous],
    ["static", statik],
  ])("adds snapshots the replay itself agrees with (%s)", (_, replay) => {
    // A recorded trace with the M1 fields added still has no violations,
    // now including the per-slot and queue checks.
    const enriched = [headerLine(replay), ...lines(replay)].join("\n");
    const trace = buildTrace(enriched);
    expect([...trace.timeline.violations.values()].flat()).toEqual([]);
    const withSlots = parseTrace(enriched).events.filter(
      (e) => e.kind === "engine" && e.payload.$case === "stats" && e.payload.stats.slots.length > 0,
    );
    expect(withSlots.length).toBeGreaterThan(100);
  });

  test("a loop renames request ids and keeps the clock rising", () => {
    const period = continuous.durationUs + 500_000;
    const second = rowsBetween(continuous, period, period + 2_000_000);
    expect(second.length).toBeGreaterThan(0);
    expect(second.join()).toMatch(/"requestId":"[^"]+\.1"/);
    const times = second.map((l) => Number(JSON.parse(l).tUs));
    expect(Math.min(...times)).toBeGreaterThan(period);
  });
});

describe("live trace", () => {
  const full = buildTrace(continuousText);
  const finalState = full.timeline.seek(full.timeline.length);

  test("joined at the start, it ends where the recording does", () => {
    const live = new LiveTrace("t");
    feed(live, [headerLine(continuous), ...lines(continuous)]);
    expect(violations(live)).toEqual([]);
    const trace = live.snapshot()!;
    const state = trace.timeline.seek(trace.timeline.length);
    expect(slots(state)).toEqual(slots(finalState));
    // the first step is the resync: the recording's first step is skipped
    expect(trace.timeline.length).toBe(full.timeline.length);
    expect(live.isSynced).toBe(true);
  });

  test("joined mid-session, it starts from the next snapshot", () => {
    const all = lines(continuous);
    const live = new LiveTrace("t");
    feed(live, [headerLine(continuous), ...all.slice(5000)]);
    expect(violations(live)).toEqual([]);
    const trace = live.snapshot()!;
    expect(trace.timeline.length).toBeLessThan(full.timeline.length);
    expect(slots(trace.timeline.seek(trace.timeline.length))).toEqual(slots(finalState));
    // the first state already has requests in slots, picked up from the snapshot
    expect(trace.timeline.seek(1).slots.some(Boolean)).toBe(true);
    // and every one of them has a span for the history strip
    const active = trace.timeline.seek(1).slots.flatMap((s) => (s ? [s.requestId] : []));
    for (const id of active) expect(trace.spans.some((s) => s.requestId === id && s.admitStep === 0)).toBe(true);
  });

  test("nothing shows before the header and the first snapshot", () => {
    const live = new LiveTrace("t");
    feed(live, lines(continuous).slice(0, 50));
    expect(live.snapshot()).toBeUndefined();
    live.ingest(headerLine(continuous));
    expect(live.snapshot()).toBeUndefined();
  });

  test("a gap drops the partial step and resyncs from the next snapshot", () => {
    const all = lines(continuous);
    const live = new LiveTrace("t");
    feed(live, [headerLine(continuous), ...all.slice(0, 3000)]);
    const before = live.steps;
    live.ingest(JSON.stringify({ gap: { dropped: "40" } }));
    feed(live, all.slice(3040));
    expect(live.dropped).toBe(40);
    expect(live.resyncs).toBe(1);
    expect(violations(live)).toEqual([]);
    const trace = live.snapshot()!;
    expect(trace.timeline.length).toBeGreaterThan(before);
    expect(slots(trace.timeline.seek(trace.timeline.length))).toEqual(slots(finalState));
    // requests that finished unseen during the gap leave their slot without a completion
    const resync = trace.timeline.group(before);
    expect(resync?.resync).toBe(true);
  });

  test("the same header again (a reconnect) resyncs; a different one starts over", () => {
    const all = lines(continuous);
    const live = new LiveTrace("t");
    feed(live, [headerLine(continuous), ...all.slice(0, 2000)]);
    const steps = live.steps;
    feed(live, [headerLine(continuous), ...all.slice(2500, 3000)]);
    expect(live.steps).toBeGreaterThan(steps);
    expect(live.epoch).toBe(0);
    expect(violations(live)).toEqual([]);

    feed(live, [headerLine(statik), ...lines(statik).slice(0, 500)]);
    expect(live.epoch).toBe(1);
    expect(live.snapshot()!.header.policy).toBe("static");
    expect(live.snapshot()!.file).toBe("live:t#1");
  });

  test("snapshots are new objects only after a change", () => {
    const live = new LiveTrace("t");
    feed(live, [headerLine(continuous), ...lines(continuous).slice(0, 500)]);
    const a = live.snapshot();
    expect(live.snapshot()).toBe(a);
    feed(live, lines(continuous).slice(500, 600));
    expect(live.snapshot()).not.toBe(a);
  });

  test("trimming keeps the newest steps, their state and their times", () => {
    const live = new LiveTrace("t", { maxSteps: 400 });
    const untrimmed = new LiveTrace("t");
    feed(live, [headerLine(continuous), ...lines(continuous)]);
    feed(untrimmed, [headerLine(continuous), ...lines(continuous)]);
    expect(violations(live)).toEqual([]);
    const trace = live.snapshot()!;
    expect(trace.timeline.length).toBeLessThanOrEqual(400);
    expect(live.epoch).toBeGreaterThan(0);
    expect(slots(trace.timeline.seek(trace.timeline.length))).toEqual(slots(finalState));
    // trace time is untouched, so a time-based playhead stays put
    expect(trace.clock.end).toEqual(untrimmed.snapshot()!.clock.end.slice(-trace.clock.end.length));
    // every request in a slot at the new first step has a span from it
    for (const s of trace.timeline.seek(0).slots) {
      if (s) expect(trace.spans.some((span) => span.requestId === s.requestId && span.admitStep === 0)).toBe(true);
    }
  });

  test("idle stretches are cut to IDLE_CAP_US", () => {
    const live = new LiveTrace("t");
    const row = (tUs: number, step: number) =>
      JSON.stringify({ tUs: String(tUs), engine: { stats: { step: String(step), freeSlots: 8 } } });
    feed(live, [headerLine(continuous), row(5_000_000, 1), row(5_050_000, 2), row(65_000_000, 3)]);
    expect(live.snapshot()!.clock.end).toEqual([0, 50_000, 50_000 + IDLE_CAP_US]);
  });

  test("liveUrl builds the tap's endpoint", () => {
    expect(liveUrl("http://localhost:8080", "tiny llama")).toBe(
      "http://localhost:8080/v1/engine/trace?model=tiny+llama",
    );
    expect(liveUrl("http://localhost:5173/?gapEvery=3", "m")).toBe(
      "http://localhost:5173/v1/engine/trace?gapEvery=3&model=m",
    );
  });
});

describe("parsing live rows", () => {
  test("gap rows parse, but not inside a recorded trace", () => {
    expect(parseTraceLine('{"gap":{"dropped":"12"}}')).toEqual({ kind: "gap", dropped: 12 });
    const header = continuousText.split("\n")[0];
    expect(() => parseTrace(`${header}\n{"gap":{"dropped":"1"}}`)).toThrow(/gaps/);
  });

  test("malformed snapshots are rejected", () => {
    const stats = (body: object) => JSON.stringify({ engine: { stats: body } });
    expect(() => parseTraceLine(stats({ slots: [{ slotId: 1 }] }))).toThrow(/requestId/);
    expect(() => parseTraceLine(stats({ slots: [{ requestId: "a", nPast: "x" }] }))).toThrow(/nPast/);
    expect(() => parseTraceLine(stats({ waitingIds: [3] }))).toThrow(/waitingIds/);
    expect(() =>
      parseTraceLine(JSON.stringify({ engine: { kvPressure: { requestId: "a", kind: "NOPE" } } })),
    ).toThrow(/kind/);
  });
});

describe("live playback", () => {
  test("playing to the end holds there, still playing, until more arrives", () => {
    const master = createPlayback(100, 1_000_000, { live: true });
    master.seek(90);
    master.play();
    master.advance(1);
    expect(master.getSnapshot()).toMatchObject({ position: 100, playing: true });
    master.setLength(200);
    master.advance(0.00005);
    expect(master.getSnapshot().position).toBeCloseTo(150);
  });

  test("a synced view grows with its clock", () => {
    const clock = { start: [0], end: [10] };
    const master = createPlayback(10, 1, { live: true });
    const steps = syncToClock(master, clock);
    master.seek(10);
    expect(steps.getSnapshot()).toMatchObject({ position: 1, length: 1 });
    clock.start.push(10);
    clock.end.push(20);
    master.setLength(20);
    expect(steps.getSnapshot().length).toBe(2);
    master.seek(20);
    expect(steps.getSnapshot().position).toBe(2);
  });
});

test("live playback at LIVE_SPEED keeps up with a busy engine; 0.1x falls behind", () => {
  const run = (speed: number) => {
    const playback = createPlayback(0, speed * 1_000_000, { live: true });
    playback.play();
    // a busy engine: trace time grows as fast as the wall clock, 50 ms a frame
    for (let t = 1; t <= 200; t += 1) {
      playback.setLength(t * 50_000);
      playback.advance(0.05);
    }
    const { position, length } = playback.getSnapshot();
    return length - position;
  };
  expect(run(LIVE_SPEED)).toBe(0);
  expect(run(0.1)).toBeGreaterThan(8_000_000); // 10 s of load, 9 s behind
});

test("a live view waiting through an idle stretch resumes at the first new step", () => {
  // steps end at 1.00 s and 1.05 s; then 1 s idle (capped), and a step that
  // ran from 2.04 s to 2.05 s when the benchmark started
  const clock = { start: [0.95e6, 1.0e6, 2.04e6], end: [1.0e6, 1.05e6, 2.05e6] };
  expect(resumeAfterIdle(clock, 1.05e6, true)).toBe(2.04e6);
  // scrolled back, or paused: leave the playhead where the user put it
  expect(resumeAfterIdle(clock, 1.05e6, false)).toBeUndefined();
  // mid-step with nothing skipped: no jump
  expect(resumeAfterIdle(clock, 2.045e6, true)).toBeUndefined();
});
