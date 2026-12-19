import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import type { StepStats } from "../src/gen/inference";
import { quantile, slotUtilization } from "../src/model/metrics";
import {
  createTimePlayback,
  nextStepEnd,
  positionAt,
  stepsEndedBy,
  syncToClock,
  timeAt,
} from "../src/playback/sync";
import { stepOf } from "../src/playback/store";
import { buildTrace } from "../src/trace/load";
import type { LoadedTrace } from "../src/trace/load";
import { createAxis, hitTest } from "../src/view/draw/drawHistory";

function recorded(name: string): LoadedTrace {
  const path = new URL(`../public/traces/${name}.jsonl`, import.meta.url);
  return buildTrace(readFileSync(path, "utf8"), name);
}
const continuous = recorded("continuous-mixed-c8");
const statik = recorded("static-mixed-c8");

// Three steps ending at 10, 30 and 60 µs.
const clock = { start: [5, 20, 40], end: [10, 30, 60] };

describe("time ↔ position", () => {
  test("a step counts as applied once it has ended", () => {
    expect(stepsEndedBy(clock.end, 9)).toBe(0);
    expect(stepsEndedBy(clock.end, 10)).toBe(1);
    expect(stepsEndedBy(clock.end, 59)).toBe(2);
    expect(stepsEndedBy(clock.end, 60)).toBe(3);
  });

  test("position runs linearly between step ends and round-trips", () => {
    expect(positionAt(clock.end, 0)).toBe(0);
    expect(positionAt(clock.end, 5)).toBe(0.5);
    expect(positionAt(clock.end, 20)).toBe(1.5);
    expect(positionAt(clock.end, 1000)).toBe(3);
    for (const p of [0, 0.25, 1, 1.5, 2, 2.75, 3]) expect(positionAt(clock.end, timeAt(clock.end, p))).toBeCloseTo(p);
  });

  test("whole steps map to exact step ends on the recorded traces", () => {
    for (const { clock: c } of [continuous, statik]) {
      for (let k = 1; k <= c.end.length; k += 97) expect(positionAt(c.end, timeAt(c.end, k))).toBe(k);
    }
  });
});

describe("synced playback", () => {
  test("follows the master and holds at its end while the other trace plays on", () => {
    const master = createTimePlayback(100);
    const synced = syncToClock(master, clock);
    master.play();
    master.seek(20);
    expect(synced.getSnapshot()).toMatchObject({ position: 1.5, length: 3, playing: true });
    master.seek(80);
    expect(synced.getSnapshot()).toMatchObject({ position: 3, playing: false });
    expect(master.getSnapshot().playing).toBe(true);
  });

  test("steps and seeks move the master to whole steps", () => {
    const master = createTimePlayback(100);
    const synced = syncToClock(master, clock);
    master.play();
    synced.stepBy(2);
    expect(master.getSnapshot()).toMatchObject({ position: 30, playing: false });
    expect(synced.getSnapshot().position).toBe(2);
    synced.stepBy(-5);
    expect(master.getSnapshot().position).toBe(0);
    synced.seek(3);
    expect(stepOf(synced.getSnapshot())).toBe(3);
  });

  test("speed is the master's rate in this trace's steps per second", () => {
    const master = createTimePlayback(100, 1); // 1× real time = 1e6 µs/s
    const synced = syncToClock(master, clock); // mean step 20 µs
    expect(synced.getSnapshot().speed).toBe(50_000);
    synced.setSpeed(5);
    expect(master.getSnapshot().speed).toBe(100);
  });

  test("the snapshot object is stable while nothing changes", () => {
    const master = createTimePlayback(100);
    const synced = syncToClock(master, clock);
    const first = synced.getSnapshot();
    expect(synced.getSnapshot()).toBe(first);
    master.seek(1); // inside step 0: position changes
    expect(synced.getSnapshot()).not.toBe(first);
  });

  test("stepping the comparison lands on the next step end in either trace", () => {
    const other = { start: [0, 12], end: [12, 25] };
    expect(nextStepEnd([clock, other], 0, 1)).toBe(10);
    expect(nextStepEnd([clock, other], 10, 1)).toBe(12);
    expect(nextStepEnd([clock, other], 25, 1)).toBe(30);
    expect(nextStepEnd([clock, other], 30, -1)).toBe(25);
    expect(nextStepEnd([clock, other], 10, -1)).toBeUndefined();
    expect(nextStepEnd([clock, other], 60, 1)).toBeUndefined();
  });
});

describe("metrics", () => {
  test("quantile interpolates like pandas", () => {
    expect(quantile([4, 1, 3, 2], 0.5)).toBe(2.5);
    expect(quantile([1, 2, 3, 4], 0.99)).toBeCloseTo(3.97);
    expect(quantile([7], 0.99)).toBe(7);
    expect(quantile([], 0.5)).toBeUndefined();
  });

  test("utilization weights each step's active slots by the time until the next step ends", () => {
    const active = [2, 4, 0];
    const stats = (i: number) => ({ activeSlots: active[i] }) as StepStats;
    // (2 × 20 + 4 × 30) / (50 × 4)
    expect(slotUtilization(stats, clock, 4)).toBeCloseTo(160 / 200);
  });

  test("done when: the recorded c=8 runs land near the bench figures", () => {
    // bench/results, c=8 mixed: utilization from stats.csv, TTFT p50 from runs.csv
    const bench = {
      static: { util: 0.347, ttftP50Us: 2_449_000 },
      continuous: { util: 0.896, ttftP50Us: 71_000 },
    };
    const near = (value: number, target: number) => value / target > 1 / 3 && value / target < 3;

    for (const [trace, figures] of [[statik, bench.static], [continuous, bench.continuous]] as const) {
      expect(near(trace.metrics.slotUtilization, figures.util)).toBe(true);
      expect(near(trace.metrics.ttftP50Us!, figures.ttftP50Us)).toBe(true);
      expect(trace.metrics.ttftCount).toBe(160);
    }
    // the direction the comparison is for
    expect(continuous.metrics.slotUtilization).toBeGreaterThan(2 * statik.metrics.slotUtilization);
    expect(statik.metrics.ttftP50Us!).toBeGreaterThan(5 * continuous.metrics.ttftP50Us!);
    expect(continuous.metrics.durationUs).toBeLessThan(statik.metrics.durationUs);
    expect(continuous.metrics.outputTokens).toBe(statik.metrics.outputTokens);
  });
});

describe("shared history axis", () => {
  const hi = statik.metrics.durationUs;
  const { clock: c, timeline, spans, header } = continuous;
  const axis = createAxis("wall", c, timeline.length, { lo: 0, hi });

  test("spans the shared range but places the playhead at this trace's end", () => {
    expect(axis.lo).toBe(0);
    expect(axis.hi).toBe(hi);
    expect(axis.at(timeline.length)).toBe(c.end.at(-1));
    expect(axis.toPosition(hi)).toBe(timeline.length);
  });

  test("past this trace's end there is nothing to hit", () => {
    const width = 1000;
    const pastEnd = ((c.end.at(-1)! + hi) / 2 / hi) * width;
    expect(hitTest(spans, header.nSlots, axis, width, pastEnd, 2).kind).toBe("none");
    expect(hitTest(spans, header.nSlots, axis, width, 200, 2).kind).toBe("span");
  });
});
