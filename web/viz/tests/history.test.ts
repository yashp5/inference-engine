import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import { deriveStepClock, occupancy } from "../src/model/derive";
import { loadEdgeFixture } from "../src/trace/fixtures";
import { buildTrace } from "../src/trace/load";
import type { LoadedTrace } from "../src/trace/load";
import {
  axisTicks,
  createAxis,
  drawHistory,
  historyLayout,
  hitTest,
  LANE_HEIGHT,
  niceStep,
} from "../src/view/draw/drawHistory";

function recorded(name: string): LoadedTrace {
  const path = new URL(`../public/traces/${name}.jsonl`, import.meta.url);
  return buildTrace(readFileSync(path, "utf8"), name);
}
const continuous = recorded("continuous-mixed-c8");
const statik = recorded("static-mixed-c8");

function input(trace: LoadedTrace, mode: "steps" | "wall", width = 1000) {
  return {
    spans: trace.spans,
    hue: (id: string) => `hue-${trace.hues.get(id) ?? 0}`,
    nSlots: trace.header.nSlots,
    stats: (step: number) => trace.timeline.group(step)?.stats,
    peaks: trace.peaks,
    axis: createAxis(mode, trace.clock, trace.timeline.length),
    width,
  };
}

describe("history data", () => {
  test("done when: continuous packs its slots, static leaves holes", () => {
    const busy = (t: LoadedTrace) => occupancy(t.spans, t.header.nSlots, t.timeline.length);
    expect(busy(continuous)).toBeGreaterThan(0.8);
    expect(busy(statik)).toBeLessThan(0.5);
  });

  test("step clock: steps are ordered and never overlap", () => {
    for (const trace of [continuous, statik]) {
      const { start, end } = trace.clock;
      expect(start).toHaveLength(trace.timeline.length);
      for (let i = 0; i < start.length; i += 1) {
        expect(end[i]).toBeGreaterThanOrEqual(start[i]);
        if (i > 0) expect(start[i]).toBeGreaterThanOrEqual(end[i - 1]);
      }
    }
  });

  test("step clock: a step ends at its stats event and starts stepTimeUs earlier", async () => {
    const trace = await loadEdgeFixture("edges/rollback.jsonl");
    expect(trace.clock.end.slice(0, 2)).toEqual([30800, 31800]);
    expect(trace.clock.start.slice(0, 2)).toEqual([800, 30950]);
    // without timestamps, steps are laid end to end
    const { start, end } = deriveStepClock([
      { events: [], stats: { stepTimeUs: 5 } as never },
      { events: [], stats: { stepTimeUs: 7 } as never },
    ]);
    expect(start).toEqual([0, 5]);
    expect(end).toEqual([5, 12]);
  });
});

describe("axis", () => {
  test("wall clock maps positions to time and back, and an idle gap to the step after it", () => {
    const axis = createAxis("wall", continuous.clock, continuous.timeline.length);
    const { start, end } = continuous.clock;
    for (const p of [0, 0.5, 10.25, 400.9, 1280.5]) {
      expect(axis.toPosition(axis.at(p))).toBeCloseTo(p, 6);
    }
    const gap = start.findIndex((s, i) => i > 0 && s - end[i - 1] > 1000);
    expect(gap).toBeGreaterThan(0);
    expect(axis.toPosition((end[gap - 1] + start[gap]) / 2)).toBe(gap);
    expect(axis.toPosition(axis.lo - 1)).toBe(0);
    expect(axis.toPosition(axis.hi + 1)).toBe(continuous.timeline.length);
  });

  test("ticks are round numbers across the width", () => {
    expect([niceStep(1281, 8), niceStep(63, 8), niceStep(0.9, 4)]).toEqual([200, 10, 0.5]);
    const ticks = axisTicks(createAxis("steps", continuous.clock, 1281), 1000);
    expect(ticks[0]).toEqual({ x: 0, label: "0" });
    expect(ticks[1].label).toBe("200");
    expect(ticks.at(-1)!.x).toBeLessThanOrEqual(1000);
    const wall = axisTicks(createAxis("wall", continuous.clock, 1281), 1000);
    expect(wall[1].label).toMatch(/^\d+ s$/);
  });
});

describe("drawHistory", () => {
  test("one bar per request span, in its hue, within its lane", () => {
    const shapes = drawHistory(input(continuous, "steps"));
    const bars = shapes.filter((s) => s.type === "fill" && s.color.startsWith("hue-"));
    expect(bars).toHaveLength(continuous.spans.length);
    for (const bar of bars) {
      if (bar.type !== "fill") continue;
      expect(bar.x).toBeGreaterThanOrEqual(0);
      expect(bar.x + bar.w).toBeLessThanOrEqual(1000 + 1e-6);
      expect(bar.h).toBe(LANE_HEIGHT);
    }
  });

  test("a span covers admit step through finish step", () => {
    const span = continuous.spans.find((s) => s.finishStep !== undefined)!;
    const shapes = drawHistory(input(continuous, "steps", continuous.timeline.length));
    const bar = shapes.find((s) => s.type === "fill" && s.color === `hue-${continuous.hues.get(span.requestId)}` &&
      s.x === span.admitStep);
    expect(bar).toMatchObject({ x: span.admitStep, w: span.finishStep! - span.admitStep + 1 - 1 });
  });

  test("bands keep every prefill spike and stay inside their band", () => {
    const shapes = drawHistory(input(statik, "steps", 300)); // many steps per pixel
    const layout = historyLayout(statik.header.nSlots);
    const prefill = shapes.filter((s) => s.type === "fill" && s.color === "ink-2");
    expect(prefill.length).toBeGreaterThan(0);
    const tallest = Math.max(...prefill.map((s) => (s.type === "fill" ? s.h : 0)));
    expect(tallest).toBeGreaterThan(10);
    for (const s of prefill) {
      if (s.type === "fill") expect(s.y).toBeGreaterThanOrEqual(layout.tokensTop - 1e-6);
    }
    const line = shapes.find((s) => s.type === "path");
    expect(line?.type === "path" && line.points.length).toBeGreaterThan(100);
  });

  test("hit testing finds the span under the pointer and the step in the bands", () => {
    const width = continuous.timeline.length; // 1 px per step
    const axis = createAxis("steps", continuous.clock, width);
    const span = continuous.spans[20];
    const mid = (span.admitStep + (span.finishStep ?? width - 1)) / 2;
    const y = span.slotId * (LANE_HEIGHT + 2) + LANE_HEIGHT / 2;
    const hit = hitTest(continuous.spans, 8, axis, width, mid + 0.5, y);
    expect(hit).toMatchObject({ kind: "span", span: { requestId: span.requestId } });
    const layout = historyLayout(8);
    expect(hitTest(continuous.spans, 8, axis, width, 150.5, layout.tokensTop + 5)).toMatchObject({
      kind: "step",
      step: 150,
      band: "tokens",
    });
    expect(hitTest(continuous.spans, 8, axis, width, 150.5, layout.timeTop + 5)).toMatchObject({ band: "time" });
  });
});
