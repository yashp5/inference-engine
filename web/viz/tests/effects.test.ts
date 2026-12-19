import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import { FinishReason } from "../src/gen/inference";
import { stepEffects } from "../src/model/effects";
import type { StepEffects } from "../src/model/effects";
import { ReplayCursor } from "../src/model/cursor";
import { EDGE_FIXTURES, loadEdgeFixture } from "../src/trace/fixtures";
import { buildTrace } from "../src/trace/load";
import type { LoadedTrace } from "../src/trace/load";
import { drawGrid, drawLens, fade, flash, isAnimated, sweep, TRACK_PAD } from "../src/view/draw/drawGrid";
import type { TrackScene } from "../src/view/draw/drawGrid";
import type { Shape } from "../src/view/draw/shapes";

function effectsAt(trace: LoadedTrace, step: number): StepEffects {
  const state = trace.timeline.seek(step);
  return stepEffects(trace.timeline.group(step - 1), state);
}

describe("stepEffects", () => {
  test("edge fixtures load through the bundled loader and replay cleanly", async () => {
    expect(EDGE_FIXTURES).toEqual(expect.arrayContaining(["edges/rollback.jsonl", "edges/evict.jsonl"]));
    for (const file of ["edges/rollback.jsonl", "edges/evict.jsonl"]) {
      const trace = await loadEdgeFixture(file);
      expect(trace.file).toBe(file);
      expect([...trace.timeline.violations]).toEqual([]);
    }
    await expect(loadEdgeFixture("edges/nope.jsonl")).rejects.toThrow(/no edge fixture/);
  });

  test("a rollback keeps the head waiting and decodes nothing", async () => {
    const trace = await loadEdgeFixture("edges/rollback.jsonl");
    const admitted = effectsAt(trace, 1);
    expect(admitted.prefill).toEqual({ slotId: 0, requestId: "R1", tokens: 3 });
    expect(admitted.rollback).toBeUndefined();

    const rollback = effectsAt(trace, 2);
    expect(rollback.rollback).toEqual({ requestId: "R2", tokens: 2 });
    expect(rollback.prefill).toBeUndefined();
    expect(rollback.decoded.size).toBe(0);

    // the retry admits R2 into slot 1: a prefill, not a rollback
    const retry = effectsAt(trace, 4);
    expect(retry.rollback).toBeUndefined();
    expect(retry.prefill).toMatchObject({ requestId: "R2", slotId: 1 });
  });

  test("an eviction frees the longer row and does not advance the survivor", async () => {
    const trace = await loadEdgeFixture("edges/evict.jsonl");
    const before = effectsAt(trace, 2);
    expect([...before.decoded]).toEqual([0]); // R1 decoded; R2 was prefilled
    expect(before.prefill).toMatchObject({ slotId: 1, requestId: "R2" });

    const eviction = effectsAt(trace, 3);
    expect(eviction.decoded.size).toBe(0);
    const evicted = eviction.finished.get(0);
    expect(evicted).toMatchObject({ evicted: true, kv: 5 });
    expect(evicted?.request).toMatchObject({ requestId: "R1", reason: FinishReason.FINISH_REASON_ERROR, promptTokens: 4 });

    // R2 finishes normally afterwards: an ordinary finish, not an eviction
    expect(effectsAt(trace, 4).finished.get(1)).toMatchObject({ evicted: false });
  });

  test("EOS on the first sample is a prefill and a finish in one step", async () => {
    const trace = await loadEdgeFixture("edges/eos-first-sample.jsonl");
    const effects = effectsAt(trace, 1);
    expect(effects.prefill).toMatchObject({ slotId: 0, tokens: 3 });
    expect(effects.finished.get(0)).toMatchObject({ kv: 3, evicted: false });
  });

  test.each(["continuous-mixed-c8", "static-mixed-c8"])(
    "%s: every decode row is a decoded slot or a sampled finish",
    (name) => {
      const path = new URL(`../public/traces/${name}.jsonl`, import.meta.url);
      const trace = buildTrace(readFileSync(path, "utf8"), name);
      const cursor = new ReplayCursor(trace.timeline);
      for (let step = 1; step <= trace.timeline.length; step += 1) {
        const group = trace.timeline.group(step - 1)!;
        const state = cursor.at(step);
        const effects = stepEffects(group, state);
        expect(effects.rollback).toBeUndefined();
        if (!group.stats) continue;
        expect(effects.prefill?.tokens ?? 0).toBe(group.stats.prefillTokens);
        // finishes that were sampled this step, not cancelled before it and
        // not the admitted request finishing on its prefill's first sample
        const sampledFinishes = [...effects.finished.values()].filter(
          (f) =>
            f.request.reason !== FinishReason.FINISH_REASON_CANCELLED &&
            f.request.slotId !== effects.prefill?.slotId,
        ).length;
        expect(effects.decoded.size + sampledFinishes, `step ${step}`).toBe(
          group.stats.batchTokens - group.stats.prefillTokens,
        );
        for (const f of effects.finished.values()) expect(f.evicted).toBe(false);
      }
    },
  );
});

const fills = (shapes: Shape[], color: string) =>
  shapes.filter((s): s is Extract<Shape, { type: "fill" }> => s.type === "fill" && s.color === color);
const strokes = (shapes: Shape[], color: string) =>
  shapes.filter((s): s is Extract<Shape, { type: "stroke" }> => s.type === "stroke" && s.color === color);

describe("drawGrid", () => {
  const width = 512; // one px per cell
  const base = { perSeqCtx: 512, tick: 64 };
  const prefilling: TrackScene = {
    ...base,
    active: { hue: "hue-2", prompt: 200, kv: 200, prefill: true, decode: false },
  };

  test("timing curves run from 0 to 1 and settle", () => {
    expect(sweep(0)).toBe(0);
    expect(sweep(0.6)).toBe(1);
    expect(sweep(1)).toBe(1);
    expect(flash(0)).toBe(0);
    expect(flash(0.08)).toBe(1);
    expect(flash(1)).toBe(0);
    expect(fade(0)).toBe(1);
    expect(fade(1)).toBe(0);
    for (let p = 0; p < 1; p += 0.05) {
      expect(sweep(p + 0.05)).toBeGreaterThanOrEqual(sweep(p));
      expect(fade(p + 0.05)).toBeLessThanOrEqual(fade(p));
    }
  });

  test("the prefill sweeps across the prompt, outlined as it goes", () => {
    expect(fills(drawGrid(prefilling, width, 0), "hue-2")).toHaveLength(0);
    const mid = fills(drawGrid(prefilling, width, 0.3), "hue-2");
    expect(mid).toHaveLength(1);
    expect(mid[0].w).toBeGreaterThan(0);
    expect(mid[0].w).toBeLessThan(200);
    const done = drawGrid(prefilling, width, 1);
    expect(fills(done, "hue-2")[0].w).toBe(200);
    const outline = strokes(done, "ink");
    expect(outline).toHaveLength(1);
    expect(outline[0].x + outline[0].w).toBeGreaterThan(TRACK_PAD + 200);
  });

  test("a decode outlines the newest cell and does not animate", () => {
    const scene: TrackScene = { ...base, active: { hue: "hue-0", prompt: 100, kv: 140, prefill: false, decode: true } };
    expect(isAnimated(scene)).toBe(false);
    const shapes = drawGrid(scene, width, 0.5);
    const [outline] = strokes(shapes, "ink");
    const newest = TRACK_PAD + 139;
    expect(outline.x).toBeLessThan(newest);
    expect(outline.x + outline.w).toBeGreaterThan(newest);
    // the prompt and the generated tint, with a 1px gap
    const [prompt, generated] = fills(shapes, "hue-0");
    expect(prompt.w).toBe(100);
    expect(generated.x).toBe(TRACK_PAD + 101);
  });

  test("a finish flashes in its reason colour, then its cells fade", () => {
    const scene: TrackScene = {
      ...base,
      finished: { hue: "hue-4", prompt: 50, kv: 80, reason: "good", evicted: false },
    };
    expect(isAnimated(scene)).toBe(true);
    const early = drawGrid(scene, width, 0.08);
    const [flashFill] = fills(early, "good");
    expect(flashFill.alpha).toBeGreaterThan(0.5);
    expect(flashFill.w).toBe(80);
    const settled = drawGrid(scene, width, 1);
    expect(fills(settled, "good")[0].alpha).toBe(0);
    expect(fills(settled, "hue-4").every((f) => f.alpha === 0)).toBe(true);
    expect(strokes(settled, "good")).toHaveLength(1); // the reason outline stays
  });

  test("an eviction flashes the whole row", () => {
    const scene: TrackScene = {
      ...base,
      finished: { hue: "hue-4", prompt: 50, kv: 80, reason: "critical", evicted: true },
    };
    expect(fills(drawGrid(scene, width, 0.08), "critical")[0].w).toBe(width);
  });

  test("the lens magnifies cells around the pointer, marking ticks and the newest cell", () => {
    const scene: TrackScene = { ...base, active: { hue: "hue-1", prompt: 60, kv: 70, prefill: false, decode: true } };
    const shapes = drawLens(scene, 64);
    expect(fills(shapes, "hue-1")).toHaveLength(70 - 48); // cells 48..69 are filled
    expect(shapes.filter((s) => s.type === "line")).toHaveLength(1); // the tick at 64
    expect(strokes(shapes, "ink")).toHaveLength(1); // newest cell, 69
    // at the row's start, nothing before cell 0 is drawn
    expect(drawLens(scene, 0).filter((s) => s.type !== "line").length).toBe(17 + 1); // cells 0..16 and the pointer mark
  });
});
