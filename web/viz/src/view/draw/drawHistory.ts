import type { StepStats } from "../../gen/inference";
import type { RequestSpan, StepClock } from "../../model/derive";
import { FinishReason } from "../../gen/inference";
import type { Shape } from "./shapes";

/**
 * The history strip: one lane per slot with a bar per request span, then
 * two bands, batchTokens per step (prefill spikes) and stepTimeUs as a line.
 * Tokens and time each get their own band and scale; they never share an
 * axis. Pure: returns shapes in CSS px for paint().
 */

export type AxisMode = "steps" | "wall";

/**
 * Maps playback positions (applied steps, fractional) to the x axis's
 * domain: step numbers, or trace microseconds when the axis is wall clock.
 * Step i runs from left(i) to right(i); in wall mode the gaps between steps
 * are time the engine was idle.
 */
export interface HistoryAxis {
  mode: AxisMode;
  length: number;
  lo: number;
  hi: number;
  left(step: number): number;
  right(step: number): number;
  /** Domain value of a playback position. */
  at(position: number): number;
  /** The playback position at a domain value; inside an idle gap, the step after it. */
  toPosition(value: number): number;
}

/**
 * range widens the wall-clock domain past this trace's own run, so several
 * traces' strips share one time scale (the comparison view). Ignored on
 * the steps axis.
 */
export function createAxis(
  mode: AxisMode,
  clock: StepClock,
  length: number,
  /**
   * Wall mode's span in trace µs. It widens to cover the whole trace unless
   * clip is set (live mode's moving window), when it is used as is.
   */
  range?: { lo: number; hi: number; clip?: boolean },
): HistoryAxis {
  if (mode === "steps" || length === 0) {
    return {
      mode,
      length,
      lo: 0,
      hi: Math.max(length, 1),
      left: (i) => i,
      right: (i) => i + 1,
      at: (p) => p,
      toPosition: (v) => Math.min(Math.max(v, 0), length),
    };
  }
  const { start, end } = clock;
  const last = end[length - 1];
  const lo = range?.clip ? range.lo : Math.min(range?.lo ?? start[0], start[0]);
  const hi = range?.clip ? Math.max(range.hi, lo + 1) : Math.max(range?.hi ?? last, last, lo + 1);
  return {
    mode,
    length,
    lo,
    hi,
    left: (i) => (i >= length ? last : start[Math.max(i, 0)]),
    right: (i) => (i >= length ? last : end[Math.max(i, 0)]),
    at(p) {
      const i = Math.floor(p);
      if (i >= length) return last;
      if (i < 0) return lo;
      return start[i] + (p - i) * (end[i] - start[i]);
    },
    toPosition(v) {
      if (v <= start[0]) return 0;
      if (v >= last) return length;
      // the last step starting at or before v
      let a = 0;
      let b = length - 1;
      while (a < b) {
        const mid = (a + b + 1) >> 1;
        if (start[mid] <= v) a = mid;
        else b = mid - 1;
      }
      if (v >= end[a]) return a + 1;
      const duration = end[a] - start[a];
      return duration > 0 ? a + (v - start[a]) / duration : a;
    },
  };
}

export const LANE_HEIGHT = 8;
export const LANE_GAP = 2;
export const BAND_GAP = 12;
export const BAND_HEIGHT = 28;

export interface HistoryLayout {
  lanesHeight: number;
  tokensTop: number;
  timeTop: number;
  height: number;
}

export function historyLayout(nSlots: number): HistoryLayout {
  const lanesHeight = nSlots * (LANE_HEIGHT + LANE_GAP) - LANE_GAP;
  const tokensTop = lanesHeight + BAND_GAP;
  const timeTop = tokensTop + BAND_HEIGHT + BAND_GAP;
  return { lanesHeight, tokensTop, timeTop, height: timeTop + BAND_HEIGHT };
}

export interface HistoryInput {
  spans: readonly RequestSpan[];
  /** Design token per request, e.g. "hue-3". */
  hue: (requestId: string) => string;
  nSlots: number;
  stats: (step: number) => StepStats | undefined;
  peaks: { batchTokens: number; stepTimeUs: number };
  axis: HistoryAxis;
  width: number;
}

/** Bars narrower than this merge into per-pixel columns (max per column). */
const MIN_BAR = 1.5;

export function drawHistory(input: HistoryInput): Shape[] {
  const { spans, nSlots, axis, width, peaks } = input;
  const shapes: Shape[] = [];
  const layout = historyLayout(nSlots);
  const x = (v: number) => ((v - axis.lo) / (axis.hi - axis.lo)) * width;
  const laneTop = (slot: number) => slot * (LANE_HEIGHT + LANE_GAP);

  // Lanes: an empty lane is a faint track, so idle slots read as holes.
  for (let slot = 0; slot < nSlots; slot += 1) {
    shapes.push({ type: "fill", x: 0, y: laneTop(slot), w: width, h: LANE_HEIGHT, color: "grid", alpha: 0.7, radius: 1.5 });
  }
  for (const span of spans) {
    if (span.slotId >= nSlots) continue;
    const last = span.finishStep ?? axis.length - 1;
    const x0 = x(axis.left(span.admitStep));
    const x1 = x(axis.right(last));
    if (x1 < 0 || x0 > width) continue; // outside a clipped window
    // a 1px surface gap between back-to-back requests in one slot
    const w = x1 - x0 > 3 ? x1 - x0 - 1 : Math.max(x1 - x0, 1);
    const y = laneTop(span.slotId);
    shapes.push({ type: "fill", x: x0, y, w, h: LANE_HEIGHT, color: input.hue(span.requestId), alpha: 0.85, radius: 1.5 });
    // Only the unusual endings are marked; the tooltip names every reason.
    if (span.reason === FinishReason.FINISH_REASON_ERROR || span.reason === FinishReason.FINISH_REASON_CANCELLED) {
      const color = span.reason === FinishReason.FINISH_REASON_ERROR ? "critical" : "ink-2";
      shapes.push({ type: "fill", x: x0 + w - 2, y, w: 2, h: LANE_HEIGHT, color, alpha: 1 });
    }
  }

  // Per-step bands. Wide steps draw as their own bars; narrow ones merge
  // into pixel columns keeping each column's largest step, so spikes survive.
  const columns = new Map<number, { stats: StepStats; mid: number }>();
  const wide: Array<{ x0: number; x1: number; stats: StepStats }> = [];
  for (let step = 0; step < axis.length; step += 1) {
    const stats = input.stats(step);
    if (!stats) continue;
    const x0 = x(axis.left(step));
    const x1 = x(axis.right(step));
    if (x1 < 0 || x0 > width) continue;
    if (x1 - x0 >= MIN_BAR) {
      wide.push({ x0, x1, stats });
      continue;
    }
    const col = Math.min(Math.max(Math.floor((x0 + x1) / 2), 0), Math.max(Math.ceil(width) - 1, 0));
    const seen = columns.get(col);
    if (!seen || stats.batchTokens > seen.stats.batchTokens) {
      columns.set(col, { stats, mid: col + 0.5 });
    }
  }
  const bars = [
    ...wide.map(({ x0, x1, stats }) => ({ x: x0, w: x1 - x0 > 3 ? x1 - x0 - 1 : x1 - x0, mid: (x0 + x1) / 2, stats })),
    ...[...columns.entries()].map(([col, { stats, mid }]) => ({ x: col, w: 1, mid, stats })),
  ].sort((a, b) => a.mid - b.mid);

  const tokensBottom = layout.tokensTop + BAND_HEIGHT;
  const tokenH = (n: number) => (peaks.batchTokens > 0 ? (n / peaks.batchTokens) * BAND_HEIGHT : 0);
  for (const bar of bars) {
    const decode = bar.stats.batchTokens - bar.stats.prefillTokens;
    const hDecode = decode > 0 ? Math.max(tokenH(decode), 1) : 0;
    // the 1px floor for decode must not push the tallest prefill out of the band
    const hPrefill = bar.stats.prefillTokens > 0
      ? Math.min(Math.max(tokenH(bar.stats.prefillTokens), 1), BAND_HEIGHT - hDecode)
      : 0;
    if (hDecode > 0) shapes.push({ type: "fill", x: bar.x, y: tokensBottom - hDecode, w: bar.w, h: hDecode, color: "axis", alpha: 1 });
    if (hPrefill > 0) {
      shapes.push({ type: "fill", x: bar.x, y: tokensBottom - hDecode - hPrefill, w: bar.w, h: hPrefill, color: "ink-2", alpha: 1 });
    }
  }
  shapes.push({ type: "fill", x: 0, y: tokensBottom, w: width, h: 1, color: "axis", alpha: 1 });

  const timeBottom = layout.timeTop + BAND_HEIGHT;
  const points: number[] = [];
  for (const bar of bars) {
    const h = peaks.stepTimeUs > 0 ? (bar.stats.stepTimeUs / peaks.stepTimeUs) * (BAND_HEIGHT - 1) : 0;
    points.push(bar.mid, timeBottom - 0.5 - h);
  }
  shapes.push({ type: "path", points, color: "ink-2", alpha: 1, width: 1.25 });
  shapes.push({ type: "fill", x: 0, y: timeBottom, w: width, h: 1, color: "axis", alpha: 1 });
  return shapes;
}

/** Where a pointer at (px, py) on the strip points. */
export type HistoryHit =
  | { kind: "span"; span: RequestSpan; position: number }
  | { kind: "step"; step: number; band: "tokens" | "time"; position: number }
  | { kind: "none"; position: number };

export function hitTest(
  spans: readonly RequestSpan[],
  nSlots: number,
  axis: HistoryAxis,
  width: number,
  px: number,
  py: number,
): HistoryHit {
  const value = axis.lo + (Math.min(Math.max(px, 0), width) / width) * (axis.hi - axis.lo);
  const position = axis.toPosition(value);
  // past this trace's end on a shared axis: nothing of this trace is there
  if (axis.length === 0 || value > axis.right(axis.length - 1)) return { kind: "none", position };
  const step = Math.min(Math.floor(position), axis.length - 1);
  const layout = historyLayout(nSlots);
  if (py < layout.lanesHeight + LANE_GAP / 2) {
    const slot = Math.floor(py / (LANE_HEIGHT + LANE_GAP));
    const span = spans.find(
      (s) => s.slotId === slot && s.admitStep <= step && step <= (s.finishStep ?? axis.length - 1),
    );
    return span ? { kind: "span", span, position } : { kind: "none", position };
  }
  if (step < 0) return { kind: "none", position };
  if (py >= layout.tokensTop - BAND_GAP / 2 && py < layout.timeTop - BAND_GAP / 2) {
    return { kind: "step", step, band: "tokens", position };
  }
  if (py >= layout.timeTop - BAND_GAP / 2) return { kind: "step", step, band: "time", position };
  return { kind: "none", position };
}

/** Round tick spacing: 1, 2 or 5 × 10^k, aiming for about `target` ticks. */
export function niceStep(range: number, target: number): number {
  if (range <= 0) return 1;
  const raw = range / Math.max(target, 1);
  const pow = 10 ** Math.floor(Math.log10(raw));
  const m = raw / pow;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * pow;
}

/** x-axis ticks: step numbers, or seconds from the first step in wall mode. */
export function axisTicks(axis: HistoryAxis, width: number): Array<{ x: number; label: string }> {
  const target = Math.max(Math.floor(width / 110), 2);
  const scale = axis.mode === "wall" ? 1_000_000 : 1;
  const range = (axis.hi - axis.lo) / scale;
  const every = Math.max(niceStep(range, target), axis.mode === "steps" ? 1 : 0);
  const ticks: Array<{ x: number; label: string }> = [];
  for (let t = 0; t <= range + 1e-9; t += every) {
    const label = axis.mode === "wall" ? `${Number(t.toFixed(3))} s` : String(Math.round(t));
    ticks.push({ x: (t / range) * width, label });
  }
  return ticks;
}
