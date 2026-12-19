import type { StepStats } from "../gen/inference";
import type { RequestSpan, StepClock } from "./derive";

/** One trace's headline numbers, for the comparison panel. */
export interface TraceMetrics {
  /**
   * Time-weighted mean of activeSlots / nSlots. Each step's activeSlots
   * holds from its end until the next step ends, as the bench's 100 ms
   * sampler sees it, so idle gaps between steps count too.
   */
  slotUtilization: number;
  /** Gateway arrival to first token, over requests that got one. */
  ttftP50Us?: number;
  ttftP99Us?: number;
  ttftCount: number;
  /** From the trace's start to its last step's end. */
  durationUs: number;
  outputTokens: number;
  /** outputTokens over durationUs, per second. */
  tokensPerSecond: number;
  steps: number;
}

/**
 * Quantile with linear interpolation between order statistics, as pandas'
 * default (the bench's analyze.py), so the two agree on small samples.
 */
export function quantile(values: readonly number[], q: number): number | undefined {
  if (values.length === 0) return undefined;
  const sorted = [...values].sort((a, b) => a - b);
  const at = Math.min(Math.max(q, 0), 1) * (sorted.length - 1);
  const lo = Math.floor(at);
  const hi = Math.ceil(at);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo);
}

/**
 * Time-weighted slot utilization over [end[0], end[last]]: the bench drops
 * samples taken before the first step (no engine session yet).
 */
export function slotUtilization(
  stats: (step: number) => StepStats | undefined,
  clock: StepClock,
  nSlots: number,
): number {
  const { end } = clock;
  const n = end.length;
  if (n < 2 || nSlots <= 0) return 0;
  const total = end[n - 1] - end[0];
  if (total <= 0) {
    // every step ended at once (no timestamps): fall back to a step mean
    let sum = 0;
    for (let i = 0; i < n; i += 1) sum += stats(i)?.activeSlots ?? 0;
    return sum / (n * nSlots);
  }
  let busy = 0;
  for (let i = 0; i < n - 1; i += 1) busy += (stats(i)?.activeSlots ?? 0) * (end[i + 1] - end[i]);
  return busy / (total * nSlots);
}

export interface MetricsInput {
  stats: (step: number) => StepStats | undefined;
  clock: StepClock;
  spans: readonly RequestSpan[];
  nSlots: number;
}

export function traceMetrics({ stats, clock, spans, nSlots }: MetricsInput): TraceMetrics {
  const ttfts = spans.flatMap((s) => (s.ttftUs !== undefined ? [s.ttftUs] : []));
  const durationUs = clock.end.at(-1) ?? 0;
  const outputTokens = spans.reduce((sum, s) => sum + (s.tokens ?? 0), 0);
  return {
    slotUtilization: slotUtilization(stats, clock, nSlots),
    ttftP50Us: quantile(ttfts, 0.5),
    ttftP99Us: quantile(ttfts, 0.99),
    ttftCount: ttfts.length,
    durationUs,
    outputTokens,
    tokensPerSecond: durationUs > 0 ? outputTokens / (durationUs / 1e6) : 0,
    steps: clock.end.length,
  };
}
