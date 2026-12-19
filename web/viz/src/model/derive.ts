import type { FinishReason } from "../gen/inference";
import type { StepGroup } from "../trace/schema";

/** One request's life, for the history strip and metrics. */
export interface RequestSpan {
  requestId: string;
  slotId: number;
  /** 0-based group index, as in ReplayState. */
  admitStep: number;
  finishStep?: number;
  reason?: FinishReason;
  /** Tokens generated, from the Finished event. */
  tokens?: number;
  arrivedUs?: number;
  /** Gateway arrival to the first Token event. */
  ttftUs?: number;
}

/**
 * One pass over the whole trace. Requests that never reach a slot (rejected,
 * or still waiting at the end) have no span.
 */
export function deriveRequestSpans(groups: readonly StepGroup[]): RequestSpan[] {
  const spans = new Map<string, RequestSpan>();
  const arrivals = new Map<string, number>();

  groups.forEach((group, groupIndex) => {
    for (const event of group.events) {
      if (event.kind === "arrival") {
        if (event.tUs !== undefined) arrivals.set(event.requestId, event.tUs);
        continue;
      }

      const payload = event.payload;

      if (payload.$case === "admitted") {
        const { requestId, slotId } = payload.admitted;
        spans.set(requestId, {
          requestId,
          slotId,
          admitStep: groupIndex,
          arrivedUs: arrivals.get(requestId),
        });
      }

      if (payload.$case === "token") {
        const span = spans.get(payload.token.requestId);
        if (
          span &&
          span.ttftUs === undefined &&
          span.arrivedUs !== undefined &&
          event.tUs !== undefined
        ) {
          span.ttftUs = event.tUs - span.arrivedUs;
        }
      }

      if (payload.$case === "finished") {
        const span = spans.get(payload.finished.requestId);
        if (span) {
          span.finishStep = groupIndex;
          span.reason = payload.finished.reason;
          span.tokens = payload.finished.tokensGenerated;
        }
      }
    }
  });

  return [...spans.values()];
}

/**
 * Share of slot-steps that held a request: Σ span lengths / (nSlots × steps).
 * A span covers its admit step through its finish step; one still running
 * at the end of the trace runs to the last step.
 */
export function occupancy(spans: readonly RequestSpan[], nSlots: number, steps: number): number {
  if (nSlots <= 0 || steps <= 0) return 0;
  let busy = 0;
  for (const span of spans) busy += (span.finishStep ?? steps - 1) - span.admitStep + 1;
  return busy / (nSlots * steps);
}

/** When each step ran, in trace microseconds: step i is [start[i], end[i]]. */
export interface StepClock {
  start: number[];
  end: number[];
}

/**
 * Step i ends at its StepStats event's tUs and started stepTimeUs before.
 * Without tUs (a trace recorded without timestamps) steps are laid end to end.
 */
export function deriveStepClock(groups: readonly StepGroup[]): StepClock {
  const start: number[] = [];
  const end: number[] = [];
  let previous = 0;
  for (const group of groups) {
    const last = group.events.at(-1);
    const duration = group.stats?.stepTimeUs ?? 0;
    const stop = Math.max(last?.tUs ?? previous + duration, previous);
    start.push(Math.max(stop - duration, previous));
    end.push(stop);
    previous = stop;
  }
  return { start, end };
}
