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
 * Builds spans one step group at a time, so a live trace can grow. Requests
 * that never reach a slot (rejected, or still waiting) get no span.
 */
export class SpanBuilder {
  readonly spans: RequestSpan[] = [];
  private readonly open = new Map<string, RequestSpan>();
  private readonly byId = new Map<string, RequestSpan>();
  private readonly arrivals = new Map<string, number>();

  add(group: StepGroup, groupIndex: number): void {
    if (group.resync && group.stats) {
      this.resync(group.stats.slots, groupIndex);
      return;
    }
    for (const event of group.events) {
      if (event.kind === "arrival") {
        if (event.tUs !== undefined) this.arrivals.set(event.requestId, event.tUs);
        continue;
      }
      const payload = event.payload;
      if (payload.$case === "admitted") {
        const { requestId, slotId } = payload.admitted;
        this.start({ requestId, slotId, admitStep: groupIndex, arrivedUs: this.arrivals.get(requestId) });
      } else if (payload.$case === "token") {
        const span = this.byId.get(payload.token.requestId);
        if (span && span.ttftUs === undefined && span.arrivedUs !== undefined && event.tUs !== undefined) {
          span.ttftUs = event.tUs - span.arrivedUs;
        }
      } else if (payload.$case === "finished") {
        const span = this.byId.get(payload.finished.requestId);
        if (span) {
          span.finishStep = groupIndex;
          span.reason = payload.finished.reason;
          span.tokens = payload.finished.tokensGenerated;
          this.open.delete(span.requestId);
        }
      }
    }
  }

  /**
   * Requests seen in a slot snapshot without their admission start a span
   * here. Spans whose request vanished during the gap end here, with no
   * reason, since the finish was missed.
   */
  resync(slots: readonly { slotId: number; requestId: string }[], groupIndex: number): void {
    const present = new Map(slots.map((s) => [s.requestId, s.slotId]));
    for (const span of [...this.open.values()]) {
      if (present.get(span.requestId) !== span.slotId) {
        span.finishStep = groupIndex;
        this.open.delete(span.requestId);
      }
    }
    for (const [requestId, slotId] of present) {
      if (!this.open.has(requestId)) {
        this.start({ requestId, slotId, admitStep: groupIndex, arrivedUs: this.arrivals.get(requestId) });
      }
    }
  }

  private start(span: RequestSpan): void {
    this.spans.push(span);
    this.open.set(span.requestId, span);
    this.byId.set(span.requestId, span);
    this.arrivals.delete(span.requestId);
  }
}

/** All spans of a whole trace in one pass. */
export function deriveRequestSpans(groups: readonly StepGroup[]): RequestSpan[] {
  const builder = new SpanBuilder();
  groups.forEach((group, i) => builder.add(group, i));
  return builder.spans;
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
 * Appends in place, so a live trace's clock grows.
 */
export function appendStepClock(clock: StepClock, group: StepGroup): void {
  const previous = clock.end.at(-1) ?? 0;
  const last = group.events.at(-1);
  const duration = group.stats?.stepTimeUs ?? 0;
  const stop = Math.max(last?.tUs ?? previous + duration, previous);
  clock.start.push(Math.max(stop - duration, previous));
  clock.end.push(stop);
}

export function deriveStepClock(groups: readonly StepGroup[]): StepClock {
  const clock: StepClock = { start: [], end: [] };
  for (const group of groups) appendStepClock(clock, group);
  return clock;
}
