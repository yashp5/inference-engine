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
        }
      }
    }
  });

  return [...spans.values()];
}
