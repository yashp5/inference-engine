/*
the next implementation is derive.ts,
which builds request spans and TTFT data for the history and comparison views.
*/

export function deriveRequestSpans(groups: StepGroup[]): RequestSpan[] {
  const spans = new Map<string, RequestSpan>();
  const arrivals = new Map<string, number>();

  groups.forEach((group, groupIndex) => {
    for (const event of group.events) {
      if (event.kind === "arrival" && event.tUs !== undefined) {
        arrivals.set(event.requestId, event.tUs);
        continue;
      }

      if (event.kind !== "engine") continue;
      const payload = event.payload;

      if (payload.$case === "admitted") {
        const { requestId, slotId } = payload.admitted;
        spans.set(requestId, { requestId, slotId, admitStep: groupIndex });
      }

      if (payload.$case === "token") {
        const span = spans.get(payload.token.requestId);
        const arrivedAt = arrivals.get(payload.token.requestId);

        if (span && arrivedAt !== undefined && span.ttftUs === undefined && event.tUs !== undefined) {
          span.ttftUs = event.tUs - arrivedAt;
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
