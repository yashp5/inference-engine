import type { StepGroup } from "../trace/schema";

/** Ids up to this length are shown as they are (recorder traces use R1, R2…). */
const SHORT_ID = 8;

/**
 * Short display names for request ids. The Go tap passes the gateway's
 * UUIDv7s through, which are unreadable in a slot row, so each long id gets
 * R1, R2… in order of first appearance (arrival, or admission/snapshot when
 * the trace has no gateway events). Short ids keep their own name.
 */
export class RequestLabeler {
  readonly labels = new Map<string, string>();
  private next = 1;

  add(group: StepGroup): void {
    if (group.resync && group.stats) {
      for (const s of group.stats.slots) this.see(s.requestId);
      for (const id of group.stats.waitingIds) this.see(id);
    }
    for (const event of group.events) {
      if (event.kind === "arrival") {
        this.see(event.requestId);
        continue;
      }
      const p = event.payload;
      if (p.$case === "admitted") this.see(p.admitted.requestId);
      else if (p.$case === "rejected") this.see(p.rejected.requestId);
      else if (p.$case === "finished") this.see(p.finished.requestId);
    }
  }

  private see(id: string): void {
    if (id.length > SHORT_ID && !this.labels.has(id)) this.labels.set(id, `R${this.next++}`);
  }
}

export function assignLabels(groups: readonly StepGroup[]): Map<string, string> {
  const labeler = new RequestLabeler();
  for (const group of groups) labeler.add(group);
  return labeler.labels;
}

/** What the viewer shows for a request id. */
export function requestLabel(trace: { labels: Map<string, string> }, requestId: string): string {
  return trace.labels.get(requestId) ?? requestId;
}
