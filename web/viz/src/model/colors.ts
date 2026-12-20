import type { StepGroup } from "../trace/schema";

/**
 * Number of request hues: the 8-slot categorical palette in index.css
 * (--hue-0 … --hue-7), used in its fixed order and never extended. A
 * closed-loop recording at concurrency c has at most c requests live, so
 * c = 8 never shares a hue. Past that, hues are shared and the request id
 * label carries identity.
 */
export const PALETTE_SIZE = 8;

/**
 * Assign every request a hue index in one pass over the trace, so a request
 * keeps its colour however the viewer seeks. On arrival a request takes the
 * lowest index no live request holds; finishing or being rejected frees it.
 * If every index is taken, it shares the one with the fewest holders.
 * Requests with no arrival event (live traces without gateway events) get a
 * hue when they are admitted.
 */
export class HueAssigner {
  readonly hues = new Map<string, number>();
  private readonly holders: number[];
  private readonly live = new Set<string>();

  constructor(paletteSize = PALETTE_SIZE) {
    this.holders = new Array<number>(paletteSize).fill(0);
  }

  add(group: StepGroup): void {
    if (group.resync && group.stats) {
      // after a gap: whoever the snapshot holds or queues is live, no one else
      const now = new Set([...group.stats.slots.map((s) => s.requestId), ...group.stats.waitingIds]);
      for (const id of [...this.live]) if (!now.has(id)) this.release(id);
      for (const id of now) this.take(id);
      return;
    }
    for (const event of group.events) {
      if (event.kind === "arrival") {
        this.take(event.requestId);
        continue;
      }
      const p = event.payload;
      if (p.$case === "admitted") this.take(p.admitted.requestId);
      else if (p.$case === "finished") this.release(p.finished.requestId);
      else if (p.$case === "rejected") this.release(p.rejected.requestId);
    }
  }

  private take(requestId: string): void {
    if (this.live.has(requestId)) return;
    let best = 0;
    for (let i = 1; i < this.holders.length; i += 1) {
      if (this.holders[i] < this.holders[best]) best = i;
    }
    this.holders[best] += 1;
    this.live.add(requestId);
    this.hues.set(requestId, best);
  }

  private release(requestId: string): void {
    if (!this.live.delete(requestId)) return;
    this.holders[this.hues.get(requestId)!] -= 1;
  }
}

export function assignHues(
  groups: readonly StepGroup[],
  paletteSize = PALETTE_SIZE,
): Map<string, number> {
  const assigner = new HueAssigner(paletteSize);
  for (const group of groups) assigner.add(group);
  return assigner.hues;
}
