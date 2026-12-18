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
export function assignHues(
  groups: readonly StepGroup[],
  paletteSize = PALETTE_SIZE,
): Map<string, number> {
  const hues = new Map<string, number>();
  const holders = new Array<number>(paletteSize).fill(0);
  const live = new Set<string>();

  const take = (requestId: string) => {
    if (live.has(requestId)) return;
    let best = 0;
    for (let i = 1; i < paletteSize; i += 1) {
      if (holders[i] < holders[best]) best = i;
    }
    holders[best] += 1;
    live.add(requestId);
    hues.set(requestId, best);
  };

  const release = (requestId: string) => {
    if (!live.delete(requestId)) return;
    holders[hues.get(requestId)!] -= 1;
  };

  for (const group of groups) {
    for (const event of group.events) {
      if (event.kind === "arrival") {
        take(event.requestId);
        continue;
      }
      const p = event.payload;
      if (p.$case === "admitted") take(p.admitted.requestId);
      else if (p.$case === "finished") release(p.finished.requestId);
      else if (p.$case === "rejected") release(p.rejected.requestId);
    }
  }
  return hues;
}
