import { FinishReason, KvPressure_Kind } from "../gen/inference";
import type { StepGroup } from "../trace/schema";
import type { CompletedRequest, ReplayState } from "./state";

/** A request that left its slot in this step, with what it held in KV. */
export interface FinishedEffect {
  request: CompletedRequest;
  /** KV cells it held when it finished: prompt + generated - 1. */
  kv: number;
  /**
   * Evicted under KV pressure: Finished(ERROR) in a step that sampled no
   * tokens. M1's KvPressure{kind: evict} will replace this inference.
   */
  evicted: boolean;
}

/**
 * What one step did, for the views to animate. Derived from the step group
 * that produced `state` (timeline.group(state.stepIndex - 1)) and from
 * `state` itself; pure, so it is tested without a DOM.
 */
export interface StepEffects {
  /** The admitted request's prompt, computed in this step's forward pass. */
  prefill?: { slotId: number; requestId: string; tokens: number };
  /** Slots whose newest KV cell was computed by this step's decode. */
  decoded: ReadonlySet<number>;
  /** Slots freed in this step, by slot id. */
  finished: ReadonlyMap<number, FinishedEffect>;
  /**
   * The head's prefill was rolled back (llama_decode returned 1): the step
   * prefilled tokens but admitted no one. The request stays at the queue's
   * head. M1's KvPressure{kind: rollback} will replace this inference.
   */
  rollback?: { requestId?: string; tokens: number };
}

export const NO_EFFECTS: StepEffects = { decoded: new Set(), finished: new Map() };

export function stepEffects(group: StepGroup | undefined, state: ReplayState): StepEffects {
  if (!group || group.resync) return NO_EFFECTS;
  const applied = state.stepIndex - 1;
  let prefill: StepEffects["prefill"];
  const sampled = new Set<number>();
  // M1 reports KV pressure; without it, it is inferred below.
  let reported: { rollback?: string; evicted: Set<string> } | undefined;

  for (const event of group.events) {
    if (event.kind !== "engine") continue;
    const payload = event.payload;
    if (payload.$case === "admitted") {
      const { slotId, requestId } = payload.admitted;
      prefill = { slotId, requestId, tokens: payload.admitted.promptTokens || (group.stats?.prefillTokens ?? 0) };
    } else if (payload.$case === "token") {
      sampled.add(payload.token.slotId);
    } else if (payload.$case === "kvPressure") {
      reported ??= { evicted: new Set() };
      const { kind, requestId } = payload.kvPressure;
      if (kind === KvPressure_Kind.KIND_ROLLBACK) reported.rollback = requestId;
      if (kind === KvPressure_Kind.KIND_EVICT) reported.evicted.add(requestId);
    }
  }

  // A token for a slot still busy after the step: its last sample was decoded
  // into KV. The admitted slot's first token comes from its prefill instead.
  const decoded = new Set<number>();
  for (const slotId of sampled) {
    if (slotId !== prefill?.slotId && state.slots[slotId]) decoded.add(slotId);
  }

  const finished = new Map<number, FinishedEffect>();
  for (let i = state.completed.length - 1; i >= 0; i -= 1) {
    const request = state.completed[i];
    if (request.finishedAtStep !== applied) break;
    finished.set(request.slotId, {
      request,
      kv: request.promptTokens + Math.max(request.tokensGenerated - 1, 0),
      evicted: reported
        ? reported.evicted.has(request.requestId)
        : request.reason === FinishReason.FINISH_REASON_ERROR && sampled.size === 0,
    });
  }

  const prefillTokens = group.stats?.prefillTokens ?? 0;
  const rollback = reported
    ? reported.rollback !== undefined ? { requestId: reported.rollback, tokens: prefillTokens } : undefined
    : !prefill && prefillTokens > 0 ? { requestId: state.waiting[0], tokens: prefillTokens } : undefined;

  return { prefill, decoded, finished, rollback };
}
