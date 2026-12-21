import { FinishReason } from "../gen/inference";
import type { ActiveRequest, ReplayState } from "./state";
import { kvLength } from "./state";
import type { StepGroup } from "../trace/schema";

function activeOf(state: ReplayState): ActiveRequest[] {
  return state.slots.filter(
    (slot): slot is ActiveRequest => slot !== undefined,
  );
}

/**
 * Check one applied step against the engine's own StepStats, mirroring
 * Engine.run in cmd/worker/engine.py. Returns one message per violation, so
 * the viewer can flag a step instead of crashing. A trailing open step
 * (no stats) only gets the per-event checks.
 */
export function checkStepInvariants(
  prev: ReplayState,
  next: ReplayState,
  group: StepGroup,
): string[] {
  const errors: string[] = [];
  const at = `step ${prev.stepIndex}`;

  // Token.index counts from 0 per request; Finished reports the total.
  const generated = new Map(
    activeOf(prev).map((r) => [r.requestId, r.generatedTokens]),
  );
  // Slots cancelled in phase 0 leave before the batch is built. Every other
  // slot active at the start of the step is in the batch, including ones
  // that then finish (EOS, length) or are evicted (rc == 1, nothing sampled).
  const cancelled = new Set<string>();
  for (const event of group.events) {
    if (event.kind !== "engine") continue;
    const p = event.payload;
    if (p.$case === "admitted") {
      generated.set(p.admitted.requestId, 0);
    } else if (p.$case === "token") {
      const { requestId, index } = p.token;
      const before = generated.get(requestId);
      if (before !== index) {
        errors.push(`${at}: ${requestId} token index ${index}, expected ${before}`);
      }
      generated.set(requestId, (before ?? 0) + 1);
    } else if (p.$case === "finished") {
      const { requestId, tokensGenerated, reason } = p.finished;
      const count = generated.get(requestId);
      if (count !== tokensGenerated) {
        errors.push(`${at}: ${requestId} finished with ${tokensGenerated} tokens, replay counted ${count}`);
      }
      if (reason === FinishReason.FINISH_REASON_CANCELLED) cancelled.add(requestId);
    }
  }

  const stats = group.stats;
  if (!stats) return errors;

  // A resync group rebuilt the state from the snapshot itself, so only the
  // totals below say anything; the batch rows depend on the missed events.
  const decodeRows = activeOf(prev).filter(
    (r) => !cancelled.has(r.requestId),
  ).length;
  if (!group.resync && decodeRows !== stats.batchTokens - stats.prefillTokens) {
    errors.push(`${at}: decode rows replay=${decodeRows}, stats=${stats.batchTokens - stats.prefillTokens}`);
  }

  const active = activeOf(next);
  if (active.length !== stats.activeSlots) {
    errors.push(`${at}: activeSlots replay=${active.length}, stats=${stats.activeSlots}`);
  }
  const freeSlots = next.slots.length - active.length;
  if (freeSlots !== stats.freeSlots) {
    errors.push(`${at}: freeSlots replay=${freeSlots}, stats=${stats.freeSlots}`);
  }
  const kvUsed = active.reduce((sum, r) => sum + kvLength(r), 0);
  if (kvUsed !== stats.kvUsed) {
    errors.push(`${at}: kvUsed replay=${kvUsed}, stats=${stats.kvUsed}`);
  }
  // M1 snapshot: each active slot's request and KV length, as the engine
  // holds them. An empty list with active slots is a trace without it.
  if (stats.slots.length > 0 || stats.activeSlots === 0) {
    const snapshot = new Map(stats.slots.map((s) => [s.slotId, s]));
    next.slots.forEach((request, slotId) => {
      const slot = snapshot.get(slotId);
      if (request?.requestId !== slot?.requestId) {
        errors.push(`${at}: slot ${slotId} replay=${request?.requestId ?? "free"}, engine=${slot?.requestId ?? "free"}`);
      } else if (request && slot && kvLength(request) !== slot.nPast) {
        errors.push(`${at}: slot ${slotId} nPast replay=${kvLength(request)}, engine=${slot.nPast}`);
      }
    });
  }
  // Membership, not order: the Go tap publishes Arrived before the request
  // enters the priority queue, so concurrent arrivals (and priorities) can
  // reach the engine in another order. splitWaiting shows the engine's.
  if (stats.waitingIds.length > 0) {
    const waiting = new Set(next.waiting);
    const unknown = stats.waitingIds.filter((id) => !waiting.has(id));
    if (unknown.length > 0 || new Set(stats.waitingIds).size !== stats.waitingIds.length) {
      errors.push(`${at}: engine queue [${stats.waitingIds.join(", ")}] is not a set of waiting arrivals (unknown: ${unknown.join(", ") || "none"})`);
    }
  }
  // Arrivals the engine has not drained yet are in next.waiting but not in
  // stats.waiting (see splitWaiting), so only a lower bound holds.
  if (next.waiting.length < stats.waiting) {
    errors.push(`${at}: waiting replay=${next.waiting.length} < stats=${stats.waiting}`);
  }

  return errors;
}

export function assertStepInvariants(
  prev: ReplayState,
  next: ReplayState,
  group: StepGroup,
): void {
  const errors = checkStepInvariants(prev, next, group);
  if (errors.length > 0) throw new Error(errors.join("\n"));
}
