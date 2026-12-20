import type { StepStats } from "../gen/inference";
import type { ActiveRequest, ReplayState } from "./state";
import { COMPLETED_KEEP } from "./state";
import type { StepGroup } from "../trace/schema";

/**
 * Rebuild slots and the queue from a StepStats snapshot (live resync). A
 * request still in the slot it held keeps its text and admit step; one the
 * viewer never saw admitted starts here. Requests that left during the gap
 * are dropped without a completion: their finish was not seen.
 */
function resync(state: ReplayState, stats: StepStats): ReplayState {
  const next = structuredClone(state);
  const step = state.stepIndex;
  next.slots = next.slots.map(() => undefined);
  for (const slot of stats.slots) {
    if (slot.slotId < 0 || slot.slotId >= next.slots.length) continue;
    const before = state.slots[slot.slotId];
    const same = before?.requestId === slot.requestId;
    const request: ActiveRequest = {
      requestId: slot.requestId,
      slotId: slot.slotId,
      promptTokens: slot.promptTokens,
      generatedTokens: slot.tokensGenerated,
      text: same ? before.text : "",
      admittedAtStep: same ? before.admittedAtStep : step,
    };
    next.slots[slot.slotId] = request;
  }
  // Keep arrivals the engine has not drained yet, after its own queue.
  const placed = new Set([...stats.waitingIds, ...stats.slots.map((s) => s.requestId)]);
  next.waiting = [...stats.waitingIds, ...state.waiting.filter((id) => !placed.has(id))];
  next.stats = stats;
  next.stepIndex += 1;
  return next;
}

/**
 * Apply one step group. Pure: returns a new state and never throws on
 * inconsistent data; check the result with model/invariants.
 */
export function applyStep(state: ReplayState, group: StepGroup): ReplayState {
  const stats = group.stats;
  if (group.resync && stats) return resync(state, stats);
  const next = structuredClone(state);
  const step = state.stepIndex;

  for (const event of group.events) {
    if (event.kind === "arrival") {
      next.waiting.push(event.requestId);
      continue;
    }

    const payload = event.payload;
    switch (payload.$case) {
      case "admitted": {
        const { requestId, slotId } = payload.admitted;
        // M1 sends the prompt length. Before that, exactly one admission per
        // step makes the step's prefill its prompt.
        const promptTokens = payload.admitted.promptTokens || (stats?.prefillTokens ?? 0);
        next.waiting = next.waiting.filter((id) => id !== requestId);
        next.slots[slotId] = {
          requestId,
          slotId,
          promptTokens,
          generatedTokens: 0,
          text: "",
          admittedAtStep: step,
        };
        break;
      }

      case "token": {
        const token = payload.token;
        const active = next.slots[token.slotId];
        if (active?.requestId === token.requestId) {
          active.generatedTokens += 1;
          active.text += token.text;
        }
        break;
      }

      case "finished": {
        const finished = payload.finished;
        const active = next.slots[finished.slotId];
        if (active?.requestId === finished.requestId) {
          next.completed.push({
            requestId: finished.requestId,
            slotId: finished.slotId,
            reason: finished.reason,
            promptTokens: active.promptTokens,
            tokensGenerated: finished.tokensGenerated,
            admittedAtStep: active.admittedAtStep,
            finishedAtStep: step,
          });
          next.completedCount += 1;
          if (next.completed.length > COMPLETED_KEEP) next.completed.shift();
          next.slots[finished.slotId] = undefined;
        }
        break;
      }

      case "rejected":
        next.waiting = next.waiting.filter(
          (id) => id !== payload.rejected.requestId,
        );
        break;

      case "stats":
        next.stats = payload.stats;
        break;

      // KvPressure only labels what Finished/the queue already show;
      // EngineInfo describes the session (the header carries it).
      case "kvPressure":
      case "info":
        break;
    }
  }

  next.stepIndex += 1;
  return next;
}
