import type { ReplayState } from "./state";
import type { StepGroup } from "../trace/schema";

/**
 * Apply one step group. Pure: returns a new state and never throws on
 * inconsistent data; check the result with model/invariants.
 */
export function applyStep(state: ReplayState, group: StepGroup): ReplayState {
  const next = structuredClone(state);
  const stats = group.stats;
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
        // Exactly one admission per step, so the step's prefill is its prompt.
        const promptTokens = stats?.prefillTokens ?? 0;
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
    }
  }

  next.stepIndex += 1;
  return next;
}
