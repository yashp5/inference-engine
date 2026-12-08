import type { ReplayState } from "./state";
import type { StepGroup } from "../trace/schema";

export function applyStep(state: ReplayState, group: StepGroup): ReplayState {
  const next = structuredClone(state);
  const stats = group.stats;

  for (const event of group.events) {
    if (event.kind === "arrival") {
      next.waiting.push(event.requestId);
      continue;
    }

    const payload = event.payload;
    switch (payload.$case) {
      case "admitted": {
        const { requestId, slotId } = payload.admitted;
        const promptTokens = stats?.prefillTokens ?? 0;
        next.waiting = next.waiting.filter((id) => id !== requestId);
        next.slots[slotId] = {
          requestId,
          slotId,
          promptTokens,
          generatedTokens: 0,
          text: "",
          admittedAtStep: next.stepIndex + 1,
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
            tokensGenerated: finished.tokensGenerated,
            admittedAtStep: active.admittedAtStep,
            finishedAtStep: next.stepIndex + 1,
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

  // validations
  if (stats) {
    // Only slots active at the start contribute decode tokens. Cancellations
    // remove slots without sampling; EOS/max-length finishes still contribute
    // their sampled token even though the slot is cleared before stats.
    const decodeTokens = state.slots.reduce((count, request) => {
      if (request === undefined) return count;
      const remainsActive =
        next.slots[request.slotId]?.requestId === request.requestId;
      const sampled = group.events.some(
        (event) =>
          event.kind !== "arrival" &&
          event.payload.$case === "token" &&
          event.payload.token.slotId === request.slotId &&
          event.payload.token.requestId === request.requestId,
      );
      return count + (remainsActive || sampled ? 1 : 0);
    }, 0);
    if (decodeTokens !== stats.batchTokens - stats.prefillTokens) {
      throw new Error(
        `decodeTokens mismatch: replay=${decodeTokens}, stats=${stats.batchTokens - stats.prefillTokens}`,
      );
    }

    const active = next.slots.filter(
      (request): request is NonNullable<typeof request> => request !== undefined,
    );
    // The slots array is initialized with header.nSlots entries.
    const freeSlots = state.slots.length - active.length;
    const kvUsed = active.reduce(
      (sum, request) => sum + request.promptTokens + request.generatedTokens - 1,
      0,
    );

    if (active.length !== stats.activeSlots) {
      throw new Error(
        `activeSlots mismatch: replay=${active.length}, stats=${stats.activeSlots}`,
      );
    }
    if (freeSlots !== stats.freeSlots) {
      throw new Error(
        `freeSlots mismatch: replay=${freeSlots}, stats=${stats.freeSlots}`,
      );
    }
    if (kvUsed !== stats.kvUsed) {
      throw new Error(
        `kvUsed mismatch: replay=${kvUsed}, stats=${stats.kvUsed}`,
      );
    }
  }

  next.stepIndex += 1;
  return next;
}
