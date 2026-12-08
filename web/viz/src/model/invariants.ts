import type { ReplayState } from "./state";
import type { StepGroup } from "../trace/schema";

export function assertStepInvariants(
  state: ReplayState,
  group: StepGroup,
): void {
  const stats = group.stats;
  if (!stats) return; // trailing open step

  const active = state.slots.filter(
    (slot): slot is NonNullable<typeof slot> => slot !== undefined,
  );
  if (active.length !== stats.activeSlots) {
    throw new Error(`active slots: expected ${stats.activeSlots}, got ${active.length}`);
  }

  const kvUsed = active.reduce(
    (total, slot) => total + slot.promptTokens + slot.generatedTokens - 1,
    0,
  );
  if (kvUsed !== stats.kvUsed) {
    throw new Error(`KV usage: expected ${stats.kvUsed}, got ${kvUsed}`);
  }
}
