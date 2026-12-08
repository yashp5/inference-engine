import type { ReplayState } from "./state";
import { createInitialState } from "./state";
import { applyStep } from "./reduce";
import type { StepGroup } from "../trace/schema";

const CHECKPOINT_INTERVAL = 50;

export class Timeline {
  private readonly groups: StepGroup[];
  private readonly checkpoints = new Map<number, ReplayState>();

  constructor(groups: readonly StepGroup[], initialState: ReplayState) {
    // Own the input so later caller mutations cannot invalidate checkpoints.
    this.groups = structuredClone([...groups]);
    let state = structuredClone(initialState);
    this.checkpoints.set(0, structuredClone(state));

    for (let index = 0; index < this.groups.length; index += 1) {
      state = applyStep(state, this.groups[index]);
      const appliedGroups = index + 1;
      if (appliedGroups % CHECKPOINT_INTERVAL === 0) {
        this.checkpoints.set(appliedGroups, structuredClone(state));
      }
    }
  }

  get length(): number {
    return this.groups.length;
  }

  /**
   * Return the state after applying the first n groups.
   * seek(0) is the initial state; seek(length) includes the final group,
   * including an unfinished group without stats. At most 49 groups replay.
   * The returned state is independent of the stored checkpoints.
   */
  seek(n: number): ReplayState {
    if (!Number.isInteger(n) || n < 0 || n > this.groups.length) {
      throw new RangeError(
        `Group count must be an integer between 0 and ${this.groups.length}; received ${n}`,
      );
    }

    const checkpointIndex =
      Math.floor(n / CHECKPOINT_INTERVAL) * CHECKPOINT_INTERVAL;
    const checkpoint = this.checkpoints.get(checkpointIndex);
    if (!checkpoint) {
      throw new Error(`Missing checkpoint at group ${checkpointIndex}`);
    }

    let state = structuredClone(checkpoint);
    for (let index = checkpointIndex; index < n; index += 1) {
      state = applyStep(state, this.groups[index]);
    }
    return state;
  }
}

export function createTimeline(
  groups: readonly StepGroup[],
  nSlots: number,
): Timeline {
  return new Timeline(groups, createInitialState(nSlots));
}
