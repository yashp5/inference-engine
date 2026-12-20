import type { ReplayState } from "./state";
import { createInitialState } from "./state";
import { applyStep } from "./reduce";
import { checkStepInvariants } from "./invariants";
import type { StepGroup } from "../trace/schema";

const CHECKPOINT_INTERVAL = 50;

export class Timeline {
  private readonly groups: StepGroup[] = [];
  private readonly checkpoints = new Map<number, ReplayState>();
  private readonly found = new Map<number, readonly string[]>();
  /** The state after every group so far, for append. */
  private last: ReplayState;

  constructor(groups: readonly StepGroup[], initialState: ReplayState) {
    this.last = structuredClone(initialState);
    this.checkpoints.set(0, structuredClone(this.last));
    // Own the input so later caller mutations cannot invalidate checkpoints.
    for (const group of structuredClone([...groups])) this.append(group);
  }

  /** Invariant violations by 0-based group index; empty for a clean trace. */
  get violations(): ReadonlyMap<number, readonly string[]> {
    return this.found;
  }

  /**
   * Add one closed step at the end (live mode). The timeline keeps the
   * group as is: the caller must not mutate it afterwards.
   */
  append(group: StepGroup): void {
    const index = this.groups.length;
    const next = applyStep(this.last, group);
    const errors = checkStepInvariants(this.last, next, group);
    if (errors.length > 0) this.found.set(index, errors);
    this.groups.push(group);
    this.last = next;
    if ((index + 1) % CHECKPOINT_INTERVAL === 0) {
      this.checkpoints.set(index + 1, structuredClone(next));
    }
  }

  get length(): number {
    return this.groups.length;
  }

  /**
   * The group at a 0-based index: the step that turns seek(index) into
   * seek(index + 1). Read-only; do not mutate it.
   */
  group(index: number): StepGroup | undefined {
    return this.groups[index];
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
