import { applyStep } from "./reduce";
import type { ReplayState } from "./state";
import type { Timeline } from "./timeline";

/**
 * Caches the last state served, so normal playback costs one applyStep per
 * step instead of a seek, and asking for the same step again returns the
 * same object (stable for React memoisation). Treat returned states as
 * read-only: the next call may build on them.
 */
export class ReplayCursor {
  private readonly timeline: Timeline;
  private step = 0;
  private state: ReplayState;

  constructor(timeline: Timeline) {
    this.timeline = timeline;
    this.state = timeline.seek(0);
  }

  at(step: number): ReplayState {
    if (step === this.step) return this.state;
    if (step === this.step + 1 && step <= this.timeline.length) {
      this.state = applyStep(this.state, this.timeline.group(this.step)!);
    } else {
      this.state = this.timeline.seek(step); // validates the range
    }
    this.step = step;
    return this.state;
  }
}
