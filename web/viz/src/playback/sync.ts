import type { StepClock } from "../model/derive";
import type { Playback, PlaybackSnapshot } from "./store";
import { createPlayback } from "./store";

/**
 * Wall-clock playback for comparing traces. The master is an ordinary
 * Playback whose position is trace time in microseconds and whose speed is
 * microseconds per second, so the clock and scrubber work unchanged. Each
 * trace gets a step Playback derived from it (syncToClock), which the
 * single-trace views take as is.
 */

/** Real-time multipliers offered in the comparison view. */
export const TIME_SPEEDS = [0.1, 0.25, 1, 4] as const;
export const DEFAULT_TIME_SPEED = 0.25;

export function createTimePlayback(durationUs: number, rate = DEFAULT_TIME_SPEED): Playback {
  return createPlayback(Math.max(Math.ceil(durationUs), 0), rate * 1_000_000);
}

/** Applied steps at trace time t: the number of steps that ended by t. */
export function stepsEndedBy(end: readonly number[], t: number): number {
  let a = 0;
  let b = end.length;
  while (a < b) {
    const mid = (a + b) >> 1;
    if (end[mid] <= t) a = mid + 1;
    else b = mid;
  }
  return a;
}

/**
 * Trace time → playback position. Between two step ends the position runs
 * linearly from one step to the next, so step k's effects play out while
 * the engine computes step k + 1, as they do in step playback.
 */
export function positionAt(end: readonly number[], t: number): number {
  const n = stepsEndedBy(end, t);
  if (n >= end.length) return end.length;
  const from = n > 0 ? end[n - 1] : 0;
  const span = end[n] - from;
  return span > 0 ? n + Math.max(t - from, 0) / span : n;
}

/** Playback position → trace time; the inverse of positionAt. */
export function timeAt(end: readonly number[], position: number): number {
  if (end.length === 0) return 0;
  const n = Math.min(Math.max(Math.floor(position), 0), end.length);
  if (n >= end.length) return end[end.length - 1];
  const from = n > 0 ? end[n - 1] : 0;
  return from + (position - n) * (end[n] - from);
}

/**
 * A step Playback that follows a wall-clock master. Seeks and steps move
 * the master, so every trace synced to it moves together. Its speed is the
 * master's rate in this trace's mean steps per second, which decides
 * whether its effects animate (playback/progress).
 */
export function syncToClock(master: Playback, clock: StepClock): Playback {
  const { end } = clock;
  // A live clock grows in place: read its length on every use. The master
  // changes (setLength) whenever it grows, which refreshes the snapshot.
  const steps = () => end.length;
  const meanStepUs = () => {
    const n = end.length;
    return n > 0 && end[n - 1] > 0 ? end[n - 1] / n : 1;
  };

  let source: PlaybackSnapshot | undefined;
  let snapshot: PlaybackSnapshot | undefined;
  const getSnapshot = (): PlaybackSnapshot => {
    const m = master.getSnapshot();
    if (m !== source || !snapshot) {
      const length = steps();
      const position = positionAt(end, m.position);
      const next: PlaybackSnapshot = {
        position,
        length,
        // a trace that has finished holds still while the other plays on
        playing: m.playing && position < length,
        speed: m.speed / meanStepUs(),
        scrubbing: m.scrubbing,
      };
      source = m;
      // keep the old object when nothing visible changed, for cheap equality
      snapshot =
        snapshot &&
        snapshot.length === next.length &&
        snapshot.position === next.position &&
        snapshot.playing === next.playing &&
        snapshot.speed === next.speed &&
        snapshot.scrubbing === next.scrubbing
          ? snapshot
          : next;
    }
    return snapshot;
  };

  const synced: Playback = {
    getSnapshot,
    subscribe: master.subscribe,
    play: master.play,
    pause: master.pause,
    toggle: master.toggle,
    seek(position) {
      if (!Number.isFinite(position)) return;
      master.seek(timeAt(end, Math.min(Math.max(position, 0), steps())));
    },
    stepBy(delta) {
      const step = Math.min(Math.max(Math.floor(getSnapshot().position) + Math.trunc(delta), 0), steps());
      master.pause();
      master.seek(timeAt(end, step));
    },
    setSpeed: (perSecond) => master.setSpeed(perSecond * meanStepUs()),
    setScrubbing: master.setScrubbing,
    advance: () => {
      // the master's clock drives time; a synced view has no clock of its own
    },
  };
  return synced;
}

/**
 * The trace time of the next (or previous) step end in any of the clocks,
 * so stepping in the comparison lands on the next moment anything changes.
 */
export function nextStepEnd(clocks: readonly StepClock[], t: number, direction: 1 | -1): number | undefined {
  let best: number | undefined;
  for (const { end } of clocks) {
    if (direction > 0) {
      const i = stepsEndedBy(end, t);
      if (i < end.length && (best === undefined || end[i] < best)) best = end[i];
    } else {
      // the last end strictly before t
      let a = 0;
      let b = end.length;
      while (a < b) {
        const mid = (a + b) >> 1;
        if (end[mid] < t) a = mid + 1;
        else b = mid;
      }
      if (a > 0 && (best === undefined || end[a - 1] > best)) best = end[a - 1];
    }
  }
  return best;
}

/**
 * Where a live playhead that was waiting at the newest step (`held`, at
 * trace time `t`) should go when more steps arrive: the start of the first
 * new step. The view already sat through the idle stretch in real time, so
 * playing the (capped) gap again would put it behind just as load starts.
 * Undefined when it was not waiting or nothing was skipped.
 */
export function resumeAfterIdle(clock: StepClock, t: number, held: boolean): number | undefined {
  if (!held) return undefined;
  const next = clock.start[stepsEndedBy(clock.end, t)];
  return next !== undefined && next > t ? next : undefined;
}
