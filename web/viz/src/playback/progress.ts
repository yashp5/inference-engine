import type { FrameScheduler } from "./clock";
import { browserFrames } from "./clock";
import type { Playback, PlaybackSnapshot } from "./store";
import { fractionOf, stepOf } from "./store";

/** Effects play out below this speed (steps per second); above it they would only flicker. */
export const ANIMATE_BELOW_SPEED = 16;

/** How long a manual single step's effects take, in milliseconds. */
export const MANUAL_STEP_MS = 450;

/**
 * How far the effects of the step that produced the shown state have played,
 * in [0, 1]. The shown state is seek(step); its effects belong to
 * group(step - 1), which the views animate while position runs from step to
 * step + 1. Paused, scrubbing, fast or reduced-motion: 1, the settled picture.
 */
export function progressOf(snapshot: PlaybackSnapshot, manualElapsedMs?: number): number {
  if (snapshot.scrubbing) return 1;
  if (snapshot.playing) return snapshot.speed < ANIMATE_BELOW_SPEED ? fractionOf(snapshot) : 1;
  if (manualElapsedMs !== undefined) return Math.min(Math.max(manualElapsedMs / MANUAL_STEP_MS, 0), 1);
  return 1;
}

/**
 * Per-frame progress for canvas views. It changes every frame, so views
 * subscribe and redraw rather than re-render through React.
 */
export interface Progress {
  get(): number;
  /** The step whose effects get() measures: the shown step, seek(step). */
  step(): number;
  subscribe(listener: () => void): () => void;
}

export interface ProgressOptions {
  frames?: FrameScheduler;
  now?: () => number;
  reducedMotion?: () => boolean;
}

function prefersReducedMotion(): boolean {
  return typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function createProgress(playback: Playback, options: ProgressOptions = {}): Progress {
  const frames = options.frames ?? browserFrames;
  const now = options.now ?? (() => performance.now());
  const reducedMotion = options.reducedMotion ?? prefersReducedMotion;
  const listeners = new Set<() => void>();

  let previous = playback.getSnapshot();
  let manualStart: number | undefined;
  let handle: number | undefined;
  let value = 1;
  let detach: (() => void) | undefined;

  const notify = () => {
    for (const listener of listeners) listener();
  };
  const compute = () => {
    if (reducedMotion()) return 1;
    return progressOf(playback.getSnapshot(), manualStart === undefined ? undefined : now() - manualStart);
  };
  const update = () => {
    const next = compute();
    if (next === value) return;
    value = next;
    notify();
  };
  const stopFrames = () => {
    if (handle !== undefined) frames.cancel(handle);
    handle = undefined;
  };
  const tick = () => {
    handle = undefined;
    update();
    if (value < 1 && manualStart !== undefined) handle = frames.request(tick);
    else manualStart = undefined;
  };

  const onPlayback = () => {
    const snapshot = playback.getSnapshot();
    const moved = stepOf(snapshot) !== stepOf(previous);
    // A paused move of exactly one step forward (Step ›, →) plays that
    // step's effects on its own timer; any other move settles them.
    const steppedOnce =
      !snapshot.playing && !snapshot.scrubbing && !previous.scrubbing &&
      stepOf(snapshot) === stepOf(previous) + 1;
    previous = snapshot;
    if (snapshot.playing || snapshot.scrubbing || moved) {
      stopFrames();
      manualStart = undefined;
    }
    if (steppedOnce && !reducedMotion()) {
      manualStart = now();
      handle = frames.request(tick);
    }
    update();
  };

  // Attached to playback only while someone listens, so a remount (React
  // StrictMode runs effects twice) needs no dispose.
  return {
    get: () => (detach ? value : compute()),
    step: () => stepOf(playback.getSnapshot()),
    subscribe(listener) {
      if (!detach) {
        previous = playback.getSnapshot();
        value = compute();
        detach = playback.subscribe(onPlayback);
      }
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
        if (listeners.size === 0 && detach) {
          detach();
          detach = undefined;
          stopFrames();
          manualStart = undefined;
        }
      };
    },
  };
}
