import type { Playback } from "./store";

/** Longest frame gap to honour; a backgrounded tab should not leap ahead. */
const MAX_FRAME_SECONDS = 0.1;

export interface FrameScheduler {
  request(callback: (timeMs: number) => void): number;
  cancel(handle: number): void;
}

const browserFrames: FrameScheduler = {
  request: (callback) => requestAnimationFrame(callback),
  cancel: (handle) => cancelAnimationFrame(handle),
};

/**
 * Drive playback from animation frames. Returns a stop function; call it on
 * unmount (React StrictMode mounts effects twice, which this tolerates).
 * Canvas views (F3+) should run their own rAF and read the store, rather
 * than hook in here.
 */
export function startClock(
  playback: Playback,
  frames: FrameScheduler = browserFrames,
): () => void {
  let last: number | undefined;
  let handle = 0;
  let stopped = false;

  const tick = (timeMs: number) => {
    if (stopped) return;
    if (last !== undefined) {
      const seconds = Math.min((timeMs - last) / 1000, MAX_FRAME_SECONDS);
      playback.advance(seconds);
    }
    last = timeMs;
    handle = frames.request(tick);
  };
  handle = frames.request(tick);

  return () => {
    stopped = true;
    frames.cancel(handle);
  };
}
