import type { Playback } from "./store";

/**
 * Longest frame gap to honour in a recorded trace: a backgrounded tab should
 * not leap ahead. Live playback passes Infinity: it must follow real time,
 * and a slow frame under load would otherwise put it behind the engine.
 */
export const MAX_FRAME_SECONDS = 0.1;

export interface FrameScheduler {
  request(callback: (timeMs: number) => void): number;
  cancel(handle: number): void;
}

export const browserFrames: FrameScheduler = {
  request: (callback) => requestAnimationFrame(callback),
  cancel: (handle) => cancelAnimationFrame(handle),
};

/**
 * Drive playback from animation frames. Returns a stop function; call it on
 * unmount (React StrictMode mounts effects twice, which this tolerates).
 * Canvas views redraw from playback/progress rather than hooking in here.
 */
export function startClock(
  playback: Playback,
  frames: FrameScheduler = browserFrames,
  maxFrameSeconds = MAX_FRAME_SECONDS,
): () => void {
  let last: number | undefined;
  let handle = 0;
  let stopped = false;

  const tick = (timeMs: number) => {
    if (stopped) return;
    if (last !== undefined) {
      const seconds = Math.min((timeMs - last) / 1000, maxFrameSeconds);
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
