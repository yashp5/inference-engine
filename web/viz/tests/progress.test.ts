import { expect, test } from "vitest";
import type { FrameScheduler } from "../src/playback/clock";
import { createProgress, MANUAL_STEP_MS, progressOf } from "../src/playback/progress";
import { createPlayback } from "../src/playback/store";

/** Frames that run only when the test says so, with a clock it controls. */
function fakeFrames() {
  let time = 0;
  let pending: Array<() => void> = [];
  const frames: FrameScheduler = {
    request(callback) {
      pending.push(() => callback(time));
      return pending.length;
    },
    cancel() {
      pending = [];
    },
  };
  const advance = (ms: number) => {
    time += ms;
    const run = pending;
    pending = [];
    for (const callback of run) callback();
  };
  return { frames, now: () => time, advance, pending: () => pending.length };
}

test("progressOf: playing slowly follows the fraction; anything else settles", () => {
  const base = { position: 3.25, length: 10, playing: true, speed: 4, scrubbing: false };
  expect(progressOf(base)).toBeCloseTo(0.25);
  expect(progressOf({ ...base, speed: 16 })).toBe(1);
  expect(progressOf({ ...base, scrubbing: true })).toBe(1);
  expect(progressOf({ ...base, playing: false })).toBe(1);
  expect(progressOf({ ...base, playing: false }, MANUAL_STEP_MS / 2)).toBeCloseTo(0.5);
  expect(progressOf({ ...base, playing: false }, MANUAL_STEP_MS * 3)).toBe(1);
});

test("a manual single step plays its effects on a timer, then stops asking for frames", () => {
  const playback = createPlayback(10, 4);
  const clock = fakeFrames();
  const progress = createProgress(playback, { ...clock, reducedMotion: () => false });
  const seen: number[] = [];
  const off = progress.subscribe(() => seen.push(progress.get()));
  expect(progress.get()).toBe(1);

  playback.stepBy(1);
  expect(progress.get()).toBe(0);
  clock.advance(MANUAL_STEP_MS / 2);
  expect(progress.get()).toBeCloseTo(0.5);
  clock.advance(MANUAL_STEP_MS);
  expect(progress.get()).toBe(1);
  expect(clock.pending()).toBe(0);
  expect(seen[0]).toBe(0);
  expect(seen.at(-1)).toBe(1);

  // stepping back, or several steps, settles at once
  playback.stepBy(-1);
  expect(progress.get()).toBe(1);
  playback.stepBy(5);
  expect(progress.get()).toBe(1);
  off();
});

test("playing follows the position; fast, scrubbing and reduced motion settle", () => {
  const playback = createPlayback(10, 4);
  const clock = fakeFrames();
  let reduced = false;
  const progress = createProgress(playback, { ...clock, reducedMotion: () => reduced });
  const off = progress.subscribe(() => {});

  playback.play();
  playback.advance(0.1); // 0.4 steps
  expect(progress.get()).toBeCloseTo(0.4);
  playback.setSpeed(64);
  expect(progress.get()).toBe(1);
  playback.setSpeed(4);
  playback.advance(0.05);
  expect(progress.get()).toBeCloseTo(0.6);
  playback.pause();
  expect(progress.get()).toBe(1);

  playback.setScrubbing(true);
  playback.seek(4);
  playback.setScrubbing(false);
  expect(progress.get()).toBe(1);

  reduced = true;
  playback.stepBy(1);
  expect(progress.get()).toBe(1);
  off();
});

test("it detaches from playback when the last listener leaves, and reattaches", () => {
  const playback = createPlayback(10, 4);
  const clock = fakeFrames();
  const progress = createProgress(playback, { ...clock, reducedMotion: () => false });
  const off = progress.subscribe(() => {});
  playback.stepBy(1);
  expect(clock.pending()).toBe(1);
  off(); // StrictMode-style unmount mid-animation
  expect(clock.pending()).toBe(0);
  expect(progress.get()).toBe(1);

  const again = progress.subscribe(() => {});
  playback.stepBy(1);
  expect(progress.get()).toBe(0);
  again();
});
