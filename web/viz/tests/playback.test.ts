import { expect, test, vi } from "vitest";
import { startClock } from "../src/playback/clock";
import type { FrameScheduler } from "../src/playback/clock";
import { createPlayback, fractionOf, stepOf } from "../src/playback/store";

test("advance moves by speed × seconds and stops at the end", () => {
  const playback = createPlayback(10, 4);
  playback.advance(1);
  expect(playback.getSnapshot().position).toBe(0); // paused: no movement

  playback.play();
  playback.advance(0.5);
  expect(stepOf(playback.getSnapshot())).toBe(2);
  playback.advance(0.1);
  expect(fractionOf(playback.getSnapshot())).toBeCloseTo(0.4);

  playback.advance(100);
  expect(playback.getSnapshot()).toMatchObject({ position: 10, playing: false });

  playback.play(); // from the end restarts
  expect(playback.getSnapshot()).toMatchObject({ position: 0, playing: true });
});

test("stepBy pauses and moves whole steps; seek clamps", () => {
  const playback = createPlayback(5);
  playback.play();
  playback.seek(2.7);
  expect(playback.getSnapshot().playing).toBe(true);

  playback.stepBy(1);
  expect(playback.getSnapshot()).toMatchObject({ position: 3, playing: false });
  playback.stepBy(-10);
  expect(playback.getSnapshot().position).toBe(0);
  playback.seek(99);
  expect(playback.getSnapshot().position).toBe(5);
  expect(() => playback.setSpeed(0)).toThrow(RangeError);
});

test("listeners fire only on change, and snapshots are replaced, not mutated", () => {
  const playback = createPlayback(5);
  const listener = vi.fn();
  const unsubscribe = playback.subscribe(listener);
  const before = playback.getSnapshot();

  playback.pause(); // already paused
  playback.seek(0); // already at 0
  expect(listener).not.toHaveBeenCalled();

  playback.seek(1);
  expect(listener).toHaveBeenCalledTimes(1);
  expect(before.position).toBe(0);
  expect(playback.getSnapshot()).not.toBe(before);

  unsubscribe();
  playback.seek(2);
  expect(listener).toHaveBeenCalledTimes(1);
});

test("an empty trace never plays", () => {
  const playback = createPlayback(0);
  playback.play();
  expect(playback.getSnapshot().playing).toBe(false);
});

function fakeFrames() {
  const queue = new Map<number, (t: number) => void>();
  let next = 1;
  const frames: FrameScheduler = {
    request: (cb) => (queue.set(next, cb), next++),
    cancel: (h) => void queue.delete(h),
  };
  const fire = (t: number) => {
    const callbacks = [...queue.values()];
    queue.clear();
    for (const cb of callbacks) cb(t);
  };
  return { frames, fire, pending: () => queue.size };
}

test("the clock advances by frame time, caps long gaps, and stops cleanly", () => {
  const playback = createPlayback(100, 10);
  const { frames, fire, pending } = fakeFrames();
  const stop = startClock(playback, frames);
  playback.play();

  fire(1000); // first frame only records the time
  fire(1050); // 50 ms × 10 steps/s
  expect(playback.getSnapshot().position).toBeCloseTo(0.5);
  fire(6050); // 5 s gap is capped at 100 ms
  expect(playback.getSnapshot().position).toBeCloseTo(1.5);

  stop();
  expect(pending()).toBe(0);
  fire(7000);
  expect(playback.getSnapshot().position).toBeCloseTo(1.5);
});

test("an uncapped clock (live) keeps every millisecond of a slow frame", () => {
  const playback = createPlayback(10_000_000, 1_000_000, { live: true });
  const { frames, fire } = fakeFrames();
  startClock(playback, frames, Infinity);
  playback.play();
  fire(1000);
  fire(1250); // a 250 ms frame under load counts in full at 1×
  expect(playback.getSnapshot().position).toBeCloseTo(250_000);
});
