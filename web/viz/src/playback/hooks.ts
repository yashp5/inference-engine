import { useEffect, useSyncExternalStore } from "react";
import type { ReplayCursor } from "../model/cursor";
import type { ReplayState } from "../model/state";
import { startClock } from "./clock";
import type { Playback, PlaybackSnapshot } from "./store";
import { stepOf } from "./store";

/**
 * Subscribe to one value derived from the playback snapshot. The selector
 * must return a primitive (or a stable object): React re-renders only when
 * it changes, so useStep stays quiet between steps while the clock ticks.
 */
export function usePlaybackValue<T>(
  playback: Playback,
  select: (snapshot: PlaybackSnapshot) => T,
): T {
  return useSyncExternalStore(playback.subscribe, () =>
    select(playback.getSnapshot()),
  );
}

/** The integer step; re-renders once per step. */
export function useStep(playback: Playback): number {
  return usePlaybackValue(playback, stepOf);
}

/** The state at the current step; re-renders once per step. */
export function useReplayState(
  playback: Playback,
  cursor: ReplayCursor,
): ReplayState {
  return cursor.at(useStep(playback));
}

/** Run the clock for as long as the component is mounted. */
export function useClock(playback: Playback, maxFrameSeconds?: number): void {
  useEffect(() => startClock(playback, undefined, maxFrameSeconds), [playback, maxFrameSeconds]);
}
