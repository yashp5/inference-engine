/** Playback speeds, in steps per second. */
export const SPEEDS = [1, 4, 16, 64] as const;
export const DEFAULT_SPEED = 4;

/**
 * position ∈ [0, length] counts applied step groups. Its integer part is the
 * step whose state is shown (timeline.seek(step)); its fractional part is
 * how far the effects of group(step - 1), the step that produced that state,
 * have played (see playback/progress).
 */
export interface PlaybackSnapshot {
  readonly position: number;
  readonly length: number;
  readonly playing: boolean;
  readonly speed: number;
  /** True while the user drags the scrubber: views skip transitions. */
  readonly scrubbing: boolean;
}

export interface Playback {
  getSnapshot(): PlaybackSnapshot;
  subscribe(listener: () => void): () => void;
  play(): void;
  pause(): void;
  toggle(): void;
  /** Jump to a position, clamped to [0, length]. Keeps playing state. */
  seek(position: number): void;
  /** Pause and move by whole steps from the current step. */
  stepBy(delta: number): void;
  setSpeed(speed: number): void;
  setScrubbing(scrubbing: boolean): void;
  /** Called by the clock each frame while playing. */
  advance(seconds: number): void;
}

/** A playback whose length grows as a live trace arrives. */
export interface LivePlayback extends Playback {
  /** Grow (or shrink) the playable range; the position is clamped to it. */
  setLength(length: number): void;
}

export function stepOf(snapshot: PlaybackSnapshot): number {
  return Math.floor(snapshot.position);
}

export function fractionOf(snapshot: PlaybackSnapshot): number {
  return snapshot.position - Math.floor(snapshot.position);
}

/**
 * A small external store for useSyncExternalStore. Each change replaces the
 * snapshot object, so equality checks on it are cheap.
 */
export function createPlayback(length: number, speed?: number): Playback;
/**
 * live: playing on to the end holds there, still playing, and goes on when
 * setLength adds more; play at the end does not restart.
 */
export function createPlayback(length: number, speed: number, options: { live: true }): LivePlayback;
export function createPlayback(length: number, speed = DEFAULT_SPEED, options?: { live: true }): LivePlayback {
  const live = options?.live ?? false;
  if (!Number.isInteger(length) || length < 0) {
    throw new RangeError(`length must be a nonnegative integer; received ${length}`);
  }
  let snapshot: PlaybackSnapshot = {
    position: 0,
    length,
    playing: false,
    speed,
    scrubbing: false,
  };
  const listeners = new Set<() => void>();
  const clamp = (p: number) => Math.min(Math.max(p, 0), length);

  const set = (patch: Partial<PlaybackSnapshot>) => {
    const next = { ...snapshot, ...patch };
    if (
      next.length === snapshot.length &&
      next.position === snapshot.position &&
      next.playing === snapshot.playing &&
      next.speed === snapshot.speed &&
      next.scrubbing === snapshot.scrubbing
    ) {
      return;
    }
    snapshot = next;
    for (const listener of listeners) listener();
  };

  const playback: LivePlayback = {
    getSnapshot: () => snapshot,
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    play() {
      if (length === 0 && !live) return;
      // Play from the end restarts, like a media player; live waits for more.
      set({ playing: true, position: snapshot.position >= length && !live ? 0 : snapshot.position });
    },
    pause: () => set({ playing: false }),
    toggle: () => (snapshot.playing ? playback.pause() : playback.play()),
    seek(position) {
      if (!Number.isFinite(position)) return;
      set({ position: clamp(position) });
    },
    stepBy(delta) {
      set({ playing: false, position: clamp(Math.floor(snapshot.position) + Math.trunc(delta)) });
    },
    setSpeed(next) {
      if (!Number.isFinite(next) || next <= 0) {
        throw new RangeError(`speed must be positive; received ${next}`);
      }
      set({ speed: next });
    },
    setScrubbing: (scrubbing) => set({ scrubbing }),
    advance(seconds) {
      if (!snapshot.playing || seconds <= 0) return;
      const position = snapshot.position + seconds * snapshot.speed;
      if (position >= length) set({ position: length, playing: live });
      else set({ position });
    },
    setLength(next) {
      if (!Number.isInteger(next) || next < 0) {
        throw new RangeError(`length must be a nonnegative integer; received ${next}`);
      }
      length = next;
      set({ length, position: clamp(snapshot.position) });
    },
  };
  return playback;
}
