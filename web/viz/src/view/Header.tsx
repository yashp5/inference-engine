import { useRef } from "react";
import type { CSSProperties } from "react";
import type { ReplayState } from "../model/state";
import { usePlaybackValue, useStep } from "../playback/hooks";
import type { Playback } from "../playback/store";
import { SPEEDS } from "../playback/store";
import type { CatalogEntry, LoadedTrace } from "../trace/load";

interface HeaderProps {
  trace: LoadedTrace;
  playback: Playback;
  state: ReplayState;
  catalog: CatalogEntry[];
  onSelectTrace: (file: string) => void;
  onCompare?: () => void;
}

export function Scrubber({ playback, label = "Step" }: { playback: Playback; label?: string }) {
  const step = useStep(playback);
  const length = usePlaybackValue(playback, (s) => s.length);
  const resume = useRef(false);

  const begin = () => {
    resume.current = playback.getSnapshot().playing;
    playback.pause();
    playback.setScrubbing(true);
  };
  const end = () => {
    playback.setScrubbing(false);
    if (resume.current) playback.play();
    resume.current = false;
  };

  return (
    <input
      className="scrubber"
      type="range"
      min={0}
      max={length}
      step={1}
      value={step}
      aria-label={label}
      // the played part of the track is filled up to the thumb
      style={{ "--fill": `${length > 0 ? (step / length) * 100 : 0}%` } as CSSProperties}
      onPointerDown={begin}
      onPointerUp={end}
      onPointerCancel={end}
      onChange={(e) => playback.seek(Number(e.currentTarget.value))}
    />
  );
}

/** Speeds in the playback's own units, with how to label them. */
export interface SpeedOptions {
  values: readonly number[];
  label: (value: number) => string;
  unit: string;
  name: string;
}

const STEP_SPEEDS: SpeedOptions = {
  values: SPEEDS,
  label: String,
  unit: "steps/s",
  name: "Speed, steps per second",
};

export function Controls({ playback, speeds = STEP_SPEEDS, stepHint = "step" }: {
  playback: Playback;
  speeds?: SpeedOptions;
  stepHint?: string;
}) {
  const playing = usePlaybackValue(playback, (s) => s.playing);
  const speed = usePlaybackValue(playback, (s) => s.speed);

  return (
    <div className="controls">
      <button type="button" className="text-button play" title={playing ? "Pause (space)" : "Play (space)"}
        onClick={playback.toggle}>
        {playing ? "❚❚ Pause" : "▶ Play"}
      </button>
      <span className="sep" aria-hidden>·</span>
      <button type="button" className="text-button" title={`Previous ${stepHint} (←)`} onClick={() => playback.stepBy(-1)}>
        ‹ Back
      </button>
      <button type="button" className="text-button" title={`Next ${stepHint} (→)`} onClick={() => playback.stepBy(1)}>
        Step ›
      </button>
      <span className="sep" aria-hidden>·</span>
      <div className="speeds" role="group" aria-label={speeds.name}>
        <span className="quiet">Speed</span>
        {speeds.values.map((s) => (
          <button key={s} type="button" className="text-button" aria-pressed={speed === s}
            onClick={() => playback.setSpeed(s)}>
            {speeds.label(s)}
          </button>
        ))}
        {speeds.unit && <span className="quiet">{speeds.unit}</span>}
      </div>
    </div>
  );
}

/** Remembered by App when a live stream opens, so "live" goes back to it. */
export const LIVE_ROUTE_KEY = "viz.liveRoute";
const DEFAULT_LIVE_ROUTE = "?live=http://localhost:8080&model=default";

function liveHref(): string {
  try {
    return localStorage.getItem(LIVE_ROUTE_KEY) ?? DEFAULT_LIVE_ROUTE;
  } catch {
    return DEFAULT_LIVE_ROUTE; // storage blocked
  }
}

/**
 * Traces as text options, like the speeds; labelled by policy unless two
 * share one. "compare" opens static and continuous side by side.
 */
export function TracePicker({ catalog, file, onSelect, onCompare, comparing = false, live = false }: {
  catalog: CatalogEntry[];
  file?: string;
  onSelect: (file: string) => void;
  onCompare?: () => void;
  comparing?: boolean;
  /** Showing a live stream: "live" (always offered, last) is pressed. */
  live?: boolean;
}) {
  const policies = catalog.map((entry) => entry.policy);
  const label = (entry: CatalogEntry) =>
    policies.filter((p) => p === entry.policy).length > 1 ? entry.file.replace(/\.jsonl$/, "") : entry.policy;
  return (
    <div className="trace-picker" role="group" aria-label="Trace">
      <span className="quiet">Trace</span>
      {catalog.map((entry) => (
        <button key={entry.file} type="button" className="text-button" aria-pressed={entry.file === file}
          title={entry.file} onClick={() => onSelect(entry.file)}>
          {label(entry)}
        </button>
      ))}
      {onCompare && (
        <>
          <span className="sep" aria-hidden>·</span>
          <button type="button" className="text-button" aria-pressed={comparing}
            title="Static and continuous side by side, on one clock" onClick={onCompare}>
            compare
          </button>
        </>
      )}
      <span className="sep" aria-hidden>·</span>
      {live ? (
        <button type="button" className="text-button" aria-pressed title="Streaming from the engine">
          live
        </button>
      ) : (
        // a page load, like any ?live= link: the route is read from the URL
        <a className="text-button" href={liveHref()} title="Stream a running engine (Go server with -trace)">
          live
        </a>
      )}
    </div>
  );
}

export function StepInfo({ trace, state }: { trace: LoadedTrace; state: ReplayState }) {
  const { timeline } = trace;
  const step = state.stepIndex;
  const violations = step > 0 ? timeline.violations.get(step - 1) : undefined;

  return (
    <div className="step-info">
      {violations && (
        <span className="warning" role="status" title={violations.join("\n")}>
          ⚠ replay disagrees with the engine here
        </span>
      )}
      <span className="step-count">
        Step <strong>{step}</strong> / {timeline.length}
      </span>
    </div>
  );
}

function Header({ trace, playback, state, catalog, onSelectTrace, onCompare }: HeaderProps) {
  const { header } = trace;
  return (
    <header className="header">
      <div className="header-row top">
        <Controls playback={playback} />
        <div className="policy">
          Policy: <strong>{header.policy}</strong>
        </div>
        <StepInfo trace={trace} state={state} />
      </div>
      <div className="header-row">
        <Scrubber playback={playback} />
        <TracePicker catalog={catalog} file={trace.file} onSelect={onSelectTrace} onCompare={onCompare} />
      </div>
    </header>
  );
}

export default Header;
