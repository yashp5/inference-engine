import { useRef } from "react";
import type { CSSProperties } from "react";
import type { ReplayState } from "../model/state";
import { usePlaybackValue, useStep } from "../playback/hooks";
import type { Playback } from "../playback/store";
import { SPEEDS } from "../playback/store";
import type { CatalogEntry, LoadedTrace } from "../trace/load";
import { formatMs } from "./reasons";

interface HeaderProps {
  trace: LoadedTrace;
  playback: Playback;
  state: ReplayState;
  catalog: CatalogEntry[];
  onSelectTrace: (file: string) => void;
}

function Scrubber({ playback }: { playback: Playback }) {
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
      aria-label="Step"
      // the played part of the track is filled up to the thumb
      style={{ "--fill": `${length > 0 ? (step / length) * 100 : 0}%` } as CSSProperties}
      onPointerDown={begin}
      onPointerUp={end}
      onPointerCancel={end}
      onChange={(e) => playback.seek(Number(e.currentTarget.value))}
    />
  );
}

function Controls({ playback }: { playback: Playback }) {
  const playing = usePlaybackValue(playback, (s) => s.playing);
  const speed = usePlaybackValue(playback, (s) => s.speed);

  return (
    <div className="controls">
      <button type="button" className="text-button play" title={playing ? "Pause (space)" : "Play (space)"}
        onClick={playback.toggle}>
        {playing ? "❚❚ Pause" : "▶ Play"}
      </button>
      <span className="sep" aria-hidden>·</span>
      <button type="button" className="text-button" title="Previous step (←)" onClick={() => playback.stepBy(-1)}>
        ‹ Back
      </button>
      <button type="button" className="text-button" title="Next step (→)" onClick={() => playback.stepBy(1)}>
        Step ›
      </button>
      <span className="sep" aria-hidden>·</span>
      <div className="speeds" role="group" aria-label="Speed, steps per second">
        <span className="quiet">Speed</span>
        {SPEEDS.map((s) => (
          <button key={s} type="button" className="text-button" aria-pressed={speed === s}
            onClick={() => playback.setSpeed(s)}>
            {s}
          </button>
        ))}
        <span className="quiet">steps/s</span>
      </div>
    </div>
  );
}

/** Traces as text options, like the speeds; labelled by policy unless two share one. */
function TracePicker({ catalog, file, onSelect }: {
  catalog: CatalogEntry[];
  file: string;
  onSelect: (file: string) => void;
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
    </div>
  );
}

function StepInfo({ trace, state }: { trace: LoadedTrace; state: ReplayState }) {
  const { timeline } = trace;
  const step = state.stepIndex;
  const stats = step > 0 ? timeline.group(step - 1)?.stats : undefined;
  const violations = step > 0 ? timeline.violations.get(step - 1) : undefined;

  return (
    <div className="step-info">
      <span className="step-count">
        Step <strong>{step}</strong> / {timeline.length}
      </span>
      {stats ? (
        <span className="quiet" title="Tokens in this step's llama_decode call">
          {stats.prefillTokens > 0 ? `${stats.prefillTokens} prefill + ` : ""}
          {stats.batchTokens - stats.prefillTokens} decode = {stats.batchTokens} tokens ·{" "}
          {formatMs(stats.stepTimeUs)}
        </span>
      ) : (
        <span className="quiet">{step === 0 ? "before the first step" : "step in progress"}</span>
      )}
      {violations && (
        <span className="warning" role="status" title={violations.join("\n")}>
          ⚠ replay disagrees with the engine here
        </span>
      )}
    </div>
  );
}

function Header({ trace, playback, state, catalog, onSelectTrace }: HeaderProps) {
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
        <TracePicker catalog={catalog} file={trace.file} onSelect={onSelectTrace} />
      </div>
    </header>
  );
}

export default Header;
