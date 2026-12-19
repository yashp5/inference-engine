import { useMemo } from "react";
import { ReplayCursor } from "../model/cursor";
import type { TraceMetrics } from "../model/metrics";
import { useClock, usePlaybackValue, useReplayState } from "../playback/hooks";
import type { Playback } from "../playback/store";
import { createTimePlayback, nextStepEnd, syncToClock, TIME_SPEEDS } from "../playback/sync";
import type { CatalogEntry, LoadedTrace } from "../trace/load";
import { Controls, Scrubber, StepInfo, TracePicker } from "./Header";
import type { SpeedOptions } from "./Header";
import { formatMs } from "./reasons";
import { useKeyboard } from "./keys";
import { ReplayBody } from "./Viewer";

const REAL_TIME_SPEEDS: SpeedOptions = {
  values: TIME_SPEEDS.map((x) => x * 1_000_000),
  label: (usPerSecond) => `${usPerSecond / 1_000_000}×`,
  unit: "real time",
  name: "Speed, times real time",
};

function seconds(us: number): string {
  return `${(us / 1_000_000).toFixed(2)} s`;
}

function Clock({ master }: { master: Playback }) {
  const now = usePlaybackValue(master, (s) => Math.floor(s.position / 10_000) * 10_000);
  const length = usePlaybackValue(master, (s) => s.length);
  return (
    <div className="step-info">
      <span className="step-count">
        t = <strong>{seconds(now)}</strong> / {seconds(length)}
      </span>
    </div>
  );
}

function Percent({ value }: { value: number }) {
  return <>{(value * 100).toFixed(1)}%</>;
}

/**
 * Whole-run numbers, one row per trace, so the two policies read across.
 * Slot utilization is time-weighted like the bench's sampler; TTFT runs
 * from gateway arrival to the first token.
 */
function MetricsTable({ traces }: { traces: readonly LoadedTrace[] }) {
  const cell = (m: TraceMetrics, key: "ttftP50Us" | "ttftP99Us") => {
    const v = m[key];
    return v === undefined ? "–" : formatMs(v);
  };
  return (
    <table className="metrics">
      <caption className="quiet">Whole run</caption>
      <thead>
        <tr>
          <th scope="col">Policy</th>
          <th scope="col">Slot utilization</th>
          <th scope="col" className="num">TTFT p50</th>
          <th scope="col" className="num">TTFT p99</th>
          <th scope="col" className="num">Finished at</th>
          <th scope="col" className="num">Output</th>
          <th scope="col" className="num">Steps</th>
        </tr>
      </thead>
      <tbody>
        {traces.map(({ file, header, metrics: m }) => (
          <tr key={file}>
            <th scope="row">{header.policy}</th>
            <td>
              <span className="util">
                <span className="util-track" aria-hidden>
                  <span className="util-fill" style={{ width: `${m.slotUtilization * 100}%` }} />
                </span>
                <Percent value={m.slotUtilization} />
              </span>
            </td>
            <td className="num">{cell(m, "ttftP50Us")}</td>
            <td className="num">{cell(m, "ttftP99Us")}</td>
            <td className="num">{seconds(m.durationUs)}</td>
            <td className="num">{Math.round(m.tokensPerSecond)} tok/s</td>
            <td className="num">{m.steps.toLocaleString()}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Pane({ trace, master, durationUs }: { trace: LoadedTrace; master: Playback; durationUs: number }) {
  const playback = useMemo(() => syncToClock(master, trace.clock), [master, trace]);
  const cursor = useMemo(() => new ReplayCursor(trace.timeline), [trace]);
  const state = useReplayState(playback, cursor);
  const done = state.stepIndex >= trace.timeline.length;
  const sharedHistory = useMemo(
    () => ({ range: { lo: 0, hi: durationUs }, seekTime: master.seek }),
    [durationUs, master],
  );

  return (
    <section className="pane" aria-label={`${trace.header.policy} batching`}>
      <div className="pane-head">
        <h2>
          Policy: <strong>{trace.header.policy}</strong>
        </h2>
        {done && <span className="done-badge">✓ finished at {seconds(trace.metrics.durationUs)}</span>}
        <StepInfo trace={trace} state={state} />
      </div>
      <ReplayBody trace={trace} playback={playback} state={state} sharedHistory={sharedHistory} />
    </section>
  );
}

interface CompareProps {
  traces: readonly LoadedTrace[];
  catalog: CatalogEntry[];
  onSelectTrace: (file: string) => void;
  onCompare?: () => void;
}

/**
 * Two (or more) traces side by side on one wall clock: trace time since
 * each recorder started. Step counts differ between policies, so each pane
 * shows the last step that had ended by then; the one that finishes first
 * holds its final state while the other plays on.
 */
function Compare({ traces, catalog, onSelectTrace, onCompare }: CompareProps) {
  const durationUs = Math.max(0, ...traces.map((t) => t.clock.end.at(-1) ?? 0));
  const master = useMemo(() => createTimePlayback(durationUs), [durationUs]);
  useClock(master);

  const keys = useMemo(() => {
    const clocks = traces.map((t) => t.clock);
    return {
      toggle: master.toggle,
      // a step lands on the next moment either trace changes
      step(delta: number) {
        master.pause();
        let t = master.getSnapshot().position;
        const direction = delta > 0 ? 1 : -1;
        for (let i = 0; i < Math.abs(delta); i += 1) t = nextStepEnd(clocks, t, direction) ?? (direction > 0 ? durationUs : 0);
        master.seek(t);
      },
      home: () => master.seek(0),
      end: () => master.seek(durationUs),
    };
  }, [master, traces, durationUs]);
  useKeyboard(keys);

  const steppingMaster = useMemo(
    (): Playback => ({ ...master, stepBy: keys.step }),
    [master, keys],
  );
  const workloads = new Set(traces.map((t) => t.header.workload));

  return (
    <div className="viewer compare">
      <header className="header">
        <div className="header-row top">
          <Controls playback={steppingMaster} speeds={REAL_TIME_SPEEDS} stepHint="step end in either run" />
          <div className="policy">
            <strong>{traces.map((t) => t.header.policy).join(" vs ")}</strong>, one clock
          </div>
          <Clock master={master} />
        </div>
        <div className="header-row">
          <Scrubber playback={master} label="Time" />
          <TracePicker catalog={catalog} onSelect={onSelectTrace} onCompare={onCompare ?? (() => undefined)} comparing />
        </div>
      </header>
      <MetricsTable traces={traces} />
      <div className="panes">
        {traces.map((trace) => (
          <Pane key={trace.file} trace={trace} master={master} durationUs={durationUs} />
        ))}
      </div>
      <footer className="footnote quiet small">
        {workloads.size === 1
          ? `Same workload: ${[...workloads][0]}.`
          : "⚠ Recorded with different workloads, so not like for like."}{" "}
        Keys: space, ←/→ (shift: 10), Home/End.
      </footer>
    </div>
  );
}

export default Compare;
