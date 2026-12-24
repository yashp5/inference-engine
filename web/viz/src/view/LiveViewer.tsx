import { useEffect, useMemo, useState } from "react";
import { ReplayCursor } from "../model/cursor";
import { useClock, usePlaybackValue, useReplayState } from "../playback/hooks";
import { createPlayback } from "../playback/store";
import type { LivePlayback, Playback } from "../playback/store";
import { resumeAfterIdle, syncToClock } from "../playback/sync";
import { connectLive, liveUrl } from "../sources/live";
import type { LiveStatus, LiveTrace } from "../sources/live";
import type { CatalogEntry, LoadedTrace } from "../trace/load";
import { Controls, Scrubber, StepInfo, TracePicker } from "./Header";
import LoadPanel from "./LoadPanel";
import { useKeyboard } from "./keys";
import { REAL_TIME_SPEEDS } from "./speeds";
import { ReplayBody } from "./Viewer";

/**
 * Live playback runs at real time: trace time never outruns the wall clock
 * (idle stretches are only ever cut), so 1× stays at the newest step however
 * busy the engine is. Slower speeds fall behind; "jump to live" restores 1×.
 */
export const LIVE_SPEED = 1;
/** The history strip shows this much trace time around the playhead. */
const WINDOW_US = 60_000_000;
/** It moves in jumps of this, so it does not redraw every frame. */
const WINDOW_STEP_US = 15_000_000;
/** Closer to the newest step than this counts as live. */
const AT_LIVE_US = 250_000;

interface LiveViewerProps {
  origin: string;
  model: string;
  catalog: CatalogEntry[];
  onSelectTrace: (file: string) => void;
  onCompare?: () => void;
}

interface Received {
  trace: LoadedTrace;
  dropped: number;
  resyncs: number;
}

/**
 * A model's engine as it runs, from the Go trace tap. Steps play from a
 * buffer at a chosen speed on trace time: at 1× the view keeps up, at 0.1×
 * it falls behind the engine; "jump to live" catches up.
 */
function LiveViewer({ origin, model, catalog, onSelectTrace, onCompare }: LiveViewerProps) {
  const [status, setStatus] = useState<LiveStatus>({ kind: "connecting" });
  const [received, setReceived] = useState<Received>();
  const master = useMemo(() => createPlayback(0, LIVE_SPEED * 1_000_000, { live: true }), []);
  // no frame cap: slow frames under load must not put the view behind
  useClock(master, Infinity);
  const url = liveUrl(origin, model);

  useEffect(() => {
    const started = { current: false };
    const stop = connectLive(
      url,
      model,
      (trace: LoadedTrace, live: LiveTrace) => {
        const head = Math.ceil(trace.clock.end.at(-1) ?? 0);
        const before = master.getSnapshot();
        const held = started.current && before.playing && before.position >= before.length;
        master.setLength(head);
        const resume = resumeAfterIdle(trace.clock, before.position, held);
        if (resume !== undefined) master.seek(resume);
        if (!started.current) {
          // open at the newest step, playing
          started.current = true;
          master.seek(head);
          master.play();
        }
        setReceived({ trace, dropped: live.dropped, resyncs: live.resyncs });
      },
      setStatus,
    );
    return stop;
  }, [url, model, master]);

  const nav = { catalog, onSelectTrace, onCompare };
  if (!received) return <Waiting status={status} url={url} origin={origin} model={model} {...nav} />;
  return <LiveBody received={received} status={status} master={master} origin={origin} model={model} {...nav} />;
}

function Waiting({ status, url, origin, model, catalog, onSelectTrace, onCompare }: {
  status: LiveStatus;
  url: string;
  origin: string;
  model: string;
  catalog: CatalogEntry[];
  onSelectTrace: (file: string) => void;
  onCompare?: () => void;
}) {
  const text =
    status.kind === "error"
      ? `${status.error}. Is the server running with -trace, and does -traceCORSOrigin allow this page?`
      : status.kind === "connecting"
        ? `Connecting to ${url}…`
        : "Connected. Waiting for the engine's next step; send it a request if it is idle.";
  return (
    <div className="viewer">
      <header className="header">
        <div className="header-row">
          <p className={status.kind === "error" ? "status error" : "status"}>{text}</p>
          <TracePicker catalog={catalog} onSelect={onSelectTrace} onCompare={onCompare} live />
        </div>
        {status.kind !== "error" && <LoadPanel origin={origin} model={model} />}
      </header>
    </div>
  );
}

function LiveBody({ received, status, master, origin, model, catalog, onSelectTrace, onCompare }: {
  received: Received;
  status: LiveStatus;
  master: LivePlayback;
  origin: string;
  model: string;
  catalog: CatalogEntry[];
  onSelectTrace: (file: string) => void;
  onCompare?: () => void;
}) {
  const { trace } = received;
  const playback = useMemo(() => syncToClock(master, trace.clock), [master, trace.clock]);
  const cursor = useMemo(() => new ReplayCursor(trace.timeline), [trace.timeline]);
  const state = useReplayState(playback, cursor);

  const jumpToLive = useMemo(
    () => () => {
      master.seek(master.getSnapshot().length);
      master.setSpeed(LIVE_SPEED * 1_000_000); // slower would fall behind again
      master.play();
    },
    [master],
  );
  const keys = useMemo(
    () => ({
      toggle: master.toggle,
      step: playback.stepBy,
      home: () => master.seek(0),
      end: jumpToLive,
    }),
    [master, playback, jumpToLive],
  );
  useKeyboard(keys);
  // Back/Step move by engine steps, not by microseconds of the master.
  const steppingMaster = useMemo((): Playback => ({ ...master, stepBy: playback.stepBy }), [master, playback]);

  // The strip's window jumps in WINDOW_STEP_US so it redraws rarely.
  const windowLo = usePlaybackValue(master, (s) =>
    Math.max(0, Math.floor((s.position - WINDOW_US / 2) / WINDOW_STEP_US) * WINDOW_STEP_US),
  );
  const sharedHistory = useMemo(
    () => ({
      range: { lo: windowLo, hi: windowLo + WINDOW_US, clip: true },
      seekTime: master.seek,
      note: "Live: the strip shows a minute around the playhead.",
    }),
    [windowLo, master],
  );

  const { header } = trace;
  return (
    <div className="viewer">
      <header className="header">
        <div className="header-row top">
          <Controls playback={steppingMaster} speeds={REAL_TIME_SPEEDS} stepHint="step" />
          <div className="policy">
            Policy: <strong>{header.policy}</strong>
          </div>
          <div className="live-info">
            <LiveBadge master={master} status={status} onJump={jumpToLive} />
            <StepInfo trace={trace} state={state} />
          </div>
        </div>
        <div className="header-row">
          <Scrubber playback={master} label="Time" />
          <TracePicker catalog={catalog} onSelect={onSelectTrace} onCompare={onCompare} live />
        </div>
        <LoadPanel origin={origin} model={model} />
      </header>
      <ReplayBody trace={trace} playback={playback} state={state} sharedHistory={sharedHistory} />
      <footer className="footnote quiet small">
        Live from {origin} · {header.nSlots} slots · {header.model}
        {received.dropped > 0 && ` · missed ${received.dropped} events, resynced ${received.resyncs}×`}. Idle
        stretches are cut to 1 s. Token text shows only if the server runs with -traceText. Keys: space play/pause,
        ←/→ step (shift: 10), Home, End jumps to live.
      </footer>
    </div>
  );
}

/** How far behind the engine the view is, and the way back. */
function LiveBadge({ master, status, onJump }: { master: LivePlayback; status: LiveStatus; onJump: () => void }) {
  // tenths of a second, so this re-renders ten times a second at most
  const lag = usePlaybackValue(master, (s) => Math.round((s.length - s.position) / 100_000) / 10);
  if (status.kind === "error") {
    return <span className="warning" role="status" title={status.error}>⚠ disconnected</span>;
  }
  if (status.kind === "connecting") return <span className="quiet" role="status">reconnecting…</span>;
  if (status.kind === "syncing") return <span className="quiet" role="status">resyncing…</span>;
  if (lag * 1_000_000 < AT_LIVE_US) {
    return (
      <span className="live-dot" role="status">
        <span aria-hidden>●</span> live
      </span>
    );
  }
  return (
    <span className="lag" role="status">
      <span className="quiet">{lag.toFixed(1)} s behind</span>
      <button type="button" className="text-button" title="Jump to the newest step (End)" onClick={onJump}>
        jump to live ›
      </button>
    </span>
  );
}

export default LiveViewer;
