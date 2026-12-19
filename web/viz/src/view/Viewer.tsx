import { LayoutGroup, MotionConfig } from "framer-motion";
import { useMemo, useState } from "react";
import type { ComponentProps } from "react";
import { ReplayCursor } from "../model/cursor";
import { stepEffects } from "../model/effects";
import type { ReplayState } from "../model/state";
import { useClock, usePlaybackValue, useReplayState } from "../playback/hooks";
import { ANIMATE_BELOW_SPEED, createProgress } from "../playback/progress";
import { createPlayback } from "../playback/store";
import type { Playback } from "../playback/store";
import { EDGE_FIXTURES, EDGE_PREFIX } from "../trace/fixtures";
import type { CatalogEntry, LoadedTrace } from "../trace/load";
import CompletedList from "./CompletedList";
import Header from "./Header";
import { playbackKeys, useKeyboard } from "./keys";
import History from "./History";
import KvPool from "./KvPool";
import QueueColumn from "./QueueColumn";
import SlotRows from "./SlotRows";
import StepAnatomy from "./StepAnatomy";

interface ViewerProps {
  trace: LoadedTrace;
  catalog: CatalogEntry[];
  onSelectTrace: (file: string) => void;
  onCompare?: () => void;
}

interface ReplayBodyProps {
  trace: LoadedTrace;
  playback: Playback;
  state: ReplayState;
  /** Comparison view: the history strip's shared wall-clock axis. */
  sharedHistory?: ComponentProps<typeof History>["shared"];
}

/**
 * One trace's replay below the header: queue, slots, side column and the
 * history strip. The playback may be the trace's own or one synced to a
 * shared clock (playback/sync).
 */
export function ReplayBody({ trace, playback, state, sharedHistory }: ReplayBodyProps) {
  const progress = useMemo(() => createProgress(playback), [playback]);
  const effects = useMemo(() => stepEffects(trace.timeline.group(state.stepIndex - 1), state), [trace, state]);

  // A jump of more than one step (shift+arrow, Home/End, a history click)
  // moves many cards at once; animating them only blurs the jump, and lets
  // a new layout land mid-animation, which Framer Motion's projection can
  // trip over. Previous-value state, per React's "storing information from
  // previous renders".
  const [shown, setShown] = useState({ step: state.stepIndex, jumped: false });
  if (shown.step !== state.stepIndex) {
    setShown({ step: state.stepIndex, jumped: Math.abs(state.stepIndex - shown.step) > 1 });
  }

  // Card moves, like canvas effects, are skipped when they would only flicker.
  const fastOrScrubbing = usePlaybackValue(
    playback,
    (s) => s.scrubbing || (s.playing && s.speed >= ANIMATE_BELOW_SPEED),
  );
  const motionOn = !fastOrScrubbing && !shown.jumped;

  return (
    <MotionConfig reducedMotion="user" transition={motionOn ? { duration: 0.22, ease: "easeOut" } : { duration: 0 }}>
      {/* Cards and rows move by layoutId = request id. Two runs side by side
          share request ids, and layoutIds are page-wide, so each run gets its
          own group; otherwise Framer treats R1 in both panes as one element
          and hides one of them. */}
      <LayoutGroup id={trace.file}>
      <main className="columns">
        <QueueColumn trace={trace} state={state} effects={effects} />
        <SlotRows trace={trace} state={state} effects={effects} progress={progress} />
        <div className="side">
          <StepAnatomy trace={trace} state={state} effects={effects} />
          <KvPool trace={trace} state={state} />
          <CompletedList trace={trace} state={state} />
        </div>
      </main>
      </LayoutGroup>
      <History trace={trace} playback={playback} shared={sharedHistory} />
    </MotionConfig>
  );
}

/** One trace's replay. Remount it (key by file) to switch traces. */
function Viewer({ trace, catalog, onSelectTrace, onCompare }: ViewerProps) {
  const playback = useMemo(() => createPlayback(trace.timeline.length), [trace]);
  const cursor = useMemo(() => new ReplayCursor(trace.timeline), [trace]);
  useClock(playback);
  useKeyboard(useMemo(() => playbackKeys(playback), [playback]));
  const state = useReplayState(playback, cursor);

  return (
    <div className="viewer">
      <Header trace={trace} playback={playback} state={state} catalog={catalog} onSelectTrace={onSelectTrace}
        onCompare={onCompare} />
      <ReplayBody trace={trace} playback={playback} state={state} />
      <footer className="footnote quiet small">
        {trace.header.nSlots} slots · {trace.header.model} · {trace.header.workload} · recorded with{" "}
        {trace.header.source}. Keys: space play/pause, ←/→ step (shift: 10), Home/End.
        {import.meta.env.DEV && (
          <span className="edge-picker">
            Edge-case fixtures (dev only):
            {EDGE_FIXTURES.map((file) => (
              <button key={file} type="button" className="text-button" aria-pressed={file === trace.file}
                onClick={() => onSelectTrace(file)}>
                {file.slice(EDGE_PREFIX.length).replace(/\.jsonl$/, "")}
              </button>
            ))}
          </span>
        )}
      </footer>
    </div>
  );
}

export default Viewer;
