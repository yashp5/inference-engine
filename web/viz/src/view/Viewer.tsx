import { MotionConfig } from "framer-motion";
import { useEffect, useMemo, useState } from "react";
import { ReplayCursor } from "../model/cursor";
import { stepEffects } from "../model/effects";
import { useClock, usePlaybackValue, useReplayState } from "../playback/hooks";
import { ANIMATE_BELOW_SPEED, createProgress } from "../playback/progress";
import { createPlayback } from "../playback/store";
import type { Playback } from "../playback/store";
import { EDGE_FIXTURES, EDGE_PREFIX } from "../trace/fixtures";
import type { CatalogEntry, LoadedTrace } from "../trace/load";
import CompletedList from "./CompletedList";
import Header from "./Header";
import History from "./History";
import KvPool from "./KvPool";
import QueueColumn from "./QueueColumn";
import SlotRows from "./SlotRows";
import StepAnatomy from "./StepAnatomy";

interface ViewerProps {
  trace: LoadedTrace;
  catalog: CatalogEntry[];
  onSelectTrace: (file: string) => void;
}

function isTextControl(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && target.closest("input, select, textarea, button") !== null;
}

function useKeyboard(playback: Playback) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || isTextControl(e.target)) return;
      const { length } = playback.getSnapshot();
      const actions: Record<string, () => void> = {
        " ": playback.toggle,
        ArrowLeft: () => playback.stepBy(e.shiftKey ? -10 : -1),
        ArrowRight: () => playback.stepBy(e.shiftKey ? 10 : 1),
        Home: () => playback.seek(0),
        End: () => playback.seek(length),
      };
      const action = actions[e.key];
      if (action) {
        e.preventDefault();
        action();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [playback]);
}

/** One trace's replay. Remount it (key by file) to switch traces. */
function Viewer({ trace, catalog, onSelectTrace }: ViewerProps) {
  const playback = useMemo(() => createPlayback(trace.timeline.length), [trace]);
  const cursor = useMemo(() => new ReplayCursor(trace.timeline), [trace]);
  const progress = useMemo(() => createProgress(playback), [playback]);
  useClock(playback);
  useKeyboard(playback);

  const state = useReplayState(playback, cursor);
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
      <div className="viewer">
        <Header trace={trace} playback={playback} state={state} catalog={catalog} onSelectTrace={onSelectTrace} />
        <main className="columns">
          <QueueColumn trace={trace} state={state} effects={effects} />
          <SlotRows trace={trace} state={state} effects={effects} progress={progress} />
          <div className="side">
            <StepAnatomy trace={trace} state={state} effects={effects} />
            <KvPool trace={trace} state={state} />
            <CompletedList trace={trace} state={state} />
          </div>
        </main>
        <History trace={trace} playback={playback} />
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
    </MotionConfig>
  );
}

export default Viewer;
