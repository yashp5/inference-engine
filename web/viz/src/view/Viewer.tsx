import { MotionConfig } from "framer-motion";
import { useEffect, useMemo } from "react";
import { ReplayCursor } from "../model/cursor";
import { useClock, usePlaybackValue, useReplayState } from "../playback/hooks";
import { createPlayback } from "../playback/store";
import type { Playback } from "../playback/store";
import type { CatalogEntry, LoadedTrace } from "../trace/load";
import CompletedList from "./CompletedList";
import Header from "./Header";
import KvPool from "./KvPool";
import QueueColumn from "./QueueColumn";
import SlotRows from "./SlotRows";

interface ViewerProps {
  trace: LoadedTrace;
  catalog: CatalogEntry[];
  onSelectTrace: (file: string) => void;
}

/** Card moves are skipped at or above this speed (steps per second). */
const MOTION_MAX_SPEED = 16;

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
  useClock(playback);
  useKeyboard(playback);

  const state = useReplayState(playback, cursor);
  const motionOn = usePlaybackValue(
    playback,
    (s) => !s.scrubbing && !(s.playing && s.speed >= MOTION_MAX_SPEED),
  );

  return (
    <MotionConfig reducedMotion="user" transition={motionOn ? { duration: 0.22, ease: "easeOut" } : { duration: 0 }}>
      <div className="viewer">
        <Header trace={trace} playback={playback} state={state} catalog={catalog} onSelectTrace={onSelectTrace} />
        <main className="columns">
          <QueueColumn trace={trace} state={state} />
          <SlotRows trace={trace} state={state} />
          <div className="side">
            <KvPool trace={trace} state={state} />
            <CompletedList trace={trace} state={state} />
          </div>
        </main>
        <footer className="footnote quiet small">
          {trace.header.nSlots} slots · {trace.header.model} · {trace.header.workload} · recorded with{" "}
          {trace.header.source}. Keys: space play/pause, ←/→ step (shift: 10), Home/End.
        </footer>
      </div>
    </MotionConfig>
  );
}

export default Viewer;
