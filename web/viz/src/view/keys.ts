import { useEffect } from "react";
import type { Playback } from "../playback/store";

function isTextControl(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && target.closest("input, select, textarea, button") !== null;
}

/** What the transport keys do; shift moves ten at a time. */
export interface KeyActions {
  toggle: () => void;
  step: (delta: number) => void;
  home: () => void;
  end: () => void;
}

export function useKeyboard(actions: KeyActions) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || isTextControl(e.target)) return;
      const byKey: Record<string, () => void> = {
        " ": actions.toggle,
        ArrowLeft: () => actions.step(e.shiftKey ? -10 : -1),
        ArrowRight: () => actions.step(e.shiftKey ? 10 : 1),
        Home: actions.home,
        End: actions.end,
      };
      const action = byKey[e.key];
      if (action) {
        e.preventDefault();
        action();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [actions]);
}

export function playbackKeys(playback: Playback): KeyActions {
  return {
    toggle: playback.toggle,
    step: playback.stepBy,
    home: () => playback.seek(0),
    end: () => playback.seek(playback.getSnapshot().length),
  };
}
