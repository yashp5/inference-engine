import { applyStep } from "../model/reduce";
import { createInitialState, kvLength, splitWaiting } from "../model/state";
import type { ReplayState } from "../model/state";
import { parseTrace } from "../trace/parse";
import type { TraceHeader } from "../trace/schema";

/**
 * Dev only: turn a recorded trace into what the Go trace tap will stream,
 * so live mode can run without a model (vite.config.ts serves it at
 * /v1/engine/trace). Recorded traces predate M1, so each StepStats gets
 * the slot snapshot and queue the engine will send, from the reducer's own
 * state, and each Admitted gets its prompt length.
 */

export interface ReplayRow {
  /** Trace time, from 0. */
  tUs: number;
  /** The row as the tap sends it (protojson), without tUs. */
  row: Record<string, unknown>;
}

export interface LiveReplay {
  header: TraceHeader;
  rows: ReplayRow[];
  durationUs: number;
}

function snapshot(state: ReplayState) {
  return state.slots.flatMap((slot) =>
    slot
      ? [{
          slotId: slot.slotId,
          requestId: slot.requestId,
          nPast: kvLength(slot),
          promptTokens: slot.promptTokens,
          tokensGenerated: slot.generatedTokens,
        }]
      : [],
  );
}

export function liveReplay(jsonl: string): LiveReplay {
  const { header, events } = parseTrace(jsonl);
  const raw = jsonl.split("\n").filter((l) => l.trim()).slice(1); // after the header
  const rows: ReplayRow[] = [];
  let state = createInitialState(header.nSlots);
  let step: typeof events = [];
  let lastT = 0;

  events.forEach((event, i) => {
    const row = JSON.parse(raw[i]) as Record<string, unknown>;
    const tUs = event.tUs ?? lastT;
    lastT = tUs;
    step.push(event);
    if (event.kind === "engine" && event.payload.$case === "stats") {
      const stats = event.payload.stats;
      state = applyStep(state, { events: step, stats });
      step = [];
      const queued = splitWaiting(state).queued;
      const engine = row.engine as { stats: Record<string, unknown> };
      engine.stats = { ...engine.stats, slots: snapshot(state), waitingIds: queued };
    } else if (event.kind === "engine" && event.payload.$case === "admitted") {
      // the prompt is this step's prefill; the step's stats come later in it
      let prefill = 0;
      for (let j = i + 1; j < events.length; j += 1) {
        const e = events[j];
        if (e.kind === "engine" && e.payload.$case === "stats") {
          prefill = e.payload.stats.prefillTokens;
          break;
        }
      }
      const engine = row.engine as { admitted: Record<string, unknown> };
      engine.admitted = { ...engine.admitted, promptTokens: prefill };
    }
    delete row.tUs;
    rows.push({ tUs, row });
  });
  return { header: { ...header, source: "dev-replay" }, rows, durationUs: lastT };
}

/**
 * The rows due in (fromUs, toUs] of a replay that loops forever, each with
 * its time shifted by the loops before it, so a looped session's clock keeps
 * rising like a real server's. Request ids get a suffix per loop, as a real
 * server never reuses one.
 */
export function rowsBetween(replay: LiveReplay, fromUs: number, toUs: number): string[] {
  const period = replay.durationUs + 500_000; // a short idle pause between loops
  const out: string[] = [];
  for (let loop = Math.floor(Math.max(fromUs, 0) / period); loop * period <= toUs; loop += 1) {
    const base = loop * period;
    for (const row of replay.rows) {
      const t = base + row.tUs;
      if (t <= fromUs || t > toUs) continue;
      const line = JSON.stringify({ tUs: String(t), ...row.row }, (key, value: unknown) => {
        if (loop === 0) return value;
        if (key === "requestId" && typeof value === "string") return `${value}.${loop}`;
        if (key === "waitingIds" && Array.isArray(value)) return value.map((id) => `${id}.${loop}`);
        return value;
      });
      out.push(line);
    }
  }
  return out;
}
