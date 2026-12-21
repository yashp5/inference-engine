import { appendStepClock, SpanBuilder } from "../model/derive";
import type { StepClock } from "../model/derive";
import { HueAssigner } from "../model/colors";
import { traceMetrics } from "../model/metrics";
import { createInitialState } from "../model/state";
import { Timeline } from "../model/timeline";
import type { LoadedTrace } from "../trace/load";
import { parseTraceLine } from "../trace/parse";
import type { ReplayEvent, StepGroup, TraceHeader } from "../trace/schema";
import { RequestLabeler } from "../model/labels";

/**
 * Live mode: events from the Go trace tap's server-sent event stream
 * (GET /v1/engine/trace?model=), grown into a LoadedTrace one step at a
 * time. The views read it exactly like a recorded trace.
 */

/**
 * Idle stretches longer than this are cut down to it. Trace time drives
 * playback, and minutes of an idle engine would otherwise take ten times
 * as long to watch at 0.1×.
 */
export const IDLE_CAP_US = 1_000_000;

/**
 * Steps kept in memory, about 25 minutes at 20 steps per second. Past it
 * the oldest half is dropped; playback runs on trace time, which trimming
 * does not change, so the view stays where it was.
 */
export const MAX_LIVE_STEPS = 30_000;

/** The tap's endpoint. Query parameters on origin are passed along. */
export function liveUrl(origin: string, model: string): string {
  const base = new URL(origin);
  const url = new URL("/v1/engine/trace", base);
  url.search = base.search;
  url.searchParams.set("model", model);
  return url.toString();
}

/** Why the trace is not showing steps yet, or any more. */
export type LiveStatus =
  | { kind: "connecting" }
  /** Connected; waiting for a step with a slot snapshot to start from. */
  | { kind: "syncing"; header?: TraceHeader }
  | { kind: "live" }
  | { kind: "error"; error: string };

/**
 * Accumulates a live stream. Pure apart from its own state, so tests feed
 * it lines directly; connectLive wires it to an EventSource.
 *
 * A viewer can join mid-session and can miss events (a gap, or EventSource
 * reconnecting), so the state is never built from scratch: it starts from
 * the next StepStats' slot snapshot (a resync group) and goes on from
 * events after that.
 */
export class LiveTrace {
  readonly name: string;
  header?: TraceHeader;
  /** Bumped when the trace starts over or is trimmed; part of file. */
  epoch = 0;
  /** Events dropped by the server, summed over gaps. */
  dropped = 0;
  /** Gaps and reconnects resynced from a snapshot. */
  resyncs = 0;

  private timeline?: Timeline;
  private spans = new SpanBuilder();
  private hues = new HueAssigner();
  private labels = new RequestLabeler();
  private clock: StepClock = { start: [], end: [] };
  private maxTokens = new Map<string, number>();
  private peaks = { batchTokens: 0, stepTimeUs: 0 };
  /** Kept to rebuild the derived indexes when trimming. */
  private groups: StepGroup[] = [];
  private open: ReplayEvent[] = [];
  private synced = false;
  private changed = false;
  private snapshotCache?: LoadedTrace;
  private time = { origin: undefined as number | undefined, shift: 0, last: 0 };

  private readonly maxSteps: number;

  constructor(name: string, options: { maxSteps?: number } = {}) {
    this.name = name;
    this.maxSteps = options.maxSteps ?? MAX_LIVE_STEPS;
  }

  get steps(): number {
    return this.timeline?.length ?? 0;
  }

  get isSynced(): boolean {
    return this.synced;
  }

  /** Feed one SSE data line. Throws on a malformed line. */
  ingest(line: string): void {
    const event = parseTraceLine(line);
    if (event.kind === "header") {
      const same = this.header && sameSession(this.header, event.header);
      if (!same) this.reset(event.header);
      // a header mid-stream means the server (re)started our subscription
      else this.desync();
      return;
    }
    if (event.kind === "gap") {
      this.dropped += event.dropped;
      this.desync();
      return;
    }
    if (!this.header) return; // nothing makes sense before the header

    const timed = { ...event, tUs: this.normalize(event.tUs) };
    if (timed.kind === "arrival") this.maxTokens.set(timed.requestId, timed.maxTokens);

    if (!this.synced) {
      // Wait for a whole step's snapshot; everything before it is partial.
      if (timed.kind === "engine" && timed.payload.$case === "stats") {
        if (this.timeline && this.timeline.length > 0) this.resyncs += 1;
        this.push({ events: [timed], stats: timed.payload.stats, resync: true });
        this.synced = true;
      }
      return;
    }

    this.open.push(timed);
    if (timed.kind === "engine" && timed.payload.$case === "stats") {
      this.push({ events: this.open, stats: timed.payload.stats });
      this.open = [];
    }
  }

  /**
   * The trace so far, as the views take it. A new object after each change
   * (views memoise on it), the same one otherwise; undefined until the
   * first snapshot step.
   */
  snapshot(): LoadedTrace | undefined {
    if (!this.header || !this.timeline || this.timeline.length === 0) return undefined;
    if (this.snapshotCache && !this.changed) return this.snapshotCache;
    const timeline = this.timeline;
    const nSlots = this.header.nSlots;
    const spans = [...this.spans.spans];
    const clock = this.clock;
    this.snapshotCache = {
      file: `live:${this.name}#${this.epoch}`,
      header: this.header,
      timeline,
      spans,
      hues: this.hues.hues,
      labels: this.labels.labels,
      maxTokens: this.maxTokens,
      clock,
      peaks: { ...this.peaks },
      metrics: traceMetrics({ stats: (i) => timeline.group(i)?.stats, clock, spans, nSlots }),
    };
    this.changed = false;
    return this.snapshotCache;
  }

  private push(group: StepGroup): void {
    const index = this.timeline!.length;
    this.timeline!.append(group);
    this.groups.push(group);
    this.spans.add(group, index);
    this.hues.add(group);
    this.labels.add(group);
    appendStepClock(this.clock, group);
    this.peaks.batchTokens = Math.max(this.peaks.batchTokens, group.stats?.batchTokens ?? 0);
    this.peaks.stepTimeUs = Math.max(this.peaks.stepTimeUs, group.stats?.stepTimeUs ?? 0);
    this.changed = true;
    if (this.groups.length > this.maxSteps) this.trim(Math.floor(this.maxSteps / 2));
  }

  /** Drop the first `cut` steps, starting the timeline from the state there. */
  private trim(cut: number): void {
    const start = this.timeline!.seek(cut);
    const kept = this.groups.slice(cut);
    // step numbers in the state count from the new first step
    this.timeline = new Timeline([], {
      ...start,
      stepIndex: 0,
      slots: start.slots.map((s) => s && { ...s, admittedAtStep: s.admittedAtStep - cut }),
      completed: start.completed.map((c) => ({
        ...c,
        admittedAtStep: c.admittedAtStep - cut,
        finishedAtStep: c.finishedAtStep - cut,
      })),
    });
    this.groups = [];
    this.spans = new SpanBuilder();
    this.spans.resync(
      start.slots.flatMap((s) => (s ? [{ slotId: s.slotId, requestId: s.requestId }] : [])),
      0,
    );
    this.clock = { start: [], end: [] };
    this.peaks = { batchTokens: 0, stepTimeUs: 0 };
    // Hues carry on, so no request changes colour. Indexes restart at 0.
    for (const group of kept) {
      const index = this.timeline.length;
      this.timeline.append(group);
      this.groups.push(group);
      this.spans.add(group, index);
      appendStepClock(this.clock, group);
      this.peaks.batchTokens = Math.max(this.peaks.batchTokens, group.stats?.batchTokens ?? 0);
      this.peaks.stepTimeUs = Math.max(this.peaks.stepTimeUs, group.stats?.stepTimeUs ?? 0);
    }
    this.epoch += 1;
  }

  private reset(header: TraceHeader): void {
    if (this.header) this.epoch += 1;
    this.header = header;
    this.timeline = new Timeline([], createInitialState(header.nSlots));
    this.groups = [];
    this.spans = new SpanBuilder();
    this.hues = new HueAssigner();
    this.labels = new RequestLabeler();
    this.clock = { start: [], end: [] };
    this.maxTokens = new Map();
    this.peaks = { batchTokens: 0, stepTimeUs: 0 };
    this.time = { origin: undefined, shift: 0, last: 0 };
    this.desync();
    this.changed = true;
  }

  private desync(): void {
    this.open = [];
    this.synced = false;
  }

  /** Server microseconds → trace time from 0, with idle stretches capped. */
  private normalize(tUs: number | undefined): number | undefined {
    if (tUs === undefined) return undefined;
    const time = this.time;
    time.origin ??= tUs;
    let t = tUs - time.origin - time.shift;
    if (t - time.last > IDLE_CAP_US) {
      time.shift += t - time.last - IDLE_CAP_US;
      t = time.last + IDLE_CAP_US;
    }
    time.last = Math.max(time.last, t);
    return t;
  }
}

function sameSession(a: TraceHeader, b: TraceHeader): boolean {
  return a.policy === b.policy && a.nSlots === b.nSlots && a.perSeqCtx === b.perSeqCtx && a.model === b.model;
}

/** How often new steps reach the views; the stream itself runs at ~20 Hz. */
const PUBLISH_MS = 200;

/**
 * Stream a model's live trace. onTrace gets each new snapshot (at most every
 * PUBLISH_MS); onStatus reports the connection. EventSource reconnects on its
 * own; the server sends the header again, which resyncs. Returns a stop
 * function.
 */
export function connectLive(
  url: string,
  name: string,
  onTrace: (trace: LoadedTrace, live: LiveTrace) => void,
  onStatus: (status: LiveStatus) => void,
): () => void {
  const live = new LiveTrace(name);
  const source = new EventSource(url);
  let timer: ReturnType<typeof setTimeout> | undefined;
  let status: LiveStatus["kind"] = "connecting";
  const report = (next: LiveStatus) => {
    status = next.kind;
    onStatus(next);
  };
  report({ kind: "connecting" });

  const publish = () => {
    timer = undefined;
    const trace = live.snapshot();
    if (trace) onTrace(trace, live);
    if (live.isSynced && status !== "live") report({ kind: "live" });
    if (!live.isSynced && status !== "syncing") report({ kind: "syncing", header: live.header });
  };

  let failures = 0;
  source.onopen = () => {
    failures = 0;
    report({ kind: "syncing", header: live.header });
  };
  source.onmessage = (message: MessageEvent<string>) => {
    try {
      live.ingest(message.data);
    } catch (error) {
      report({ kind: "error", error: `bad trace event: ${error instanceof Error ? error.message : String(error)}` });
      source.close();
      return;
    }
    timer ??= setTimeout(publish, PUBLISH_MS);
  };
  source.onerror = () => {
    // CLOSED means the browser gave up (CORS, 404, wrong content type);
    // otherwise it is retrying by itself.
    failures += 1;
    if (source.readyState === EventSource.CLOSED) {
      report({ kind: "error", error: `could not connect to ${url}` });
    } else if (failures >= 2) {
      report({ kind: "error", error: `cannot reach ${url}; still retrying` });
    } else {
      report({ kind: "connecting" });
    }
  };

  return () => {
    source.close();
    if (timer !== undefined) clearTimeout(timer);
  };
}
