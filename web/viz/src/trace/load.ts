import { assignHues } from '../model/colors'
import { deriveRequestSpans, deriveStepClock } from '../model/derive'
import type { RequestSpan, StepClock } from '../model/derive'
import { traceMetrics } from '../model/metrics'
import type { TraceMetrics } from '../model/metrics'
import { createTimeline } from '../model/timeline'
import type { Timeline } from '../model/timeline'
import { groupSteps } from './group'
import { parseTrace } from './parse'
import type { ReplayEvent, TraceHeader } from './schema'
import { assignLabels } from '../model/labels'

export interface CatalogEntry {
  policy: TraceHeader['policy']
  file: string
}

/** Everything the viewer needs from one trace, computed once at load. */
export interface LoadedTrace {
  file: string
  header: TraceHeader
  timeline: Timeline
  spans: RequestSpan[]
  /** Hue index per request id; see model/colors. */
  hues: Map<string, number>
  /** Display name per request id (R1, R2… for UUIDs); see model/labels. */
  labels: Map<string, string>
  /** Requested max_tokens per request id, from gateway arrivals. */
  maxTokens: Map<string, number>
  /** When each step ran, for the wall-clock axis. */
  clock: StepClock
  /** Largest step in the trace, to scale per-step bars. */
  peaks: { batchTokens: number; stepTimeUs: number }
  /** Utilization, TTFT and throughput, for the comparison view. */
  metrics: TraceMetrics
}

/** Served from public/traces/, respecting Vite's base (GitHub Pages). */
export const TRACE_BASE = `${import.meta.env.BASE_URL}traces/`

/** Parse and index a trace. Pure, so tests can use it. */
export function buildTrace(jsonl: string, file = '<memory>'): LoadedTrace {
  const { header, events } = parseTrace(jsonl)
  return buildTraceFromEvents(header, events, file)
}

/** Index already-parsed events (live mode will build traces this way). */
export function buildTraceFromEvents(header: TraceHeader, events: readonly ReplayEvent[], file: string): LoadedTrace {
  const groups = groupSteps(events)
  const spans = deriveRequestSpans(groups)
  const clock = deriveStepClock(groups)
  return {
    file,
    header,
    timeline: createTimeline(groups, header.nSlots),
    spans,
    clock,
    metrics: traceMetrics({ stats: i => groups[i]?.stats, clock, spans, nSlots: header.nSlots }),
    hues: assignHues(groups),
    labels: assignLabels(groups),
    maxTokens: new Map(
      events.flatMap(e => (e.kind === 'arrival' ? [[e.requestId, e.maxTokens] as const] : [])),
    ),
    peaks: {
      batchTokens: Math.max(0, ...groups.map(g => g.stats?.batchTokens ?? 0)),
      stepTimeUs: Math.max(0, ...groups.map(g => g.stats?.stepTimeUs ?? 0)),
    },
  }
}

async function fetchText(url: string, signal?: AbortSignal): Promise<string> {
  const response = await fetch(url, { signal })
  if (!response.ok) throw new Error(`GET ${url}: ${response.status} ${response.statusText}`)
  return response.text()
}

export async function fetchCatalog(signal?: AbortSignal, base = TRACE_BASE): Promise<CatalogEntry[]> {
  const rows: unknown = JSON.parse(await fetchText(`${base}index.json`, signal))
  if (!Array.isArray(rows)) throw new Error('traces/index.json must be an array')
  return rows.map((row, i) => {
    const { policy, file } = (row ?? {}) as Record<string, unknown>
    if ((policy !== 'static' && policy !== 'continuous') || typeof file !== 'string' || !file) {
      throw new Error(`traces/index.json entry ${i} needs a policy and a file`)
    }
    return { policy, file }
  })
}

export async function loadTrace(file: string, signal?: AbortSignal, base = TRACE_BASE): Promise<LoadedTrace> {
  return buildTrace(await fetchText(`${base}${file}`, signal), file)
}
