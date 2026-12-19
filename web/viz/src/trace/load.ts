import { assignHues } from '../model/colors'
import { deriveRequestSpans, deriveStepClock } from '../model/derive'
import type { RequestSpan, StepClock } from '../model/derive'
import { createTimeline } from '../model/timeline'
import type { Timeline } from '../model/timeline'
import { groupSteps } from './group'
import { parseTrace } from './parse'
import type { TraceHeader } from './schema'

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
  /** Requested max_tokens per request id, from gateway arrivals. */
  maxTokens: Map<string, number>
  /** When each step ran, for the wall-clock axis. */
  clock: StepClock
  /** Largest step in the trace, to scale per-step bars. */
  peaks: { batchTokens: number; stepTimeUs: number }
}

/** Served from public/traces/, respecting Vite's base (GitHub Pages). */
export const TRACE_BASE = `${import.meta.env.BASE_URL}traces/`

/** Parse and index a trace. Pure, so tests and the simulator can use it. */
export function buildTrace(jsonl: string, file = '<memory>'): LoadedTrace {
  const { header, events } = parseTrace(jsonl)
  const groups = groupSteps(events)
  return {
    file,
    header,
    timeline: createTimeline(groups, header.nSlots),
    spans: deriveRequestSpans(groups),
    clock: deriveStepClock(groups),
    hues: assignHues(groups),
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
