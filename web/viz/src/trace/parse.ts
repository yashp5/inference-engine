import { EngineEvent, FinishReason } from '../gen/inference'
import type { ReplayEvent, TraceEvent, TraceHeader } from './schema'

function object(value: unknown, field: string): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error(`${field} must be an object`)
  }
  return value as Record<string, unknown>
}

function text(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new Error(`${field} must be a nonempty string`)
  }
  return value
}

function integer(value: unknown, field: string, min = 0, max = Number.MAX_SAFE_INTEGER): number {
  // ProtoJSON represents int64 fields as decimal strings. Keep only values
  // that can be represented exactly by the viewer's number-based clock.
  const n = typeof value === 'string' && /^-?\d+$/.test(value) ? Number(value) : value
  if (typeof n !== 'number' || !Number.isSafeInteger(n) || n < min || n > max) {
    throw new Error(`invalid integer for ${field}`)
  }
  return n
}

function parseHeader(value: unknown): TraceHeader {
  const h = object(value, 'header')
  if (h.version !== 1) throw new Error('expected trace header version 1')
  if (h.policy !== 'static' && h.policy !== 'continuous') throw new Error('unknown header.policy')
  return {
    version: 1,
    source: text(h.source, 'header.source'),
    policy: h.policy,
    nSlots: integer(h.nSlots, 'header.nSlots', 1),
    perSeqCtx: integer(h.perSeqCtx, 'header.perSeqCtx', 1),
    nBatch: integer(h.nBatch, 'header.nBatch', 1),
    model: text(h.model, 'header.model'),
    workload: text(h.workload, 'header.workload'),
  }
}

function parseEngine(value: unknown): NonNullable<EngineEvent['payload']> {
  const engine = object(value, 'engine')
  const keys = Object.keys(engine)
  if (keys.length !== 1) throw new Error('expected one engine payload')
  const kind = keys[0]
  const body = object(engine[kind], `engine.${kind}`)
  const payload = EngineEvent.fromJSON(engine).payload
  if (!payload) throw new Error(`unknown engine payload: ${kind}`)

  if (payload.$case !== 'stats') text(body.requestId ?? body.request_id, `engine.${kind}.requestId`)
  // fromJSON supplies omitted defaults but would also coerce malformed numbers.
  const counts = payload.$case === 'stats'
    ? Object.keys(payload.stats)
    : ['slotId', 'index', 'tokensGenerated', 'tokenId']
  for (const [key, value] of Object.entries(body)) {
    if (value == null) continue
    const field = key.replace(/_([a-z])/g, (_, letter: string) => letter.toUpperCase())
    if (counts.includes(field)) integer(value, `engine.${kind}.${key}`)
  }
  if (payload.$case === 'token' && body.text != null && typeof body.text !== 'string') {
    throw new Error('engine.token.text must be a string')
  }
  if (payload.$case === 'rejected' && body.reason != null && typeof body.reason !== 'string') {
    throw new Error('engine.rejected.reason must be a string')
  }
  if (payload.$case === 'finished' && payload.finished.reason === FinishReason.UNRECOGNIZED) {
    throw new Error('unknown engine.finished.reason')
  }
  return payload
}

export function parseTraceLine(line: string): TraceEvent {
  const row = object(JSON.parse(line), 'trace row')
  const kinds = ['header', 'gateway', 'engine'].filter(key => key in row)
  if (kinds.length !== 1) throw new Error('expected exactly one header, gateway, or engine event')
  if (kinds[0] === 'header') return { kind: 'header', header: parseHeader(row.header) }

  const tUs = row.tUs === undefined ? undefined : integer(row.tUs, 'tUs')
  if (kinds[0] === 'engine') return { kind: 'engine', payload: parseEngine(row.engine), tUs }

  const arrived = object(object(row.gateway, 'gateway').arrived, 'gateway.arrived')
  return {
    kind: 'arrival',
    tUs,
    requestId: text(arrived.requestId, 'gateway.arrived.requestId'),
    maxTokens: integer(arrived.maxTokens ?? 0, 'gateway.arrived.maxTokens', -(2 ** 31), 2 ** 31 - 1),
  }
}

export function parseTrace(jsonl: string): { header: TraceHeader; events: ReplayEvent[] } {
  let header: TraceHeader | undefined
  const events: ReplayEvent[] = []
  for (const [index, line] of jsonl.split('\n').entries()) {
    if (!line.trim()) continue
    try {
      const event = parseTraceLine(line)
      if (event.kind === 'header') {
        if (header) throw new Error('unexpected second header')
        header = event.header
      } else {
        if (!header) throw new Error('expected a header before the first event')
        events.push(event)
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      throw new Error(`Trace line ${index + 1}: ${message}`)
    }
  }
  if (!header) throw new Error('missing trace header')
  return { header, events }
}
