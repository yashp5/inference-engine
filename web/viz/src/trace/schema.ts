import type { EngineEvent, StepStats } from '../gen/inference'

export interface TraceHeader {
  version: 1
  source: string
  policy: 'continuous' | 'static'
  nSlots: number
  perSeqCtx: number
  nBatch: number
  model: string
  workload: string
}

export type ReplayEvent =
  | { kind: 'arrival'; requestId: string; maxTokens: number; tUs?: number }
  | { kind: 'engine'; payload: NonNullable<EngineEvent['payload']>; tUs?: number }

export type TraceEvent = { kind: 'header'; header: TraceHeader } | ReplayEvent

export interface StepGroup {
  events: ReplayEvent[]
  /** The closing event's stats, absent for an unfinished final step. */
  stats?: StepStats
}
