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

/** A row of a trace file or live stream. Gaps occur only in live streams. */
export type TraceEvent =
  | { kind: 'header'; header: TraceHeader }
  | { kind: 'gap'; dropped: number }
  | ReplayEvent

export interface StepGroup {
  events: ReplayEvent[]
  /** The closing event's stats, absent for an unfinished final step. */
  stats?: StepStats
  /**
   * Live only: the viewer joined late or missed events, so this group holds
   * just a StepStats and the state is rebuilt from its slots and waitingIds
   * snapshot instead of from events.
   */
  resync?: true
}
