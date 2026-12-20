import type { FinishReason, StepStats } from "../gen/inference";

/**
 * Step numbers throughout the model are 0-based group indexes: the request
 * admitted while applying groups[i] has admittedAtStep === i. After applying
 * n groups, state.stepIndex === n.
 */
export interface ActiveRequest {
  requestId: string;
  slotId: number;
  promptTokens: number;
  generatedTokens: number;
  text: string;
  admittedAtStep: number;
}

export interface CompletedRequest {
  requestId: string;
  slotId: number;
  reason: FinishReason;
  promptTokens: number;
  tokensGenerated: number;
  admittedAtStep: number;
  finishedAtStep: number;
}

export interface ReplayState {
  slots: Array<ActiveRequest | undefined>;
  /**
   * Arrived requests not yet admitted or rejected, in arrival (FIFO) order.
   * Includes requests the engine has not drained from its inbox yet; see
   * splitWaiting.
   */
  waiting: string[];
  /** The latest COMPLETED_KEEP finishes, oldest first. */
  completed: CompletedRequest[];
  /** All finishes so far, including ones trimmed from completed. */
  completedCount: number;
  stats?: StepStats;
  stepIndex: number;
}

/**
 * Finishes kept in state. A recorded trace stays well under it; a long live
 * session would otherwise copy an ever-growing list into every checkpoint.
 */
export const COMPLETED_KEEP = 500;

export function createInitialState(nSlots: number): ReplayState {
  return {
    slots: Array.from({ length: nSlots }),
    waiting: [],
    completed: [],
    completedCount: 0,
    stepIndex: 0,
  };
}

/**
 * Tokens of this request held in the KV cache. The most recently sampled
 * token is not decoded yet, so it is not in KV.
 */
export function kvLength(request: Pick<ActiveRequest, "promptTokens" | "generatedTokens">): number {
  return request.promptTokens + Math.max(request.generatedTokens - 1, 0);
}

/**
 * Split the waiting list into the engine's queue and requests still in flight
 * from the gateway. The engine drains its inbox at the start of a step, so a
 * request that arrives mid-step is only queued from the next step on. The
 * queue is FIFO, so the engine's queue is the first stats.waiting entries.
 * M1's StepStats.waitingIds replaces this inference when present.
 */
export function splitWaiting(state: ReplayState): {
  queued: string[];
  inFlight: string[];
} {
  const stats = state.stats;
  if (stats && (stats.waitingIds.length > 0 || stats.waiting === 0)) {
    // the engine reported its queue (M1): trust it, in its order
    const queued = new Set(stats.waitingIds);
    return { queued: stats.waitingIds, inFlight: state.waiting.filter((id) => !queued.has(id)) };
  }
  const n = Math.min(stats?.waiting ?? 0, state.waiting.length);
  return { queued: state.waiting.slice(0, n), inFlight: state.waiting.slice(n) };
}
