import type { FinishReason, StepStats } from "../gen/inference";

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
  tokensGenerated: number;
  admittedAtStep: number;
  finishedAtStep: number;
}

export interface ReplayState {
  slots: Array<ActiveRequest | undefined>;
  waiting: string[];
  completed: CompletedRequest[];
  stats?: StepStats;
  stepIndex: number;
}

export function createInitialState(nSlots: number): ReplayState {
  return {
    slots: Array.from({ length: nSlots }),
    waiting: [],
    completed: [],
    stepIndex: 0,
  };
}
