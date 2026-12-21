import { motion } from "framer-motion";
import { useMemo } from "react";
import type { FinishedEffect, StepEffects } from "../model/effects";
import type { ActiveRequest, ReplayState } from "../model/state";
import { kvLength } from "../model/state";
import type { Progress } from "../playback/progress";
import type { LoadedTrace } from "../trace/load";
import type { TrackScene } from "./draw/drawGrid";
import { hueToken, reasonStyle } from "./reasons";
import Track from "./Track";
import { requestLabel } from "../model/labels";

interface SlotRowsProps {
  trace: LoadedTrace;
  state: ReplayState;
  effects: StepEffects;
  progress: Progress;
}

/** A tick on the KV track every this many tokens. */
const TICK_TOKENS = 64;
const TEXT_TAIL = 44;

function tail(text: string): string {
  const flat = text.replace(/\n/g, "⏎");
  return flat.length > TEXT_TAIL ? `…${flat.slice(-TEXT_TAIL)}` : flat;
}

/** Slot ids admitted by the next step, from its Admitted event: exact, not inferred. */
function nextAdmissions(trace: LoadedTrace, step: number): Map<number, string> {
  const next = new Map<number, string>();
  for (const event of trace.timeline.group(step)?.events ?? []) {
    if (event.kind === "engine" && event.payload.$case === "admitted") {
      next.set(event.payload.admitted.slotId, event.payload.admitted.requestId);
    }
  }
  return next;
}

function sceneFor(
  trace: LoadedTrace,
  slotId: number,
  request: ActiveRequest | undefined,
  effects: StepEffects,
): TrackScene {
  const finished = effects.finished.get(slotId);
  return {
    perSeqCtx: trace.header.perSeqCtx,
    tick: TICK_TOKENS,
    active: request && {
      hue: hueToken(trace.hues.get(request.requestId)),
      prompt: request.promptTokens,
      kv: kvLength(request),
      prefill: effects.prefill?.slotId === slotId,
      decode: effects.decoded.has(slotId),
    },
    finished: finished && {
      hue: hueToken(trace.hues.get(finished.request.requestId)),
      prompt: finished.request.promptTokens,
      kv: finished.kv,
      reason: reasonStyle(finished.request.reason).token,
      evicted: finished.evicted,
    },
  };
}

function trackLabel(scene: TrackScene): string {
  const active = scene.active;
  if (!active) return "free slot";
  return `KV ${active.prompt} prompt + ${active.kv - active.prompt} generated of ${scene.perSeqCtx}`;
}

function Label({ trace, request, justAdmitted, finished, next }: {
  trace: LoadedTrace;
  request?: ActiveRequest;
  justAdmitted: boolean;
  finished?: FinishedEffect;
  next?: string;
}) {
  if (request) {
    const maxTokens = trace.maxTokens.get(request.requestId);
    return (
      <div className="slot-label">
        <div className="slot-line">
          <motion.span layoutId={request.requestId} layout="position" className="req">
            {requestLabel(trace, request.requestId)}
          </motion.span>
          {justAdmitted ? (
            <strong>· prefill {request.promptTokens}</strong>
          ) : (
            <span className="quiet">
              · {request.generatedTokens}
              {maxTokens !== undefined ? `/${maxTokens}` : ""} tok · KV {kvLength(request)}
            </span>
          )}
        </div>
        <div className="slot-text" title={request.text}>{tail(request.text) || "\u00a0"}</div>
      </div>
    );
  }
  const reason = finished && reasonStyle(finished.request.reason);
  return (
    <div className="slot-label">
      {finished && reason && (
        <div className="slot-line">
          <strong>
            {requestLabel(trace, finished.request.requestId)} · <span style={{ color: reason.color }}>{reason.icon}</span>{" "}
            {finished.evicted ? "evicted" : reason.label}
          </strong>
          {finished.evicted && <span className="quiet">· KV full, slot freed</span>}
        </div>
      )}
      {next ? (
        <div className="quiet">next: {next}</div>
      ) : (
        !finished && <div className="quiet">&nbsp;</div>
      )}
    </div>
  );
}

function SlotRows({ trace, state, effects, progress }: SlotRowsProps) {
  const { perSeqCtx } = trace.header;
  const next = nextAdmissions(trace, state.stepIndex);
  const scenes = useMemo(
    () => state.slots.map((request, slotId) => sceneFor(trace, slotId, request, effects)),
    [trace, state, effects],
  );

  return (
    <section className="slots" aria-label="Slots">
      <h2>Slots = KV cache, one cell per token</h2>
      <ol className="slot-list">
        {state.slots.map((request, slotId) => {
          const scene = scenes[slotId];
          return (
            <li key={slotId} className="slot">
              <span className="slot-id">slot {slotId}</span>
              <Track scene={scene} step={state.stepIndex} progress={progress} label={trackLabel(scene)} />
              <Label
                trace={trace}
                request={request}
                justAdmitted={effects.prefill?.slotId === slotId}
                finished={effects.finished.get(slotId)}
                next={next.get(slotId)}
              />
            </li>
          );
        })}
      </ol>
      <div className="legend quiet">
        <p>
          Solid = prompt, tint = generated, outlined = computed this step. Each row holds {perSeqCtx} tokens, with a
          tick every {TICK_TOKENS}; hover a row to magnify its cells.
        </p>
        <p>One admission per step: the head of the queue takes a free slot on the next step.</p>
      </div>
    </section>
  );
}

export default SlotRows;
