import { motion } from "framer-motion";
import type { ActiveRequest, CompletedRequest, ReplayState } from "../model/state";
import { kvLength } from "../model/state";
import type { LoadedTrace } from "../trace/load";
import { hueVar, reasonStyle } from "./reasons";

interface SlotRowsProps {
  trace: LoadedTrace;
  state: ReplayState;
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

function Track({ request, perSeqCtx, hue, justAdmitted, finished }: {
  request?: ActiveRequest;
  perSeqCtx: number;
  hue?: number;
  justAdmitted: boolean;
  finished?: CompletedRequest;
}) {
  const pct = (tokens: number) => `${Math.min((tokens / perSeqCtx) * 100, 100)}%`;
  const prompt = request?.promptTokens ?? 0;
  const kv = request ? kvLength(request) : 0;
  const generated = kv - prompt;

  return (
    <div className={request ? "track" : "track free"}>
      <div
        className="track-cells"
        style={{ backgroundSize: `${(TICK_TOKENS / perSeqCtx) * 100}% 100%` }}
        role="img"
        aria-label={request ? `KV ${prompt} prompt + ${generated} generated of ${perSeqCtx}` : "free slot"}
      >
        {request && (
          <>
            <div className="kv prompt" style={{ width: pct(prompt), background: hueVar(hue) }} />
            {generated > 0 && (
              <div className="kv generated" style={{ left: pct(prompt), width: pct(generated), background: hueVar(hue) }} />
            )}
          </>
        )}
        {!request && <span className="free-label">free</span>}
      </div>
      {/* Outlined = computed in this step's forward pass. */}
      {request && justAdmitted && <div className="outline prefill" style={{ width: `calc(${pct(prompt)} + 4px)` }} />}
      {request && !justAdmitted && kv > 0 && (
        <div className="outline decode" style={{ left: `calc(${pct(kv - 1)} - 2px)` }} />
      )}
      {!request && finished && (
        <div className="outline finish" style={{ borderColor: reasonStyle(finished.reason).color }} />
      )}
    </div>
  );
}

function Label({ trace, request, justAdmitted, finished, next }: {
  trace: LoadedTrace;
  request?: ActiveRequest;
  justAdmitted: boolean;
  finished?: CompletedRequest;
  next?: string;
}) {
  if (request) {
    const maxTokens = trace.maxTokens.get(request.requestId);
    return (
      <div className="slot-label">
        <div className="slot-line">
          <motion.span layoutId={request.requestId} layout="position" className="req">
            {request.requestId}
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
  const reason = finished && reasonStyle(finished.reason);
  return (
    <div className="slot-label">
      {finished && reason && (
        <div className="slot-line">
          <strong>
            {finished.requestId} · <span style={{ color: reason.color }}>{reason.icon}</span> {reason.label}
          </strong>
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

function SlotRows({ trace, state }: SlotRowsProps) {
  const { perSeqCtx } = trace.header;
  const applied = state.stepIndex - 1; // the group that produced this state
  const finishedHere = new Map<number, CompletedRequest>();
  for (let i = state.completed.length - 1; i >= 0; i -= 1) {
    const done = state.completed[i];
    if (done.finishedAtStep !== applied) break;
    finishedHere.set(done.slotId, done);
  }
  const next = nextAdmissions(trace, state.stepIndex);

  return (
    <section className="slots" aria-label="Slots">
      <h2>Slots = KV cache, one cell per token</h2>
      <ol className="slot-list">
        {state.slots.map((request, slotId) => {
          const justAdmitted = request?.admittedAtStep === applied;
          const finished = finishedHere.get(slotId);
          return (
            <li key={slotId} className="slot">
              <span className="slot-id">slot {slotId}</span>
              <Track
                request={request}
                perSeqCtx={perSeqCtx}
                hue={request && trace.hues.get(request.requestId)}
                justAdmitted={justAdmitted}
                finished={finished}
              />
              <Label
                trace={trace}
                request={request}
                justAdmitted={justAdmitted}
                finished={finished}
                next={next.get(slotId)}
              />
            </li>
          );
        })}
      </ol>
      <div className="legend quiet">
        <p>
          Solid = prompt, tint = generated, outlined = computed this step. Each row holds {perSeqCtx} tokens, with a
          tick every {TICK_TOKENS}.
        </p>
        <p>One admission per step: the head of the queue takes a free slot on the next step.</p>
      </div>
    </section>
  );
}

export default SlotRows;
