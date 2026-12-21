import { motion } from "framer-motion";
import type { StepEffects } from "../model/effects";
import type { ReplayState } from "../model/state";
import { splitWaiting } from "../model/state";
import type { LoadedTrace } from "../trace/load";
import { hueVar } from "./reasons";
import { requestLabel } from "../model/labels";

interface QueueColumnProps {
  trace: LoadedTrace;
  state: ReplayState;
  effects: StepEffects;
}

/** More cards than this collapse into a "+N more" line. */
const MAX_CARDS = 12;

function Card({ trace, requestId, note, inFlight, rolledBack }: {
  trace: LoadedTrace;
  requestId: string;
  note?: string;
  inFlight?: boolean;
  rolledBack?: boolean;
}) {
  const maxTokens = trace.maxTokens.get(requestId);
  const className = ["card", inFlight && "in-flight", rolledBack && "rolled-back"].filter(Boolean).join(" ");
  return (
    <motion.li
      layoutId={requestId}
      layout="position"
      className={className}
      // Rolled back: it reached for a slot and bounced back to the head.
      // Timing comes from the Viewer's MotionConfig, so it is instant when fast.
      initial={false}
      animate={{ x: rolledBack ? [0, 18, -3, 0] : 0 }}
    >
      <span className="swatch" style={{ background: hueVar(trace.hues.get(requestId)) }} />
      <span>
        {requestLabel(trace, requestId)}
        {note && <span className={rolledBack ? "card-note error" : "card-note"}> · {note}</span>}
      </span>
      {maxTokens !== undefined && <span className="card-meta quiet">max {maxTokens} tokens</span>}
    </motion.li>
  );
}

function QueueColumn({ trace, state, effects }: QueueColumnProps) {
  const { queued, inFlight } = splitWaiting(state);
  // The head's admission was rolled back (llama_decode returned 1): it is
  // back at the front of the queue. See model/effects.
  const rolledBack = !!effects.rollback && effects.rollback.requestId === queued[0];

  const shownQueued = queued.slice(0, MAX_CARDS);
  const shownInFlight = inFlight.slice(0, Math.max(MAX_CARDS - shownQueued.length, 0));
  const hidden = queued.length + inFlight.length - shownQueued.length - shownInFlight.length;

  return (
    <section className="queue" aria-label="Waiting queue">
      <h2>Waiting queue</h2>
      <h3>Engine waiting (FIFO) · {queued.length}</h3>
      {queued.length === 0 ? (
        <p className="empty">empty</p>
      ) : (
        <ol className="cards">
          {shownQueued.map((id, i) => (
            <Card
              key={id}
              trace={trace}
              requestId={id}
              note={i === 0 ? (rolledBack ? "rolled back, no KV slot" : "head") : undefined}
              rolledBack={i === 0 && rolledBack}
            />
          ))}
        </ol>
      )}
      {shownInFlight.length > 0 && (
        <>
          <hr />
          <h3 title="Arrived mid-step; the engine reads its inbox at the start of the next step">
            In flight from the gateway
          </h3>
          <ol className="cards">
            {shownInFlight.map((id) => (
              <Card key={id} trace={trace} requestId={id} inFlight />
            ))}
          </ol>
        </>
      )}
      {hidden > 0 && <p className="quiet">+{hidden} more</p>}
    </section>
  );
}

export default QueueColumn;
