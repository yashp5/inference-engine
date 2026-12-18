import { motion } from "framer-motion";
import type { ReplayState } from "../model/state";
import { splitWaiting } from "../model/state";
import type { LoadedTrace } from "../trace/load";
import { hueVar } from "./reasons";

interface QueueColumnProps {
  trace: LoadedTrace;
  state: ReplayState;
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
    <motion.li layoutId={requestId} layout="position" className={className}>
      <span className="swatch" style={{ background: hueVar(trace.hues.get(requestId)) }} />
      <span>
        {requestId}
        {note && <span className={rolledBack ? "card-note error" : "card-note"}> · {note}</span>}
      </span>
      {maxTokens !== undefined && <span className="card-meta quiet">max {maxTokens} tokens</span>}
    </motion.li>
  );
}

function QueueColumn({ trace, state }: QueueColumnProps) {
  const { queued, inFlight } = splitWaiting(state);
  const step = state.stepIndex;
  const last = step > 0 ? trace.timeline.group(step - 1) : undefined;
  // A prefill with no Admitted means the head's admission was rolled back
  // (llama_decode returned 1) and it went back to the front of the queue.
  const rolledBack =
    !!last?.stats &&
    last.stats.prefillTokens > 0 &&
    !last.events.some((e) => e.kind === "engine" && e.payload.$case === "admitted");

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
