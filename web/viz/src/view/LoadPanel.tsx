import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { DEFAULT_SPEC, LoadTestOff, describeLoad, loadStatus, startLoad, stopLoad } from "../sources/loadtest";
import type { LoadSpec, LoadStatus } from "../sources/loadtest";

/** How often a running test's counts refresh. */
const POLL_MS = 500;
const SPEC_KEY = "viz.loadSpec";

type Fields = Omit<LoadSpec, "model">;

function savedFields(): Fields {
  try {
    return { ...DEFAULT_SPEC, ...JSON.parse(localStorage.getItem(SPEC_KEY) ?? "{}") };
  } catch {
    return DEFAULT_SPEC;
  }
}

/**
 * Start a load test on the engine being watched (the server's -loadtest
 * API) and see it arrive in the trace. One row in the live header.
 */
function LoadPanel({ origin, model }: { origin: string; model: string }) {
  const [fields, setFields] = useState(savedFields);
  const [status, setStatus] = useState<LoadStatus>();
  const [off, setOff] = useState(false);
  const [error, setError] = useState<string>();
  const running = status?.state === "running";

  // once on open (a test may already be running), then while one runs
  useEffect(() => {
    let alive = true;
    const poll = () =>
      loadStatus(origin).then(
        (s) => alive && setStatus(s),
        (e: unknown) => {
          if (!alive) return;
          if (e instanceof LoadTestOff) setOff(true);
          else setError(e instanceof Error ? e.message : String(e));
        },
      );
    void poll();
    if (!running) return () => void (alive = false);
    const timer = setInterval(poll, POLL_MS);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [origin, running]);

  if (off) {
    return (
      <div className="header-row load-panel">
        <span className="quiet">Load test</span>
        <span className="quiet small">off: start the server with -loadtest to run one from here</span>
      </div>
    );
  }

  const set = <K extends keyof Fields>(key: K, value: Fields[K]) => setFields((f) => ({ ...f, [key]: value }));
  const submit = (e: FormEvent) => {
    e.preventDefault();
    setError(undefined);
    if (running) {
      stopLoad(origin).then(setStatus, (err: Error) => setError(err.message));
      return;
    }
    localStorage.setItem(SPEC_KEY, JSON.stringify(fields));
    startLoad(origin, { ...fields, model: model || undefined }).then(setStatus, (err: Error) =>
      setError(err.message),
    );
  };

  return (
    <form className="header-row load-panel" onSubmit={submit} aria-label="Load test">
      <span className="quiet">Load test</span>
      <label>
        <span className="quiet">concurrency</span>
        <input type="number" min={1} value={fields.concurrency} disabled={running} style={{ width: "4ch" }}
          onChange={(e) => set("concurrency", e.currentTarget.valueAsNumber || 0)} />
      </label>
      <label>
        <span className="quiet">requests</span>
        <input type="number" min={1} value={fields.requests} disabled={running} style={{ width: "5ch" }}
          onChange={(e) => set("requests", e.currentTarget.valueAsNumber || 0)} />
      </label>
      <label title="tokens:weight pairs">
        <span className="quiet">max tokens</span>
        <input value={fields.max_tokens} disabled={running} spellCheck={false} style={{ width: "14ch" }}
          onChange={(e) => set("max_tokens", e.currentTarget.value)} />
      </label>
      <label title="tokens:weight pairs; empty sends a 5-token prompt">
        <span className="quiet">prompt tokens</span>
        <input value={fields.prompt_tokens} disabled={running} spellCheck={false} style={{ width: "28ch" }}
          onChange={(e) => set("prompt_tokens", e.currentTarget.value)} />
      </label>
      <button type="submit" className="text-button play">{running ? "■ stop" : "▶ run"}</button>
      {(() => {
        const text = error ?? (status && status.state !== "idle" ? describeLoad(status) : "");
        return (
          <span className={error ? "load-status warning small" : "load-status quiet small"} role="status" title={text}>
            {text}
          </span>
        );
      })()}
    </form>
  );
}

export default LoadPanel;
