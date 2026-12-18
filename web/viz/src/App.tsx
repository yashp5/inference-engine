import { useState } from "react";
import "./App.css";
import { useCatalog, useLoadedTrace } from "./view/useTrace";
import Viewer from "./view/Viewer";

/** ?trace=<file> picks the trace, so a link can point at one. */
function initialTrace(): string | undefined {
  return new URLSearchParams(window.location.search).get("trace") ?? undefined;
}

function App() {
  const catalog = useCatalog();
  const [chosen, setChosen] = useState(initialTrace);
  const entries = catalog.status === "ready" ? catalog.value : undefined;
  const file = chosen ?? entries?.[0]?.file;
  const trace = useLoadedTrace(entries ? file : undefined);

  const select = (next: string) => {
    const url = new URL(window.location.href);
    url.searchParams.set("trace", next);
    window.history.replaceState(null, "", url);
    setChosen(next);
  };

  if (catalog.status === "error") return <p className="status error">Could not load the trace list: {catalog.error}</p>;
  if (!entries) return <p className="status">Loading traces…</p>;
  if (entries.length === 0) return <p className="status">No traces in public/traces/index.json.</p>;
  if (trace.status === "error") {
    return (
      <div className="status error">
        <p>Could not load {file}: {trace.error}</p>
        <button type="button" onClick={() => select(entries[0].file)}>Open {entries[0].file}</button>
      </div>
    );
  }
  if (trace.status === "loading") return <p className="status">Loading {file}…</p>;

  return (
    <div className="app">
      <h1>Inference engine</h1>
      <Viewer key={trace.value.file} trace={trace.value} catalog={entries} onSelectTrace={select} />
    </div>
  );
}

export default App;
