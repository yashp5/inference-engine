import { useEffect, useState } from "react";
import "./App.css";
import type { CatalogEntry } from "./trace/load";
import { LIVE_ROUTE_KEY } from "./view/Header";
import Compare from "./view/Compare";
import LiveViewer from "./view/LiveViewer";
import { useCatalog, useLoadedTrace, useLoadedTraces } from "./view/useTrace";
import Viewer from "./view/Viewer";

/**
 * What the page shows, from the URL so a link can point at it:
 * ?trace=<file> for one trace, ?compare=<file>,<file> for two side by side,
 * ?live=<origin>&model=<name> for an engine's live stream.
 */
type Route =
  | { kind: "single"; file?: string }
  | { kind: "compare"; files?: string[] }
  | { kind: "live"; origin: string; model: string };

function initialRoute(): Route {
  const params = new URLSearchParams(window.location.search);
  const live = params.get("live");
  if (live !== null) {
    return { kind: "live", origin: live || "http://localhost:8080", model: params.get("model") ?? "" };
  }
  const compare = params.get("compare");
  if (compare !== null) {
    const files = compare.split(",").filter(Boolean);
    return { kind: "compare", files: files.length >= 2 ? files : undefined };
  }
  return { kind: "single", file: params.get("trace") ?? undefined };
}

function setUrl(route: Route) {
  const url = new URL(window.location.href);
  const params = new URLSearchParams();
  if (route.kind === "single" && route.file) params.set("trace", route.file);
  if (route.kind === "compare" && route.files) params.set("compare", route.files.join(","));
  if (route.kind === "live") {
    params.set("live", route.origin);
    params.set("model", route.model);
  }
  // keep the comma readable in ?compare=a,b
  url.search = params.toString().replace(/%2C/gi, ",");
  if (route.kind === "live") {
    try {
      localStorage.setItem(LIVE_ROUTE_KEY, url.search);
    } catch {
      // storage blocked: "live" falls back to localhost:8080
    }
  }
  window.history.replaceState(null, "", url);
}

const REPO_URL = "https://github.com/yashp5/inference-engine";

function Title() {
  return (
    <div className="title-row">
      <h1>Inference engine</h1>
      <a className="text-button repo-link" href={REPO_URL} target="_blank" rel="noreferrer"
        title="Source, and how to run the engine for live mode">
        GitHub ↗
      </a>
    </div>
  );
}

/** The first static and the first continuous trace, baseline first. */
function defaultPair(entries: CatalogEntry[]): string[] | undefined {
  const statik = entries.find((e) => e.policy === "static");
  const continuous = entries.find((e) => e.policy === "continuous");
  return statik && continuous ? [statik.file, continuous.file] : undefined;
}

function App() {
  const catalog = useCatalog();
  const [route, setRoute] = useState(initialRoute);
  useEffect(() => {
    if (route.kind === "live") setUrl(route); // normalizes the URL and remembers it for "live"
  }, [route]);
  const entries = catalog.status === "ready" ? catalog.value : undefined;
  const pair = entries && defaultPair(entries);

  const file = route.kind === "single" ? (route.file ?? entries?.[0]?.file) : undefined;
  const files = route.kind === "compare" ? (route.files ?? pair) : undefined;
  const trace = useLoadedTrace(entries ? file : undefined);
  const compared = useLoadedTraces(entries ? files : undefined);

  const go = (next: Route) => {
    setUrl(next);
    setRoute(next);
  };
  const select = (next: string) => go({ kind: "single", file: next });
  const compare = pair ? () => go({ kind: "compare", files: pair }) : undefined;
  const nav = { catalog: entries ?? [], onSelectTrace: select, onCompare: compare };

  if (route.kind === "live") {
    return (
      <div className="app">
        <Title />
        <LiveViewer key={`${route.origin}|${route.model}`} origin={route.origin} model={route.model} {...nav} />
      </div>
    );
  }
  if (catalog.status === "error") return <p className="status error">Could not load the trace list: {catalog.error}</p>;
  if (!entries) return <p className="status">Loading traces…</p>;
  if (entries.length === 0) return <p className="status">No traces in public/traces/index.json.</p>;
  const loading = route.kind === "single" ? trace : compared;
  const what = route.kind === "single" ? file : files?.join(" and ");
  if (route.kind === "compare" && !files) {
    return <p className="status error">Comparing needs a static and a continuous trace in public/traces/index.json.</p>;
  }
  if (loading.status === "error") {
    return (
      <div className="status error">
        <p>Could not load {what}: {loading.error}</p>
        <button type="button" onClick={() => select(entries[0].file)}>Open {entries[0].file}</button>
      </div>
    );
  }
  if (loading.status === "loading") return <p className="status">Loading {what}…</p>;

  return (
    <div className={route.kind === "compare" ? "app wide" : "app"}>
      <Title />
      {route.kind === "compare" && compared.status === "ready" ? (
        <Compare key={files!.join("|")} traces={compared.value} {...nav} />
      ) : (
        trace.status === "ready" && <Viewer key={trace.value.file} trace={trace.value} {...nav} />
      )}
    </div>
  );
}

export default App;
