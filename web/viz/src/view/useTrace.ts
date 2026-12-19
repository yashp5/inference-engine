import { useEffect, useState } from "react";
import { isEdgeFixture, loadEdgeFixture } from "../trace/fixtures";
import { fetchCatalog, loadTrace } from "../trace/load";
import type { CatalogEntry, LoadedTrace } from "../trace/load";

export type Loadable<T> =
  | { status: "loading" }
  | { status: "error"; error: string }
  | { status: "ready"; value: T };

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function useLoad<T>(key: string | undefined, load: (signal: AbortSignal) => Promise<T>): Loadable<T> {
  const [result, setResult] = useState<{ key?: string; value: Loadable<T> }>({
    value: { status: "loading" },
  });

  useEffect(() => {
    if (key === undefined) return;
    const controller = new AbortController();
    load(controller.signal).then(
      (value) => setResult({ key, value: { status: "ready", value } }),
      (error: unknown) => {
        if (!controller.signal.aborted) {
          setResult({ key, value: { status: "error", error: message(error) } });
        }
      },
    );
    return () => controller.abort();
    // load is a fresh closure each render; key alone decides when to reload.
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  // A result for a previous key is stale: show loading until the new one lands.
  return result.key === key ? result.value : { status: "loading" };
}

export function useCatalog(): Loadable<CatalogEntry[]> {
  return useLoad("catalog", (signal) => fetchCatalog(signal));
}

export function useLoadedTrace(file: string | undefined): Loadable<LoadedTrace> {
  return useLoad(file, (signal) => (isEdgeFixture(file!) ? loadEdgeFixture(file!) : loadTrace(file!, signal)));
}

/** Several traces at once, for the comparison view; ready when all are. */
export function useLoadedTraces(files: readonly string[] | undefined): Loadable<LoadedTrace[]> {
  return useLoad(files?.join("|"), (signal) =>
    Promise.all(files!.map((file) => (isEdgeFixture(file) ? loadEdgeFixture(file) : loadTrace(file, signal)))),
  );
}
