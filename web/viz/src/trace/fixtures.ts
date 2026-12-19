import { buildTrace } from './load'
import type { LoadedTrace } from './load'

/**
 * The hand-written edge-case fixtures (rollback, evict, cancels…), bundled
 * lazily from fixtures/edges so the viewer can play them without copying
 * them into public/. Loaded as ?trace=edges/<name>.jsonl.
 */
const sources = import.meta.glob<string>('../../fixtures/edges/*.jsonl', { query: '?raw', import: 'default' })

export const EDGE_PREFIX = 'edges/'

const byFile = new Map(
  Object.entries(sources).map(([path, load]) => [`${EDGE_PREFIX}${path.slice(path.lastIndexOf('/') + 1)}`, load]),
)

/** Fixture files as trace ids, e.g. "edges/rollback.jsonl", sorted. */
export const EDGE_FIXTURES: readonly string[] = [...byFile.keys()].sort()

export function isEdgeFixture(file: string): boolean {
  return file.startsWith(EDGE_PREFIX)
}

export async function loadEdgeFixture(file: string): Promise<LoadedTrace> {
  const load = byFile.get(file)
  if (!load) throw new Error(`no edge fixture ${file}; have ${EDGE_FIXTURES.join(', ')}`)
  return buildTrace(await load(), file)
}
