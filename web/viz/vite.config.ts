import { readFile } from 'node:fs/promises'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import type { Plugin, ViteDevServer } from 'vite'

/**
 * Dev only: GET /v1/engine/trace?model=<trace> streams a recorded trace from
 * public/traces/ as server-sent events, the way the Go trace tap will, so
 * live mode (?live=http://localhost:5173&model=continuous-mixed-c8) runs
 * without a model. One shared clock per server, looping, so a viewer joins
 * mid-session like a real one. &gapEvery=<s> drops a second of events that
 * often and sends a gap; &speed=<x> scales time.
 */
function liveReplay(): Plugin {
  const started = Date.now()
  type Replay = { header: unknown; durationUs: number }
  const cache = new Map<string, Promise<Replay>>()
  const load = (server: ViteDevServer, model: string) => {
    if (!cache.has(model)) {
      cache.set(model, (async () => {
        const mod = await server.ssrLoadModule('/src/dev/liveReplay.ts')
        const text = await readFile(new URL(`./public/traces/${model}.jsonl`, import.meta.url), 'utf8')
        return mod.liveReplay(text)
      })())
    }
    return cache.get(model)!
  }
  return {
    name: 'viz-live-replay',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/v1/engine/trace', async (req, res) => {
        const query = new URL(req.url ?? '', 'http://dev').searchParams
        const model = query.get('model') || 'continuous-mixed-c8'
        res.setHeader('Access-Control-Allow-Origin', '*')
        if (!/^[\w.-]+$/.test(model)) {
          res.statusCode = 400
          res.end('bad model name')
          return
        }
        let replay: Replay
        const { rowsBetween } = await server.ssrLoadModule('/src/dev/liveReplay.ts')
        try {
          replay = await load(server, model)
        } catch (error) {
          cache.delete(model)
          res.statusCode = 404
          res.end(`no trace ${model}: ${String(error)}`)
          return
        }
        const speed = Number(query.get('speed') ?? 1) || 1
        const gapEveryUs = Number(query.get('gapEvery') ?? 0) * 1_000_000
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' })
        const send = (row: string) => res.write(`data: ${row}\n\n`)
        send(JSON.stringify({ header: replay.header }))

        const now = () => (Date.now() - started) * 1000 * speed
        let from = now()
        let nextGap = gapEveryUs > 0 ? from + gapEveryUs : Infinity
        const timer = setInterval(() => {
          const to = now()
          const rows: string[] = rowsBetween(replay, from, to)
          from = to
          if (to >= nextGap) {
            // a slow subscriber: the tap drops what would not fit and says so
            const skipped = rowsBetween(replay, to, to + 1_000_000)
            from = to + 1_000_000
            nextGap = from + gapEveryUs
            rows.forEach(send)
            send(JSON.stringify({ gap: { dropped: String(skipped.length) } }))
            return
          }
          rows.forEach(send)
        }, 50)
        req.on('close', () => clearInterval(timer))
      })
    },
  }
}

// https://vite.dev/config/
export default defineConfig(({ command, isPreview }) => ({
  // GitHub Pages serves the repo at /inference-engine/; the dev server stays
  // at /, and `vite preview` serves the build as Pages will. Override with
  // VIZ_BASE=/ for a build served from a domain root.
  base: command === 'build' || isPreview ? (process.env.VIZ_BASE ?? '/inference-engine/') : '/',
  devtools: {
    // Remove this `apply` property to enable devtools for build as well
    apply: 'serve',
  },
  plugins: [react(), liveReplay()]
}))
