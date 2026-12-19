import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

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
  plugins: [react()]
}))
