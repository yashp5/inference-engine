/**
 * Design tokens for canvas, read from the CSS custom properties in
 * index.css. Cached until the colour scheme changes.
 */
const cache = new Map<string, string>();
const listeners = new Set<() => void>();
let watching = false;

function watch() {
  if (watching || typeof matchMedia !== "function") return;
  watching = true;
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    cache.clear();
    for (const listener of listeners) listener();
  });
}

/** The colour of a token such as "ink" or "hue-3" (the CSS variable --ink, --hue-3). */
export function tokenColor(token: string): string {
  watch();
  let color = cache.get(token);
  if (color === undefined) {
    color = getComputedStyle(document.documentElement).getPropertyValue(`--${token}`).trim() || "#888";
    cache.set(token, color);
  }
  return color;
}

/** Call back when light/dark switches, so canvases redraw. */
export function onThemeChange(listener: () => void): () => void {
  watch();
  listeners.add(listener);
  return () => listeners.delete(listener);
}
