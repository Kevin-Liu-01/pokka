# Pokka website

Run `npm ci` in this directory with Node 22.12+ and then `npm run dev`.
Use `npm run build` to prerender the Fig TanStack Start routes, then
`npm run check` and `npm test`. Deploy only `dist/client` as the static
site. The generated route tree uses TanStack's Solid import names. The Fig
Start plugin and TypeScript paths both resolve those to Fig.

The docs pages are the Markdown files in `../docs`. `scripts/docs.mjs` renders
them, checks their links, and writes the raw Markdown and `llms.txt` to `public`.
To add a page, add it to the list in that script.

The asset script verifies SHA-256 hashes for the listening room recordings,
benchmark download and Rust WebAssembly package. It prefers cached
files in `public`, then `POKKA_SITE_ASSETS` (defaults to the local launch
archive), and fetches missing files from pokka.bgub.dev. For a new release,
update the asset digests, `src/manifest.json` and waveform peaks together. Keep the demo worker
and audio worklet at their existing public URLs.

The model runs in a browser worker. Navigating away closes the audio context
and terminates the worker. The listening room has its own route-scoped
transport. The benchmarks page reads its
numbers from the JSON files in `src/benchmarks/`; `npm test` checks them.
