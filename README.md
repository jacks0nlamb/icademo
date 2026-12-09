# EEG Artifact Removal · Interactive ICA Demo

A static, client-side teaching app for Vercel. No build step, Python service, or runtime API is required.

## Deploy to Vercel

1. Extract this ZIP.
2. In Vercel, choose **Add New → Project → Deploy without Git** (or import the extracted folder through Vercel CLI).
3. Set the project root to this folder. Framework preset: **Other**. Build command: leave empty. Output directory: `.`.
4. Deploy. The app is served from `index.html`.

With the Vercel CLI, from this directory run:

```bash
vercel deploy --prod
```

## Use the demo

The top row contains always-visible Back, seven direct page buttons, and Next. On each step, parameters sit beside that operation and do not change the stored signal until its Run button is clicked. Before/after charts are shown on every processing page. ICA exposes one-update and ten-update controls for FastICA and Infomax. The opening page draws four scalp source sites connected by color to their simulated waveforms.

## Scope

All calculations run in the browser. The demo uses four synthetic source traces and four sensor channels. ICA components have arbitrary order and sign; this compact visualization is for teaching, not clinical EEG processing.
