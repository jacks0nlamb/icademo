# Python Streamlit ICA demo — reduced Vercel package

This package preserves the working local Streamlit interface, Plotly charts, SciPy Butterworth filters and Welch spectra. Infomax uses an extended, kurtosis-adaptive natural-gradient update with automatic stability stopping; the synthetic demo includes a ground-truth component-correlation check. Offline Matplotlib/GIF code is not imported or installed.

## Deploy

1. Extract this ZIP into a NEW, empty project directory. Do not merge an old venv or requirements file into it.
2. Import that directory into Vercel, framework **Other**, build command unset, Output Directory unset. Keep Fluid Compute enabled.
3. Python is pinned to 3.12. Requirements pin the complete tested dependency resolution, including PyArrow 17.0.0 and pandas 2.3.3.
4. Redeploy without using the existing Build Cache for the first build of this reduced package.

`api/index.py` exposes Streamlit's Starlette ASGI application. `vercel.json` routes all requests to that function, includes the application files and excludes tests, bytecode, PyArrow headers and notebook extensions. `.vercelignore` excludes local virtual environments and generated media.

## Size and validation

The Linux Python 3.12 dependency installation after the configured exclusions was measured locally at 426,203,480 bytes (406.46 MiB). This is installed dependency size, not ZIP size. The final Vercel build includes its own runtime overhead and must be confirmed in the deployment log; no remote Vercel build has been run here.

The corrected Infomax solver was exercised against the exact simulated input: it stopped after 1,911 updates when the learning-rate-independent natural-gradient residual stayed below 1e-7 for 20 updates. Best absolute correlations with the four known sources were 0.982, 0.986, 0.715 and 0.940; FastICA reached the same separation quality in seven updates. Full-rank back-projection reproduced the filtered input within 2.3e-15. The local app and this Vercel copy use the same update and validation.

WebSocket invocations have the configured 300-second duration limit; reconnecting to another instance may lose in-memory session state.

See `BUNDLE_SIZE_REPORT.json` for measured size and exclusion patterns.
