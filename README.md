# EEG ICA Interactive Demo — Streamlit on Vercel

This package deploys the **original Python/Streamlit interface**. It does not replace it with a static HTML recreation. Vercel routes requests to Streamlit's own Starlette ASGI application, including the Streamlit session WebSocket. Vercel documents Python ASGI WebSocket support; WebSockets require Fluid Compute, enabled by default for new projects.

## Deploy

1. Extract this ZIP and import the extracted project root into Vercel.
2. Framework preset: **Other**. Leave build and output commands empty.
3. Keep Fluid Compute enabled (required by Vercel WebSockets).
4. Deploy. The project root must contain `vercel.json`, `requirements.txt`, `app_ica_demo.py`, and `api/index.py`.

Vercel installs the Python dependencies from `requirements.txt`. The API entrypoint imports the same Streamlit app used locally at `streamlit run app_ica_demo.py` and exposes its ASGI routes. `maxDuration` is 300 seconds (the Hobby-plan maximum); a WebSocket is tied to one function instance and closes if that invocation reaches its duration limit.

## Local run (same original app)

```bash
python -m pip install -r requirements.txt
streamlit run app_ica_demo.py
```

The interactive stages and calculations are in `app_ica_demo.py`; numerical helpers are in `ica_eeg_pipeline_demo.py`.
