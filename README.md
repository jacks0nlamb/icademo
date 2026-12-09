# Original EEG ICA Streamlit app on Vercel

This package runs the same Python/Streamlit app used locally at `streamlit run app_ica_demo.py`. The Vercel entrypoint exposes Streamlit's Starlette ASGI server, including its session WebSocket. It does not include a prebuilt virtual environment: Vercel installs only the pinned dependencies in `requirements.txt` during build.

## Deploy

1. Extract the ZIP and import the extracted folder as the Vercel project root.
2. Select **Other** as the framework; leave the build command empty.
3. Keep Fluid Compute enabled for WebSocket support.
4. Deploy. The project root contains `vercel.json`, `requirements.txt`, `app_ica_demo.py`, and `api/index.py`.

The ZIP is source-only. `.vercelignore` explicitly excludes local `venv`, `.venv`, `env`, bytecode, and generated media so a local environment cannot inflate the uploaded bundle. The dependency set omits Matplotlib and uses a small NumPy-only ICA helper; signal filtering and spectrum calculations retain SciPy's implementations.

Vercel's Hobby function maximum duration is 300 seconds. WebSocket connections are tied to a function instance and close when that invocation reaches its configured duration.

## Local run

```bash
python -m pip install -r requirements.txt
streamlit run app_ica_demo.py
```
