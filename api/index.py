"""Expose the original Streamlit app as a Vercel ASGI Python function."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Pin Streamlit: these server APIs are internal to the Streamlit package.
from streamlit.web.server.server import Server
from streamlit.web.server.starlette import create_starlette_app

_streamlit_server = Server(
    main_script_path=str(ROOT / "app_ica_demo.py"),
    is_hello=False,
)
app = create_starlette_app(_streamlit_server._runtime)
