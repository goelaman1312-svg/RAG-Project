"""Start file for the ONLINE version (Streamlit Community Cloud runs only one app).

It starts the FastAPI backend in the background, loads the sample videos and then
shows the normal web page (src/frontend.py). On your laptop you can keep using the
two-terminal way from the README, or try this one:  streamlit run streamlit_app.py
"""
import os
import runpy
import threading
import time
from pathlib import Path

import streamlit as st

PORT = int(os.getenv("BACKEND_PORT", "8765"))  # not 8000, so it cannot clash with a dev server


def read_secrets():
    """Copy the keys typed into Streamlit's "Secrets" box into the environment."""
    try:
        for name, value in st.secrets.items():
            os.environ.setdefault(name, str(value))
    except FileNotFoundError:  # no secrets file on a laptop: .env is used instead
        pass


@st.cache_resource(show_spinner="Starting the app...")
def start_backend():
    """Runs once per server, not once per visitor."""
    import uvicorn
    from src.main import app
    from src.samples import load_samples

    video_ids = load_samples()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError(f"The backend could not start. Is port {PORT} already in use?")
        time.sleep(0.1)
    return video_ids


read_secrets()
os.environ.setdefault("MODEL_PROVIDER", "gemini")
os.environ["API_BASE_URL"] = f"http://127.0.0.1:{PORT}/api/v1"

sample_ids = start_backend()
if sample_ids:
    links = "\n".join(f"- https://youtu.be/{video_id}" for video_id in sample_ids)
    os.environ["DEMO_NOTE"] = (
        "**Online demo.** Other YouTube links may not work here. Try one of these, "
        f"or upload a document:\n\n{links}\n\nPlease do not upload private files."
    )

runpy.run_path(str(Path(__file__).parent / "src" / "frontend.py"), run_name="__main__")
