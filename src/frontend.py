import json
import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")

st.set_page_config(
    page_title="LectureLens",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ styling
# Colors use rgba/inherit so the design works in both light and dark themes.
st.markdown(
    """
<style>
:root { --accent: #6366f1; --accent-soft: rgba(99,102,241,.12); --line: rgba(128,128,128,.25); }

.block-container { padding-top: 2rem; max-width: 980px; }
#MainMenu, footer { visibility: hidden; }

/* Sidebar brand */
.brand { display:flex; align-items:center; gap:.6rem; margin-bottom:.25rem; }
.brand .logo { width:36px; height:36px; border-radius:10px; display:grid; place-items:center;
               background:linear-gradient(135deg,#6366f1,#8b5cf6); font-size:1.15rem; }
.brand .name { font-size:1.25rem; font-weight:700; letter-spacing:-.01em; }
.tagline { opacity:.65; font-size:.85rem; margin-bottom:.5rem; }

/* Section label */
.label { font-size:.72rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
         opacity:.55; margin:1rem 0 .4rem; }

/* Hero */
.hero { text-align:center; padding:3.5rem 1rem 2rem; }
.hero h1 { font-size:2.4rem; font-weight:800; letter-spacing:-.02em; margin-bottom:.4rem; }
.hero h1 span { background:linear-gradient(135deg,#6366f1,#a855f7); -webkit-background-clip:text;
                background-clip:text; color:transparent; }
.hero p { opacity:.7; font-size:1.05rem; max-width:560px; margin:0 auto; }
.cards { display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:2rem; }
.card { border:1px solid var(--line); border-radius:14px; padding:1.1rem 1.2rem; text-align:left; }
.card .ico { font-size:1.4rem; }
.card b { display:block; margin:.35rem 0 .15rem; }
.card span { opacity:.65; font-size:.88rem; }
@media (max-width:760px){ .cards{ grid-template-columns:1fr; } }

/* Active source banner */
.banner { display:flex; align-items:center; gap:.9rem; padding:.9rem 1.1rem; margin-bottom:1rem;
          border:1px solid var(--line); border-left:4px solid var(--accent);
          border-radius:12px; background:var(--accent-soft); }
.banner .ico { font-size:1.5rem; }
.banner .title { font-weight:600; word-break:break-all; }
.banner .meta { opacity:.65; font-size:.82rem; }

/* Citations */
.cite { border:1px solid var(--line); border-radius:10px; padding:.6rem .8rem; margin:.4rem 0; }
.cite .head { display:flex; justify-content:space-between; align-items:center; margin-bottom:.25rem; }
.chip { display:inline-block; padding:.05rem .55rem; border-radius:999px; font-size:.75rem;
        font-weight:600; background:var(--accent-soft); color:var(--accent); text-decoration:none; }
.score { opacity:.5; font-size:.75rem; }
.cite .text { font-size:.88rem; opacity:.85; }

/* Buttons */
.stButton > button { border-radius:10px; font-weight:600; }
</style>
""",
    unsafe_allow_html=True,
)

# -------------------------------------------------------------- state helpers
# st.session_state.sources: {source_id: {type, name, url, chunks, messages}}
if "sources" not in st.session_state:
    st.session_state.sources = {}
if "active" not in st.session_state:
    st.session_state.active = None


def active_source():
    return st.session_state.sources.get(st.session_state.active)


def fmt_time(sec) -> str:
    sec = int(sec)
    h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def short(text: str, n: int = 34) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def escape(text: str) -> str:
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def api_error(response) -> str:
    try:
        return response.json().get("detail", "Unknown error")
    except Exception:
        return response.text or "Empty response from server"


def register_source(data: dict, kind: str, name: str, url: str = None):
    sid = data["video_id"]
    existing = st.session_state.sources.get(sid)
    st.session_state.sources[sid] = {
        "type": kind,
        "name": name,
        "url": url,
        "chunks": data["total_chunks"],
        "messages": existing["messages"] if existing else [],
    }
    st.session_state.active = sid


def post_to_api(path: str, **kwargs):
    """Returns (response, error_message)."""
    try:
        return requests.post(f"{API_BASE_URL}{path}", timeout=300, **kwargs), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot reach the API. Is the FastAPI server running on port 8000?"
    except requests.exceptions.Timeout:
        return None, "The request timed out. The backend or Ollama is taking too long."


# ------------------------------------------------------------------ citations
def render_sources(sources):
    label = f"📎 {len(sources)} supporting passage{'s' if len(sources) != 1 else ''}"
    with st.expander(label):
        for s in sources:
            if s.get("source_type") == "document":
                chip = f'<span class="chip">Page {s["page"]}</span>' if s.get("page") else '<span class="chip">Document</span>'
            else:
                chip = f'<a class="chip" href="{s["url"]}" target="_blank">▶ {fmt_time(s["start_time"])}</a>'
            score = f'<span class="score">match {s["score"]:.2f}</span>' if s.get("score") is not None else ""
            st.markdown(
                f'<div class="cite"><div class="head">{chip}{score}</div>'
                f'<div class="text">{escape(s["text"])}</div></div>',
                unsafe_allow_html=True,
            )


def stream_answer(source_id, question, sources_out):
    with requests.post(
        f"{API_BASE_URL}/chat/stream",
        json={"video_id": source_id, "question": question},
        stream=True,
        timeout=300,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if event["type"] == "sources":
                sources_out.extend(event["data"])
            else:
                yield event["data"]


# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="logo">🔎</div><div class="name">LectureLens</div></div>'
        '<div class="tagline">Ask questions about videos and documents.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="label">Add a source</div>', unsafe_allow_html=True)
    tab_video, tab_doc = st.tabs(["🎥 YouTube", "📄 Document"])

    with tab_video:
        video_input = st.text_input(
            "YouTube URL or ID",
            placeholder="https://youtube.com/watch?v=...",
            label_visibility="collapsed",
        )
        if st.button("Add video", type="primary", use_container_width=True):
            if not video_input.strip():
                st.warning("Paste a YouTube link first.")
            else:
                with st.spinner("Fetching transcript and building the index…"):
                    resp, err = post_to_api("/ingest", json={"video_url_or_id": video_input.strip()})
                if err:
                    st.error(err)
                elif resp.status_code in (200, 201):
                    data = resp.json()
                    register_source(
                        data, "video", f"YouTube · {data['video_id']}",
                        f"https://www.youtube.com/watch?v={data['video_id']}",
                    )
                    st.rerun()
                else:
                    st.error(f"({resp.status_code}) {api_error(resp)}")

    with tab_doc:
        uploaded = st.file_uploader(
            "Upload a document",
            type=["pdf", "docx", "txt", "md"],
            label_visibility="collapsed",
            help="PDF, Word (.docx), text or Markdown. Up to 20 MB.",
        )
        if st.button("Add document", type="primary", use_container_width=True):
            if uploaded is None:
                st.warning("Choose a file first.")
            else:
                with st.spinner(f"Reading and indexing {uploaded.name}…"):
                    resp, err = post_to_api(
                        "/ingest/document",
                        files={"file": (uploaded.name, uploaded.getvalue())},
                    )
                if err:
                    st.error(err)
                elif resp.status_code in (200, 201):
                    register_source(resp.json(), "document", uploaded.name)
                    st.rerun()
                else:
                    st.error(f"({resp.status_code}) {api_error(resp)}")

    # Set only by the online version (streamlit_app.py)
    if os.getenv("DEMO_NOTE"):
        st.info(os.getenv("DEMO_NOTE"))

    # Library of everything added this session
    if st.session_state.sources:
        st.markdown('<div class="label">Your sources</div>', unsafe_allow_html=True)
        for sid, src in st.session_state.sources.items():
            icon = "🎥" if src["type"] == "video" else "📄"
            is_active = sid == st.session_state.active
            if st.button(
                f"{icon}  {short(src['name'])}",
                key=f"pick_{sid}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.active = sid
                st.rerun()

    src = active_source()
    if src:
        st.divider()
        if st.button("🧹 Clear this chat", use_container_width=True):
            src["messages"] = []
            st.rerun()

# ----------------------------------------------------------------------- main
src = active_source()

if not src:
    st.markdown(
        """
<div class="hero">
  <h1>Chat with your <span>videos & documents</span></h1>
  <p>Add a YouTube link or upload a file from the sidebar, then ask anything.
     Every answer comes with the exact passages it was based on.</p>
  <div class="cards">
    <div class="card"><div class="ico">🎥</div><b>YouTube videos</b><span>Answers link to the exact moment in the video.</span></div>
    <div class="card"><div class="ico">📄</div><b>PDF, Word, text</b><span>Answers cite the page they came from.</span></div>
    <div class="card"><div class="ico">🛡️</div><b>Grounded answers</b><span>If it isn't in the source, it says so.</span></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()

# Active source banner
icon = "🎥" if src["type"] == "video" else "📄"
kind = "YouTube video" if src["type"] == "video" else "Document"
st.markdown(
    f'<div class="banner"><div class="ico">{icon}</div><div>'
    f'<div class="title">{escape(src["name"])}</div>'
    f'<div class="meta">{kind} · {src["chunks"]} passages indexed</div></div></div>',
    unsafe_allow_html=True,
)

if src["type"] == "video" and src["url"]:
    with st.expander("▶ Watch video", expanded=False):
        st.video(src["url"])

# History
if not src["messages"]:
    st.markdown(
        "**Ask your first question below.** Try *“Summarize the main points”* or "
        "*“What does it say about …?”*"
    )

for message in src["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            render_sources(message["sources"])

# New question
if prompt := st.chat_input(f"Ask about this {'video' if src['type'] == 'video' else 'document'}…"):
    src["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources = []
        try:
            answer = st.write_stream(stream_answer(st.session_state.active, prompt, sources))
            if sources:
                render_sources(sources)
            src["messages"].append({"role": "assistant", "content": answer, "sources": sources})
        except requests.exceptions.ConnectionError:
            st.error("API connection failed. Check that the FastAPI server is running.")
        except requests.exceptions.Timeout:
            st.error("The answer took too long. Check that Ollama is running.")
        except requests.exceptions.RequestException as e:
            st.error(f"API error: {e}")
