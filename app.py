import streamlit as st
import requests

BACKEND_URL = "http://localhost:8000"

IMAGE_TYPES = ["jpg", "jpeg", "png", "heic", "heif", "webp", "bmp", "tiff"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm", "flv", "wmv"]
ALL_MEDIA_TYPES = VIDEO_TYPES + IMAGE_TYPES

MAX_IMAGE_SIZE = 50 * 1024 * 1024   # 50 MB
MAX_VIDEO_SIZE = 500 * 1024 * 1024  # 500 MB

st.set_page_config(
    page_title="FindIt",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STYLES
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"], .stApp {
    font-family: 'Inter', sans-serif !important;
    background-color: #f5f6fa !important;
    color: #1a1d2e !important;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="collapsedControl"] { display: none !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #d1d5db; border-radius: 10px; }

/* Main container */
[data-testid="stAppViewContainer"] > .main { padding: 0 !important; }
.block-container {
    max-width: 1240px !important;
    padding: 0 2.5rem 5rem !important;
    margin: 0 auto !important;
}

/* Sticky navbar */
.findit-navbar {
    position: fixed;
    top: 0; left: 0; right: 0;
    z-index: 999;
    background: rgba(255,255,255,0.92);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-bottom: 1px solid #e8eaed;
    height: 72px;
    display: flex;
    align-items: center;
}
.findit-navbar-inner {
    max-width: 1240px;
    width: 100%;
    margin: 0 auto;
    padding: 0 2.5rem;
    display: flex;
    align-items: center;
    gap: 14px;
}
.findit-navbar-icon {
    width: 40px; height: 40px;
    background: #4f46e5;
    border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem;
    flex-shrink: 0;
    box-shadow: 0 3px 10px rgba(79,70,229,0.3);
}
.findit-navbar-name {
    font-size: 1.35rem;
    font-weight: 800;
    color: #1a1d2e;
    letter-spacing: -0.02em;
}
.findit-navbar-badge {
    font-size: 0.68rem;
    font-weight: 600;
    color: #4f46e5;
    background: #ede9fe;
    border-radius: 20px;
    padding: 2px 9px;
    letter-spacing: 0.03em;
    margin-left: 2px;
}
.findit-navbar-sep {
    flex: 1;
}
.findit-navbar-tag {
    font-size: 0.8rem;
    font-weight: 400;
    color: #9ca3af;
}
/* Push content below navbar */
.block-container { padding-top: 50px !important; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e8eaed !important;
}
[data-testid="stSidebar"] * { color: #374151 !important; }

/* Text inputs */
.stTextInput > div > div > input {
    background: #ffffff !important;
    border: 1.5px solid #e2e5ec !important;
    border-radius: 10px !important;
    color: #1a1d2e !important;
    font-size: 0.95rem !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.7rem 1rem !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important;
}
.stTextInput > div > div > input:focus {
    border-color: #4f46e5 !important;
    box-shadow: 0 0 0 3px rgba(79,70,229,0.1) !important;
    outline: none !important;
}
.stTextInput > div > div > input::placeholder { color: #b0b7c4 !important; }
.stTextInput label { display: none !important; }

/* File uploader */
[data-testid="stFileUploader"] {
    background: #ffffff !important;
    border: 2px dashed #d1d5db !important;
    border-radius: 16px !important;
    transition: all 0.2s ease !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #4f46e5 !important;
    background: #faf9ff !important;
}
[data-testid="stFileUploader"] * { color: #6b7280 !important; }
[data-testid="stFileUploader"] svg { stroke: #9ca3af !important; }
[data-testid="stFileUploaderDropzoneInstructions"] p {
    font-size: 0.9rem !important;
    color: #6b7280 !important;
}

/* Primary button */
.stButton > button[kind="primary"] {
    background: #4f46e5 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.65rem 2.5rem !important;
    letter-spacing: 0.01em !important;
    transition: all 0.15s ease !important;
    box-shadow: 0 2px 8px rgba(79,70,229,0.25), 0 1px 2px rgba(0,0,0,0.08) !important;
}
.stButton > button[kind="primary"]:hover {
    background: #4338ca !important;
    box-shadow: 0 4px 14px rgba(79,70,229,0.35) !important;
    transform: translateY(-1px) !important;
}
.stButton > button[kind="primary"]:active { transform: translateY(0) !important; }

/* Secondary button */
.stButton > button:not([kind="primary"]) {
    background: #ffffff !important;
    color: #374151 !important;
    border: 1.5px solid #e2e5ec !important;
    border-radius: 10px !important;
    font-size: 0.88rem !important;
    font-family: 'Inter', sans-serif !important;
    transition: all 0.15s ease !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important;
}
.stButton > button:not([kind="primary"]):hover {
    border-color: #4f46e5 !important;
    color: #4f46e5 !important;
    background: #faf9ff !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #ffffff !important;
    border-radius: 12px !important;
    padding: 5px !important;
    border: 1.5px solid #e8eaed !important;
    gap: 2px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05) !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #6b7280 !important;
    border-radius: 8px !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.45rem 1.1rem !important;
    border: none !important;
    transition: all 0.15s ease !important;
}
.stTabs [data-baseweb="tab"]:hover { color: #374151 !important; background: #f3f4f6 !important; }
.stTabs [aria-selected="true"] {
    background: #4f46e5 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }
.stTabs [data-baseweb="tab-border"] { display: none !important; }

/* Alerts */
.stAlert { border-radius: 10px !important; }
div[data-testid="stNotification"] { border-radius: 10px !important; }

/* Code blocks */
.stCode, [data-testid="stCode"] {
    background: #f8fafc !important;
    border-radius: 10px !important;
    border: 1.5px solid #e8eaed !important;
}
.stCode code {
    color: #374151 !important;
    font-size: 0.9rem !important;
    line-height: 1.75 !important;
}

/* Images */
[data-testid="stImage"] img { border-radius: 10px !important; }

/* Slider */
.stSlider [data-baseweb="slider"] > div:first-child > div:first-child { background: #e5e7eb !important; }
.stSlider [data-baseweb="slider"] > div:first-child > div > div[role="slider"] {
    background: #4f46e5 !important;
    border-color: #4f46e5 !important;
}

/* Dividers */
hr { border-color: #f0f1f4 !important; margin: 1.5rem 0 !important; }

/* Captions */
.stCaption { color: #9ca3af !important; font-size: 0.78rem !important; }

/* Spinner */
.stSpinner > div { border-top-color: #4f46e5 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def check_backend() -> bool:
    try:
        return requests.get(f"{BACKEND_URL}/health", timeout=2).status_code == 200
    except Exception:
        return False


def pill(text: str, color: str, bg: str) -> str:
    return (
        f'<span style="display:inline-flex;align-items:center;padding:3px 10px;'
        f'border-radius:20px;font-size:0.73rem;font-weight:600;'
        f'background:{bg};color:{color};letter-spacing:0.02em;white-space:nowrap">'
        f'{text}</span>'
    )


def confidence_pill(score: float) -> str:
    pct = int(score * 100)
    if score >= 0.70:
        return pill(f"↑ {pct}% match", "#065f46", "#d1fae5")
    elif score >= 0.40:
        return pill(f"~ {pct}% match", "#92400e", "#fef3c7")
    else:
        return pill(f"↓ {pct}% match", "#991b1b", "#fee2e2")


def timestamp_pill(ts: float, is_image: bool) -> str:
    label = "Photo" if is_image else f"{int(ts//60):02d}:{int(ts%60):02d}"
    return pill(label, "#312e81", "#ede9fe")


def file_size(n: int) -> str:
    if n < 1024: return f"{n} B"
    if n < 1024**2: return f"{n/1024:.1f} KB"
    return f"{n/1024**2:.1f} MB"


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    backend_ok = check_backend()

    dot_color = "#10b981" if backend_ok else "#ef4444"
    dot_label = "Backend online" if backend_ok else "Backend offline"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;padding:0.25rem 0 0.75rem">'
        f'<span style="width:8px;height:8px;border-radius:50%;background:{dot_color};'
        f'display:inline-block"></span>'
        f'<span style="font-size:0.83rem;font-weight:500;color:{dot_color}">{dot_label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not backend_ok:
        st.caption("Run:  `uvicorn backend:app --port 8000`")
        st.divider()

    st.markdown(
        '<p style="font-size:0.72rem;letter-spacing:0.06em;color:#9ca3af;'
        'text-transform:uppercase;font-weight:600;margin:0.5rem 0 0.4rem">Frame Interval</p>',
        unsafe_allow_html=True,
    )
    frame_interval = st.slider(
        "frame_interval", min_value=0.5, max_value=5.0,
        value=1.0, step=0.5, label_visibility="collapsed",
    )
    st.caption(f"{frame_interval}s between frames · lower = more thorough")

    st.divider()
    st.markdown(
        '<p style="font-size:0.72rem;color:#9ca3af;text-align:center;line-height:1.6">'
        'FindIt v1.0<br>OWLv2 + CLIP + EasyOCR<br>All processing is local</p>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# NAVBAR
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<nav class="findit-navbar">
  <div class="findit-navbar-inner">
    <div class="findit-navbar-icon">🔍</div>
    <span class="findit-navbar-name">FindIt</span>
    <span class="findit-navbar-badge">v1.0</span>
    <span class="findit-navbar-sep"></span>
    <span class="findit-navbar-tag">Local · Private · Fast</span>
  </div>
</nav>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:1.25rem 0 2rem">
  <h2 style="margin:0 0 0.75rem;font-size:2rem;font-weight:800;
             color:#1a1d2e;letter-spacing:-0.025em;line-height:1.2">
    Search your media,<br>
    <span style="color:#4f46e5">the smart way.</span>
  </h2>
  <p style="color:#6b7280;font-size:0.97rem;margin:0 0 0.75rem;line-height:1.7">
    FindIt lets you search through videos and photos using plain English descriptions,
    a reference image, or text visible on screen — no cloud, no accounts, everything
    runs locally on your machine.
  </p>
  <p style="margin:0;font-size:0.82rem;color:#9ca3af;font-style:italic">
    v1.0 — more accuracy improvements, search modes, and model support coming soon.
  </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD SECTION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<p style="font-size:0.72rem;letter-spacing:0.08em;color:#9ca3af;'
    'text-transform:uppercase;font-weight:600;margin-bottom:0.6rem">Your Media</p>',
    unsafe_allow_html=True,
)

media_file = st.file_uploader(
    "Upload a video or photo",
    type=ALL_MEDIA_TYPES,
    label_visibility="collapsed",
)

is_image = False
upload_valid = True

if media_file:
    ext = (media_file.name.rsplit(".", 1)[-1].lower()) if media_file.name else ""
    is_image = ext in IMAGE_TYPES
    kind = "Image" if is_image else "Video"

    size_limit = MAX_IMAGE_SIZE if is_image else MAX_VIDEO_SIZE
    if media_file.size > size_limit:
        limit_label = "50 MB" if is_image else "500 MB"
        st.error(f"File too large ({file_size(media_file.size)}). Limit is {limit_label} for {kind.lower()}s.")
        upload_valid = False
    elif ext not in ALL_MEDIA_TYPES:
        st.error(f"Unsupported file type: .{ext}. Please upload a valid image or video.")
        upload_valid = False

    if upload_valid:
        st.markdown(
            f'<div style="display:flex;gap:8px;align-items:center;margin:0.6rem 0 0.9rem;flex-wrap:wrap">'
            f'{pill("📄 " + media_file.name, "#374151", "#f3f4f6")}'
            f'{pill(kind, "#312e81", "#ede9fe")}'
            f'{pill(file_size(media_file.size), "#374151", "#f3f4f6")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        col_prev, _ = st.columns([1, 3])
        with col_prev:
            if is_image:
                st.image(media_file, use_container_width=True)
            else:
                st.video(media_file)

st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SEARCH MODES
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<p style="font-size:0.72rem;letter-spacing:0.08em;color:#9ca3af;'
    'text-transform:uppercase;font-weight:600;margin-bottom:0.75rem">Search Mode</p>',
    unsafe_allow_html=True,
)

tab_describe, tab_text, tab_extract, tab_image = st.tabs([
    "  Describe  ", "  Find Text  ", "  Extract Text  ", "  Image Match  "
])

query_text  = None
query_image = None
active_mode = None


def mode_hint(text: str) -> str:
    return (
        f'<p style="color:#6b7280;font-size:0.88rem;margin:0.6rem 0 0.9rem;'
        f'line-height:1.6">{text}</p>'
    )


with tab_describe:
    st.markdown(
        mode_hint("Describe what you're looking for — objects, people, scenes, or attributes."),
        unsafe_allow_html=True,
    )
    q = st.text_input(
        "Describe query",
        placeholder="e.g.  tiger   ·   person in yellow tshirt   ·   red car near a tree",
        key="q_describe",
        label_visibility="collapsed",
    )
    if q:
        query_text = q
        active_mode = "describe"

with tab_text:
    st.markdown(
        mode_hint("Find specific visible text — signs, captions, labels, subtitles."),
        unsafe_allow_html=True,
    )
    q = st.text_input(
        "Text query",
        placeholder="e.g.  Railway Station   ·   EXIT   ·   Gate 22",
        key="q_text",
        label_visibility="collapsed",
    )
    if q:
        query_text = q
        active_mode = "ocr"

with tab_extract:
    st.markdown(
        mode_hint("Extract every piece of text found in the media. No query needed."),
        unsafe_allow_html=True,
    )
    active_mode = "extract"

with tab_image:
    st.markdown(
        mode_hint("Upload a reference image to find visually similar moments."),
        unsafe_allow_html=True,
    )
    query_image = st.file_uploader(
        "Reference image",
        type=IMAGE_TYPES,
        key="q_image",
        label_visibility="collapsed",
    )
    if query_image:
        col_ref, _ = st.columns([1, 3])
        with col_ref:
            st.image(query_image, use_container_width=True, caption="Reference image")
        active_mode = "visual"


# ─────────────────────────────────────────────────────────────────────────────
# SEARCH BUTTON + VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

can_search = (
    media_file is not None
    and upload_valid
    and backend_ok
    and (
        active_mode == "extract"
        or (active_mode == "describe" and query_text)
        or (active_mode == "ocr"      and query_text)
        or (active_mode == "visual"   and query_image)
    )
)

if not media_file:
    st.markdown(
        '<div style="text-align:center;padding:1rem 0;color:#9ca3af;font-size:0.9rem">'
        'Upload a file above to get started</div>',
        unsafe_allow_html=True,
    )
elif not backend_ok:
    st.error("Backend is offline — run `uvicorn backend:app --port 8000` in a terminal.")
elif not can_search:
    st.markdown(
        '<div style="text-align:center;padding:0.5rem 0;color:#9ca3af;font-size:0.88rem">'
        'Enter a search query above, or switch to Extract Text</div>',
        unsafe_allow_html=True,
    )

search_clicked = st.button("Search", type="primary", disabled=not can_search)


# ─────────────────────────────────────────────────────────────────────────────
# SEARCH EXECUTION + RESULTS
# ─────────────────────────────────────────────────────────────────────────────
if search_clicked:
    with st.spinner("Analyzing…"):
        media_file.seek(0)
        try:
            response = None

            if active_mode == "describe":
                response = requests.post(
                    f"{BACKEND_URL}/search/text",
                    files={"media": (media_file.name, media_file, media_file.type)},
                    data={"query_text": query_text, "frame_interval": frame_interval},
                    timeout=600,
                )
            elif active_mode == "ocr":
                response = requests.post(
                    f"{BACKEND_URL}/search/ocr",
                    files={"media": (media_file.name, media_file, media_file.type)},
                    data={"query_text": query_text, "frame_interval": frame_interval},
                    timeout=600,
                )
            elif active_mode == "extract":
                response = requests.post(
                    f"{BACKEND_URL}/extract/text",
                    files={"media": (media_file.name, media_file, media_file.type)},
                    data={"frame_interval": frame_interval},
                    timeout=600,
                )
            elif active_mode == "visual":
                query_image.seek(0)
                response = requests.post(
                    f"{BACKEND_URL}/search/visual",
                    files={
                        "query_image": ("query.jpg", query_image, query_image.type),
                        "media": (media_file.name, media_file, media_file.type),
                    },
                    data={"frame_interval": frame_interval},
                    timeout=600,
                )

        except requests.ConnectionError:
            st.error("Lost connection to the backend.")
            st.stop()
        except requests.Timeout:
            st.error("Request timed out. Try a larger frame interval.")
            st.stop()

    if response is None or response.status_code != 200:
        code = response.status_code if response else "—"
        st.error(f"Backend error (HTTP {code}). Check the terminal for details.")
        st.stop()

    data = response.json()

    st.markdown("<div style='height:2.5rem'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div style="width:100%;height:1px;background:#e8eaed;margin-bottom:2rem"></div>',
        unsafe_allow_html=True,
    )

    if active_mode == "extract":
        full_text        = data.get("full_text", "")
        lines            = data.get("lines", [])
        total            = data.get("total_frames_analyzed", 0)
        frames_with_text = data.get("frames_with_text", 0)

        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:1.5rem">'
            f'<h3 style="margin:0;font-size:1.05rem;font-weight:700;color:#1a1d2e">Extracted Text</h3>'
            f'{pill(f"{total} frames scanned", "#374151", "#f3f4f6")}'
            f'{pill(f"{frames_with_text} with text", "#065f46" if frames_with_text else "#374151", "#d1fae5" if frames_with_text else "#f3f4f6")}'
            f'{pill(f"{len(lines)} unique lines", "#374151", "#f3f4f6")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        if not full_text.strip():
            st.markdown(
                '<div style="background:#ffffff;border:1.5px solid #e8eaed;border-radius:16px;'
                'padding:3.5rem;text-align:center">'
                '<p style="color:#9ca3af;margin:0;font-size:0.95rem">No text was detected in this media.</p>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.code(full_text, language=None)

    else:
        matches = data.get("matches", [])
        total   = data.get("total_frames_analyzed", 0)

        mode_labels = {
            "describe": "Object / Scene Search",
            "ocr":      "Text Search",
            "visual":   "Visual Match",
        }
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:1.75rem">'
            f'<h3 style="margin:0;font-size:1.05rem;font-weight:700;color:#1a1d2e">'
            f'{mode_labels.get(active_mode, "Results")}</h3>'
            f'{pill(f"{total} frames scanned", "#374151", "#f3f4f6")}'
            f'{pill(f"{len(matches)} match{"es" if len(matches)!=1 else ""}", "#065f46" if matches else "#374151", "#d1fae5" if matches else "#f3f4f6")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        if not matches:
            hint = (
                "Try a different search term or reduce the frame interval."
                if active_mode == "ocr" else
                "Try rephrasing your description or reducing the frame interval."
            )
            st.markdown(
                f'<div style="background:#ffffff;border:1.5px solid #e8eaed;border-radius:16px;'
                f'padding:3.5rem;text-align:center;box-shadow:0 1px 4px rgba(0,0,0,0.05)">'
                f'<p style="color:#1a1d2e;margin:0 0 0.5rem;font-size:1rem;font-weight:600">No matches found</p>'
                f'<p style="color:#9ca3af;margin:0;font-size:0.88rem">{hint}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            n_cols = min(len(matches), 4)
            cols = st.columns(n_cols, gap="small")

            for idx, match in enumerate(matches):
                with cols[idx % n_cols]:
                    st.markdown(
                        '<div style="background:#ffffff;border:1.5px solid #e8eaed;'
                        'border-radius:12px;overflow:hidden;margin-bottom:1rem;'
                        'box-shadow:0 1px 3px rgba(0,0,0,0.05)">',
                        unsafe_allow_html=True,
                    )
                    st.image(match["thumbnail"], use_container_width=True)
                    st.markdown(
                        f'<div style="padding:0.55rem 0.65rem">'
                        f'<div style="display:flex;gap:5px;flex-wrap:wrap">'
                        f'{timestamp_pill(match["timestamp"], is_image)}'
                        f'{confidence_pill(match["similarity"])}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if "detected_text" in match:
                        st.markdown(
                            f'<p style="font-size:0.75rem;color:#6b7280;margin:4px 0 0;'
                            f'font-style:italic;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">'
                            f'&ldquo;{match["detected_text"]}&rdquo;</p>',
                            unsafe_allow_html=True,
                        )
                    st.markdown("</div></div>", unsafe_allow_html=True)
