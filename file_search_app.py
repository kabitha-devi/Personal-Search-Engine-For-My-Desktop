"""
🔍 LocalFind — Smart Local File Search Engine with AI Semantic Search
Run with: streamlit run file_search_app.py

Install dependencies:
    pip install streamlit sentence-transformers faiss-cpu numpy
"""

import os
import json
import time
import datetime
import numpy as np
import streamlit as st

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LocalFind AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.app-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2rem; font-weight: 600;
    letter-spacing: -0.5px; margin-bottom: 0;
}
.app-tagline {
    font-size: 1rem; 
    color: var(--text-color);
    opacity: 0.7;
    margin-top: 0; margin-bottom: 1.5rem;
}
.mode-label {
    display: inline-block;
    background: var(--secondary-background-color); border-radius: 4px;
    padding: 3px 10px; font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 1rem;
    border: 1px solid var(--border-color);
}
.mode-ai { color: #8a2be2; border-color: rgba(138, 43, 226, 0.3); }

/* Removing custom input styling to let Streamlit handle light/dark inputs natively */

.result-card {
    background: var(--secondary-background-color); 
    border: 1px solid var(--secondary-background-color);
    border-radius: 8px; padding: 16px;
    margin-bottom: 12px; transition: all 0.2s ease;
}
.result-card:hover { 
    border-color: var(--primary-color);
    box-shadow: 0 4px 12px rgba(0,0,0,0.05); /* very subtle for light mode */
}
.result-card-ai { border-left: 4px solid #8a2be2; border-radius: 4px 8px 8px 4px; }
.result-card-ai:hover { border-color: #8a2be2; }

.result-filename {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1rem;
    font-weight: 600; margin-bottom: 6px;
}
.result-path { 
    font-size: 0.8rem; 
    opacity: 0.6;
    word-break: break-all; margin-bottom: 8px; 
}
.result-meta { 
    display: flex; gap: 12px; font-size: 0.8rem; 
    opacity: 0.8;
    flex-wrap: wrap; 
}

.badge {
    background: var(--background-color); 
    border-radius: 4px;
    padding: 2px 8px; font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem; border: 1px solid var(--secondary-background-color);
}
.badge-ai { border-color: rgba(138, 43, 226, 0.3); color: #8a2be2; }

.score-bar-wrap { margin-top: 10px; }
.score-bar-bg {
    background: var(--background-color); border-radius: 4px;
    height: 4px; width: 100%; overflow: hidden;
}
.score-bar-fill {
    background: linear-gradient(90deg, #8a2be2, #b57bff);
    height: 4px; border-radius: 4px;
}
.score-label { font-size: 0.75rem; color: #8a2be2; margin-top: 4px; font-weight: 500;}

.stat-box {
    background: var(--secondary-background-color); 
    border: 1px solid var(--secondary-background-color);
    border-radius: 8px; padding: 12px 16px; text-align: center;
}
.stat-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem; font-weight: 600; 
}
.stat-label { font-size: 0.8rem; opacity: 0.7; }

.ai-tip {
    background: var(--secondary-background-color); border-left: 3px solid var(--primary-color);
    border-radius: 4px 8px 8px 4px; padding: 12px 16px;
    font-size: 0.9rem; margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ─── Constants ────────────────────────────────────────────────────────────────
INDEX_FILE     = "localfind_index.json"
EMBEDDING_FILE = "localfind_embeddings.npy"
AI_MODEL_NAME  = "all-MiniLM-L6-v2"   # fast, free, local — ~80 MB download once

FILE_ICONS = {
    "pdf": "📄", "doc": "📝", "docx": "📝", "txt": "📃",
    "xls": "📊", "xlsx": "📊", "csv": "📊",
    "jpg": "🖼️", "jpeg": "🖼️", "png": "🖼️", "gif": "🖼️", "svg": "🖼️",
    "mp4": "🎬", "mov": "🎬", "avi": "🎬",
    "mp3": "🎵", "wav": "🎵",
    "zip": "📦", "rar": "📦", "tar": "📦",
    "py": "🐍", "js": "⚡", "ts": "⚡", "html": "🌐", "css": "🎨",
    "json": "🗂️", "xml": "🗂️", "yml": "🗂️", "yaml": "🗂️",
    "ipynb": "📓", "md": "📋",
}

COMMON_FOLDERS = {
    "Documents":   os.path.expanduser("~/Documents"),
    "Downloads":   os.path.expanduser("~/Downloads"),
    "Desktop":     os.path.expanduser("~/Desktop"),
    "Home (full)": os.path.expanduser("~"),
}

import platform
import subprocess

# ─── Helpers ──────────────────────────────────────────────────────────────────

def open_file_or_folder(path):
    try:
        if platform.system() == 'Windows':
            os.startfile(path)
        elif platform.system() == 'Darwin':
            subprocess.call(('open', path))
        else:
            subprocess.call(('xdg-open', path))
    except Exception as e:
        st.error(f"Error opening: {e}")

def format_size(b):
    if b < 1024:      return f"{b} B"
    if b < 1024**2:   return f"{b/1024:.1f} KB"
    if b < 1024**3:   return f"{b/1024**2:.1f} MB"
    return f"{b/1024**3:.1f} GB"

def get_icon(ext):
    return FILE_ICONS.get(ext.lower(), "📁")

def file_to_text(f):
    """Text description of a file used for embedding."""
    parts = [f["name"]]
    if f.get("folder"): parts.append(f["folder"])
    if f.get("ext"):    parts.append(f["ext"])
    return " ".join(parts)

# ─── File Scanning ────────────────────────────────────────────────────────────

def scan_directory(directory, progress_bar, status_text):
    file_data, count = [], 0
    skip = {'node_modules', '__pycache__', '.git', '$Recycle.Bin', 'System Volume Information'}
    for root, dirs, files in os.walk(directory, onerror=lambda e: None):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in skip]
        for file in files:
            try:
                full_path = os.path.join(root, file)
                stat = os.stat(full_path)
                ext = file.rsplit('.', 1)[-1].lower() if '.' in file else ""
                file_data.append({
                    "name":     file,
                    "path":     full_path,
                    "ext":      ext,
                    "size":     stat.st_size,
                    "modified": datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d"),
                    "folder":   os.path.basename(root),
                })
                count += 1
                if count % 200 == 0:
                    status_text.text(f"Scanning… {count:,} files found")
                    progress_bar.progress(min(count / 50000, 0.99))
            except (PermissionError, OSError):
                pass
    return file_data

# ─── Index I/O ───────────────────────────────────────────────────────────────

def save_index(data):
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump({"timestamp": time.time(), "files": data}, f)

def load_index():
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

# ─── AI / Embeddings ─────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(AI_MODEL_NAME)

def build_embeddings(file_list, progress_bar, status_text):
    model = load_model()
    texts = [file_to_text(f) for f in file_list]
    batch_size = 512
    all_embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i+batch_size]
        embs = model.encode(chunk, show_progress_bar=False, normalize_embeddings=True)
        all_embs.append(embs)
        pct = min((i + batch_size) / len(texts), 1.0)
        progress_bar.progress(pct)
        status_text.text(f"Embedding… {min(i+batch_size, len(texts)):,}/{len(texts):,} files")
    return np.vstack(all_embs).astype("float32")

def save_embeddings(embs):
    np.save(EMBEDDING_FILE, embs)

def load_embeddings():
    return np.load(EMBEDDING_FILE)

def semantic_search(query, file_list, embeddings, top_k=50):
    import faiss
    model = load_model()
    q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    scores, indices = index.search(q_emb, min(top_k, len(file_list)))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0: continue
        f = dict(file_list[idx])
        f["_ai_score"] = float(score)
        results.append(f)
    return results

# ─── Keyword Search ───────────────────────────────────────────────────────────

def keyword_search(file_list, query, ext_filter, size_filter):
    q = query.strip().lower()
    results = []
    for f in file_list:
        if ext_filter != "All" and f["ext"].lower() != ext_filter.lower(): continue
        mb = f["size"] / 1024**2
        if size_filter == "Small (<1 MB)"    and mb >= 1:        continue
        if size_filter == "Medium (1–50 MB)" and not (1<=mb<50): continue
        if size_filter == "Large (>50 MB)"   and mb < 50:        continue
        if q and q not in f["name"].lower() and q not in f["folder"].lower(): continue
        results.append(f)
    results.sort(key=lambda x: x["modified"], reverse=True)
    return results

# ─── Session State ────────────────────────────────────────────────────────────
for k, v in {"file_index": [], "last_scan": None, "embeddings": None, "embeddings_ready": False}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Auto-load on startup
if not st.session_state.file_index and os.path.exists(INDEX_FILE):
    try:
        data = load_index()
        st.session_state.file_index = data["files"]
        st.session_state.last_scan = datetime.datetime.fromtimestamp(
            data["timestamp"]).strftime("%b %d, %Y %H:%M")
        if os.path.exists(EMBEDDING_FILE):
            st.session_state.embeddings = load_embeddings()
            st.session_state.embeddings_ready = True
    except Exception:
        pass

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 LocalFind AI")
    st.markdown("---")

    st.markdown("### 📂 Scan Folders")
    folder_choice = st.selectbox("Quick pick", list(COMMON_FOLDERS.keys()) + ["Custom path"])
    scan_path = (st.text_input("Enter path", value=os.path.expanduser("~"))
                 if folder_choice == "Custom path" else COMMON_FOLDERS[folder_choice])
    st.caption(f"📍 `{scan_path}`")

    if st.button("⚡ Scan Now", use_container_width=True, type="primary"):
        if os.path.isdir(scan_path):
            prog = st.progress(0)
            status = st.empty()
            files = scan_directory(scan_path, prog, status)
            save_index(files)
            st.session_state.file_index = files
            st.session_state.last_scan = datetime.datetime.now().strftime("%b %d, %Y %H:%M")
            st.session_state.embeddings = None
            st.session_state.embeddings_ready = False
            prog.progress(1.0)
            status.success(f"✅ Found {len(files):,} files!")
        else:
            st.error("❌ Folder not found")

    if st.session_state.last_scan:
        st.caption(f"🕐 Last scan: {st.session_state.last_scan}")

    st.markdown("---")
    st.markdown("### 🤖 AI Semantic Search")
    if st.session_state.embeddings_ready:
        st.success("✅ AI index ready")
    else:
        st.warning("⚠️ AI index not built yet")

    if st.session_state.file_index:
        if st.button("🧠 Build AI Index", use_container_width=True,
                     disabled=st.session_state.embeddings_ready):
            prog2 = st.progress(0)
            status2 = st.empty()
            status2.text("Loading AI model (first time ~30s download)…")
            try:
                embs = build_embeddings(st.session_state.file_index, prog2, status2)
                save_embeddings(embs)
                st.session_state.embeddings = embs
                st.session_state.embeddings_ready = True
                prog2.progress(1.0)
                status2.success("✅ AI index built!")
                st.rerun()
            except ImportError:
                status2.error("❌ Missing packages. Run:\npip install sentence-transformers faiss-cpu")

        if st.session_state.embeddings_ready:
            if st.button("🔄 Rebuild AI Index", use_container_width=True):
                st.session_state.embeddings_ready = False
                st.rerun()

    st.markdown("---")
    st.markdown("### 🎛️ Filters")
    all_exts = sorted(set(f["ext"] for f in st.session_state.file_index if f["ext"]))
    ext_filter = st.selectbox("File Type", ["All"] + all_exts)
    size_filter = st.radio("Size", ["Any", "Small (<1 MB)", "Medium (1–50 MB)", "Large (>50 MB)"])

    if st.session_state.file_index:
        st.markdown("---")
        st.markdown("### 📊 Index Stats")
        total = len(st.session_state.file_index)
        total_size = sum(f["size"] for f in st.session_state.file_index)
        st.markdown(f"""
        <div class="stat-box" style="margin-bottom:8px">
            <div class="stat-number">{total:,}</div><div class="stat-label">Total Files</div>
        </div>
        <div class="stat-box">
            <div class="stat-number">{format_size(total_size)}</div><div class="stat-label">Total Size</div>
        </div>""", unsafe_allow_html=True)

# ─── Main ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="app-header">LocalFind 🔍</p>', unsafe_allow_html=True)
st.markdown('<p class="app-tagline">// your laptop, fully searchable — now with AI</p>',
            unsafe_allow_html=True)

if not st.session_state.file_index:
    st.info("👈 Pick a folder in the sidebar and click **Scan Now** to index your files.")
    st.stop()

# ── Search mode toggle ──
col_q, col_mode = st.columns([5, 1])
with col_mode:
    use_ai = st.toggle("🤖 AI Mode", value=False,
                       disabled=not st.session_state.embeddings_ready,
                       help="Semantic search — finds by meaning, not just name")
with col_q:
    if use_ai:
        st.markdown('<span class="mode-label mode-ai">🤖 AI Semantic Search</span>',
                    unsafe_allow_html=True)
        query = st.text_input("", placeholder='Describe what you\'re looking for… e.g. "machine learning notes"',
                              label_visibility="collapsed")
    else:
        st.markdown('<span class="mode-label">⌨️ Keyword Search</span>', unsafe_allow_html=True)
        query = st.text_input("", placeholder="Search files by name or folder…",
                              label_visibility="collapsed")

if not st.session_state.embeddings_ready:
    st.markdown("""<div class="ai-tip">
    💡 <strong>Tip:</strong> Click <strong>"Build AI Index"</strong> in the sidebar to unlock semantic search
    — find files by what they <em>mean</em>, not just their name.
    </div>""", unsafe_allow_html=True)

# ── Run search ──
PAGE_SIZE = 30

if use_ai and query.strip():
    raw = semantic_search(query, st.session_state.file_index,
                          st.session_state.embeddings, top_k=200)
    results = []
    for f in raw:
        if ext_filter != "All" and f["ext"].lower() != ext_filter.lower(): continue
        mb = f["size"] / 1024**2
        if size_filter == "Small (<1 MB)"    and mb >= 1:        continue
        if size_filter == "Medium (1–50 MB)" and not (1<=mb<50): continue
        if size_filter == "Large (>50 MB)"   and mb < 50:        continue
        results.append(f)
    ai_mode_active = True
else:
    results = keyword_search(st.session_state.file_index, query, ext_filter, size_filter)
    ai_mode_active = False

# ── Stats row ──
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f"""<div class="stat-box"><div class="stat-number">{len(results):,}</div>
    <div class="stat-label">Results</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="stat-box"><div class="stat-number">{len(st.session_state.file_index):,}</div>
    <div class="stat-label">Indexed Files</div></div>""", unsafe_allow_html=True)
with c3:
    unique_types = len(set(f["ext"] for f in results if f["ext"]))
    st.markdown(f"""<div class="stat-box"><div class="stat-number">{unique_types}</div>
    <div class="stat-label">File Types</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

if not results:
    st.warning("No files match your search. Try a different keyword or phrase.")
    st.stop()

# ── Pagination ──
total_pages = max(1, (len(results) - 1) // PAGE_SIZE + 1)
page = (st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1,
                         label_visibility="collapsed") if total_pages > 1 else 1)

st.caption(
    f"Showing {PAGE_SIZE*(page-1)+1}–{min(PAGE_SIZE*page, len(results))} "
    f"of {len(results):,} results  |  Page {page}/{total_pages}"
    + ("  |  🤖 Ranked by AI similarity" if ai_mode_active else "")
)

page_results = results[(page-1)*PAGE_SIZE : page*PAGE_SIZE]

# ── Render results ──
for f in page_results:
    icon     = get_icon(f["ext"])
    size_str = format_size(f["size"])
    is_ai    = "_ai_score" in f
    card_cls = "result-card result-card-ai" if is_ai else "result-card"
    bdg_cls  = "badge badge-ai" if is_ai else "badge"

    score_html = ""
    if is_ai:
        pct = int(f["_ai_score"] * 100)
        score_html = f"""
        <div class="score-bar-wrap">
            <div class="score-bar-bg">
                <div class="score-bar-fill" style="width:{pct}%"></div>
            </div>
            <div class="score-label">AI match: {pct}%</div>
        </div>"""

    col_card, col_btns = st.columns([6, 1])
    with col_card:
        st.markdown(f"""
        <div class="{card_cls}">
            <div class="result-filename">{icon} {f['name']}</div>
            <div class="result-path">{f['path']}</div>
            <div class="result-meta">
                <span class="{bdg_cls}">.{f['ext'] or '?'}</span>
                <span>{size_str}</span>
                <span>🗓 {f['modified']}</span>
                <span>📂 {f['folder']}</span>
            </div>
            {score_html}
        </div>
        """, unsafe_allow_html=True)
    with col_btns:
        st.markdown("<br>", unsafe_allow_html=True)
        # Using hash to avoid invalid key character errors inside Streamlit
        import hashlib
        key_hash = hashlib.md5(f['path'].encode()).hexdigest()
        if st.button("📂 Open", key=f"file_{key_hash}"):
            open_file_or_folder(f['path'])
        if st.button("📁 Folder", key=f"folder_{key_hash}"):
            open_file_or_folder(os.path.dirname(f['path']))

# ── Export ──
st.markdown("---")
if st.button("📥 Export results as JSON"):
    export_data = [{k: v for k, v in f.items() if k != "_ai_score"} for f in results]
    st.download_button("⬇️ Download results.json",
                       data=json.dumps(export_data, indent=2),
                       file_name="localfind_results.json", mime="application/json")
