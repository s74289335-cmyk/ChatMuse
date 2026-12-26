import os
import warnings

os.environ["ANONYMIZED_TELEMETRY"] = "False"
# macOS system Python uses LibreSSL, which triggers a harmless urllib3 v2 warning.
warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL", category=Warning)

import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from app.config import settings
from app.schemas import AskRequest, AskResponse, UploadResponse
from app.services.chunker import chunk_pages
from app.services.embedding import embed_query, embed_texts
from app.services.llm import NOT_FOUND, generate_answer, select_chunks, verify_answer
from app.services.pdf_extractor import extract_pdf
from app.vectorstore import add_chunks, delete_document, search_chunks

app = FastAPI(
    title=settings.app_name,
    description="ChatMuse: document-grounded PDF question answering with retrieval and independent evidence verification.",
    version="1.0.0",
)

Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
Path(settings.chroma_path).mkdir(parents=True, exist_ok=True)
DOCUMENTS: dict[str, dict] = {}


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ChatMuse</title>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Ctext y='50' x='6' font-size='48'%3E%E2%9C%A8%3C/text%3E%3C/svg%3E">
  <style>
    :root{
      --bg:#0f1020; --bg2:#17182d; --card:#1b1d35cc; --card-solid:#1e2040;
      --text:#f6f3ff; --muted:#b9b3d9; --accent:#b388ff; --accent2:#ff8bd5;
      --accent3:#7ee7d6; --border:#ffffff1a; --ok:#67e8a5; --warn:#ffd37a; --bad:#ff8fa3;
      --shadow:0 10px 40px rgba(0,0,0,.35);
    }
    *{box-sizing:border-box}
    body{
      margin:0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
      color:var(--text); background: radial-gradient(1200px 700px at 10% -10%, #3a2a6a 0%, transparent 60%),
      radial-gradient(900px 600px at 100% 0%, #6a2a5a 0%, transparent 55%),
      linear-gradient(180deg, #0d0e1a 0%, #14162a 100%);
      min-height:100vh; overflow-x:hidden;
    }
    .stars{position:fixed; inset:0; pointer-events:none; background-image:
      radial-gradient(2px 2px at 20px 30px, #fff8, transparent 60%),
      radial-gradient(1.5px 1.5px at 120px 90px, #fff6, transparent 60%),
      radial-gradient(2px 2px at 220px 160px, #ffd6ff88, transparent 60%),
      radial-gradient(1.5px 1.5px at 320px 60px, #fff7, transparent 60%),
      radial-gradient(2px 2px at 420px 220px, #b3ffe988, transparent 60%);
      background-size: 520px 260px; opacity:.7; animation: drift 40s linear infinite;}
    @keyframes drift{from{transform:translateY(0)}to{transform:translateY(-260px)}}
    .wrap{max-width:1200px; margin:0 auto; padding:28px 20px 40px; position:relative;}
    .top{display:flex; gap:24px; align-items:center; justify-content:space-between; margin-bottom:22px; flex-wrap:wrap;}
    .brand{display:flex; gap:16px; align-items:center;}
    .logo{
      width:64px; height:64px; border-radius:20px; display:grid; place-items:center;
      background:linear-gradient(135deg, #b388ff, #ff8bd5); box-shadow:0 10px 30px #b388ff55;
      font-size:30px; animation: float 4s ease-in-out infinite;
    }
    @keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}
    h1{margin:0; font-size:clamp(28px,4vw,42px); line-height:1.05; letter-spacing:-.02em;}
    h1 span{background:linear-gradient(90deg,#d6c2ff,#ffb0e6,#9ef3e7); -webkit-background-clip:text; background-clip:text; color:transparent;}
    .tag{color:var(--muted); margin-top:6px; font-size:15px;}
    .pill{padding:10px 14px; border:1px solid var(--border); background:#ffffff0d; border-radius:999px; color:var(--muted); font-size:13px; backdrop-filter: blur(8px);}
    .pill b{color:var(--text)}
    .grid{display:grid; grid-template-columns: 360px 1fr; gap:20px;}
    @media (max-width: 980px){.grid{grid-template-columns:1fr;}}
    .card{
      background:linear-gradient(180deg, #ffffff12, #ffffff08); border:1px solid var(--border);
      border-radius:24px; box-shadow:var(--shadow); backdrop-filter: blur(10px); overflow:hidden;
    }
    .card-h{padding:18px 20px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; gap:10px;}
    .card-h h2{margin:0; font-size:16px; font-weight:700; letter-spacing:.01em;}
    .card-b{padding:20px;}
    .muted{color:var(--muted); font-size:14px; line-height:1.6;}
    .upload-box{
      border:1.5px dashed #b388ff66; border-radius:18px; padding:18px; background:#b388ff0d; text-align:center;
      transition:.2s ease; margin-top:14px;
    }
    .upload-box:hover{border-color:#d0b2ff; background:#b388ff18;}
    input[type="file"]{width:100%; color:var(--muted); font-size:13px;}
    .btn{
      appearance:none; border:0; border-radius:14px; padding:12px 16px; font-weight:700; font-size:14px; cursor:pointer;
      transition:transform .08s ease, filter .2s ease, box-shadow .2s ease; color:#1a1230;
      background:linear-gradient(135deg,#caa8ff,#ffb3e4); box-shadow:0 8px 24px #b388ff44; width:100%;
    }
    .btn:hover{filter:brightness(1.04)} .btn:active{transform:translateY(1px)}
    .btn:disabled{opacity:.6; cursor:not-allowed; transform:none}
    .btn.secondary{background:#ffffff12; color:var(--text); box-shadow:none; border:1px solid var(--border);}
    .row{display:flex; gap:10px; align-items:center;}
    .field{margin-top:14px;}
    label{display:block; font-size:13px; color:#e9e2ff; margin-bottom:8px; font-weight:600;}
    .input, textarea{
      width:100%; background:#0f1124; color:var(--text); border:1px solid #ffffff1f; border-radius:14px;
      padding:13px 14px; font:inherit; font-size:14px; outline:none; transition:border .2s, box-shadow .2s;
    }
    .input:focus, textarea:focus{border-color:#caa8ff88; box-shadow:0 0 0 4px #b388ff1f;}
    textarea{min-height:96px; resize:vertical; line-height:1.5;}
    .status{
      margin-top:14px; padding:14px; border-radius:14px; background:#0d0f20; border:1px solid var(--border);
      font-size:13px; color:var(--muted); line-height:1.6; white-space:pre-wrap; word-break:break-word;
    }
    .status.ok{border-color:#67e8a555; color:#c9ffe3;}
    .status.bad{border-color:#ff8fa355; color:#ffd7de;}
    .meta{display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:14px;}
    .meta .m{background:#ffffff0a; border:1px solid var(--border); border-radius:14px; padding:12px;}
    .m .k{font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.06em;}
    .m .v{margin-top:6px; font-size:18px; font-weight:700;}
    /* chat */
    .chat{display:flex; flex-direction:column; min-height:680px;}
    .chat-log{flex:1; padding:22px; overflow:auto; display:flex; flex-direction:column; gap:16px;}
    .msg{display:flex; gap:12px; max-width:92%;}
    .msg.user{align-self:flex-end; flex-direction:row-reverse;}
    .avatar{
      width:38px; height:38px; border-radius:14px; flex:0 0 auto; display:grid; place-items:center; font-size:18px;
      background:#ffffff12; border:1px solid var(--border);
    }
    .msg.bot .avatar{background:linear-gradient(135deg,#7c5cff55,#ff8bd555); border-color:#caa8ff44;}
    .bubble{
      padding:14px 16px; border-radius:18px; line-height:1.65; font-size:15px; border:1px solid var(--border);
      background:#ffffff0d; white-space:pre-wrap; word-wrap:break-word;
    }
    .msg.user .bubble{background:linear-gradient(135deg,#7c5cff,#b86ad9); color:white; border-color:#caa8ff55;}
    .msg.bot .bubble{background:#1a1c38; }
    .sources{margin-top:10px; display:flex; flex-wrap:wrap; gap:8px;}
    .chip{
      font-size:11px; padding:6px 10px; border-radius:999px; background:#ffffff10; border:1px solid var(--border); color:#ddd6ff;
    }
    .chip.ok{background:#67e8a51a; border-color:#67e8a555; color:#bff5d8;}
    .chip.warn{background:#ffd37a1a; border-color:#ffd37a55; color:#ffe7b0;}
    .composer{padding:18px 20px; border-top:1px solid var(--border); background:#12142a99;}
    .composer .row{align-items:flex-end;}
    .send{width:auto; min-width:120px; padding:14px 20px;}
    .hint{margin-top:10px; font-size:12px; color:#a9a1c9;}
    /* mascot */
    .mascot-wrap{position:relative; height:180px; margin-bottom:10px; display:grid; place-items:center;}
    .mascot{width:170px; height:170px; animation: bob 3.6s ease-in-out infinite; filter: drop-shadow(0 10px 25px rgba(179,136,255,.35));}
    @keyframes bob{0%,100%{transform:translateY(0) rotate(-1deg)}50%{transform:translateY(-8px) rotate(1deg)}}
    .sparkle{position:absolute; font-size:18px; animation: twinkle 2.4s ease-in-out infinite; opacity:.9;}
    .s1{top:10px; left:24%; animation-delay:0s}.s2{top:26px; right:22%; animation-delay:.6s}.s3{bottom:18px; left:28%; animation-delay:1.2s}
    @keyframes twinkle{0%,100%{transform:scale(.8) translateY(0); opacity:.4}50%{transform:scale(1.2) translateY(-6px); opacity:1}}
    .welcome{padding:26px 24px; text-align:center; max-width:560px; margin:10px auto 0;}
    .welcome h3{margin:0 0 10px 0; font-size:22px;}
    .welcome p{margin:0; color:var(--muted); line-height:1.7;}
    .mini{font-size:12px; color:#a8a0c8; margin-top:10px;}
    .footer{margin-top:18px; text-align:center; color:#9c93bd; font-size:12px;}
    a{color:#d7c7ff}
    .hidden{display:none !important;}
  </style>
</head>
<body>
  <div class="stars"></div>
  <div class="wrap">
    <div class="top">
      <div class="brand">
        <div class="logo">✦</div>
        <div>
          <h1><span>ChatMuse</span></h1>
          <div class="tag">Your anime-inspired PDF companion — ask questions grounded in your document.</div>
        </div>
      </div>
      <div class="pill">Powered by <b>RAG + Groq</b> · evidence-verified answers</div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="card-h">
          <h2>📄 Your Document</h2>
          <span id="docBadge" class="chip warn">No document</span>
        </div>
        <div class="card-b">
          <div class="mascot-wrap">
            <div class="sparkle s1">✦</div>
            <div class="sparkle s2">✨</div>
            <div class="sparkle s3">✧</div>
            <!-- Cute anime-style muse mascot (inline SVG, no external assets) -->
            <svg class="mascot" viewBox="0 0 220 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ChatMuse mascot">
              <defs>
                <linearGradient id="hair" x1="0" x2="1"><stop offset="0%" stop-color="#c9a7ff"/><stop offset="100%" stop-color="#ff9fdc"/></linearGradient>
                <linearGradient id="dress" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#7c6cff"/><stop offset="100%" stop-color="#4f46a8"/></linearGradient>
                <radialGradient id="blushL" cx="35%" cy="60%" r="20%"><stop offset="0%" stop-color="#ff9ec9" stop-opacity=".9"/><stop offset="100%" stop-color="#ff9ec9" stop-opacity="0"/></radialGradient>
                <radialGradient id="blushR" cx="65%" cy="60%" r="20%"><stop offset="0%" stop-color="#ff9ec9" stop-opacity=".9"/><stop offset="100%" stop-color="#ff9ec9" stop-opacity="0"/></radialGradient>
              </defs>
              <!-- hair back -->
              <path d="M45 95 C35 55 60 25 110 22 C160 20 188 58 176 105 C182 140 165 170 140 178 L80 178 C55 168 40 140 45 95Z" fill="url(#hair)"/>
              <!-- body/dress -->
              <path d="M78 150 L142 150 L160 200 L60 200 Z" fill="url(#dress)" rx="10"/>
              <path d="M98 145 L122 145 L126 162 L94 162 Z" fill="#f3d7ff"/>
              <!-- neck -->
              <rect x="101" y="126" width="18" height="18" rx="6" fill="#ffdccc"/>
              <!-- face -->
              <ellipse cx="110" cy="95" rx="44" ry="46" fill="#ffe8d9"/>
              <!-- bangs/front hair -->
              <path d="M67 88 C66 55 86 38 112 37 C142 36 158 58 154 90 C145 78 132 74 120 82 C108 72 90 72 78 86 Z" fill="url(#hair)"/>
              <path d="M66 95 C58 110 58 130 72 148 C62 132 60 112 66 95Z" fill="#d3aef8"/>
              <path d="M154 96 C162 112 161 132 148 150 C158 132 160 112 154 96Z" fill="#d3aef8"/>
              <!-- eyes -->
              <g class="eyes">
                <ellipse cx="94" cy="102" rx="5.5" ry="7" fill="#3b2f5e"/>
                <circle cx="96" cy="99" r="2.2" fill="#fff"/>
                <ellipse cx="126" cy="102" rx="5.5" ry="7" fill="#3b2f5e"/>
                <circle cx="128" cy="99" r="2.2" fill="#fff"/>
              </g>
              <!-- blush -->
              <ellipse cx="82" cy="112" rx="7" ry="4" fill="#ff9ec9" opacity=".55"/>
              <ellipse cx="138" cy="112" rx="7" ry="4" fill="#ff9ec9" opacity=".55"/>
              <!-- mouth -->
              <path d="M104 118 Q110 124 116 118" stroke="#8a5a6a" stroke-width="2.2" fill="none" stroke-linecap="round"/>
              <!-- star accessory -->
              <g transform="translate(150,52) rotate(10)">
                <polygon points="0,-10 2.8,-3 10,-3 4.2,1.8 6.4,9 0,4.5 -6.4,9 -4.2,1.8 -10,-3 -2.8,-3" fill="#ffe28a"/>
              </g>
              <!-- book -->
              <path d="M52 168 L108 160 L108 198 L52 206 Z" fill="#8ee6da"/>
              <path d="M108 160 L164 168 L164 206 L108 198 Z" fill="#6fd8ca"/>
              <path d="M108 160 L108 198" stroke="#eafffb" stroke-width="2"/>
              <text x="110" y="186" font-size="16" text-anchor="middle" fill="#1f5f5a" font-family="Georgia,serif">PDF</text>
            </svg>
          </div>
          <p class="muted" style="margin-top:0;">Upload a text-based PDF. ChatMuse will read it, index it, and answer only from what it finds.</p>

          <div class="upload-box">
            <input id="pdf" type="file" accept="application/pdf,.pdf" />
            <div style="height:12px"></div>
            <button id="uploadBtn" class="btn" onclick="uploadPdf()">Upload &amp; Index PDF</button>
          </div>

          <div class="field">
            <label for="docid">Document ID</label>
            <div class="row">
              <input id="docid" class="input" placeholder="Upload a PDF to get an ID" />
              <button class="btn secondary" style="width:auto;white-space:nowrap" onclick="copyId()">Copy</button>
            </div>
          </div>

          <div class="meta">
            <div class="m"><div class="k">Pages</div><div class="v" id="metaPages">—</div></div>
            <div class="m"><div class="k">Chunks</div><div class="v" id="metaChunks">—</div></div>
          </div>

          <div id="uploadStatus" class="status">Ready when you are. ✨</div>
          <div class="mini">Tip: first upload may take a moment while the embedding model loads.</div>
        </div>
      </div>

      <div class="card chat">
        <div class="card-h">
          <h2>💬 Chat with ChatMuse</h2>
          <span class="chip" id="chatState">Grounded mode</span>
        </div>
        <div id="chatLog" class="chat-log">
          <div class="welcome" id="welcome">
            <h3>Hi, I'm Muse! 🌙</h3>
            <p>Upload a PDF on the left, then ask me anything about it. If the answer isn't in the document, I'll honestly tell you: <i>"Information not found in the document."</i></p>
          </div>
        </div>
        <div class="composer">
          <div class="row">
            <textarea id="question" class="input" placeholder="Ask a question about your PDF... (e.g., What is the main conclusion?)"></textarea>
            <button id="askBtn" class="btn send" onclick="ask()">Send ✨</button>
          </div>
          <div class="hint">Answers are verified against retrieved document evidence. Press <b>Ctrl/Cmd + Enter</b> to send.</div>
        </div>
      </div>
    </div>

    <div class="footer">ChatMuse · Built with FastAPI, ChromaDB, Sentence Transformers &amp; Groq · <a href="/docs" target="_blank">API docs</a></div>
  </div>

  <script>
    const chatLog = document.getElementById('chatLog');
    const questionEl = document.getElementById('question');
    const uploadStatus = document.getElementById('uploadStatus');
    const docBadge = document.getElementById('docBadge');

    function setStatus(msg, type) {
      uploadStatus.textContent = msg;
      uploadStatus.className = 'status ' + (type || '');
    }
    function escapeHtml(s) {
      return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }
    function addMessage(role, text, meta) {
      document.getElementById('welcome')?.classList.add('hidden');
      const wrap = document.createElement('div');
      wrap.className = 'msg ' + role;
      const avatar = document.createElement('div');
      avatar.className = 'avatar';
      avatar.textContent = role === 'user' ? '🧑' : '✦';
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.innerHTML = escapeHtml(text);
      if (meta) {
        const sources = document.createElement('div');
        sources.className = 'sources';
        if (meta.supported === true) {
          const c = document.createElement('span'); c.className='chip ok'; c.textContent='Verified by evidence'; sources.appendChild(c);
        } else if (meta.supported === false) {
          const c = document.createElement('span'); c.className='chip warn'; c.textContent='Not found / not supported'; sources.appendChild(c);
        }
        (meta.sources || []).slice(0,5).forEach(s => {
          const c = document.createElement('span'); c.className='chip'; c.textContent = 'Page ' + s.page; sources.appendChild(c);
        });
        if (meta.verification && meta.verification.reason) {
          const c = document.createElement('span'); c.className='chip'; c.title = meta.verification.reason; c.textContent = 'Verifier: ' + (meta.verification.supported ? 'supported' : 'rejected'); sources.appendChild(c);
        }
        if (sources.children.length) bubble.appendChild(sources);
      }
      wrap.appendChild(avatar);
      wrap.appendChild(bubble);
      chatLog.appendChild(wrap);
      chatLog.scrollTop = chatLog.scrollHeight;
      return bubble;
    }

    async function uploadPdf() {
      const fileInput = document.getElementById('pdf');
      const btn = document.getElementById('uploadBtn');
      if (!fileInput.files[0]) { setStatus('Please choose a PDF file first.', 'bad'); return; }
      const form = new FormData();
      form.append('file', fileInput.files[0]);
      btn.disabled = true; btn.textContent = 'Uploading & indexing...';
      setStatus('Reading your PDF and creating embeddings. This can take a moment on first run...', '');
      try {
        const res = await fetch('/upload', { method: 'POST', body: form });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || ('Upload failed (' + res.status + ')'));
        document.getElementById('docid').value = data.document_id;
        document.getElementById('metaPages').textContent = data.pages;
        document.getElementById('metaChunks').textContent = data.chunks;
        docBadge.textContent = 'Ready';
        docBadge.className = 'chip ok';
        setStatus('Indexed "' + data.filename + '"\\nDocument ID: ' + data.document_id + '\\nPages: ' + data.pages + ' | Chunks: ' + data.chunks, 'ok');
        addMessage('bot', 'I\\'ve finished reading "' + data.filename + '". Ask me anything about it!');
      } catch (err) {
        docBadge.textContent = 'Error';
        docBadge.className = 'chip warn';
        setStatus('Upload error: ' + err.message, 'bad');
      } finally {
        btn.disabled = false; btn.textContent = 'Upload & Index PDF';
      }
    }

    async function ask() {
      const docId = document.getElementById('docid').value.trim();
      const question = questionEl.value.trim();
      const btn = document.getElementById('askBtn');
      if (!docId) { setStatus('Upload a PDF first (or paste a document ID).', 'bad'); return; }
      if (!question) { questionEl.focus(); return; }
      addMessage('user', question);
      questionEl.value = '';
      btn.disabled = true; btn.textContent = 'Thinking...';
      const pending = addMessage('bot', 'Muse is reading the relevant pages...');
      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ document_id: docId, question })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || ('Request failed (' + res.status + ')'));
        pending.innerHTML = escapeHtml(data.answer || 'No answer returned.');
        // add meta chips
        const meta = {supported: data.supported, sources: data.sources, verification: data.verification};
        const sources = document.createElement('div');
        sources.className = 'sources';
        const v = document.createElement('span');
        v.className = 'chip ' + (data.supported ? 'ok' : 'warn');
        v.textContent = data.supported ? 'Verified by evidence' : 'Not found / not supported';
        sources.appendChild(v);
        (data.sources || []).slice(0,6).forEach(s => {
          const c = document.createElement('span'); c.className='chip'; c.textContent = 'Page ' + s.page; sources.appendChild(c);
        });
        if (sources.children.length) pending.appendChild(sources);
      } catch (err) {
        pending.innerHTML = escapeHtml('Something went wrong: ' + err.message);
      } finally {
        btn.disabled = false; btn.textContent = 'Send ✨';
        chatLog.scrollTop = chatLog.scrollHeight;
      }
    }

    function copyId() {
      const id = document.getElementById('docid').value.trim();
      if (!id) return;
      navigator.clipboard?.writeText(id);
      setStatus('Document ID copied to clipboard.', 'ok');
    }

    questionEl.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); ask(); }
    });
  </script>
</body>
</html>"""


@app.get("/health")
def health():
    return {"status": "ok", "app": settings.app_name, "llm_configured": bool(settings.groq_api_key)}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")
    content = await file.read()
    if not content:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"PDF exceeds {settings.max_upload_mb} MB limit.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(415, "File does not appear to be a valid PDF.")
    document_id = str(uuid.uuid4())
    path = os.path.join(settings.upload_dir, f"{document_id}.pdf")
    with open(path, "wb") as f:
        f.write(content)
    pages = extract_pdf(path)
    chunks = chunk_pages(pages, settings.chunk_size_words, settings.chunk_overlap_words)
    if not chunks:
        os.remove(path)
        raise HTTPException(422, "No text chunks could be created.")
    try:
        vectors = embed_texts([c["text"] for c in chunks])
    except Exception as exc:
        # Common local issue: embedding model not cached and no internet.
        os.remove(path)
        raise HTTPException(
            503,
            "Embedding model could not be loaded. On first run the model must be downloaded "
            "(internet required once). If you're offline, pre-download "
            f"'{settings.embedding_model}' or set it to a locally cached model. Details: {exc}",
        ) from exc
    add_chunks(document_id, chunks, vectors)
    DOCUMENTS[document_id] = {
        "filename": Path(file.filename).name,
        "pages": len(pages),
        "chunks": len(chunks),
        "path": path,
    }
    return UploadResponse(
        document_id=document_id,
        filename=Path(file.filename).name,
        pages=len(pages),
        chunks=len(chunks),
        message="PDF processed and indexed.",
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    if payload.document_id not in DOCUMENTS:
        raise HTTPException(404, "Document not found in this running instance. Upload it again.")
    try:
        vector = embed_query(payload.question)
    except Exception as exc:
        raise HTTPException(503, f"Embedding model unavailable: {exc}") from exc
    chunks = search_chunks(payload.document_id, vector, settings.top_k)
    if not chunks or chunks[0]["distance"] > settings.max_cosine_distance:
        return AskResponse(
            answer=NOT_FOUND,
            supported=False,
            verification={
                "supported": True,
                "confidence": 1.0,
                "reason": "No sufficiently relevant retrieved evidence.",
                "unsupported_claims": [],
                "contradictions": [],
            },
            sources=[],
        )
    # Filter weak candidates rather than stuffing irrelevant text into the prompt.
    chunks = [c for c in chunks if c["distance"] <= settings.max_cosine_distance]
    if not chunks:
        return AskResponse(answer=NOT_FOUND, supported=False, sources=[])
    try:
        chunks = select_chunks(payload.question, chunks, limit=settings.selected_chunk_limit)
        if not chunks:
            return AskResponse(
                answer=NOT_FOUND,
                supported=False,
                verification={"supported": True, "reason": "No retrieved excerpt contains the requested information."},
                sources=[],
            )
        draft = generate_answer(payload.question, chunks)
        if not draft or NOT_FOUND in draft:
            return AskResponse(
                answer=NOT_FOUND,
                supported=False,
                verification={"supported": True, "reason": "The generator abstained because evidence was insufficient."},
                sources=[],
            )
        audit = verify_answer(payload.question, draft, chunks)
        if not audit.get("supported", False):
            return AskResponse(answer=NOT_FOUND, supported=False, verification=audit, sources=[])
        sources = [{"page": c["page"], "chunk_id": c["id"], "relevance_distance": round(c["distance"], 4)} for c in chunks]
        return AskResponse(answer=draft, supported=True, verification=audit, sources=sources)
    except Exception as exc:
        msg = str(exc)
        if "429" in msg or "rate_limit" in msg.lower():
            raise HTTPException(
                429,
                "Groq free-tier rate limit reached. Wait a few seconds and try again "
                "(or set GROQ_MODEL to a lighter model in .env).",
            ) from exc
        raise HTTPException(502, f"AI processing failed: {msg}") from exc


@app.get("/documents")
def list_documents():
    return [{"document_id": key, **{k: v for k, v in value.items() if k != "path"}} for key, value in DOCUMENTS.items()]


@app.delete("/documents/{document_id}")
def remove_document(document_id: str):
    metadata = DOCUMENTS.pop(document_id, None)
    if metadata and os.path.exists(metadata["path"]):
        os.remove(metadata["path"])
    delete_document(document_id)
    return {"deleted": True, "document_id": document_id}
