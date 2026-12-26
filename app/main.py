import os
import warnings

os.environ["ANONYMIZED_TELEMETRY"] = "False"
# macOS system Python uses LibreSSL, which triggers a harmless urllib3 v2 warning.
warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL", category=Warning)

import json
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
REGISTRY_PATH = Path(settings.upload_dir).parent / "documents.json"


def _load_documents() -> dict[str, dict]:
    """Restore uploaded document metadata across server reloads/restarts."""
    if not REGISTRY_PATH.exists():
        return {}
    try:
        data = json.loads(REGISTRY_PATH.read_text())
        return {
            doc_id: meta for doc_id, meta in data.items()
            if isinstance(meta, dict) and Path(meta.get("path", "")).is_file()
        }
    except (OSError, ValueError):
        return {}


def _save_documents() -> None:
    try:
        REGISTRY_PATH.write_text(json.dumps(DOCUMENTS))
    except OSError:
        pass


DOCUMENTS: dict[str, dict] = _load_documents()


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse("""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ChatMuse</title>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Ctext y='50' x='6' font-size='48'%3E%E2%9C%A6%3C/text%3E%3C/svg%3E">
  <style>
    :root{
      --bg:#050505; --line:rgba(255,255,255,.09); --line-strong:rgba(255,255,255,.20);
      --text:#f5f5f6; --muted:#8c8c94; --muted-2:#c9c9d0;
      --ok:#e4e4e7; --ok-soft:rgba(255,255,255,.08);
      --warn:#a1a1aa; --warn-soft:rgba(255,255,255,.05);
      --bad:#f4f4f5; --bad-soft:rgba(255,255,255,.10);
      --shadow:0 24px 80px rgba(0,0,0,.65);
      --radius:20px;
    }
    *{box-sizing:border-box}
    html,body{height:100%}
    body{
      margin:0; color:var(--text);
      font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
      background:var(--bg); overflow-x:hidden;
    }
    /* ambient monochrome background */
    .ambient{position:fixed; inset:0; z-index:-2; overflow:hidden; pointer-events:none; background:
      radial-gradient(ellipse 900px 500px at 15% -10%, rgba(255,255,255,.06), transparent 60%),
      radial-gradient(ellipse 700px 420px at 85% 10%, rgba(255,255,255,.04), transparent 60%),
      linear-gradient(180deg,#030303 0%, #0a0a0a 100%);}
    .orb{position:absolute; border-radius:50%; opacity:.5; animation:floatOrb 18s ease-in-out infinite;}
    .orb.a{width:420px;height:420px;left:-80px;top:120px;background:radial-gradient(circle at 30% 30%, rgba(255,255,255,.09), rgba(255,255,255,0) 70%); animation-duration:22s;}
    .orb.b{width:340px;height:340px;right:-60px;top:40px;background:radial-gradient(circle at 30% 30%, rgba(255,255,255,.07), rgba(255,255,255,0) 70%); animation-duration:18s; animation-delay:-6s;}
    .gridlines{position:absolute; inset:0; background-image:linear-gradient(rgba(255,255,255,.022) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.022) 1px, transparent 1px); background-size:56px 56px; mask-image:radial-gradient(ellipse 70% 70% at 50% 20%, #000 30%, transparent 100%);}
    @keyframes floatOrb{0%,100%{transform:translate3d(0,0,0) scale(1)}33%{transform:translate3d(30px,-20px,0) scale(1.03)}66%{transform:translate3d(-20px,24px,0) scale(.98)}}

    .app{max-width:1320px; margin:0 auto; padding:32px 24px 28px; min-height:100vh; display:flex; flex-direction:column;}
    /* header */
    .header{display:flex; align-items:center; justify-content:space-between; gap:20px; margin-bottom:28px; animation:fadeDown .7s ease both;}
    .brand{display:flex; align-items:center; gap:14px;}
    .mark{
      width:44px; height:44px; border-radius:14px; display:grid; place-items:center;
      background:linear-gradient(135deg, #262626, #050505);
      border:1px solid rgba(255,255,255,.22);
      box-shadow:0 8px 28px rgba(0,0,0,.6), inset 0 1px 0 rgba(255,255,255,.14);
      color:#fff; font-size:20px; position:relative; overflow:hidden;
    }
    .mark::after{content:""; position:absolute; inset:-40%; background:linear-gradient(115deg, transparent 35%, rgba(255,255,255,.22) 50%, transparent 65%); transform:translateX(-120%); animation:sheen 5s ease-in-out infinite;}
    @keyframes sheen{0%,70%{transform:translateX(-120%)}100%{transform:translateX(120%)}}
    .brand h1{margin:0; font-size:24px; font-weight:650; letter-spacing:-.02em; color:#fafafa;}
    .brand p{margin:3px 0 0; font-size:13px; color:var(--muted); letter-spacing:.01em;}
    .header-right{display:flex; align-items:center; gap:10px;}
    .status-pill{
      display:inline-flex; align-items:center; gap:8px; padding:9px 14px; border-radius:999px;
      background:rgba(255,255,255,.035); border:1px solid var(--line); color:var(--muted-2); font-size:12px; font-weight:500;
      backdrop-filter:blur(10px);
    }
    .dot{width:7px; height:7px; border-radius:50%; background:var(--warn); box-shadow:0 0 0 4px rgba(255,255,255,.06); transition:all .3s ease;}
    .dot.ready{background:#fff; box-shadow:0 0 0 4px rgba(255,255,255,.14);}

    /* layout */
    .workspace{display:grid; grid-template-columns:380px minmax(0,1fr); gap:22px; flex:1; min-height:0;}
    @media (max-width: 1040px){.workspace{grid-template-columns:1fr;}}

    .panel{
      background:linear-gradient(180deg, rgba(255,255,255,.035), rgba(255,255,255,.012));
      border:1px solid var(--line); border-radius:var(--radius); box-shadow:var(--shadow);
      backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px);
      animation:fadeUp .7s ease both;
    }
    .panel.side{animation-delay:.05s;}
    .panel.main{animation-delay:.12s; display:flex; flex-direction:column; min-height:720px;}
    @keyframes fadeUp{from{opacity:0; transform:translateY(14px)}to{opacity:1; transform:translateY(0)}}
    @keyframes fadeDown{from{opacity:0; transform:translateY(-10px)}to{opacity:1; transform:translateY(0)}}

    .panel-head{padding:20px 22px; border-bottom:1px solid var(--line); display:flex; align-items:center; justify-content:space-between; gap:12px;}
    .panel-head h2{margin:0; font-size:14px; font-weight:600; letter-spacing:.01em; color:#f4f4f5;}
    .panel-body{padding:22px;}
    /* ChatMuse character */
    .muse-card{
      display:flex; align-items:center; gap:14px; padding:16px; margin-bottom:18px;
      border-radius:16px; background:linear-gradient(180deg, rgba(255,255,255,.06), rgba(255,255,255,.015));
      border:1px solid rgba(255,255,255,.12);
    }
    .muse-avatar{position:relative; width:72px; height:72px; flex:0 0 auto;}
    .muse-avatar svg{width:72px; height:72px; display:block; filter:drop-shadow(0 8px 18px rgba(0,0,0,.6)); animation:museFloat 4.5s ease-in-out infinite;}
    @keyframes museFloat{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}
    .muse-status{
      position:absolute; right:4px; bottom:6px; width:12px; height:12px; border-radius:50%;
      background:#fff; border:2px solid #0b0b0b; box-shadow:0 0 0 4px rgba(255,255,255,.10);
    }
    .muse-name{font-size:15px; font-weight:650; color:#fafafa; letter-spacing:-.01em;}
    .muse-role{margin-top:4px; font-size:12px; color:var(--muted);}

    .badge{
      display:inline-flex; align-items:center; gap:6px; padding:6px 10px; border-radius:999px;
      font-size:11px; font-weight:600; letter-spacing:.02em; border:1px solid transparent; transition:all .25s ease;
    }
    .badge.neutral{color:var(--muted); background:rgba(255,255,255,.04); border-color:var(--line);}
    .badge.ok{color:#fafafa; background:var(--ok-soft); border-color:rgba(255,255,255,.22);}
    .badge.warn{color:var(--warn); background:var(--warn-soft); border-color:var(--line);}

    /* upload area */
    .drop{
      border:1px dashed rgba(255,255,255,.22); background:rgba(255,255,255,.02); border-radius:16px;
      padding:26px 20px; text-align:center; transition:all .25s ease; position:relative;
    }
    .drop:hover{border-color:rgba(255,255,255,.45); background:rgba(255,255,255,.045); transform:translateY(-1px);}
    .drop-icon{
      width:46px; height:46px; margin:0 auto 14px; border-radius:14px; display:grid; place-items:center;
      background:rgba(255,255,255,.06); color:#e4e4e7; border:1px solid rgba(255,255,255,.12);
    }
    .drop-title{font-size:14px; font-weight:550; color:#f4f4f5; margin-bottom:6px;}
    .drop-sub{font-size:12px; color:var(--muted); margin-bottom:16px;}
    input[type="file"]{width:100%; color:var(--muted); font-size:12px; margin-bottom:14px;}
    input[type="file"]::file-selector-button{
      margin-right:10px; padding:8px 12px; border-radius:10px; border:1px solid var(--line-strong);
      background:rgba(255,255,255,.05); color:var(--text); font:inherit; font-size:12px; cursor:pointer;
    }
    .btn{
      appearance:none; border:1px solid rgba(255,255,255,.22); border-radius:12px; padding:12px 18px;
      font:inherit; font-weight:600; font-size:13px;
      cursor:pointer; color:#fff; background:linear-gradient(135deg, #262626, #080808);
      box-shadow:0 8px 24px rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.08);
      transition:all .2s ease; position:relative; width:100%;
    }
    .btn:hover{transform:translateY(-1px); border-color:rgba(255,255,255,.42); background:linear-gradient(135deg, #303030, #0c0c0c); box-shadow:0 12px 30px rgba(0,0,0,.65);}
    .btn:active{transform:translateY(0);}
    .btn:disabled{opacity:.6; cursor:not-allowed; transform:none; box-shadow:none;}
    .btn.secondary{
      background:rgba(255,255,255,.035); color:var(--muted-2); border:1px solid var(--line);
      box-shadow:none; width:auto; white-space:nowrap;
    }
    .btn.secondary:hover{background:rgba(255,255,255,.08); color:var(--text); border-color:var(--line-strong);}
    .btn-inner{display:inline-flex; align-items:center; gap:10px; justify-content:center;}
    .spinner{
      width:15px; height:15px; border:2px solid rgba(255,255,255,.25); border-top-color:#fff;
      border-radius:50%; animation:spin .8s linear infinite; display:none;
    }
    .loading .spinner{display:inline-block;}
    @keyframes spin{to{transform:rotate(360deg)}}

    .field{margin-top:20px;}
    label{display:block; font-size:12px; font-weight:600; color:#d4d4d8; margin-bottom:8px; letter-spacing:.01em;}
    .row{display:flex; gap:10px; align-items:center;}
    .input, textarea{
      width:100%; background:rgba(0,0,0,.55); color:var(--text); border:1px solid var(--line);
      border-radius:12px; padding:13px 14px; font:inherit; font-size:13px; outline:none;
      transition:border-color .2s ease, box-shadow .2s ease, background .2s ease;
    }
    .input::placeholder, textarea::placeholder{color:#6b6b73;}
    .input:focus, textarea:focus{border-color:rgba(255,255,255,.45); box-shadow:0 0 0 4px rgba(255,255,255,.07); background:rgba(0,0,0,.75);}
    textarea{min-height:92px; resize:vertical; line-height:1.6;}

    .meta{display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:20px;}
    .metric{padding:14px 16px; border-radius:14px; background:rgba(255,255,255,.025); border:1px solid var(--line);}
    .metric .k{font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; font-weight:600;}
    .metric .v{margin-top:8px; font-size:22px; font-weight:650; color:#f5f5f6; letter-spacing:-.01em;}

    .status{
      margin-top:20px; padding:14px 16px; border-radius:14px; background:rgba(255,255,255,.02); border:1px solid var(--line);
      font-size:12px; color:var(--muted); line-height:1.7; white-space:pre-wrap; word-break:break-word; min-height:52px;
      transition:all .25s ease;
    }
    .status.ok{border-color:rgba(255,255,255,.22); background:rgba(255,255,255,.05); color:#e4e4e7;}
    .status.bad{border-color:rgba(255,255,255,.36); background:rgba(255,255,255,.08); color:#fafafa;}

    /* chat */
    .chat-log{flex:1; padding:24px; overflow:auto; display:flex; flex-direction:column; gap:18px; scroll-behavior:smooth;}
    .empty{margin:auto; text-align:center; max-width:420px; padding:40px 20px; animation:fadeUp .8s ease .2s both;}
    .empty-icon{
      width:64px; height:64px; margin:0 auto 20px; border-radius:20px; display:grid; place-items:center;
      background:linear-gradient(180deg, rgba(255,255,255,.10), rgba(255,255,255,.03));
      border:1px solid rgba(255,255,255,.14); color:#e4e4e7;
    }
    .empty h3{margin:0 0 10px; font-size:20px; font-weight:600; letter-spacing:-.01em; color:#fafafa;}
    .empty p{margin:0; font-size:14px; line-height:1.75; color:var(--muted);}

    .msg{display:flex; gap:12px; max-width:84%; animation:msgIn .35s ease both;}
    @keyframes msgIn{from{opacity:0; transform:translateY(10px) scale(.98)}to{opacity:1; transform:translateY(0) scale(1)}}
    .msg.user{align-self:flex-end; flex-direction:row-reverse;}
    .avatar{
      width:34px; height:34px; border-radius:12px; flex:0 0 auto; display:grid; place-items:center;
      font-size:12px; font-weight:700; border:1px solid var(--line); background:rgba(255,255,255,.05); color:var(--muted-2);
    }
    .msg.bot .avatar{background:linear-gradient(135deg, #262626, #0a0a0a); color:#fff; border-color:rgba(255,255,255,.20);}
    .chat-title-wrap{display:flex; align-items:center; gap:12px;}
    .chat-title-avatar{
      width:34px; height:34px; border-radius:12px; display:grid; place-items:center; font-size:11px; font-weight:700;
      color:#fff; background:linear-gradient(135deg, #2b2b2b, #090909); border:1px solid rgba(255,255,255,.20);
    }
    .chat-sub{margin-top:3px; font-size:11px; color:var(--muted);}
    .msg.user .avatar{background:rgba(255,255,255,.09); color:#fafafa;}
    .bubble{
      padding:14px 16px; border-radius:16px; line-height:1.75; font-size:14px; border:1px solid var(--line);
      background:rgba(255,255,255,.03); color:#e8e8ea; white-space:pre-wrap; word-wrap:break-word;
      box-shadow:0 2px 10px rgba(0,0,0,.35);
    }
    .msg.user .bubble{
      background:linear-gradient(135deg, #282828, #0b0b0b);
      color:#fff; border-color:rgba(255,255,255,.18);
    }
    .msg.bot .bubble{border-top-left-radius:6px;}
    .msg.user .bubble{border-top-right-radius:6px;}

    .sources{margin-top:12px; display:flex; flex-wrap:wrap; gap:8px;}
    .chip{
      display:inline-flex; align-items:center; padding:5px 9px; border-radius:999px; font-size:11px; font-weight:500;
      background:rgba(255,255,255,.05); border:1px solid var(--line); color:#d4d4d8;
    }
    .chip.ok{background:var(--ok-soft); border-color:rgba(255,255,255,.22); color:#fafafa;}
    .chip.warn{background:var(--warn-soft); border-color:var(--line); color:var(--warn);}

    /* typing indicator */
    .typing{display:inline-flex; align-items:center; gap:5px; padding:4px 2px;}
    .typing-label{font-size:11px; color:var(--muted); margin-bottom:8px;}
    .typing span{width:7px; height:7px; border-radius:50%; background:#c4c4cc; animation:bounce 1.2s infinite ease-in-out;}
    .typing span:nth-child(2){animation-delay:.16s}
    .typing span:nth-child(3){animation-delay:.32s}
    @keyframes bounce{0%,80%,100%{transform:translateY(0); opacity:.35}40%{transform:translateY(-5px); opacity:1}}

    .composer{padding:18px 22px 20px; border-top:1px solid var(--line); background:rgba(0,0,0,.35);}
    .composer-row{display:flex; gap:12px; align-items:flex-end;}
    .send{width:auto; min-width:112px; padding:13px 22px; flex:0 0 auto;}
    .hint{margin-top:10px; font-size:11px; color:#7c7c85; letter-spacing:.01em;}
    .hint kbd{font:inherit; padding:1px 5px; border-radius:5px; background:rgba(255,255,255,.06); border:1px solid var(--line); color:#b4b4bc;}

    .footer{margin-top:20px; padding:8px 4px; display:flex; justify-content:space-between; gap:16px; align-items:center; color:#707079; font-size:12px;}
    .footer a{color:#b4b4bc; text-decoration:none; transition:color .2s;}
    .footer a:hover{color:#fafafa;}
    .hidden{display:none !important;}

    @media (max-width: 700px){
      .app{padding:20px 16px;}
      .msg{max-width:94%;}
      .composer-row{flex-direction:column; align-items:stretch;}
      .send{width:100%;}
      .header{flex-direction:column; align-items:flex-start;}
    }
    @media (prefers-reduced-motion: reduce){
      *,*::before,*::after{animation:none !important; transition:none !important; scroll-behavior:auto !important;}
    }
  </style>
</head>
<body>
  <div class="ambient"><div class="orb a"></div><div class="orb b"></div><div class="gridlines"></div></div>
  <div class="app">
    <header class="header">
      <div class="brand">
        <div class="mark">✦</div>
        <div>
          <h1>ChatMuse</h1>
          <p>Document intelligence workspace</p>
        </div>
      </div>
      <div class="header-right">
        <div class="status-pill"><span class="dot" id="topDot"></span><span id="topStatus">No document loaded</span></div>
      </div>
    </header>

    <div class="workspace">
      <section class="panel side">
        <div class="panel-head">
          <h2>Document</h2>
          <span id="docBadge" class="badge warn">No document</span>
        </div>
        <div class="panel-body">
          <div class="muse-card">
            <div class="muse-avatar" aria-hidden="true">
              <svg viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg" role="img">
                <defs>
                  <linearGradient id="mHair" x1="0" x2="1"><stop offset="0%" stop-color="#171717"/><stop offset="100%" stop-color="#4a4a4a"/></linearGradient>
                  <linearGradient id="mSuit" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#242424"/><stop offset="100%" stop-color="#080808"/></linearGradient>
                </defs>
                <circle cx="60" cy="60" r="54" fill="rgba(255,255,255,.05)" stroke="rgba(255,255,255,.16)"/>
                <path d="M34 56 C30 34 44 18 60 17 C78 16 92 34 88 58 C90 74 82 88 70 92 L50 92 C38 88 31 74 34 56Z" fill="url(#mHair)"/>
                <path d="M46 88 L74 88 L84 112 L36 112 Z" fill="url(#mSuit)"/>
                <rect x="55" y="76" width="10" height="12" rx="4" fill="#e8ddd6"/>
                <ellipse cx="60" cy="58" rx="23" ry="24" fill="#f3eae4"/>
                <path d="M38 54 C38 36 48 27 60 26 C74 25 83 38 82 55 C76 48 69 46 62 50 C55 44 46 45 40 52 Z" fill="url(#mHair)"/>
                <ellipse cx="52" cy="61" rx="2.8" ry="3.4" fill="#18181b"/><circle cx="53.2" cy="59.6" r="1.1" fill="#fff"/>
                <ellipse cx="68" cy="61" rx="2.8" ry="3.4" fill="#18181b"/><circle cx="69.2" cy="59.6" r="1.1" fill="#fff"/>
                <path d="M55 70 Q60 73 65 70" stroke="#7a7a80" stroke-width="1.6" fill="none" stroke-linecap="round"/>
                <circle cx="46" cy="67" r="3.2" fill="#a1a1aa" opacity=".35"/>
                <circle cx="74" cy="67" r="3.2" fill="#a1a1aa" opacity=".35"/>
                <rect x="44" y="84" width="32" height="20" rx="4" fill="#f4f4f5" opacity=".95"/>
                <path d="M60 84 L60 104" stroke="#a1a1aa" stroke-width="1.2"/>
              </svg>
              <span class="muse-status"></span>
            </div>
            <div class="muse-meta">
              <div class="muse-name">ChatMuse</div>
              <div class="muse-role">Your document assistant</div>
            </div>
          </div>

          <div class="drop">
            <div class="drop-icon">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M12 18v-6"/><path d="M9 15l3-3 3 3"/></svg>
            </div>
            <div class="drop-title">Upload a PDF</div>
            <div class="drop-sub">Select a text-based PDF to index and query.</div>
            <input id="pdf" type="file" accept="application/pdf,.pdf" />
            <button id="uploadBtn" class="btn" onclick="uploadPdf()">
              <span class="btn-inner"><span class="spinner"></span><span id="uploadBtnText">Upload and index</span></span>
            </button>
          </div>

          <div class="field">
            <label for="docid">Document ID</label>
            <div class="row">
              <input id="docid" class="input" placeholder="Document ID will appear here" />
              <button class="btn secondary" onclick="copyId()">Copy</button>
            </div>
          </div>

          <div class="meta">
            <div class="metric"><div class="k">Pages</div><div class="v" id="metaPages">—</div></div>
            <div class="metric"><div class="k">Chunks</div><div class="v" id="metaChunks">—</div></div>
          </div>

          <div id="uploadStatus" class="status">Upload a document to begin.</div>
        </div>
      </section>

      <section class="panel main">
        <div class="panel-head">
          <div class="chat-title-wrap">
            <div class="chat-title-avatar">CM</div>
            <div>
              <h2>ChatMuse</h2>
              <div class="chat-sub">Online · Ready to help</div>
            </div>
          </div>
          <span class="badge neutral" id="chatState">Ready</span>
        </div>
        <div id="chatLog" class="chat-log">
          <div class="empty" id="welcome">
            <div class="empty-icon">
              <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
            </div>
            <h3>Ask about your document</h3>
            <p>Upload a PDF on the left, then ask a question. Answers are grounded in the document’s content.</p>
          </div>
        </div>
        <div class="composer">
          <div class="composer-row">
            <textarea id="question" class="input" placeholder="Ask a question about the document..."></textarea>
            <button id="askBtn" class="btn send" onclick="ask()">
              <span class="btn-inner"><span class="spinner"></span><span id="askBtnText">Send</span></span>
            </button>
          </div>
          <div class="hint">Press <kbd>Ctrl</kbd> + <kbd>Enter</kbd> to send.</div>
        </div>
      </section>
    </div>

    <footer class="footer">
      <span>ChatMuse</span>
      <span>Document-grounded answers</span>
    </footer>
  </div>

  <script>
    const chatLog = document.getElementById('chatLog');
    const questionEl = document.getElementById('question');
    const uploadStatus = document.getElementById('uploadStatus');
    const docBadge = document.getElementById('docBadge');
    const topDot = document.getElementById('topDot');
    const topStatus = document.getElementById('topStatus');

    function setStatus(msg, type) {
      uploadStatus.textContent = msg;
      uploadStatus.className = 'status ' + (type || '');
    }
    function escapeHtml(s) {
      return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }
    function setLoading(btnId, textId, isLoading, loadingText, normalText) {
      const btn = document.getElementById(btnId);
      const txt = document.getElementById(textId);
      btn.disabled = isLoading;
      btn.classList.toggle('loading', isLoading);
      txt.textContent = isLoading ? loadingText : normalText;
    }
    function addMessage(role, text, meta) {
      document.getElementById('welcome')?.classList.add('hidden');
      const wrap = document.createElement('div');
      wrap.className = 'msg ' + role;
      const avatar = document.createElement('div');
      avatar.className = 'avatar';
      avatar.textContent = role === 'user' ? 'You' : 'CM';
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.innerHTML = escapeHtml(text);
      if (meta) appendMeta(bubble, meta);
      wrap.appendChild(avatar);
      wrap.appendChild(bubble);
      chatLog.appendChild(wrap);
      chatLog.scrollTop = chatLog.scrollHeight;
      return bubble;
    }
    function addTyping() {
      document.getElementById('welcome')?.classList.add('hidden');
      const wrap = document.createElement('div');
      wrap.className = 'msg bot';
      wrap.id = 'typingMsg';
      const avatar = document.createElement('div');
      avatar.className = 'avatar';
      avatar.textContent = 'CM';
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.innerHTML = '<div class="typing-label">ChatMuse is thinking</div><div class="typing" aria-label="Loading"><span></span><span></span><span></span></div>';
      wrap.appendChild(avatar);
      wrap.appendChild(bubble);
      chatLog.appendChild(wrap);
      chatLog.scrollTop = chatLog.scrollHeight;
      return bubble;
    }
    function appendMeta(bubble, meta) {
      const sources = document.createElement('div');
      sources.className = 'sources';
      if (meta.supported === true) {
        const c = document.createElement('span'); c.className='chip ok'; c.textContent='Evidence verified'; sources.appendChild(c);
      } else if (meta.supported === false) {
        const c = document.createElement('span'); c.className='chip warn'; c.textContent='Not supported by document'; sources.appendChild(c);
      }
      (meta.sources || []).slice(0,6).forEach(s => {
        const c = document.createElement('span'); c.className='chip'; c.textContent = 'Page ' + s.page; sources.appendChild(c);
      });
      if (sources.children.length) bubble.appendChild(sources);
    }

    async function uploadPdf() {
      const fileInput = document.getElementById('pdf');
      if (!fileInput.files[0]) { setStatus('Please choose a PDF file first.', 'bad'); return; }
      const form = new FormData();
      form.append('file', fileInput.files[0]);
      setLoading('uploadBtn', 'uploadBtnText', true, 'Indexing document...', 'Upload and index');
      setStatus('Reading and indexing your document. This may take a moment.', '');
      try {
        const res = await fetch('/upload', { method: 'POST', body: form });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || ('Upload failed (' + res.status + ')'));
        document.getElementById('docid').value = data.document_id;
        document.getElementById('metaPages').textContent = data.pages;
        document.getElementById('metaChunks').textContent = data.chunks;
        docBadge.textContent = 'Indexed';
        docBadge.className = 'badge ok';
        topDot.classList.add('ready');
        topStatus.textContent = data.filename;
        setStatus('Document indexed successfully.\\n' + data.filename + ' · ' + data.pages + ' pages · ' + data.chunks + ' chunks', 'ok');
        addMessage('bot', 'Document ready. You can now ask questions about "' + data.filename + '".');
      } catch (err) {
        docBadge.textContent = 'Error';
        docBadge.className = 'badge warn';
        topDot.classList.remove('ready');
        topStatus.textContent = 'Upload failed';
        setStatus('Upload error: ' + err.message, 'bad');
      } finally {
        setLoading('uploadBtn', 'uploadBtnText', false, 'Indexing document...', 'Upload and index');
      }
    }

    async function ask() {
      const docId = document.getElementById('docid').value.trim();
      const question = questionEl.value.trim();
      if (!docId) { setStatus('Upload a PDF first, or paste a document ID.', 'bad'); return; }
      if (!question) { questionEl.focus(); return; }
      addMessage('user', question);
      questionEl.value = '';
      setLoading('askBtn', 'askBtnText', true, 'Thinking...', 'Send');
      const pending = addTyping();
      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ document_id: docId, question })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || ('Request failed (' + res.status + ')'));
        pending.innerHTML = escapeHtml(data.answer || 'No answer returned.');
        appendMeta(pending, {supported: data.supported, sources: data.sources, verification: data.verification});
      } catch (err) {
        pending.innerHTML = escapeHtml('Something went wrong: ' + err.message);
      } finally {
        pending.parentElement && (pending.parentElement.id = '');
        setLoading('askBtn', 'askBtnText', false, 'Thinking...', 'Send');
        chatLog.scrollTop = chatLog.scrollHeight;
      }
    }

    function copyId() {
      const id = document.getElementById('docid').value.trim();
      if (!id) return;
      navigator.clipboard?.writeText(id);
      setStatus('Document ID copied.', 'ok');
    }

    questionEl.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); ask(); }
    });
  </script>
</body>
</html>""", headers={"Cache-Control": "no-store"})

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
    _save_documents()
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
