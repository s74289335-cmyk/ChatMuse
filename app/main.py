import os
import warnings

os.environ["ANONYMIZED_TELEMETRY"] = "False"
# macOS system Python uses LibreSSL, which triggers a harmless urllib3 v2 warning.
warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL", category=Warning)

import json
import secrets
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse

from app.config import settings
from app.schemas import AskRequest, AskResponse, UploadResponse
from app.services.chunker import chunk_pages
from app.services.embedding import embed_query, embed_texts
from app.services.llm import (
    NOT_FOUND,
    generate_answer,
    prepare_retrieval_query,
    select_chunks,
    using_local_llm,
    verify_answer,
)
from app.services.pdf_extractor import extract_pdf, ocr_available
from app.services.ratelimit import SlidingWindowLimiter
from app.vectorstore import add_chunks, delete_document, hybrid_search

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
limiter = SlidingWindowLimiter()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _is_admin(request: Request) -> bool:
    if not settings.admin_api_key:
        return False
    return secrets.compare_digest(request.headers.get("x-admin-key", ""), settings.admin_api_key)


def _enforce_rate_limit(bucket: str, request: Request, per_minute: int) -> None:
    if not settings.rate_limit_enabled:
        return
    if not limiter.allow(f"{bucket}:{_client_ip(request)}", per_minute, 60.0):
        raise HTTPException(
            429,
            f"Too many {bucket} requests from your network. Please wait a minute and try again.",
        )


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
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
      --bg:#000000; --surface:#0a0a0b; --surface-2:#111113;
      --line:rgba(255,255,255,.10); --line-strong:rgba(255,255,255,.24);
      --text:#f6f6f7; --muted:#8b8b93; --muted-2:#ccccd2;
      --ok:#f4f4f5; --ok-soft:rgba(255,255,255,.08);
      --warn:#a1a1aa; --warn-soft:rgba(255,255,255,.045);
      --shadow:0 28px 90px rgba(0,0,0,.85);
      --radius:20px;
    }
    *{box-sizing:border-box}
    html,body{height:100%}
    body{
      margin:0; color:var(--text);
      font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
      background:var(--bg); overflow-x:hidden;
    }
    /* monochrome anime atmosphere */
    .ambient{position:fixed; inset:0; z-index:-2; overflow:hidden; pointer-events:none; background:
      radial-gradient(ellipse 900px 520px at 14% -12%, rgba(255,255,255,.075), transparent 60%),
      radial-gradient(ellipse 760px 460px at 88% 8%, rgba(255,255,255,.045), transparent 60%),
      linear-gradient(180deg,#020202 0%, #080809 100%);}
    .orb{position:absolute; border-radius:50%; animation:floatOrb 20s ease-in-out infinite;}
    .orb.a{width:460px;height:460px;left:-100px;top:100px;background:radial-gradient(circle at 30% 30%, rgba(255,255,255,.08), rgba(255,255,255,0) 70%);}
    .orb.b{width:360px;height:360px;right:-80px;top:30px;background:radial-gradient(circle at 30% 30%, rgba(255,255,255,.06), rgba(255,255,255,0) 70%); animation-duration:17s; animation-delay:-7s;}
    .gridlines{position:absolute; inset:0; background-image:linear-gradient(rgba(255,255,255,.02) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.02) 1px, transparent 1px); background-size:56px 56px; mask-image:radial-gradient(ellipse 72% 72% at 50% 18%, #000 28%, transparent 100%);}
    .sparkles{position:absolute; inset:0;}
    .sparkles i{
      position:absolute; color:rgba(255,255,255,.55); font-style:normal; font-size:14px; line-height:1;
      animation:twinkle 5.5s ease-in-out infinite, drift 14s ease-in-out infinite;
    }
    .sparkles i:nth-child(1){left:8%; top:18%; font-size:16px; animation-delay:-1s}
    .sparkles i:nth-child(2){left:24%; top:9%; font-size:10px; animation-delay:-3.2s}
    .sparkles i:nth-child(3){left:46%; top:14%; font-size:13px; animation-delay:-2s}
    .sparkles i:nth-child(4){left:72%; top:8%; font-size:11px; animation-delay:-4.4s}
    .sparkles i:nth-child(5){left:91%; top:22%; font-size:16px; animation-delay:-.5s}
    .sparkles i:nth-child(6){left:6%; top:72%; font-size:11px; animation-delay:-2.8s}
    .sparkles i:nth-child(7){left:94%; top:68%; font-size:12px; animation-delay:-3.6s}
    .sparkles i:nth-child(8){left:54%; top:86%; font-size:9px; animation-delay:-1.7s}
    @keyframes twinkle{0%,100%{opacity:.12; transform:scale(.8) rotate(0deg)}50%{opacity:.85; transform:scale(1.15) rotate(25deg)}}
    @keyframes drift{0%,100%{translate:0 0}50%{translate:8px -14px}}
    @keyframes floatOrb{0%,100%{transform:translate3d(0,0,0) scale(1)}33%{transform:translate3d(28px,-18px,0) scale(1.04)}66%{transform:translate3d(-18px,22px,0) scale(.97)}}

    .app{max-width:1320px; margin:0 auto; padding:32px 24px 28px; min-height:100vh; display:flex; flex-direction:column;}
    /* header */
    .header{display:flex; align-items:center; justify-content:space-between; gap:20px; margin-bottom:28px; animation:fadeDown .7s ease both;}
    .brand{display:flex; align-items:center; gap:14px;}
    .mark{
      width:46px; height:46px; border-radius:14px; display:grid; place-items:center;
      background:linear-gradient(135deg, #2a2a2d, #050505);
      border:1px solid rgba(255,255,255,.26);
      box-shadow:0 8px 30px rgba(0,0,0,.9), inset 0 1px 0 rgba(255,255,255,.18);
      color:#fff; font-size:21px; position:relative; overflow:hidden;
    }
    .mark::after{content:""; position:absolute; inset:-40%; background:linear-gradient(115deg, transparent 35%, rgba(255,255,255,.28) 50%, transparent 65%); transform:translateX(-120%); animation:sheen 5.5s ease-in-out infinite;}
    @keyframes sheen{0%,68%{transform:translateX(-120%)}100%{transform:translateX(120%)}}
    .brand h1{margin:0; font-size:25px; font-weight:680; letter-spacing:.01em; color:#fafafa;}
    .brand h1::after{content:""; display:block; width:52px; height:2px; margin-top:7px; border-radius:2px; background:linear-gradient(90deg,#fff,rgba(255,255,255,0)); animation:lineGrow 1.2s ease .35s both;}
    @keyframes lineGrow{from{width:0}to{width:52px}}
    .brand p{margin:3px 0 0; font-size:12px; color:var(--muted); letter-spacing:.06em; text-transform:uppercase;}
    .header-right{display:flex; align-items:center; gap:10px;}
    .status-pill{
      display:inline-flex; align-items:center; gap:8px; padding:9px 14px; border-radius:999px;
      background:rgba(255,255,255,.035); border:1px solid var(--line); color:var(--muted-2); font-size:12px; font-weight:500;
      backdrop-filter:blur(10px);
    }
    .dot{width:7px; height:7px; border-radius:50%; background:var(--warn); box-shadow:0 0 0 4px rgba(255,255,255,.06); transition:all .3s ease;}
    .dot.ready{background:#fff; box-shadow:0 0 0 4px rgba(255,255,255,.16);}

    /* layout */
    .workspace{display:grid; grid-template-columns:380px minmax(0,1fr); gap:22px; flex:1; min-height:0;}
    @media (max-width: 1040px){.workspace{grid-template-columns:1fr;}}

    .panel{
      position:relative;
      background:linear-gradient(180deg, rgba(255,255,255,.04), rgba(255,255,255,.012));
      border:1px solid var(--line); border-radius:var(--radius); box-shadow:var(--shadow);
      backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px);
      animation:fadeUp .7s ease both;
    }
    /* manga-frame corner accents */
    .panel::before,.panel::after{content:""; position:absolute; width:18px; height:18px; pointer-events:none; opacity:.55;}
    .panel::before{top:10px; left:10px; border-top:1px solid rgba(255,255,255,.45); border-left:1px solid rgba(255,255,255,.45); border-top-left-radius:6px;}
    .panel::after{bottom:10px; right:10px; border-bottom:1px solid rgba(255,255,255,.45); border-right:1px solid rgba(255,255,255,.45); border-bottom-right-radius:6px;}
    .panel.side{animation-delay:.05s;}
    .panel.main{animation-delay:.12s; display:flex; flex-direction:column; min-height:720px;}
    @keyframes fadeUp{from{opacity:0; transform:translateY(14px)}to{opacity:1; transform:translateY(0)}}
    @keyframes fadeDown{from{opacity:0; transform:translateY(-10px)}to{opacity:1; transform:translateY(0)}}

    .panel-head{padding:20px 22px; border-bottom:1px solid var(--line); display:flex; align-items:center; justify-content:space-between; gap:12px;}
    .panel-head h2{margin:0; font-size:14px; font-weight:600; letter-spacing:.04em; text-transform:uppercase; color:#f4f4f5;}
    .panel-body{padding:22px;}
    /* ChatMuse anime character */
    .muse-card{
      position:relative; overflow:hidden;
      display:flex; align-items:center; gap:14px; padding:16px; margin-bottom:18px;
      border-radius:16px; background:linear-gradient(135deg, rgba(255,255,255,.075), rgba(0,0,0,.65) 65%);
      border:1px solid rgba(255,255,255,.16); box-shadow:inset 0 1px 0 rgba(255,255,255,.10);
    }
    .muse-card::before{
      content:"✦"; position:absolute; right:-6px; top:-18px; font-size:76px; color:rgba(255,255,255,.045);
      animation:slowSpin 24s linear infinite;
    }
    @keyframes slowSpin{to{transform:rotate(360deg)}}
    .muse-avatar{position:relative; width:86px; height:96px; flex:0 0 auto;}
    .muse-avatar svg{width:86px; height:96px; display:block; filter:drop-shadow(0 10px 20px rgba(0,0,0,.9)); animation:museFloat 4.5s ease-in-out infinite;}
    @keyframes museFloat{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}
    .muse-eyes{transform-box:fill-box; transform-origin:center; animation:blink 6s ease-in-out infinite;}
    @keyframes blink{0%,92%,100%{transform:scaleY(1)}95%{transform:scaleY(.08)}}
    .muse-spark{animation:twinkle 3.5s ease-in-out infinite; transform-box:fill-box; transform-origin:center;}
    .muse-spark.b{animation-delay:-1.7s}
    .muse-status{
      position:absolute; right:4px; bottom:8px; width:11px; height:11px; border-radius:50%;
      background:#fff; border:2px solid #080808; box-shadow:0 0 0 4px rgba(255,255,255,.10);
    }
    .muse-meta{position:relative; z-index:1;}
    .muse-name{font-size:16px; font-weight:680; color:#fafafa; letter-spacing:.01em;}
    .muse-role{margin-top:7px; font-size:12px; color:var(--muted-2);}

    .badge{
      display:inline-flex; align-items:center; gap:6px; padding:6px 10px; border-radius:999px;
      font-size:11px; font-weight:600; letter-spacing:.02em; border:1px solid transparent; transition:all .25s ease;
    }
    .badge.neutral{color:var(--muted); background:rgba(255,255,255,.04); border-color:var(--line);}
    .badge.ok{color:#fafafa; background:var(--ok-soft); border-color:rgba(255,255,255,.24);}
    .badge.warn{color:var(--warn); background:var(--warn-soft); border-color:var(--line);}

    /* upload area */
    .drop{
      border:1px dashed rgba(255,255,255,.24); background:rgba(255,255,255,.02); border-radius:16px;
      padding:24px 20px; text-align:center; transition:all .25s ease; position:relative;
    }
    .drop:hover{border-color:rgba(255,255,255,.46); background:rgba(255,255,255,.045); transform:translateY(-1px);}
    .drop-icon{
      width:46px; height:46px; margin:0 auto 14px; border-radius:14px; display:grid; place-items:center;
      background:rgba(255,255,255,.06); color:#e4e4e7; border:1px solid rgba(255,255,255,.14);
    }
    .drop-title{font-size:14px; font-weight:550; color:#f4f4f5; margin-bottom:6px;}
    .drop-sub{font-size:12px; color:var(--muted); margin-bottom:16px;}
    input[type="file"]{width:100%; color:var(--muted); font-size:12px; margin-bottom:14px;}
    input[type="file"]::file-selector-button{
      margin-right:10px; padding:8px 12px; border-radius:10px; border:1px solid var(--line-strong);
      background:rgba(255,255,255,.05); color:var(--text); font:inherit; font-size:12px; cursor:pointer;
    }
    .btn{
      appearance:none; border:1px solid rgba(255,255,255,.24); border-radius:12px; padding:12px 18px;
      font:inherit; font-weight:600; font-size:13px;
      cursor:pointer; color:#fff; background:linear-gradient(135deg, #2a2a2d, #070708);
      box-shadow:0 8px 24px rgba(0,0,0,.7), inset 0 1px 0 rgba(255,255,255,.10);
      transition:all .2s ease; position:relative; overflow:hidden; width:100%;
    }
    .btn::after{content:""; position:absolute; inset:-40%; background:linear-gradient(115deg, transparent 40%, rgba(255,255,255,.14) 50%, transparent 60%); transform:translateX(-130%); transition:transform .6s ease;}
    .btn:hover::after{transform:translateX(130%);}
    .btn:hover{transform:translateY(-1px); border-color:rgba(255,255,255,.44); background:linear-gradient(135deg, #343438, #0b0b0c);}
    .btn:active{transform:translateY(0);}
    .btn:disabled{opacity:.6; cursor:not-allowed; transform:none;}
    .btn.secondary{
      background:rgba(255,255,255,.035); color:var(--muted-2); border:1px solid var(--line);
      box-shadow:none; width:auto; white-space:nowrap;
    }
    .btn.secondary::after{display:none;}
    .btn.secondary:hover{background:rgba(255,255,255,.08); color:var(--text); border-color:var(--line-strong);}
    .btn-inner{display:inline-flex; align-items:center; gap:10px; justify-content:center; position:relative; z-index:1;}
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
      width:100%; background:rgba(0,0,0,.6); color:var(--text); border:1px solid var(--line);
      border-radius:12px; padding:13px 14px; font:inherit; font-size:13px; outline:none;
      transition:border-color .2s ease, box-shadow .2s ease, background .2s ease;
    }
    .input::placeholder, textarea::placeholder{color:#6b6b73;}
    .input:focus, textarea:focus{border-color:rgba(255,255,255,.45); box-shadow:0 0 0 4px rgba(255,255,255,.07); background:rgba(0,0,0,.8);}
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
    .empty{margin:auto; text-align:center; max-width:440px; padding:36px 20px; animation:fadeUp .8s ease .2s both;}
    .empty-icon{
      width:70px; height:70px; margin:0 auto 20px; border-radius:22px; display:grid; place-items:center;
      background:linear-gradient(180deg, rgba(255,255,255,.10), rgba(255,255,255,.025));
      border:1px solid rgba(255,255,255,.16); color:#f4f4f5;
      box-shadow:0 10px 30px rgba(0,0,0,.7);
    }
    .empty-icon svg{animation:museFloat 4.5s ease-in-out infinite;}
    .empty h3{margin:0 0 10px; font-size:20px; font-weight:620; letter-spacing:.01em; color:#fafafa;}
    .empty p{margin:0; font-size:14px; line-height:1.75; color:var(--muted);}

    .msg{display:flex; gap:12px; max-width:84%; animation:msgIn .35s ease both;}
    @keyframes msgIn{from{opacity:0; transform:translateY(10px) scale(.98)}to{opacity:1; transform:translateY(0) scale(1)}}
    .msg.user{align-self:flex-end; flex-direction:row-reverse;}
    .avatar{
      width:36px; height:36px; border-radius:12px; flex:0 0 auto; display:grid; place-items:center; overflow:hidden;
      font-size:12px; font-weight:700; border:1px solid var(--line); background:rgba(255,255,255,.05); color:var(--muted-2);
    }
    .avatar svg{width:36px; height:36px; display:block;}
    .msg.bot .avatar{background:linear-gradient(135deg, #262629, #080809); border-color:rgba(255,255,255,.22);}
    .chat-title-wrap{display:flex; align-items:center; gap:12px;}
    .chat-title-avatar{
      width:36px; height:36px; border-radius:12px; display:grid; place-items:center; overflow:hidden;
      background:linear-gradient(135deg, #2b2b2e, #09090a); border:1px solid rgba(255,255,255,.22);
    }
    .chat-title-avatar svg{width:36px; height:36px; display:block;}
    .chat-sub{margin-top:3px; font-size:11px; color:var(--muted);}
    .msg.user .avatar{background:rgba(255,255,255,.09); color:#fafafa;}
    .bubble{
      padding:14px 16px; border-radius:16px; line-height:1.75; font-size:14px; border:1px solid var(--line);
      background:rgba(255,255,255,.03); color:#e8e8ea; white-space:pre-wrap; word-wrap:break-word;
      box-shadow:0 2px 10px rgba(0,0,0,.4);
    }
    .msg.user .bubble{
      background:linear-gradient(135deg, #28282b, #0a0a0b);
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

    .suggestions{margin-top:18px; display:flex; flex-wrap:wrap; justify-content:center; gap:8px; max-width:520px;}
    .sug-chip{
      cursor:pointer; padding:7px 12px; border-radius:999px; font-size:12px; color:#d4d4d8;
      background:rgba(255,255,255,.035); border:1px solid var(--line); transition:all .2s ease;
      animation:fadeUp .6s ease both;
    }
    .sug-chip:hover{background:rgba(255,255,255,.09); border-color:var(--line-strong); color:#fff; transform:translateY(-1px);}
    .btn.delete:hover{background:rgba(255,255,255,.12); border-color:rgba(255,255,255,.3);}

    .evidence{margin-top:10px; padding-top:9px; border-top:1px solid var(--line);}
    .evidence summary{cursor:pointer; font-size:12px; font-weight:500; color:#a1a1aa; user-select:none; list-style:none;}
    .evidence summary::-webkit-details-marker{display:none;}
    .evidence summary::before{content:"▸ "; color:#8b8b93;}
    .evidence[open] summary::before{content:"▾ ";}
    .evidence summary:hover{color:#fff;}
    .ev-item{margin-top:8px; padding:10px 12px; border-radius:10px; background:rgba(255,255,255,.03); border:1px solid var(--line); font-size:12px; line-height:1.65; color:#c4c4cc;}
    .ev-head{font-size:11px; font-weight:600; color:#8b8b93; margin-bottom:4px;}

    /* typing indicator */
    .typing{display:inline-flex; align-items:center; gap:5px; padding:4px 2px;}
    .typing-label{font-size:11px; color:var(--muted); margin-bottom:8px;}
    .typing span{width:7px; height:7px; border-radius:50%; background:#c4c4cc; animation:bounce 1.2s infinite ease-in-out;}
    .typing span:nth-child(2){animation-delay:.16s}
    .typing span:nth-child(3){animation-delay:.32s}
    @keyframes bounce{0%,80%,100%{transform:translateY(0); opacity:.35}40%{transform:translateY(-5px); opacity:1}}

    .composer{padding:18px 22px 20px; border-top:1px solid var(--line); background:rgba(0,0,0,.4);}
    .composer-row{display:flex; gap:12px; align-items:flex-end;}
    .send{width:auto; min-width:112px; padding:13px 22px; flex:0 0 auto;}
    .hint{margin-top:10px; font-size:11px; color:#7c7c85; letter-spacing:.01em;}
    .hint kbd{font:inherit; padding:1px 5px; border-radius:5px; background:rgba(255,255,255,.06); border:1px solid var(--line); color:#b4b4bc;}

    .footer{margin-top:20px; padding:8px 4px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:12px; align-items:center; color:#707079; font-size:12px;}
    .footer a{color:#a1a1aa; text-decoration:none; border-bottom:1px solid rgba(255,255,255,.2);}
    .footer a:hover{color:#fff; border-color:#fff;}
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
  <div class="ambient"><div class="orb a"></div><div class="orb b"></div><div class="gridlines"></div>
    <div class="sparkles"><i>✦</i><i>✧</i><i>✦</i><i>✧</i><i>✦</i><i>✧</i><i>✦</i><i>✧</i></div></div>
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
              <svg viewBox="0 0 160 180" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ChatMuse anime character">
                <defs>
                  <linearGradient id="mHair" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#f0f0f2"/><stop offset="55%" stop-color="#b8b8c0"/><stop offset="100%" stop-color="#6e6e78"/></linearGradient>
                  <linearGradient id="mSuit" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#242427"/><stop offset="100%" stop-color="#08080a"/></linearGradient>
                  <linearGradient id="mSkin" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#faf1eb"/><stop offset="100%" stop-color="#ead9cf"/></linearGradient>
                </defs>
                <circle cx="80" cy="86" r="66" fill="rgba(255,255,255,.05)" stroke="rgba(255,255,255,.16)" stroke-width="1"/>
                <circle cx="80" cy="86" r="58" fill="none" stroke="rgba(255,255,255,.08)" stroke-dasharray="3 7"/>
                <g class="muse-spark" fill="#fff"><polygon points="26,44 28,50 34,52 28,54 26,60 24,54 18,52 24,50"/></g>
                <g class="muse-spark b" fill="#d4d4d8"><polygon points="136,102 137.5,106 141.5,107.5 137.5,109 136,113 134.5,109 130.5,107.5 134.5,106"/></g>
                <!-- flowing back hair -->
                <path d="M42 92 C34 58 48 26 80 24 C113 22 128 56 120 94 C126 120 118 150 108 162 L96 142 L64 142 L52 162 C42 150 36 120 42 92 Z" fill="url(#mHair)"/>
                <path d="M44 104 C38 126 44 150 52 162 L60 144 Z" fill="#8b8b94" opacity=".65"/>
                <path d="M118 104 C124 126 118 150 108 162 L100 144 Z" fill="#8b8b94" opacity=".65"/>
                <!-- ahoge -->
                <path d="M84 27 C88 12 102 8 108 12 C99 13 94 20 93 28 Z" fill="#e4e4e7"/>
                <!-- blazer & sailor collar -->
                <path d="M56 134 L104 134 L126 174 L34 174 Z" fill="url(#mSuit)" stroke="rgba(255,255,255,.14)" stroke-width="1"/>
                <path d="M58 134 L80 158 L102 134 L94 128 L66 128 Z" fill="#f4f4f5"/>
                <path d="M66 128 L80 158 L94 128" fill="none" stroke="#9a9aa2" stroke-width="1.2"/>
                <path d="M74 156 L80 162 L86 156 L86 170 L80 175 L74 170 Z" fill="#e4e4e7"/>
                <rect x="76" y="116" width="8" height="15" rx="3" fill="#ead9cf"/>
                <!-- face -->
                <ellipse cx="80" cy="86" rx="29" ry="30" fill="url(#mSkin)"/>
                <!-- blush -->
                <ellipse cx="62" cy="95" rx="5" ry="2.6" fill="#a1a1aa" opacity=".32"/>
                <ellipse cx="98" cy="95" rx="5" ry="2.6" fill="#a1a1aa" opacity=".32"/>
                <!-- eyes (blink) -->
                <g class="muse-eyes">
                  <path d="M58 84 Q66 76 74 84" stroke="#18181b" stroke-width="2.2" fill="none" stroke-linecap="round"/>
                  <ellipse cx="66" cy="89" rx="4.6" ry="6.2" fill="#18181b"/>
                  <ellipse cx="66" cy="90" rx="2.6" ry="4" fill="#52525b"/>
                  <circle cx="67.8" cy="86.4" r="1.7" fill="#fff"/>
                  <path d="M86 84 Q94 76 102 84" stroke="#18181b" stroke-width="2.2" fill="none" stroke-linecap="round"/>
                  <ellipse cx="94" cy="89" rx="4.6" ry="6.2" fill="#18181b"/>
                  <ellipse cx="94" cy="90" rx="2.6" ry="4" fill="#52525b"/>
                  <circle cx="95.8" cy="86.4" r="1.7" fill="#fff"/>
                </g>
                <path d="M76 104 Q80 107 84 104" stroke="#7a7a80" stroke-width="1.6" fill="none" stroke-linecap="round"/>
                <!-- bangs -->
                <path d="M50 80 C50 48 63 36 80 35 C98 34 111 48 110 82 C103 68 96 62 88 68 C83 58 74 56 68 68 C61 62 55 68 50 80 Z" fill="url(#mHair)"/>
                <path d="M62 42 C58 56 56 68 54 78" stroke="#fff" stroke-opacity=".35" stroke-width="1.2" fill="none"/>
                <path d="M94 42 C98 56 101 68 104 78" stroke="#fff" stroke-opacity=".25" stroke-width="1.2" fill="none"/>
                <!-- star hairpin -->
                <polygon points="106,54 108,59 113,59 109,62 110.5,67 106,64 101.5,67 103,62 99,59 104,59" fill="#fafafa"/>
                <!-- floating PDF book -->
                <g transform="translate(98,138) rotate(8)">
                  <rect x="0" y="0" width="34" height="26" rx="3" fill="#f4f4f5" stroke="#a1a1aa" stroke-width="1"/>
                  <path d="M17 0 L17 26" stroke="#c4c4cc" stroke-width="1"/>
                  <text x="17" y="17" font-size="9" font-weight="700" text-anchor="middle" fill="#18181b" font-family="Inter, sans-serif">PDF</text>
                </g>
              </svg>
              <span class="muse-status"></span>
            </div>
            <div class="muse-meta">
              <div class="muse-name">ChatMuse</div>
              <div class="muse-role">Grounded answers, verified against your PDF.</div>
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
              <button class="btn secondary delete" id="deleteBtn" onclick="deleteCurrentDocument()" title="Permanently delete this document from server storage and index">Delete</button>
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
            <div class="chat-title-avatar"><svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
                <rect width="64" height="64" rx="14" fill="#0b0b0d"/>
                <path d="M14 38 C13 22 21 11 32 10 C44 9 52 21 50 39 L48 56 L16 56 Z" fill="#8e8e96"/>
                <path d="M19 54 L45 54 L52 64 L12 64 Z" fill="#1b1b1e"/>
                <path d="M25 54 L32 62 L39 54 Z" fill="#f4f4f5"/>
                <rect x="29" y="45" width="6" height="9" rx="2" fill="#e8ddd6"/>
                <ellipse cx="32" cy="34" rx="14" ry="15" fill="#f3eae4"/>
                <path d="M18 32 C18 19 24 13 32 13 C41 13 46 20 46 33 C41 27 36 26 32 29 C27 24 22 26 19 31 Z" fill="#d4d4d8"/>
                <path d="M35 12 C37 6 42 5 44 6 C41 8 40 11 39 13 Z" fill="#d4d4d8"/>
                <ellipse cx="27" cy="36" rx="2.2" ry="2.8" fill="#18181b"/><circle cx="27.8" cy="34.8" r=".8" fill="#fff"/>
                <ellipse cx="37" cy="36" rx="2.2" ry="2.8" fill="#18181b"/><circle cx="37.8" cy="34.8" r=".8" fill="#fff"/>
                <path d="M30 42 Q32 43.6 34 42" stroke="#7a7a80" stroke-width="1.2" fill="none" stroke-linecap="round"/>
                <polygon points="45,20 46,23 49,23 46.6,25 47.6,28 45,26.2 42.4,28 43.4,25 41,23 44,23" fill="#fafafa"/>
              </svg></div>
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
              <span style="width:48px;height:48px;display:block"><svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
                <rect width="64" height="64" rx="14" fill="#0b0b0d"/>
                <path d="M14 38 C13 22 21 11 32 10 C44 9 52 21 50 39 L48 56 L16 56 Z" fill="#8e8e96"/>
                <path d="M19 54 L45 54 L52 64 L12 64 Z" fill="#1b1b1e"/>
                <path d="M25 54 L32 62 L39 54 Z" fill="#f4f4f5"/>
                <rect x="29" y="45" width="6" height="9" rx="2" fill="#e8ddd6"/>
                <ellipse cx="32" cy="34" rx="14" ry="15" fill="#f3eae4"/>
                <path d="M18 32 C18 19 24 13 32 13 C41 13 46 20 46 33 C41 27 36 26 32 29 C27 24 22 26 19 31 Z" fill="#d4d4d8"/>
                <path d="M35 12 C37 6 42 5 44 6 C41 8 40 11 39 13 Z" fill="#d4d4d8"/>
                <ellipse cx="27" cy="36" rx="2.2" ry="2.8" fill="#18181b"/><circle cx="27.8" cy="34.8" r=".8" fill="#fff"/>
                <ellipse cx="37" cy="36" rx="2.2" ry="2.8" fill="#18181b"/><circle cx="37.8" cy="34.8" r=".8" fill="#fff"/>
                <path d="M30 42 Q32 43.6 34 42" stroke="#7a7a80" stroke-width="1.2" fill="none" stroke-linecap="round"/>
                <polygon points="45,20 46,23 49,23 46.6,25 47.6,28 45,26.2 42.4,28 43.4,25 41,23 44,23" fill="#fafafa"/>
              </svg></span>
            </div>
            <h3>Ask about your document</h3>
            <p>Upload a policy, scheme, handbook, or guide PDF on the left.<br/>Answers use only document evidence — never guesswork.</p>
            <div class="suggestions" aria-label="Example questions">
              <button type="button" class="sug-chip" onclick="useSuggestion(this.textContent)">Who is eligible?</button>
              <button type="button" class="sug-chip" onclick="useSuggestion(this.textContent)">What documents are required?</button>
              <button type="button" class="sug-chip" onclick="useSuggestion(this.textContent)">What benefits or support are provided?</button>
              <button type="button" class="sug-chip" onclick="useSuggestion(this.textContent)">Are there any deadlines or fees?</button>
            </div>
          </div>
        </div>
        <div class="composer">
          <div class="composer-row">
            <textarea id="question" class="input" placeholder="Ask a question (English, हिन्दी, தமிழ், বাংলা...) — follow-ups welcome"></textarea>
            <button id="askBtn" class="btn send" onclick="ask()">
              <span class="btn-inner"><span class="spinner"></span><span id="askBtnText">Send</span></span>
            </button>
          </div>
          <div class="hint">Follow-ups &amp; Indic languages supported · Press <kbd>Ctrl</kbd> + <kbd>Enter</kbd> to send.</div>
        </div>
      </section>
    </div>

    <footer class="footer">
      <span>ChatMuse · Open-source for public good · <a href="https://github.com/s74289335-cmyk/ChatMuse" target="_blank" rel="noopener">GitHub</a></span>
      <span>Grounded &amp; verified answers · Verify critical legal, medical, or financial decisions with official sources.</span>
    </footer>
  </div>

  <script>
    const MUSE_FACE = `<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg"> <rect width="64" height="64" rx="14" fill="#0b0b0d"/> <path d="M14 38 C13 22 21 11 32 10 C44 9 52 21 50 39 L48 56 L16 56 Z" fill="#8e8e96"/> <path d="M19 54 L45 54 L52 64 L12 64 Z" fill="#1b1b1e"/> <path d="M25 54 L32 62 L39 54 Z" fill="#f4f4f5"/> <rect x="29" y="45" width="6" height="9" rx="2" fill="#e8ddd6"/> <ellipse cx="32" cy="34" rx="14" ry="15" fill="#f3eae4"/> <path d="M18 32 C18 19 24 13 32 13 C41 13 46 20 46 33 C41 27 36 26 32 29 C27 24 22 26 19 31 Z" fill="#d4d4d8"/> <path d="M35 12 C37 6 42 5 44 6 C41 8 40 11 39 13 Z" fill="#d4d4d8"/> <ellipse cx="27" cy="36" rx="2.2" ry="2.8" fill="#18181b"/><circle cx="27.8" cy="34.8" r=".8" fill="#fff"/> <ellipse cx="37" cy="36" rx="2.2" ry="2.8" fill="#18181b"/><circle cx="37.8" cy="34.8" r=".8" fill="#fff"/> <path d="M30 42 Q32 43.6 34 42" stroke="#7a7a80" stroke-width="1.2" fill="none" stroke-linecap="round"/> <polygon points="45,20 46,23 49,23 46.6,25 47.6,28 45,26.2 42.4,28 43.4,25 41,23 44,23" fill="#fafafa"/>              </svg>`;
    const chatLog = document.getElementById('chatLog');
    const questionEl = document.getElementById('question');
    const uploadStatus = document.getElementById('uploadStatus');
    const docBadge = document.getElementById('docBadge');
    const topDot = document.getElementById('topDot');
    const topStatus = document.getElementById('topStatus');
    let chatHistory = [];
    let historyDocId = '';

    function loadOwnerTokens() {
      try { return JSON.parse(localStorage.getItem('chatmuse_owner_tokens') || '{}'); } catch (e) { return {}; }
    }
    function saveOwnerToken(docId, token) {
      if (!token) return;
      try {
        const all = loadOwnerTokens();
        all[docId] = token;
        localStorage.setItem('chatmuse_owner_tokens', JSON.stringify(all));
      } catch (e) {}
    }
    function getOwnerToken(docId) {
      return loadOwnerTokens()[docId] || '';
    }
    function removeOwnerToken(docId) {
      try {
        const all = loadOwnerTokens();
        delete all[docId];
        localStorage.setItem('chatmuse_owner_tokens', JSON.stringify(all));
      } catch (e) {}
    }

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
      if (role === 'user') { avatar.textContent = 'You'; } else { avatar.innerHTML = MUSE_FACE; }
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
      avatar.innerHTML = MUSE_FACE;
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
        const c = document.createElement('span'); c.className='chip ok'; c.textContent='Verified by evidence agent'; sources.appendChild(c);
      } else if (meta.supported === false) {
        const c = document.createElement('span'); c.className='chip warn'; c.textContent='Not supported by document'; sources.appendChild(c);
      }
      if (sources.children.length) bubble.appendChild(sources);

      if (meta.evidence && meta.evidence.length) {
        const details = document.createElement('details');
        details.className = 'evidence';
        const summary = document.createElement('summary');
        summary.textContent = (meta.supported ? 'Show evidence (' : 'Passages checked (') + meta.evidence.length + ')';
        details.appendChild(summary);
        meta.evidence.forEach((item, idx) => {
          const card = document.createElement('div');
          card.className = 'ev-item';
          const head = document.createElement('div');
          head.className = 'ev-head';
          head.textContent = 'Excerpt ' + (idx + 1) + ' · Page ' + item.page;
          const quote = document.createElement('div');
          quote.textContent = item.quote;
          card.appendChild(head);
          card.appendChild(quote);
          details.appendChild(card);
        });
        bubble.appendChild(details);
      }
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
        saveOwnerToken(data.document_id, data.delete_token);
        chatHistory = [];
        historyDocId = data.document_id;
        document.getElementById('metaPages').textContent = data.pages;
        document.getElementById('metaChunks').textContent = data.chunks;
        docBadge.textContent = 'Indexed';
        docBadge.className = 'badge ok';
        topDot.classList.add('ready');
        topStatus.textContent = data.filename;
        const ocrNote = data.ocr_pages ? '\\nOCR applied to ' + data.ocr_pages + ' scanned page(s).' : '';
        setStatus('Document indexed successfully.\\n' + data.filename + ' · ' + data.pages + ' pages · ' + data.chunks + ' chunks' + ocrNote, 'ok');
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
      const turnsToSend = (docId === historyDocId ? chatHistory : []).slice(-4);
      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ document_id: docId, question, history: turnsToSend })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || ('Request failed (' + res.status + ')'));
        pending.innerHTML = escapeHtml(data.answer || 'No answer returned.');
        appendMeta(pending, {supported: data.supported, sources: data.sources, evidence: data.evidence, verification: data.verification});
        historyDocId = docId;
        chatHistory.push({ question, answer: data.answer || '' });
        chatHistory = chatHistory.slice(-6);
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

    function useSuggestion(text) {
      questionEl.value = text;
      questionEl.focus();
    }

    async function deleteCurrentDocument() {
      const idInput = document.getElementById('docid');
      const docId = idInput.value.trim();
      if (!docId) { setStatus('No document loaded to delete.', ''); return; }
      try {
        const headers = { 'X-Document-Token': getOwnerToken(docId) };
        const adminKey = localStorage.getItem('chatmuse_admin_key');
        if (adminKey) headers['X-Admin-Key'] = adminKey;
        const res = await fetch('/documents/' + encodeURIComponent(docId), { method: 'DELETE', headers });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || ('Delete failed (' + res.status + ')'));
        removeOwnerToken(docId);
        chatHistory = [];
        historyDocId = '';
        idInput.value = '';
        document.getElementById('metaPages').textContent = '—';
        document.getElementById('metaChunks').textContent = '—';
        docBadge.textContent = 'No document';
        docBadge.className = 'badge neutral';
        topDot.classList.remove('ready');
        topStatus.textContent = 'No document loaded';
        chatLog.innerHTML = '';
        const fresh = document.createElement('div');
        fresh.className = 'empty';
        fresh.innerHTML = '<h3>Document deleted</h3><p>Uploaded file and vector index were removed from this server. Upload a PDF to continue.</p>';
        chatLog.appendChild(fresh);
        setStatus('Document and index deleted from server.', 'ok');
      } catch (err) {
        setStatus('Delete error: ' + err.message, 'bad');
      }
    }

    questionEl.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); ask(); }
    });
  </script>
</body>
</html>""", headers={"Cache-Control": "no-store"})

@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "llm_configured": bool(settings.groq_api_key or using_local_llm()),
        "llm_backend": "local" if using_local_llm() else "groq",
        "ocr_available": ocr_available(),
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(request: Request, file: UploadFile = File(...)):
    _enforce_rate_limit("upload", request, settings.rate_limit_upload_per_min)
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
    try:
        pages = extract_pdf(path)
        chunks = chunk_pages(pages, settings.chunk_size_words, settings.chunk_overlap_words)
        if not chunks:
            raise HTTPException(422, "No text chunks could be created.")
        vectors = embed_texts([c["text"] for c in chunks])
    except HTTPException:
        Path(path).unlink(missing_ok=True)
        raise
    except Exception as exc:
        Path(path).unlink(missing_ok=True)
        raise HTTPException(
            503,
            "Embedding or processing error. On first run offline MiniLM needs internet once; "
            f"otherwise set EMBEDDING_BACKEND=hashed. Details: {exc}",
        ) from exc

    ocr_pages = sum(1 for p in pages if p.get("ocr"))
    owner_token = secrets.token_urlsafe(24)
    add_chunks(document_id, chunks, vectors)
    DOCUMENTS[document_id] = {
        "filename": Path(file.filename).name,
        "pages": len(pages),
        "chunks": len(chunks),
        "path": path,
        "owner_token": owner_token,
    }
    _save_documents()
    message = "PDF processed and indexed."
    if ocr_pages:
        message += f" Offline OCR extracted text from {ocr_pages} scanned page(s)."
    return UploadResponse(
        document_id=document_id,
        filename=Path(file.filename).name,
        pages=len(pages),
        chunks=len(chunks),
        message=message,
        ocr_pages=ocr_pages,
        delete_token=owner_token,
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest, request: Request):
    _enforce_rate_limit("ask", request, settings.rate_limit_ask_per_min)
    if payload.document_id not in DOCUMENTS:
        raise HTTPException(404, "Document not found on this server. Upload the PDF again.")

    history = [t.model_dump() for t in payload.history[-4:]]
    # Resolves follow-ups and translates non-English questions into a retrieval query only.
    retrieval_q = prepare_retrieval_query(payload.question, history)
    try:
        vector = embed_query(retrieval_q)
    except Exception as exc:
        raise HTTPException(503, f"Embedding model unavailable: {exc}") from exc

    chunks = hybrid_search(
        payload.document_id,
        f"{retrieval_q}\n{payload.question}",
        vector,
        settings.top_k,
    )
    # Pass vector-close chunks and exact keyword (BM25) matches; selector + verifier filter relevance.
    chunks = [
        c for c in chunks
        if c["distance"] <= settings.max_cosine_distance or c.get("lexical")
    ]
    if not chunks:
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
            evidence=[],
        )

    try:
        # For small result sets, pass all retrieved evidence directly (saves an LLM
        # call and avoids dropping relevant sections of a multi-section chunk).
        if len(chunks) > settings.selected_chunk_limit:
            chunks = select_chunks(retrieval_q, chunks, limit=settings.selected_chunk_limit)
        evidence = [
            {"page": c["page"], "chunk_id": c["id"], "quote": c["text"][:1200]}
            for c in chunks[:6]
        ]
        if not chunks:
            return AskResponse(
                answer=NOT_FOUND,
                supported=False,
                verification={"supported": True, "reason": "No retrieved excerpt contains the requested information."},
                sources=[],
                evidence=evidence,
            )
        draft = generate_answer(payload.question, chunks)
        if not draft or NOT_FOUND in draft:
            return AskResponse(
                answer=NOT_FOUND,
                supported=False,
                verification={"supported": True, "reason": "The generator abstained because evidence was insufficient."},
                sources=[],
                evidence=evidence,
            )
        audit = verify_answer(payload.question, draft, chunks)
        if not audit.get("supported", False):
            return AskResponse(answer=NOT_FOUND, supported=False, verification=audit, sources=[], evidence=evidence)
        sources = [{"page": c["page"], "chunk_id": c["id"], "relevance_distance": round(c["distance"], 4)} for c in chunks]
        return AskResponse(answer=draft, supported=True, verification=audit, sources=sources, evidence=evidence)
    except HTTPException:
        raise
    except Exception as exc:
        msg = str(exc)
        if "429" in msg or "rate_limit" in msg.lower():
            raise HTTPException(
                429,
                "LLM rate limit reached. Wait a minute and try again, switch GROQ_MODEL, "
                "or run locally with Ollama (LLM_BASE_URL) for unlimited private queries.",
            ) from exc
        raise HTTPException(502, f"AI processing failed: {msg}") from exc


@app.get("/documents")
def list_documents(request: Request):
    if not _is_admin(request):
        detail = (
            "Admin API key required (send X-Admin-Key header)."
            if settings.admin_api_key
            else "Public document listing is disabled for privacy. Set ADMIN_API_KEY on the server to enable admin listing."
        )
        raise HTTPException(403, detail)
    return [
        {"document_id": key, **{k: v for k, v in value.items() if k not in ("path", "owner_token")}}
        for key, value in DOCUMENTS.items()
    ]


@app.delete("/documents/{document_id}")
def remove_document(document_id: str, request: Request):
    metadata = DOCUMENTS.get(document_id)
    if not metadata:
        raise HTTPException(404, "Document not found.")

    provided_token = request.headers.get("x-document-token", "")
    stored_token = metadata.get("owner_token", "")
    is_owner = bool(provided_token and stored_token) and secrets.compare_digest(provided_token, stored_token)
    is_local_legacy = (
        not stored_token
        and not settings.admin_api_key
        and (request.client.host if request.client else "") in ("127.0.0.1", "::1", "localhost")
    )
    if not (_is_admin(request) or is_owner or is_local_legacy):
        raise HTTPException(
            403,
            "Not authorized to delete this document. Delete it from the browser that uploaded it, "
            "or use the admin API key.",
        )

    DOCUMENTS.pop(document_id, None)
    if metadata.get("path") and os.path.exists(metadata["path"]):
        os.remove(metadata["path"])
    delete_document(document_id)
    _save_documents()
    return {"deleted": True, "document_id": document_id}
