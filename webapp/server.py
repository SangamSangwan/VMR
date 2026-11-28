"""
seek — Video Moment Retrieval localhost web app
Run from e:\\vmr root:  python webapp/server.py
"""
import json, os, subprocess, sys, threading, time, uuid
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                          # checkpoint paths are relative to ROOT

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from src.pipeline import MomentRetrievalPipeline, resolve_default_checkpoints, resolve_reranker_ckpt

# ---------------------------------------------------------------------------
# Directory setup
# ---------------------------------------------------------------------------
BASE       = Path(__file__).parent
UPLOAD_DIR = BASE / "uploads"
CLIPS_DIR  = BASE / "clips"
LOG_FILE   = BASE / "activity_log.jsonl"
for d in [UPLOAD_DIR, CLIPS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="seek")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

_pipe: MomentRetrievalPipeline | None = None
_pipe_lock = threading.Lock()
jobs: dict = {}
_log_lock  = threading.Lock()


# ---------------------------------------------------------------------------
# Logging / heartbeat (auto-save every 5 min)
# ---------------------------------------------------------------------------
def _log(event: dict):
    event["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _log_lock, open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def _heartbeat():
    running = sum(1 for j in jobs.values() if j.get("status") == "running")
    done    = sum(1 for j in jobs.values() if j.get("status") == "done")
    _log({"type": "heartbeat", "total_jobs": len(jobs),
          "running": running, "done": done})
    t = threading.Timer(300, _heartbeat)
    t.daemon = True
    t.start()


_hb = threading.Timer(300, _heartbeat)
_hb.daemon = True
_hb.start()
_log({"type": "startup", "cwd": str(ROOT), "ffmpeg": None})   # ffmpeg patched below


# ---------------------------------------------------------------------------
# Pipeline (lazy-loaded on first search)
# ---------------------------------------------------------------------------
def _get_pipe() -> MomentRetrievalPipeline:
    global _pipe
    if _pipe is None:
        with _pipe_lock:
            if _pipe is None:
                ckpt, detr = resolve_default_checkpoints()
                rr = resolve_reranker_ckpt()
                _pipe = MomentRetrievalPipeline(
                    grounding_ckpt=ckpt,
                    detr_ckpt=detr,
                    stage1_adapter_ckpt="auto",
                    reranker_ckpt=rr or "auto",
                    rerank_weight=0.3,
                    window_sec=7.5,
                )
                _log({"type": "pipeline_loaded", "ckpt": str(ckpt), "reranker": str(rr)})
    return _pipe


# ---------------------------------------------------------------------------
# ffmpeg check
# ---------------------------------------------------------------------------
def _has_ffmpeg() -> bool:
    try:
        r = subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


HAS_FFMPEG = _has_ffmpeg()
# patch startup log
_log({"type": "ffmpeg_check", "available": HAS_FFMPEG})


def _cut_clip(src: Path, start: float, end: float, out: Path) -> bool:
    if not HAS_FFMPEG:
        return False
    try:
        r = subprocess.run([
            "ffmpeg", "-y",
            "-ss", str(max(0.0, start - 0.5)),
            "-to", str(end + 0.5),
            "-i", str(src),
            "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "aac",
            "-movflags", "+faststart",
            str(out),
        ], capture_output=True, timeout=300)
        return r.returncode == 0 and out.exists()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fmt_time(secs: float) -> str:
    s = int(secs)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = BASE / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    ext    = Path(file.filename or "video.mp4").suffix or ".mp4"
    vid_id = str(uuid.uuid4())[:8]
    dest   = UPLOAD_DIR / f"{vid_id}{ext}"

    with open(dest, "wb") as f:
        while True:
            chunk = await file.read(1 << 20)   # 1 MB chunks
            if not chunk:
                break
            f.write(chunk)

    size = dest.stat().st_size
    _log({"type": "upload", "id": vid_id, "name": file.filename, "size": size})
    return {"video_id": vid_id, "filename": file.filename, "size": size}


@app.post("/api/search")
async def search(video_id: str = Form(...), query: str = Form(...)):
    matches = list(UPLOAD_DIR.glob(f"{video_id}.*"))
    if not matches:
        raise HTTPException(404, "Video not found — please re-upload")

    video_path = matches[0]
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {
        "status":   "running",
        "query":    query,
        "video_id": video_id,
        "created":  time.time(),
        "results":  [],
        "error":    None,
    }
    _log({"type": "search_start", "job": job_id, "video_id": video_id, "query": query})

    def _run():
        try:
            preds   = _get_pipe().run(str(video_path), query, use_grounding=True)
            results = []
            for i, p in enumerate(preds[:8]):
                r = {
                    "rank":      i + 1,
                    "start_sec": round(float(p.start_sec), 2),
                    "end_sec":   round(float(p.end_sec),   2),
                    "start_fmt": _fmt_time(p.start_sec),
                    "end_fmt":   _fmt_time(p.end_sec),
                    "score":     round(float(p.confidence), 4),
                    "clip_url":  None,
                }
                clip_name = f"{job_id}_{i}.mp4"
                clip_path = CLIPS_DIR / clip_name
                if _cut_clip(video_path, p.start_sec, p.end_sec, clip_path):
                    r["clip_url"] = f"/clips/{clip_name}"
                results.append(r)
                _log({"type": "result_cut", "job": job_id, "rank": i + 1,
                      "clip": r["clip_url"]})

            jobs[job_id].update({"status": "done", "results": results,
                                  "elapsed": round(time.time() - jobs[job_id]["created"], 1)})
            _log({"type": "search_done", "job": job_id,
                  "n_results": len(results), "elapsed": jobs[job_id]["elapsed"]})
        except Exception as exc:
            jobs[job_id].update({"status": "error", "error": str(exc)})
            _log({"type": "search_error", "job": job_id, "error": str(exc)})

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
async def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return jobs[job_id]


@app.get("/api/jobs")
async def list_jobs():
    return {"jobs": [{"id": k, **{f: v for f, v in j.items()
                                   if f in ("status","query","created","elapsed")}}
                     for k, j in jobs.items()]}


@app.get("/clips/{clip_name}")
async def serve_clip(clip_name: str):
    # sanitize
    clip_name = Path(clip_name).name
    p = CLIPS_DIR / clip_name
    if not p.exists():
        raise HTTPException(404, "Clip not found")
    return FileResponse(str(p), media_type="video/mp4",
                        headers={"Accept-Ranges": "bytes"})


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n  seek  — Video Moment Retrieval")
    print(f"  open  http://127.0.0.1:8765\n")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
