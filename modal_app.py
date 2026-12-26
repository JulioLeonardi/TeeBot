"""
TeeBot public demo on Modal: an upload page, a GPU analysis function and an hourly cleanup.
Public-demo controls (HANDOFF §9.5) are in src/app/limits.py: daily caps per IP and in total,
clip length / frame / resolution checks, generic error messages and 24 h retention.
"""

import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
import tempfile

import modal

app = modal.App("teebot")

job_dict  = modal.Dict.from_name("teebot-jobs", create_if_missing=True)
rate_dict = modal.Dict.from_name("teebot-rate", create_if_missing=True)
result_vol = modal.Volume.from_name("teebot-results", create_if_missing=True)

GENERIC_ERROR = "Something went wrong while analysing this video. Please try another clip."


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()

# ── Images ────────────────────────────────────────────────────────────────────

# Pose: MediaPipe Pose Landmarker Full (Apache-2.0), fetched once at build time; runs on CPU.
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
POSE_WEIGHTS = "/app/weights/pose_landmarker_full.task"
# Club: two-stage model (box detector | heatmap keypointer) from the private Volume, never the image.
# Stage 1 is torchvision Faster R-CNN (BSD-3 code, scripts/train_club_detector.py), not YOLO.
CLUB_WEIGHTS = "/data/runs/club/frcnn_v2_neg/best.pth|/data/runs/club/kpt_atto_v1/best.pt"
CLUB_CONF = 0.2   # box score threshold, chosen on Swing3 + negatives (HANDOFF §3)
# The app no longer uses Ultralytics (AGPL-3.0), so it is left out of the image; the
# pins stay in requirements.txt, which training and benchmarks still install whole. Read only
# where the image is built: containers import this module too, without requirements.txt.
APP_REQUIREMENTS = [line.strip() for line in Path(__file__).with_name("requirements.txt").read_text().splitlines()
                    if line.strip() and not line.startswith("#") and not line.startswith("ultralytics")
                    ] if modal.is_local() else []

data_vol = modal.Volume.from_name("teebot-data")

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(["libgl1", "libglib2.0-0", "libegl1", "libgles2"])   # EGL/GLES: MediaPipe Tasks on Linux
    .pip_install(APP_REQUIREMENTS)
    .run_commands(f"mkdir -p /app/weights && python -c \"import urllib.request; urllib.request.urlretrieve('{POSE_URL}', '{POSE_WEIGHTS}')\"")
    .env({"PYTHONPATH": "/app"})
    .add_local_dir("src", remote_path="/app/src")
)

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(["fastapi", "python-multipart"])
    .env({"PYTHONPATH": "/app"})
    .add_local_file("web/index.html", remote_path="/app/web/index.html")
    .add_local_dir("src", remote_path="/app/src")      # only src.app.limits is imported here
)

def _add_coaching(result: dict) -> None:
    """swing["coaching"] = {"text", "model"} or None; None makes the page show the cue text.
    Never fails the analysis."""
    import anthropic

    from src.feedback.coaching_text import coaching_text

    client = anthropic.Anthropic(timeout=30.0)
    for swing in result["swings"]:
        try:
            swing["coaching"] = coaching_text(swing, client)
        except Exception:
            traceback.print_exc()
            swing["coaching"] = None


# ── GPU pipeline function ──────────────────────────────────────────────────────

@app.function(
    image=gpu_image,
    gpu="T4",
    cpu=4.0,
    timeout=300,                         # a 30 s clip takes about 1 min; this caps a bad case
    volumes={"/results": result_vol, "/data": data_vol},
    # ANTHROPIC_API_KEY for the coaching text (HANDOFF §9.3); the key never reaches the browser.
    secrets=[modal.Secret.from_name("anthropic-api-key", required_keys=["ANTHROPIC_API_KEY"])],
)
def analyze_swing(job_id: str, video_bytes: bytes) -> None:
    """Session runner on the upload; the result JSON (keypoints, events, measurements, cues)
    goes to /results/<job_id>.json and the browser draws the overlay on the user's own video."""
    import json

    from src.app.limits import InputError, Limits, check_video
    from src.app.result import analyze_video
    from src.models.base import ModelSpec
    from src.session.config import SessionConfig

    created = (job_dict.get(job_id) or {}).get("created", time.time())
    job_dict[job_id] = {"status": "processing", "created": created}

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            video_path = tmp / "input.mp4"
            video_path.write_bytes(video_bytes)
            check_video(str(video_path), Limits())

            cfg = SessionConfig(
                pose=ModelSpec("mediapipe", POSE_WEIGHTS, "mediapipe33", conf=0.5),
                club=ModelSpec("club_two_stage", CLUB_WEIGHTS, "roboflow_v9", device="cuda:0", conf=CLUB_CONF),
            )
            result = analyze_video(str(video_path), str(tmp / "session"), cfg)
        _add_coaching(result)

        Path(f"/results/{job_id}.json").write_text(json.dumps(result, allow_nan=False))
        result_vol.commit()
        job_dict[job_id] = {"status": "done", "swings": len(result["swings"]), "created": created}

    except InputError as exc:                # a problem with the upload: the message is meant for the user
        job_dict[job_id] = {"status": "error", "error": str(exc), "created": created}
    except Exception:                        # anything else: details to the logs only
        traceback.print_exc()
        job_dict[job_id] = {"status": "error", "error": GENERIC_ERROR, "created": created}


# ── Hourly cleanup ─────────────────────────────────────────────────────────────

@app.function(image=web_image, volumes={"/results": result_vol}, schedule=modal.Period(hours=1))
def cleanup() -> None:
    """Delete results and job records older than the retention period, and old daily counters."""
    from src.app.limits import Limits, expired, stale_count_keys

    limits, now = Limits(), time.time()
    result_vol.reload()
    removed = 0
    for f in Path("/results").iterdir():
        if f.is_file() and expired(f.stat().st_mtime, now, limits):
            f.unlink()
            removed += 1
    result_vol.commit()
    old_jobs = [k for k, v in job_dict.items() if expired((v or {}).get("created"), now, limits)]
    for k in old_jobs:
        job_dict.pop(k, None)
    old_counts = stale_count_keys(list(rate_dict.keys()), _today())
    for k in old_counts:
        rate_dict.pop(k, None)
    print(f"cleanup: {removed} results, {len(old_jobs)} jobs, {len(old_counts)} counters")


# ── Web endpoint ───────────────────────────────────────────────────────────────

@app.function(
    image=web_image,
    volumes={"/results": result_vol},
)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, File, HTTPException, Request, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse

    from src.app.limits import Limits, take_quota

    LIMITS = Limits()
    api = FastAPI()

    INDEX_HTML = Path("/app/web/index.html").read_text()

    # Modal passes the caller's real address as the client and drops any X-Forwarded-For header
    # (checked 2026-12-25), so a client can't pick its own IP for the per-IP limit.
    def _client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    @api.get("/", response_class=HTMLResponse)
    async def index():
        return INDEX_HTML

    @api.post("/analyze")
    async def analyze(request: Request, file: UploadFile = File(...)):
        too_big = f"Video exceeds {LIMITS.max_bytes // (1024 * 1024)} MB limit."
        if int(request.headers.get("content-length") or 0) > LIMITS.max_bytes + 1024 * 1024:
            raise HTTPException(413, detail=too_big)
        video_bytes = await file.read(LIMITS.max_bytes + 1)
        if len(video_bytes) > LIMITS.max_bytes:
            raise HTTPException(413, detail=too_big)

        refused = take_quota(rate_dict, _client_ip(request), _today(), LIMITS)
        if refused:
            raise HTTPException(429, detail=refused)

        job_id = str(uuid.uuid4())
        job_dict[job_id] = {"status": "queued", "created": time.time()}
        analyze_swing.spawn(job_id, video_bytes)
        return {"job_id": job_id}

    @api.get("/status/{job_id}")
    async def status(job_id: str):
        job = job_dict.get(job_id)
        if job is None:
            raise HTTPException(404, detail="Job not found. Results are deleted after 24 hours.")
        return {k: job[k] for k in ("status", "error", "swings") if k in job}

    @api.get("/result/{job_id}")
    async def get_result(job_id: str):
        job = job_dict.get(job_id)
        if not job or job.get("status") != "done":
            raise HTTPException(404, detail="Result not ready.")

        result_vol.reload()
        path = Path(f"/results/{job_id}.json")
        if not path.exists():
            raise HTTPException(404, detail="Result not found.")

        return FileResponse(str(path), media_type="application/json")

    return api
