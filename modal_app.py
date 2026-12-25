import uuid
from datetime import date
from pathlib import Path
import tempfile

import modal

app = modal.App("teebot")

job_dict  = modal.Dict.from_name("teebot-jobs", create_if_missing=True)
rate_dict = modal.Dict.from_name("teebot-rate", create_if_missing=True)
result_vol = modal.Volume.from_name("teebot-results", create_if_missing=True)

DAILY_LIMIT = 5
MAX_BYTES   = 50 * 1024 * 1024  # 50 MB — stay under Modal's ~60 MB payload limit

# ── Images ────────────────────────────────────────────────────────────────────

# Pose: MediaPipe Pose Landmarker Full (Apache-2.0), fetched once at build time; runs on CPU.
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
POSE_WEIGHTS = "/app/weights/pose_landmarker_full.task"
# Club: two-stage model (box detector | heatmap keypointer) from the private Volume, never the image.
CLUB_WEIGHTS = "/data/runs/club/v8n_neg/weights/best.pt|/data/runs/club/kpt_atto_v1/best.pt"

data_vol = modal.Volume.from_name("teebot-data")

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(["libgl1", "libglib2.0-0", "libegl1", "libgles2"])   # EGL/GLES: MediaPipe Tasks on Linux
    .pip_install_from_requirements("requirements.txt")
    .run_commands(f"mkdir -p /app/weights && python -c \"import urllib.request; urllib.request.urlretrieve('{POSE_URL}', '{POSE_WEIGHTS}')\"")
    .env({"PYTHONPATH": "/app"})
    .add_local_dir("src", remote_path="/app/src")
)

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(["fastapi", "python-multipart"])
    .add_local_file("web/index.html", remote_path="/app/web/index.html")
)

# ── GPU pipeline function ──────────────────────────────────────────────────────

@app.function(
    image=gpu_image,
    gpu="T4",
    cpu=4.0,
    timeout=600,
    volumes={"/results": result_vol, "/data": data_vol},
)
def analyze_swing(job_id: str, video_bytes: bytes) -> None:
    """Session runner on the upload; the result JSON (keypoints, events, measurements, cues)
    goes to /results/<job_id>.json and the browser draws the overlay on the user's own video."""
    import json

    from src.app.result import analyze_video
    from src.models.base import ModelSpec
    from src.session.config import SessionConfig

    job_dict[job_id] = {"status": "processing"}

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            video_path = tmp / "input.mp4"
            video_path.write_bytes(video_bytes)

            cfg = SessionConfig(
                pose=ModelSpec("mediapipe", POSE_WEIGHTS, "mediapipe33", conf=0.5),
                club=ModelSpec("club_two_stage", CLUB_WEIGHTS, "roboflow_v9", device="cuda:0"),
            )
            result = analyze_video(str(video_path), str(tmp / "session"), cfg)

        Path(f"/results/{job_id}.json").write_text(json.dumps(result, allow_nan=False))
        result_vol.commit()
        job_dict[job_id] = {"status": "done", "swings": len(result["swings"])}

    except Exception as exc:
        job_dict[job_id] = {"status": "error", "error": str(exc)}


# ── Web endpoint ───────────────────────────────────────────────────────────────

@app.function(
    image=web_image,
    volumes={"/results": result_vol},
)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, File, HTTPException, Request, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse

    api = FastAPI()

    INDEX_HTML = Path("/app/web/index.html").read_text()

    def _client_ip(request: Request) -> str:
        fwd = request.headers.get("x-forwarded-for")
        return fwd.split(",")[0].strip() if fwd else request.client.host

    def _allow_request(ip: str) -> bool:
        key   = f"{ip}:{date.today().isoformat()}"
        count = rate_dict.get(key, 0)
        if count >= DAILY_LIMIT:
            return False
        rate_dict[key] = count + 1
        return True

    @api.get("/", response_class=HTMLResponse)
    async def index():
        return INDEX_HTML

    @api.post("/analyze")
    async def analyze(request: Request, file: UploadFile = File(...)):
        ip = _client_ip(request)
        if not _allow_request(ip):
            raise HTTPException(429, detail=f"Daily limit of {DAILY_LIMIT} analyses reached. Try again tomorrow.")

        video_bytes = await file.read()
        if len(video_bytes) > MAX_BYTES:
            raise HTTPException(413, detail=f"Video exceeds {MAX_BYTES // (1024 * 1024)} MB limit.")

        job_id = str(uuid.uuid4())
        job_dict[job_id] = {"status": "queued"}
        analyze_swing.spawn(job_id, video_bytes)
        return {"job_id": job_id}

    @api.get("/status/{job_id}")
    async def status(job_id: str):
        job = job_dict.get(job_id)
        if job is None:
            raise HTTPException(404, detail="Job not found.")
        return job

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
