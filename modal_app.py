import subprocess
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

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["libgl1-mesa-glx", "libglib2.0-0", "ffmpeg"])
    .pip_install(
        "torch==2.2.2", "torchvision==0.17.2",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install([
        "numpy<2",
        "ultralytics>=8.0.0",
        "opencv-python-headless>=4.8",
        "pandas>=1.5",
        "scikit-learn>=1.3",
        "joblib>=1.3",
        "pyyaml>=6.0",
        "scipy>=1.10",
    ])
    .env({"PYTHONPATH": "/app"})
    .add_local_dir("src",               remote_path="/app/src")
    .add_local_dir("data/models",       remote_path="/app/data/models")
    .add_local_dir("data/yolov8_club",  remote_path="/app/data/yolov8_club")
    .add_local_dir("data/yolo_pose",    remote_path="/app/data/yolo_pose")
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
    timeout=600,
    volumes={"/results": result_vol},
)
def analyze_swing(job_id: str, video_bytes: bytes) -> None:
    from src.pipelines.extract import extract_swingseq
    from src.detect.swing_segments import SegmentConfig
    from src.dataio.schema import read_swingseq_json
    from src.pipelines.scoring_common import (
        compute_bundle_with_overlay_prep,
        compute_anomaly,
        feedback_panel_lines,
        focus_seq_for_feedback,
        overlay_markers_for_hits,
    )
    from src.rules.engine import apply_rules
    from src.feedback.contract import build_feedback_contract
    from src.overlay.render import render_overlay_from_seq

    job_dict[job_id] = {"status": "processing"}

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            video_path   = tmp / "input.mp4"
            seq_json     = tmp / "swing_seq.json"
            overlay_out  = f"/results/{job_id}.mp4"

            video_path.write_bytes(video_bytes)

            extract_swingseq(
                video_path=video_path,
                out_seq_json=seq_json,
                yolo_weights_path="/app/data/yolov8_club/best.pt",
                pose_weights_path="/app/data/yolo_pose/yolo11m-pose.pt",
                yolo_device="cuda:0",
                pose_device="cuda:0",
                pose_backend="yolo",
                include_pose=True,
                include_club=True,
                do_postprocess=True,
                do_phase_label=True,
                segment=False,
                segment_cfg=SegmentConfig(primary_signal="pose"),
                segment_classifier_model=None,
                segment_classifier_meta=None,
                segment_classifier_threshold=0.5,
            )

            seq, _ = focus_seq_for_feedback(
                read_swingseq_json(seq_json, strict=True), enabled=True
            )

            bundle = compute_bundle_with_overlay_prep(seq)
            feats, indices = bundle.feats, bundle.indices

            anomaly_score, z_expl = compute_anomaly(
                feats,
                model_path="/app/data/models/isoforest_pipeline.joblib",
                meta_path="/app/data/models/isoforest_meta.json",
            )

            hits     = apply_rules([], feats, "any")
            contract = build_feedback_contract(
                seq=seq, feats=feats, hits=hits,
                anomaly_score=anomaly_score, z_expl=z_expl,
                swing_id=job_id,
            )

            extra = dict(seq.extra or {})
            extra["overlay_phase_windows"] = dict(
                contract.phase_assessment.get("windows") or {}
            )
            seq.extra = extra

            raw_out = f"/results/{job_id}_raw.mp4"
            render_overlay_from_seq(
                seq,
                indices=indices,
                overlay_markers=overlay_markers_for_hits(hits),
                out_path=raw_out,
                video_path=str(video_path),
                feedback_lines=feedback_panel_lines(contract),
            )

            # Transcode mp4v → H.264 so browsers can play it
            subprocess.run(
                ["ffmpeg", "-y", "-i", raw_out,
                 "-vcodec", "libx264", "-preset", "fast", "-crf", "23",
                 "-movflags", "+faststart", overlay_out],
                check=True, capture_output=True,
            )
            Path(raw_out).unlink()

            result_vol.commit()

            cues = [
                {
                    "id":               c["id"],
                    "cue":              c["cue"],
                    "severity":         c["severity"],
                    "priority":         c.get("priority", "secondary"),
                    "phase":            c.get("phase"),
                    "evidence_summary": c.get("evidence_summary"),
                }
                for c in contract.final_cues
            ]
            job_dict[job_id] = {"status": "done", "cues": cues}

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
            raise HTTPException(413, detail="Video exceeds 150 MB limit.")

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

    @api.get("/result/{job_id}/video")
    async def get_video(job_id: str):
        job = job_dict.get(job_id)
        if not job or job.get("status") != "done":
            raise HTTPException(404, detail="Result not ready.")

        result_vol.reload()
        video_path = Path(f"/results/{job_id}.mp4")
        if not video_path.exists():
            raise HTTPException(404, detail="Overlay video not found.")

        return FileResponse(str(video_path), media_type="video/mp4")

    return api
