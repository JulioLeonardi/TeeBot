"""
GPU benchmark of the session runner on Modal (Phase 2.1). Separate from modal_app.py,
so the public web app is untouched. Legacy: it measures the YOLO pose + club models (Ultralytics,
AGPL-3.0, from requirements-legacy.txt), which the web app no longer uses.

Data comes from the private Volume `teebot-data` (the owner uploads it; it is never baked
into an image or committed):

    /data/swing_videos/Swing1.mp4 ... Swing5.mp4
    /data/models/YOLO/best.pt

Each run writes its session directory (session.json with per-stage timings, peak RSS and
GPU peak memory) to /data/bench/<gpu>/<clip>/ on the Volume. A summary is also copied
locally to data/outputs/modal_bench/ (git-ignored).

    modal run modal_bench.py                          # T4, Swing1-5
    modal run modal_bench.py --gpus T4,L4 --clips Swing1,Swing3
"""

import json
from pathlib import Path

import modal

app = modal.App("teebot-bench")
data_vol = modal.Volume.from_name("teebot-data")

POSE_WEIGHTS = "/app/weights/yolo11m-pose.pt"
CLUB_WEIGHTS = "/data/models/YOLO/best.pt"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(["libgl1", "libglib2.0-0"])
    .pip_install_from_requirements("requirements.txt")
    .pip_install_from_requirements("requirements-legacy.txt")   # benchmarks the YOLO pose + club models
    .run_commands("mkdir -p /app/weights && cd /app/weights && python -c \"from ultralytics import YOLO; YOLO('yolo11m-pose.pt')\"")
    .env({"PYTHONPATH": "/app"})
    .add_local_dir("src", remote_path="/app/src")
)


@app.function(image=image, gpu="T4", cpu=4.0, memory=8192, timeout=1800, volumes={"/data": data_vol})
def bench_clip(clip: str, gpu_label: str) -> dict:
    import numpy as np
    import torch

    from src.models import registry
    from src.models.base import ModelSpec
    from src.session.config import SessionConfig
    from src.session.runner import process_video

    cfg = SessionConfig(
        pose=ModelSpec("yolo", POSE_WEIGHTS, "coco17", device="cuda:0"),
        club=ModelSpec("yolo", CLUB_WEIGHTS, "roboflow_v9", device="cuda:0"),
    )
    # Warm up (CUDA context, cuDNN autotune) so the first clip's infer time is comparable.
    blank = np.zeros((720, 1280, 3), np.uint8)
    for spec in (cfg.pose, cfg.club):
        registry.get_model(spec).predict([blank] * cfg.batch_size)

    out = f"/data/bench/{gpu_label}/{clip}"
    m = process_video(f"/data/swing_videos/{clip}.mp4", out, cfg, resume=False)
    data_vol.commit()
    return {
        "clip": clip,
        "gpu": gpu_label,
        "device_name": torch.cuda.get_device_name(0),
        "out": out,
        "perf": m["perf"],
        "swings": m["swings"],
        "rejected_candidates": m.get("rejected_candidates", []),
    }


@app.local_entrypoint()
def main(gpus: str = "T4", clips: str = "Swing1,Swing2,Swing3,Swing4,Swing5"):
    local = Path("data/outputs/modal_bench")
    local.mkdir(parents=True, exist_ok=True)
    calls = [
        bench_clip.with_options(gpu=g).spawn(c, g)
        for g in gpus.split(",")
        for c in clips.split(",")
    ]
    for call in calls:
        r = call.get()
        (local / f"{r['gpu']}_{r['clip']}.json").write_text(json.dumps(r, indent=2, default=str))
        a = r["perf"].get("stage_a", {})
        print(f"{r['gpu']:>5} {r['clip']:<8} {r['device_name']}: "
              f"decode {a.get('decode_s')} s, infer {a.get('infer_s')} s, fps {a.get('fps')}, "
              f"gpu_peak {r['perf'].get('gpu_peak_mb')} MB, swings {len(r['swings'])}")
