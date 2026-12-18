"""
Train a club keypoint model on Modal (Phase 4), then evaluate it with scripts/eval_club.py.

Reads the leakage-free split from the private Volume `teebot-data`
(/data/annotated_frames/<split>, made by scripts/make_club_split.py). Writes the Ultralytics
run plus eval_test.json / eval_valid.json to /data/runs/club/<name>/ on the Volume, and a
copy of the eval results locally to data/outputs/club_train/<name>.json.

Default = the recipe of the current best.pt (read from its train_args): YOLOv8n-pose,
Ultralytics defaults, 250 epochs, patience 100, imgsz 640, batch 16, seed 0. Only the
data changes, so this is the clean A/B baseline for Phase 4.

    modal run --detach modal_train.py --name v8n_baseline
    modal run modal_train.py --name smoke --epochs 1
    modal run --detach modal_train.py --name v11s --model yolo11s-pose.pt --gpu L4
"""

import json
from pathlib import Path

import modal

app = modal.App("teebot-train")
data_vol = modal.Volume.from_name("teebot-data")

NEGATIVE_VIDEO = "/data/negative_videos/Cut nature trail.mp4"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(["libgl1", "libglib2.0-0"])
    .pip_install_from_requirements("requirements.txt")
    .env({"PYTHONPATH": "/app"})
    .add_local_dir("src", remote_path="/app/src")
    .add_local_dir("scripts", remote_path="/app/scripts")
)


@app.function(image=image, gpu="T4", cpu=8.0, memory=16384, timeout=6 * 3600, volumes={"/data": data_vol})
def train(name: str, model: str, split: str, epochs: int, patience: int, imgsz: int, batch: int, seed: int) -> dict:
    import shutil
    import subprocess
    import sys

    from ultralytics import YOLO

    run_dir = Path("/data/runs/club") / name
    if run_dir.exists():
        raise ValueError(f"{run_dir} already exists; pick another --name")

    # Work on a local copy: faster than the Volume, and Ultralytics' label caches stay off it.
    work = Path("/tmp/dataset")
    shutil.copytree(f"/data/annotated_frames/{split}", work)

    yolo = YOLO(model)
    yolo.train(data=str(work / "data.yaml"), epochs=epochs, patience=patience, imgsz=imgsz, batch=batch,
               seed=seed, device=0, workers=8, project="/tmp/runs", name=name, exist_ok=True)
    shutil.copytree(yolo.trainer.save_dir, run_dir)
    data_vol.commit()

    results = {"name": name, "model": model, "split": split, "epochs": epochs, "patience": patience,
               "imgsz": imgsz, "batch": batch, "seed": seed}
    for s in ("test", "valid"):
        out = run_dir / f"eval_{s}.json"
        cmd = [sys.executable, "/app/scripts/eval_club.py", "--weights", str(run_dir / "weights" / "best.pt"),
               "--split_dir", str(work), "--split", s, "--videos", "/data/swing_videos",
               "--device", "cuda:0", "--imgsz", str(imgsz), "--out", str(out)]
        if s == "test":
            cmd += ["--negatives", NEGATIVE_VIDEO]
        subprocess.run(cmd, check=True)
        results[f"eval_{s}"] = json.loads(out.read_text())
    data_vol.commit()
    return results


@app.local_entrypoint()
def main(name: str, model: str = "yolov8n-pose.pt", split: str = "club_split_v1", epochs: int = 250,
         patience: int = 100, imgsz: int = 640, batch: int = 16, seed: int = 0, gpu: str = "T4"):
    r = train.with_options(gpu=gpu).remote(name, model, split, epochs, patience, imgsz, batch, seed)
    local = Path("data/outputs/club_train")
    local.mkdir(parents=True, exist_ok=True)
    (local / f"{name}.json").write_text(json.dumps(r, indent=2))
    for s in ("test", "valid"):
        o = r[f"eval_{s}"]["overall"]
        print(f"{name} {s}: det {o['detection_rate']:.3f} PCK@0.1shaft {o['all']['pck_shaft']['0.1']:.3f} "
              f"PCK@20px {o['all']['pck_px']['20']:.3f} median {o['all']['median_err_px']}")
    print("negatives:", r["eval_test"].get("negatives"))
