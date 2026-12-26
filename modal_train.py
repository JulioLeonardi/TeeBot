"""
Train a club keypoint model on Modal (Phase 4), then evaluate it with scripts/eval_club.py.

Reads the leakage-free split from the private Volume `teebot-data`
(/data/annotated_frames/<split>, made by scripts/make_club_split.py). Writes the Ultralytics
run plus eval_test.json / eval_valid.json to /data/runs/club/<name>/ on the Volume, and a
copy of the eval results locally to data/outputs/club_train/<name>.json.

`main` trains with Ultralytics (legacy, AGPL-3.0; the image adds requirements-legacy.txt). It is kept
to reproduce the YOLO runs in HANDOFF §3; the web app's Stage 1 comes from `detector` below.

Default = the recipe of the current best.pt (read from its train_args): YOLOv8n-pose,
Ultralytics defaults, 250 epochs, patience 100, imgsz 640, batch 16, seed 0. Only the
data changes, so this is the clean A/B baseline for Phase 4.

    modal run --detach modal_train.py::main --name v8n_baseline
    modal run modal_train.py::main --name smoke --epochs 1
    modal run --detach modal_train.py::main --name v11s --model yolo11s-pose.pt --gpu L4

Two-stage club model [CADDIE §3.2]:
    # Stage 1, box only (a model name without "-pose" trains a detector on the label boxes)
    modal run --detach modal_train.py::main --name det_v11n_neg --model yolo11n.pt --split club_split_v1_neg
    # Stage 2 heatmap keypointer, then the full two-stage evaluation with that detector
    modal run --detach modal_train.py::heatmap --name kpt_atto_v1 --det-run det_v11n_neg

Stage 1 without Ultralytics (torchvision Faster R-CNN, BSD; HANDOFF §9.4), scored as a two-stage model
with an existing Stage 2 at several detector confidence thresholds:
    modal run --detach modal_train.py::detector --name frcnn_v2_neg --split club_split_v2_neg
    # rescore an existing run at other thresholds (no training)
    modal run modal_train.py::rescore --name frcnn_v2_neg --confs 0.1,0.2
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
    .pip_install_from_requirements("requirements-legacy.txt")   # YOLO runs (main, and --det-run on a YOLO detector)
    .env({"PYTHONPATH": "/app"})
    # Pretrained Stage 2 backbone, fetched once at build time
    .run_commands("python -c \"import timm; timm.create_model('convnextv2_atto.fcmae_ft_in1k', pretrained=True)\"")
    .add_local_dir("src", remote_path="/app/src")
    .add_local_dir("scripts", remote_path="/app/scripts")
)


GPU_FN = dict(image=image, gpu="T4", cpu=8.0, memory=16384, timeout=6 * 3600, volumes={"/data": data_vol})


def _workdir(split: str, boxes_only: bool) -> Path:
    """Local copy of the split (faster than the Volume; Ultralytics' label caches stay off it).
    boxes_only: drop the keypoint columns and kpt_shape so Ultralytics trains a box detector."""
    import shutil

    work = Path("/tmp/dataset")
    shutil.copytree(f"/data/annotated_frames/{split}", work)
    if boxes_only:
        for lab in work.glob("*/labels/*.txt"):
            lab.write_text("".join(" ".join(r.split()[:5]) + "\n" for r in lab.read_text().splitlines() if r.strip()))
        y = work / "data.yaml"
        y.write_text("".join(l + "\n" for l in y.read_text().splitlines() if not l.startswith(("kpt_shape", "flip_idx"))))
    return work


def _eval_club(weights: str, work: Path, run_dir: Path, imgsz: int, kind: str = "yolo",
               conf: float = 0.15, sequential: bool = False, tag: str = "") -> dict:
    import subprocess
    import sys

    res = {}
    for s in ("test", "valid"):
        out = run_dir / f"eval_{s}{tag}.json"
        cmd = [sys.executable, "/app/scripts/eval_club.py", "--kind", kind, "--weights", weights,
               "--split_dir", str(work), "--split", s, "--videos", "/data/swing_videos",
               "--device", "cuda:0", "--imgsz", str(imgsz), "--conf", str(conf), "--out", str(out)]
        if s == "test":
            cmd += ["--negatives", NEGATIVE_VIDEO]
            if sequential:
                cmd += ["--sequential"]
        subprocess.run(cmd, check=True)
        res[f"eval_{s}"] = json.loads(out.read_text())
    return res


def _eval_detector(yolo, work: Path, imgsz: int) -> dict:
    """Stage 1 alone: box precision / recall / mAP on valid and test, false positives on negative footage."""
    res = {}
    for s in ("val", "test"):
        m = yolo.val(data=str(work / "data.yaml"), split=s, imgsz=imgsz, device=0, plots=False)
        res[f"box_{s}"] = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                           "map50": float(m.box.map50), "map50_95": float(m.box.map)}
    n = hits = 0
    for r in yolo.predict(NEGATIVE_VIDEO, stream=True, conf=0.15, imgsz=imgsz, device=0, verbose=False):
        n += 1
        hits += len(r.boxes) > 0
    res["negatives"] = {"video": NEGATIVE_VIDEO, "conf": 0.15, "frames": n, "frames_with_detection": hits,
                        "fp_per_1000": 1000.0 * hits / n if n else None}
    return res


@app.function(**GPU_FN)
def train(name: str, model: str, split: str, epochs: int, patience: int, imgsz: int, batch: int, seed: int) -> dict:
    import shutil

    from ultralytics import YOLO

    run_dir = Path("/data/runs/club") / name
    if run_dir.exists():
        raise ValueError(f"{run_dir} already exists; pick another --name")
    pose = "-pose" in model
    work = _workdir(split, boxes_only=not pose)

    yolo = YOLO(model)
    yolo.train(data=str(work / "data.yaml"), epochs=epochs, patience=patience, imgsz=imgsz, batch=batch,
               seed=seed, device=0, workers=8, project="/tmp/runs", name=name, exist_ok=True)
    shutil.copytree(yolo.trainer.save_dir, run_dir)
    data_vol.commit()

    results = {"name": name, "model": model, "task": "pose" if pose else "detect", "split": split, "epochs": epochs,
               "patience": patience, "imgsz": imgsz, "batch": batch, "seed": seed}
    if pose:
        results.update(_eval_club(str(run_dir / "weights" / "best.pt"), work, run_dir, imgsz))
    else:
        results.update(_eval_detector(YOLO(str(run_dir / "weights" / "best.pt")), work, imgsz))
        (run_dir / "eval_detector.json").write_text(json.dumps(results, indent=2))
    data_vol.commit()
    return results


@app.function(**GPU_FN)
def train_heatmap(name: str, split: str, det_run: str, epochs: int, seed: int, imgsz: int) -> dict:
    import shutil
    import subprocess
    import sys
    import time

    run_dir = Path("/data/runs/club") / name
    if run_dir.exists():
        raise ValueError(f"{run_dir} already exists; pick another --name")
    work = _workdir(split, boxes_only=False)
    tmp = Path("/tmp/heatmap")
    subprocess.run([sys.executable, "/app/scripts/train_club_heatmap.py", "--split_dir", str(work), "--out", str(tmp),
                    "--epochs", str(epochs), "--seed", str(seed), "--workers", "8", "--device", "cuda:0"], check=True)
    shutil.copytree(tmp, run_dir)
    data_vol.commit()
    # The detector is only needed for the final two-stage evaluation, so Stage 1 can train in parallel.
    det = Path("/data/runs/club") / det_run / "weights" / "best.pt"
    for _ in range(360):
        data_vol.reload()
        if det.exists():
            break
        time.sleep(30)
    else:
        raise FileNotFoundError(f"{det}: Stage 1 run not found after 3 h; Stage 2 weights are in {run_dir}")
    results = {"name": name, "split": split, "det_run": det_run, "epochs": epochs, "seed": seed,
               "stage2_history": json.loads((run_dir / "history.json").read_text())}
    results.update(_eval_club(f"{det}|{run_dir / 'best.pt'}", work, run_dir, imgsz, kind="club_two_stage"))
    data_vol.commit()
    return results


@app.function(**GPU_FN)
def train_detector(name: str, split: str, kpt_run: str, epochs: int, seed: int, confs: str) -> dict:
    import shutil
    import subprocess
    import sys

    run_dir = Path("/data/runs/club") / name
    if run_dir.exists():
        raise ValueError(f"{run_dir} already exists; pick another --name")
    work = _workdir(split, boxes_only=False)
    tmp = Path("/tmp/detector")
    subprocess.run([sys.executable, "/app/scripts/train_club_detector.py", "--split_dir", str(work), "--out", str(tmp),
                    "--epochs", str(epochs), "--seed", str(seed), "--workers", "8", "--device", "cuda:0"], check=True)
    shutil.copytree(tmp, run_dir)
    data_vol.commit()
    results = {"name": name, "split": split, "kpt_run": kpt_run, "epochs": epochs, "seed": seed,
               "detector_history": json.loads((run_dir / "history.json").read_text()), "by_conf": {}}
    weights = f"{run_dir / 'best.pth'}|/data/runs/club/{kpt_run}/best.pt"
    for c in (float(x) for x in confs.split(",")):
        results["by_conf"][str(c)] = _eval_club(weights, work, run_dir, 640, kind="club_two_stage", conf=c,
                                                sequential=True, tag=f"_conf{c}")
    (run_dir / "eval_two_stage.json").write_text(json.dumps(results, indent=2))
    data_vol.commit()
    return results


@app.function(**GPU_FN)
def rescore_detector(name: str, split: str, kpt_run: str, confs: str) -> dict:
    run_dir = Path("/data/runs/club") / name
    work = _workdir(split, boxes_only=False)
    weights = f"{run_dir / 'best.pth'}|/data/runs/club/{kpt_run}/best.pt"
    results = {"name": name, "split": split, "kpt_run": kpt_run,
               "detector_history": json.loads((run_dir / "history.json").read_text()), "by_conf": {}}
    for c in (float(x) for x in confs.split(",")):
        results["by_conf"][str(c)] = _eval_club(weights, work, run_dir, 640, kind="club_two_stage", conf=c,
                                                sequential=True, tag=f"_conf{c}")
    data_vol.commit()
    return results


def _save_and_print(name: str, r: dict) -> None:
    local = Path("data/outputs/club_train")
    local.mkdir(parents=True, exist_ok=True)
    (local / f"{name}.json").write_text(json.dumps(r, indent=2))
    if "by_conf" in r:
        local.joinpath(f"{name}.json").write_text(json.dumps(r, indent=2))
        print(f"{name}: best valid", r["detector_history"]["best_valid_ap50"])
        for c, e in r["by_conf"].items():
            t, v = e["eval_test"], e["eval_valid"]["overall"]
            print(f"conf {c}: test det {t['overall']['detection_rate']:.3f} PCK@0.1shaft {t['overall']['all']['pck_shaft']['0.1']:.3f} "
                  f"median {t['overall']['all']['median_err_px']} FP/1000 {t['negatives']['fp_per_1000']:.1f} | "
                  f"valid det {v['detection_rate']:.3f} PCK@0.1shaft {v['all']['pck_shaft']['0.1']:.3f}")
        return
    if "box_test" in r:
        for s in ("box_val", "box_test"):
            print(f"{name} {s}: " + ", ".join(f"{k} {v:.3f}" for k, v in r[s].items()))
    else:
        for s in ("test", "valid"):
            o = r[f"eval_{s}"]["overall"]
            print(f"{name} {s}: det {o['detection_rate']:.3f} PCK@0.1shaft {o['all']['pck_shaft']['0.1']:.3f} "
                  f"PCK@20px {o['all']['pck_px']['20']:.3f} median {o['all']['median_err_px']}")
    print("negatives:", r.get("negatives") or r["eval_test"].get("negatives"))


@app.local_entrypoint()
def main(name: str, model: str = "yolov8n-pose.pt", split: str = "club_split_v1", epochs: int = 250,
         patience: int = 100, imgsz: int = 640, batch: int = 16, seed: int = 0, gpu: str = "T4"):
    _save_and_print(name, train.with_options(gpu=gpu).remote(name, model, split, epochs, patience, imgsz, batch, seed))


@app.local_entrypoint()
def heatmap(name: str, det_run: str, split: str = "club_split_v1", epochs: int = 120, seed: int = 0,
            imgsz: int = 640, gpu: str = "T4"):
    _save_and_print(name, train_heatmap.with_options(gpu=gpu).remote(name, split, det_run, epochs, seed, imgsz))


@app.local_entrypoint()
def detector(name: str, split: str = "club_split_v2_neg", kpt_run: str = "kpt_atto_v1", epochs: int = 40,
             seed: int = 0, confs: str = "0.3,0.5,0.7,0.9", gpu: str = "T4"):
    _save_and_print(name, train_detector.with_options(gpu=gpu).remote(name, split, kpt_run, epochs, seed, confs))


@app.local_entrypoint()
def rescore(name: str, confs: str, split: str = "club_split_v2_neg", kpt_run: str = "kpt_atto_v1", gpu: str = "T4"):
    _save_and_print(f"{name}_rescore", rescore_detector.with_options(gpu=gpu).remote(name, split, kpt_run, confs))
