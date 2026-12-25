"""
Long-session processing: one video in, per-swing analysis out, with bounded memory
and resumable progress.

Stage A (inference, the expensive part)
  Decode the video once; run the pose and club models on the same frame batches;
  reuse results for repeated (identical) frames. Raw detections are written to
  `chunks/chunk_NNNNN.npz` every `chunk_frames` frames, and `session.json` records
  progress after each chunk (atomic writes). Only one batch of images is ever in
  memory. If interrupted, a rerun skips inference for frames already on disk, as
  long as the video, model weights and inference settings are unchanged.

Stage B (analysis, CPU)
  Assemble the (small) keypoint arrays, track the whole session (cut-aware), find
  swing windows, and for each window detect events and compute measurements.
  Writes `tracked.npz`, `swings/swing_NNN.npz` and the swing summary in `session.json`.

Logs go to `session.log.jsonl` (one JSON object per line); timings, throughput and
peak memory per stage go to `session.json["perf"]`.

CLI:
  python -m src.session.runner --video V.mp4 --out OUT_DIR \
      --pose_weights data/models/mediapipe/pose_landmarker_full.task \
      --club_weights data/models/YOLO/best.pt [--config cfg.yaml]

A `.task` pose file is MediaPipe Pose Landmarker (the default pose model, HANDOFF §0 step 4);
anything else is a COCO-17 YOLO pose model.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from src.analysis.metrics import compute_metrics, summary as metrics_summary
from src.dataio.keypoints import BODY_SCHEMAS, BodyKpt, CLUB_SCHEMAS, N_BODY, N_CLUB, NATIVE_K, to_canonical
from src.dataio.seq_v2 import PointState, PointTrack, SeqMeta, SwingSeqV2, save_npz
from src.events.swing_events import detect_events
from src.models import registry
from src.models.base import Detection, ModelSpec
from src.session.config import SessionConfig, file_digest
from src.session.segment import find_swings
from src.tracking.tracker import track
from src.video.source import VideoSource

FORMAT = "teebot.session/1"
log = logging.getLogger("teebot.session")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_video(video: str, out_dir: str, cfg: SessionConfig, *, resume: bool = True) -> Dict[str, Any]:
    """Run Stage A (resumable) and Stage B for one video. Returns the session manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    handler = _attach_jsonl(out / "session.log.jsonl")
    perf = _Perf()
    try:
        manifest = _load_or_init_manifest(video, out, cfg, resume)
        if not manifest["progress"]["complete"]:
            _stage_a(video, out, cfg, manifest, perf)
        else:
            log.info("inference already complete; skipping Stage A", extra={"stage": "A"})
        _stage_b(out, cfg, manifest, perf)
        manifest["perf"]["peak_rss_mb"] = perf.peak_rss_mb
        manifest["perf"]["gpu_peak_mb"] = perf.gpu_peak_mb()
        _write_json(out / "session.json", manifest)
        return manifest
    finally:
        if cfg.release_models:
            registry.release_all()
        else:
            registry.empty_gpu_cache()
        logging.getLogger("teebot").removeHandler(handler)
        handler.close()


# ---------------------------------------------------------------------------
# Stage A: decode once, infer, write chunks
# ---------------------------------------------------------------------------

def _stage_a(video: str, out: Path, cfg: SessionConfig, manifest: Dict[str, Any], perf: "_Perf") -> None:
    models = {name: registry.get_model(spec) for name, spec in (("pose", cfg.pose), ("club", cfg.club)) if spec is not None}
    if not models:
        raise ValueError("SessionConfig needs at least one of pose / club models.")
    for m in models.values():
        if hasattr(m, "reset"):
            m.reset()                 # models are cached across videos; drop frame-to-frame state
    chunks_dir = out / "chunks"
    chunks_dir.mkdir(exist_ok=True)
    done = int(manifest["progress"]["frames_done"])
    t0 = time.perf_counter()
    stats = {"frames_decoded": 0, "frames_inferred": 0, "frames_dedup": 0, "frames_skipped_resume": done,
             "decode_s": 0.0, "infer_s": 0.0, "model_resets_at": []}

    chunk = _ChunkBuffer(models)
    batch: List[tuple] = []           # (index, t_ms, image or None if duplicate)
    last_result = _last_result(chunks_dir, manifest, models) if done else None
    prev_thumb = None

    def flush_batch():
        nonlocal last_result
        imgs = [b[2] for b in batch if b[2] is not None]
        results = {}
        if imgs:
            ti = time.perf_counter()
            results = {name: m.predict(imgs) for name, m in models.items()}
            stats["infer_s"] += time.perf_counter() - ti
            stats["frames_inferred"] += len(imgs)
        k = 0
        for idx, t_ms, img in batch:
            if img is None:
                res, dup = last_result, True
            else:
                res, dup = {name: results[name][k] for name in models}, False
                k += 1
            chunk.add(idx, t_ms, res, dup)
            last_result = res
        batch.clear()
        perf.sample()

    with VideoSource(video) as src:
        manifest["video"]["decoded_info"] = src.info.__dict__
        it = iter(src)
        while True:
            td = time.perf_counter()
            f = next(it, None)
            stats["decode_s"] += time.perf_counter() - td
            if f is None:
                break
            stats["frames_decoded"] += 1
            thumb = _thumb(f.image) if (cfg.dedupe or cfg.cut_reset_mean_diff) else None
            diff = None if prev_thumb is None else np.abs(thumb - prev_thumb)
            is_dup = cfg.dedupe and diff is not None and int(diff.max()) <= cfg.dedupe_max_diff
            is_cut = bool(cfg.cut_reset_mean_diff) and diff is not None and float(diff.mean()) > cfg.cut_reset_mean_diff
            prev_thumb = thumb
            if f.index < done:
                continue                                  # already on disk (resume)
            if is_cut:
                if batch:
                    flush_batch()                         # frames before the cut use the old state
                for m in models.values():
                    if hasattr(m, "reset"):
                        m.reset()
                stats["model_resets_at"].append(f.index)
            if is_dup and (batch or last_result is not None):
                stats["frames_dedup"] += 1
                batch.append((f.index, f.t_ms, None))
            else:
                batch.append((f.index, f.t_ms, f.image))
            if len(batch) >= cfg.batch_size or len(chunk) + len(batch) >= cfg.chunk_frames:
                flush_batch()
            if len(chunk) >= cfg.chunk_frames:
                _write_chunk(chunks_dir, chunk, manifest, out)
        if batch:
            flush_batch()
        if len(chunk):
            _write_chunk(chunks_dir, chunk, manifest, out)
        manifest["video"]["decode_stats"] = {"failed_reads": src.n_failed_reads, "timestamp_fallbacks": src.n_timestamp_fallbacks}

    manifest["progress"]["complete"] = True
    secs = time.perf_counter() - t0
    stats.update({"seconds": round(secs, 3), "fps": round(stats["frames_decoded"] / secs, 2) if secs else None,
                  "decode_s": round(stats["decode_s"], 3), "infer_s": round(stats["infer_s"], 3)})
    manifest["perf"]["stage_a"] = stats
    _write_json(out / "session.json", manifest)
    log.info("stage A done", extra={"stage": "A", **stats, "rss_mb": perf.peak_rss_mb})


class _ChunkBuffer:
    def __init__(self, models: Dict[str, Any]):
        self.models = models
        self.reset()

    def reset(self):
        self.idx: List[int] = []
        self.t: List[float] = []
        self.dup: List[bool] = []
        self.res: List[Dict[str, Optional[Detection]]] = []

    def __len__(self):
        return len(self.idx)

    def add(self, idx, t_ms, res, dup):
        self.idx.append(idx)
        self.t.append(t_ms)
        self.dup.append(dup)
        self.res.append(res or {})

    def arrays(self) -> Dict[str, np.ndarray]:
        n = len(self)
        out = {"frame_idx": np.asarray(self.idx, np.int64), "t_ms": np.asarray(self.t, np.float64),
               "dup": np.asarray(self.dup, bool)}
        for name, model in self.models.items():
            k = NATIVE_K[model.spec.schema]
            xy = np.full((n, k, 2), np.nan, np.float32)
            conf = np.full((n, k), np.nan, np.float32)
            box = np.full(n, np.nan, np.float32)
            for i, r in enumerate(self.res):
                det = r.get(name)
                if det is not None:
                    xy[i, :len(det.xy)] = det.xy[:k]
                    conf[i, :len(det.conf)] = det.conf[:k]
                    box[i] = det.box_conf
            out[f"{name}_xy"], out[f"{name}_conf"], out[f"{name}_box"] = xy, conf, box
        return out


def _write_chunk(chunks_dir: Path, chunk: _ChunkBuffer, manifest: Dict[str, Any], out: Path) -> None:
    arr = chunk.arrays()
    first = int(arr["frame_idx"][0])
    name = f"chunk_{first:09d}.npz"
    tmp = chunks_dir / (name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arr)
    os.replace(tmp, chunks_dir / name)
    prog = manifest["progress"]
    if name not in prog["chunks"]:
        prog["chunks"].append(name)
    prog["frames_done"] = int(arr["frame_idx"][-1]) + 1
    _write_json(out / "session.json", manifest)
    log.info("chunk written", extra={"stage": "A", "chunk": name, "frames_done": prog["frames_done"]})
    chunk.reset()


def _last_result(chunks_dir: Path, manifest: Dict[str, Any], models) -> Optional[Dict[str, Optional[Detection]]]:
    """Detections of the last frame already on disk (needed if the first new frame is a duplicate)."""
    with np.load(chunks_dir / manifest["progress"]["chunks"][-1]) as z:
        res = {}
        for name in models:
            xy, conf, box = z[f"{name}_xy"][-1], z[f"{name}_conf"][-1], float(z[f"{name}_box"][-1])
            res[name] = None if not np.isfinite(box) else Detection(xy=xy, conf=conf, box_conf=box)
    return res


def _thumb(image: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.resize(g, (320, 180), interpolation=cv2.INTER_AREA).astype(np.int16)


# ---------------------------------------------------------------------------
# Stage B: track, segment, events, metrics
# ---------------------------------------------------------------------------

def _stage_b(out: Path, cfg: SessionConfig, manifest: Dict[str, Any], perf: "_Perf") -> None:
    t0 = time.perf_counter()
    arr = _assemble(out / "chunks", manifest)
    seq = _raw_seq(arr, manifest, cfg)
    timings = {}

    ts = time.perf_counter()
    tracked = track(seq, cfg.tracker)
    timings["track_s"] = round(time.perf_counter() - ts, 3)
    save_npz(tracked, out / "tracked.npz")
    perf.sample()

    ts = time.perf_counter()
    windows = find_swings(tracked, cfg.segmentation)
    swings_dir = out / "swings"
    swings_dir.mkdir(exist_ok=True)
    for old in swings_dir.glob("swing_*.npz"):
        old.unlink()
    swings, rejected = [], []
    for a, b in windows:
        sub = _window(tracked, a, b)
        ev = detect_events(sub, cfg.events)
        ok, reason = _is_full_swing(sub, ev, cfg.segmentation.min_backswing_s)
        src_range = [int(tracked.frame_idx[a]), int(tracked.frame_idx[b])]
        if not ok:
            rejected.append({"frames": src_range, "reason": reason})
            continue
        met = compute_metrics(sub, ev, cfg=cfg.metrics)
        sub.extra["events"], sub.extra["metrics"] = ev, met
        k = len(swings) + 1
        save_npz(sub, swings_dir / f"swing_{k:03d}.npz")
        swings.append(_swing_summary(k, src_range, sub, ev, met))
        perf.sample()
    timings["swings_s"] = round(time.perf_counter() - ts, 3)

    manifest["swings"] = swings
    manifest["rejected_candidates"] = rejected
    manifest["tracking"] = tracked.extra["tracking"]["stats"]
    secs = time.perf_counter() - t0
    manifest["perf"]["stage_b"] = {"seconds": round(secs, 3), "frames": tracked.n_frames(), **timings,
                                   "swings": len(swings), "rejected_candidates": len(rejected)}
    log.info("stage B done", extra={"stage": "B", **manifest["perf"]["stage_b"], "rss_mb": perf.peak_rss_mb})


def _assemble(chunks_dir: Path, manifest: Dict[str, Any]) -> Dict[str, np.ndarray]:
    parts: Dict[str, List[np.ndarray]] = {}
    for name in manifest["progress"]["chunks"]:
        with np.load(chunks_dir / name) as z:
            for k in z.files:
                parts.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def _raw_seq(arr: Dict[str, np.ndarray], manifest: Dict[str, Any], cfg: SessionConfig) -> SwingSeqV2:
    info = manifest["video"]["decoded_info"]
    n = len(arr["frame_idx"])
    seq = SwingSeqV2(
        meta=SeqMeta(fps=float(info["fps"]), w=int(info["w"]), h=int(info["h"]), src=info["src"], handedness=cfg.handedness,
                     body_source=cfg.pose.schema if cfg.pose else None, club_source=cfg.club.schema if cfg.club else None),
        frame_idx=arr["frame_idx"], t_ms=arr["t_ms"],
        extra={"dup_frames": int(arr["dup"].sum())},
    )
    if cfg.pose is not None:
        xy, conf = to_canonical(arr["pose_xy"], arr["pose_conf"], BODY_SCHEMAS[cfg.pose.schema], N_BODY)
        seq.body = _track_of(xy, conf)
    if cfg.club is not None:
        xy, conf = to_canonical(arr["club_xy"], arr["club_conf"], CLUB_SCHEMAS[cfg.club.schema], N_CLUB)
        seq.club = _track_of(xy, conf)
        seq.club_box_conf = arr["club_box"].astype(np.float32)
    seq.validate()
    assert seq.n_frames() == n
    return seq


def _track_of(xy: np.ndarray, conf: np.ndarray) -> PointTrack:
    present = np.isfinite(xy).all(-1)
    return PointTrack(xy=xy, conf=np.where(present, conf, np.nan).astype(np.float32),
                      state=np.where(present, PointState.MEASURED, PointState.MISSING).astype(np.uint8))


def _window(tracked: SwingSeqV2, a: int, b: int) -> SwingSeqV2:
    sub = tracked.slice(a, b)
    # windows never cross a cut; the session's cut indices do not apply to the slice
    sub.extra.setdefault("tracking", {}).setdefault("stats", {})["cuts"] = []
    return sub


def _is_full_swing(sub: SwingSeqV2, ev: Dict[str, Any], min_backswing_s: float):
    """
    Confirm a candidate window is a full swing, not other downward hand motion
    (e.g. lowering the club after the finish):
      - events found and in order, with a backswing of at least `min_backswing_s`
      - hands above the shoulders at the top
      - hands rise again after impact (follow-through above hip height)
    """
    if not ev.get("available"):
        return False, ev.get("reason", "no events")
    if not ev.get("ordered"):
        return False, "events out of order"
    e = ev["events"]
    if (sub.t_ms[e["top"]["frame"]] - sub.t_ms[e["takeaway"]["frame"]]) / 1000.0 < min_backswing_s:
        return False, "no backswing before the downswing"
    if e["impact"]["frame"] - e["top"]["frame"] < 2:
        return False, "no downswing between top and impact"
    if sub.body is None:
        return True, ""
    xy = sub.body.best_xy()
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hands_y = np.nanmean(xy[:, [BodyKpt.L_WRIST, BodyKpt.R_WRIST], 1], axis=1)
        shoulders_y = np.nanmean(xy[:, [BodyKpt.L_SHOULDER, BodyKpt.R_SHOULDER], 1], axis=1)
        hip_y = np.nanmean(xy[:, [BodyKpt.L_HIP, BodyKpt.R_HIP], 1], axis=1)
    top, imp = e["top"]["frame"], e["impact"]["frame"]
    if np.isfinite(hands_y[top]) and np.isfinite(shoulders_y[top]) and hands_y[top] > shoulders_y[top]:
        return False, "hands never above the shoulders (not a full swing)"
    after = slice(imp + 1, len(hands_y))
    rise = hands_y[after] < hip_y[after]
    if np.isfinite(hands_y[after]).any() and not rise.any():
        return False, "hands do not rise after impact (no follow-through)"
    return True, ""


def _swing_summary(k: int, src_range, sub: SwingSeqV2, ev: Dict[str, Any], met: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "index": k,
        "file": f"swings/swing_{k:03d}.npz",
        "frames": src_range,
        "t_ms": [float(sub.t_ms[0]), float(sub.t_ms[-1])],
        "events": {name: {"frame_idx": e["frame_idx"], "t_ms": e["t_ms"], "confidence": e["confidence"]} for name, e in ev["events"].items()},
        "tempo": ev.get("tempo"),
        "notes": ev.get("notes", []),
        "measurements": metrics_summary(met),
    }


# ---------------------------------------------------------------------------
# Manifest, logging, perf
# ---------------------------------------------------------------------------

def _load_or_init_manifest(video: str, out: Path, cfg: SessionConfig, resume: bool) -> Dict[str, Any]:
    path = out / "session.json"
    video_key, inf_key = file_digest(video), cfg.inference_key()
    if resume and path.exists():
        m = json.loads(path.read_text(encoding="utf-8"))
        if m.get("format") == FORMAT and m["video"]["key"] == video_key and m["inference_key"] == inf_key:
            log.info("resuming", extra={"stage": "init", "frames_done": m["progress"]["frames_done"]})
            m.setdefault("perf", {})
            return m
        log.warning("existing session does not match video/models/settings; starting over", extra={"stage": "init"})
    for old in (out / "chunks").glob("chunk_*.npz") if (out / "chunks").exists() else []:
        old.unlink()
    m = {
        "format": FORMAT,
        "video": {"path": str(video), "key": video_key},
        "inference_key": inf_key,
        "config": json.loads(json.dumps(cfg.to_dict(), default=str)),
        "progress": {"frames_done": 0, "chunks": [], "complete": False},
        "perf": {},
        "swings": [],
    }
    _write_json(path, m)
    return m


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class _JsonLines(logging.Handler):
    _STD = set(vars(logging.makeLogRecord({})))

    def __init__(self, path: Path):
        super().__init__()
        self.f = open(path, "a", encoding="utf-8")

    def emit(self, record: logging.LogRecord) -> None:
        entry = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        entry.update({k: v for k, v in record.__dict__.items() if k not in self._STD and k not in ("message", "asctime")})
        self.f.write(json.dumps(entry, default=_json_default) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()
        super().close()


def _attach_jsonl(path: Path) -> logging.Handler:
    h = _JsonLines(path)
    root = logging.getLogger("teebot")
    root.addHandler(h)
    root.setLevel(logging.INFO)
    return h


class _Perf:
    def __init__(self):
        import psutil

        self.proc = psutil.Process()
        self.peak_rss_mb = 0.0
        self.sample()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass

    def sample(self) -> None:
        self.peak_rss_mb = max(self.peak_rss_mb, round(self.proc.memory_info().rss / 2 ** 20, 1))

    @staticmethod
    def gpu_peak_mb() -> Optional[float]:
        try:
            import torch

            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        except ImportError:
            pass
        return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Process a (long) golf session video into per-swing analysis.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, help="Session output directory")
    ap.add_argument("--config", help="YAML overrides (see src/session/config.py)")
    ap.add_argument("--pose_weights", help="Pose model: a MediaPipe .task file, or COCO-17 YOLO pose weights")
    ap.add_argument("--club_weights", help="Club keypoint model weights (Roboflow v9 schema)")
    ap.add_argument("--device", help="Device for both models, e.g. cpu, cuda:0, auto")
    ap.add_argument("--handedness", choices=["right", "left"])
    ap.add_argument("--no_resume", action="store_true", help="Ignore existing progress and start over")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = SessionConfig.from_yaml(args.config) if args.config else SessionConfig()
    for key, weights, schema in (("pose", args.pose_weights, "coco17"), ("club", args.club_weights, "roboflow_v9")):
        spec = getattr(cfg, key)
        if weights:
            if spec:
                spec = dataclasses.replace(spec, weights=weights)
            elif key == "pose" and weights.endswith(".task"):
                spec = ModelSpec("mediapipe", weights, "mediapipe33", conf=0.5)
            else:
                spec = ModelSpec("yolo", weights, schema)
        if spec is not None and args.device:
            spec = dataclasses.replace(spec, device=args.device)
        setattr(cfg, key, spec)
    if args.handedness:
        cfg.handedness = args.handedness
    m = process_video(args.video, args.out, cfg, resume=not args.no_resume)
    print(json.dumps({"swings": len(m["swings"]), "rejected": len(m.get("rejected_candidates", [])), "perf": m["perf"]}, indent=2))


if __name__ == "__main__":
    main()
