"""
Benchmark the session runner on a long synthetic video (no weights / GPU needed).

Uses the stand-in model from tests/synthetic_session.py, so it measures the
pipeline itself (decode, dedupe, chunking, tracking, segmentation, events,
metrics), not model inference cost.

  python scripts/bench_session.py --minutes 60 --out <dir>             # one long session
  python scripts/bench_session.py --minutes 5 --runs 10 --out <dir>    # repeated runs: memory must stay flat
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import registry  # noqa: E402
from src.session.config import SessionConfig  # noqa: E402
from src.session.runner import process_video  # noqa: E402
from tests.synthetic_session import SyntheticSwingModel, specs, write_video  # noqa: E402


class RssSampler:
    def __init__(self, every_s: float = 0.1):
        self.proc, self.every, self.peak, self._stop = psutil.Process(), every_s, 0, threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.every)

    def __enter__(self):
        self.peak = self.proc.memory_info().rss
        self.t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.t.join()


def mb(x: float) -> float:
    return round(x / 2 ** 20, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    registry.register_kind("synthetic", lambda spec: SyntheticSwingModel(spec, fps=args.fps))
    pose, club = specs()
    cfg = SessionConfig(pose=pose, club=club)

    video = out / f"synthetic_{args.minutes:g}min.mp4"
    n = int(args.minutes * 60 * args.fps)
    if not video.exists():
        t = time.perf_counter()
        write_video(str(video), n, fps=args.fps)
        print(f"wrote {video} ({n} frames) in {time.perf_counter() - t:.1f}s")

    proc = psutil.Process()
    results = []
    for r in range(args.runs):
        rss_before = proc.memory_info().rss
        with RssSampler() as s:
            t = time.perf_counter()
            m = process_video(str(video), str(out / f"run{r}"), cfg, resume=False)
            secs = time.perf_counter() - t
        res = {
            "run": r, "frames": m["perf"]["stage_a"]["frames_decoded"], "seconds": round(secs, 1),
            "stage_a_s": m["perf"]["stage_a"]["seconds"], "stage_b_s": m["perf"]["stage_b"]["seconds"],
            "track_s": m["perf"]["stage_b"]["track_s"], "swings": len(m["swings"]),
            "rss_before_mb": mb(rss_before), "rss_peak_mb": mb(s.peak), "rss_after_mb": mb(proc.memory_info().rss),
        }
        results.append(res)
        print(json.dumps(res))
    (out / "bench_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
