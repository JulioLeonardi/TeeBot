"""
Streaming video decoding.

One place that turns a video file into (index, timestamp, image) frames:
- Output length is the number of frames actually decoded, never the
  container's CAP_PROP_FRAME_COUNT estimate (which can be wrong for phone video).
- Timestamps come from the decoder (CAP_PROP_POS_MSEC), so variable-frame-rate
  video gets correct times. Falls back to index / fps when the decoder gives
  nothing usable.
- A failed read before the expected end is retried a few times, so one bad
  packet does not silently truncate a long session.
- Frames are yielded one at a time; nothing holds the whole video in memory.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, List

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoInfo:
    src: str
    fps: float
    w: int
    h: int
    n_frames_header: int  # container estimate; informational only


@dataclass(frozen=True)
class Frame:
    index: int      # 0-based count of successfully decoded frames
    t_ms: float     # presentation time in milliseconds
    image: np.ndarray


class VideoSource:
    """
    Iterate decoded frames of a video file. Use as a context manager so the
    capture is always released:

        with VideoSource(path) as src:
            for frame in src:
                ...
    """

    def __init__(
        self,
        path: str,
        *,
        max_consecutive_failures: int = 5,
        capture_factory: Callable[[str], "cv2.VideoCapture"] = cv2.VideoCapture,
    ) -> None:
        self.path = str(path)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self._cap = capture_factory(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.path}")

        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            log.warning("Video %s reports no valid fps; assuming 30.", self.path)
            fps = 30.0
        self.info = VideoInfo(
            src=self.path,
            fps=fps,
            w=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            h=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            n_frames_header=int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        )
        self.n_decoded = 0
        self.n_failed_reads = 0
        self.n_timestamp_fallbacks = 0

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __iter__(self) -> Iterator[Frame]:
        if self._cap is None:
            raise RuntimeError("VideoSource already released.")
        frame_ms = 1000.0 / self.info.fps
        prev_t = -math.inf
        failures = 0

        while True:
            ok, image = self._cap.read()
            if not ok or image is None or image.size == 0:
                # Past the expected end this is just EOF. Before it, retry a
                # few times in case a single packet was corrupt.
                if self.n_decoded >= self.info.n_frames_header or failures >= self.max_consecutive_failures:
                    break
                failures += 1
                continue
            # Failures only count once a later read succeeds; trailing ones were just EOF.
            self.n_failed_reads += failures
            failures = 0

            t = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
            if not math.isfinite(t) or t <= prev_t:
                # Decoder gave no usable timestamp; keep times monotonic.
                t = 0.0 if prev_t == -math.inf else prev_t + frame_ms
                self.n_timestamp_fallbacks += 1
            prev_t = t

            yield Frame(index=self.n_decoded, t_ms=t, image=image)
            self.n_decoded += 1

        if self.n_failed_reads:
            log.warning("%s: %d failed reads skipped.", self.path, self.n_failed_reads)
        if self.n_decoded != self.info.n_frames_header:
            log.info(
                "%s: decoded %d frames, header said %d.",
                self.path, self.n_decoded, self.info.n_frames_header,
            )


def iter_batches(frames: Iterable[Frame], size: int) -> Iterator[List[Frame]]:
    """Group frames into lists of at most `size` (for batched inference)."""
    batch: List[Frame] = []
    for f in frames:
        batch.append(f)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch
