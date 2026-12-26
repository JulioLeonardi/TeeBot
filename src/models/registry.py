"""
Process-wide model cache: a model is loaded once per ModelSpec and reused across
swings, videos and sessions until `release_all()` (which also frees cached GPU memory).
"""

from __future__ import annotations

import logging
from typing import Callable, Dict

from src.models.base import KeypointModel, ModelSpec

log = logging.getLogger(__name__)

_FACTORIES: Dict[str, Callable[[ModelSpec], KeypointModel]] = {}
_CACHE: Dict[ModelSpec, KeypointModel] = {}


def register_kind(kind: str, factory: Callable[[ModelSpec], KeypointModel]) -> None:
    _FACTORIES[kind] = factory


def get_model(spec: ModelSpec) -> KeypointModel:
    model = _CACHE.get(spec)
    if model is None:
        if spec.kind not in _FACTORIES:
            raise ValueError(f"Unknown model kind {spec.kind!r}; known: {sorted(_FACTORIES)}")
        log.info("Loading model %s (%s)", spec.weights, spec.kind)
        model = _FACTORIES[spec.kind](spec)
        _CACHE[spec] = model
    return model


def loaded() -> int:
    return len(_CACHE)


def release_all() -> None:
    for m in _CACHE.values():
        m.close()
    _CACHE.clear()
    empty_gpu_cache()


def empty_gpu_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _yolo_factory(spec: ModelSpec) -> KeypointModel:
    from src.models.yolo import YoloKeypointModel

    return YoloKeypointModel(spec)


def _mediapipe_factory(spec: ModelSpec) -> KeypointModel:
    from src.models.mediapipe_pose import MediaPipePoseModel

    return MediaPipePoseModel(spec)


def _two_stage_factory(spec: ModelSpec) -> KeypointModel:
    from src.models.two_stage import TwoStageClubModel

    return TwoStageClubModel(spec)


register_kind("yolo", _yolo_factory)   # legacy, needs requirements-legacy.txt (src/models/yolo.py)
register_kind("mediapipe", _mediapipe_factory)
register_kind("club_two_stage", _two_stage_factory)
