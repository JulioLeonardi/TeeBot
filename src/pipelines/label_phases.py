"""
Pipeline: add phase labels to an existing SwingSeq (post-capture).

This keeps the extractor slim: extract first, then phase-label later if desired.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from io.schema import read_swingseq_json, write_swingseq_json
from detect.phases import detect_phases, phase_bounds, PhaseConfig


def label_phases_in_seq(
    *,
    seq_json_path: str | Path,
    out_seq_json_path: Optional[str | Path] = None,
    cfg: Optional[PhaseConfig] = None,
) -> Path:
    seq_json_path = Path(seq_json_path)
    out_path = Path(out_seq_json_path) if out_seq_json_path else seq_json_path

    seq = read_swingseq_json(seq_json_path, strict=True)
    phases = detect_phases(seq, cfg=cfg)
    seq.phase = phases

    # optional: store bounds for convenience/provenance (derived anyway)
    extra = dict(seq.extra or {})
    extra["phase_bounds"] = {k: [int(v[0]), int(v[1])] for k, v in phase_bounds(phases).items()}
    extra["phase_detector_version"] = "v0_minimal_club"
    seq.extra = extra

    return write_swingseq_json(seq, out_path)
