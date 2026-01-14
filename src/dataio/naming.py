"""
Consistent naming conventions for outputs (seq jsons, overlays, reports).

Keeps the repo clean and avoids random ad-hoc paths sprinkled everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class OutputLayout:
    root: Path
    seq_dir: Path
    overlays_dir: Path
    reports_dir: Path
    tables_dir: Path
    models_dir: Path

    @staticmethod
    def under(root: str | Path) -> "OutputLayout":
        root = Path(root)
        return OutputLayout(
            root=root,
            seq_dir=root / "interim" / "seq",
            overlays_dir=root / "outputs" / "overlays",
            reports_dir=root / "outputs" / "reports",
            tables_dir=root / "outputs" / "tables",
            models_dir=root / "models",
        )

    def ensure(self) -> "OutputLayout":
        for p in (self.seq_dir, self.overlays_dir, self.reports_dir, self.tables_dir, self.models_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self


def seq_path(layout: OutputLayout, video_path: str | Path, swing_id: int = 1) -> Path:
    vp = Path(video_path)
    return layout.seq_dir / f"{vp.stem}_swing{swing_id}_seq.json"


def overlay_path(layout: OutputLayout, video_path: str | Path, swing_id: int = 1) -> Path:
    vp = Path(video_path)
    return layout.overlays_dir / f"{vp.stem}_swing{swing_id}_overlay.mp4"


def report_path(layout: OutputLayout, video_path: str | Path, swing_id: int = 1) -> Path:
    vp = Path(video_path)
    return layout.reports_dir / f"{vp.stem}_swing{swing_id}_report.md"
