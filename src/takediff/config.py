from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(slots=True)
class AnalysisConfig:
    sample_rate: int = 16_000
    frame_length_sec: float = 0.025
    hop_length_sec: float = 0.010
    n_mels: int = 64
    coarse_window_sec: float = 4.0
    coarse_hop_sec: float = 2.0
    decision_hop_sec: float = 0.5
    decision_window_sec: float = 1.0
    smoothing_sec: float = 1.5
    min_segment_duration_sec: float = 0.5
    same_threshold: float = 0.18
    changed_threshold: float = 0.32
    offset_change_threshold_sec: float = 0.20
    offset_large_threshold_sec: float = 1.50

    def validate(self) -> None:
        if self.same_threshold >= self.changed_threshold:
            raise ValueError("same_threshold must be smaller than changed_threshold")
        if self.min_segment_duration_sec <= 0:
            raise ValueError("min_segment_duration_sec must be positive")

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(slots=True)
class AnalysisInputs:
    old_file: Path
    new_file: Path
    out_dir: Path
    evaluate_sample: bool = False
