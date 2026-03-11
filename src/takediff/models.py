from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class Segment:
    old_start: float | None
    old_end: float | None
    new_start: float
    new_end: float
    label: str
    score: float
    confidence: float
    reason: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class AlignmentPoint:
    old_time: float
    new_time: float

    def to_dict(self) -> dict:
        return asdict(self)
