from __future__ import annotations

from dataclasses import asdict, dataclass

from takediff.models import Segment


SAMPLE_V2_CHANGED_INTERVALS = [
    ("0:32:57", "0:33:03"),
    ("0:38:44", "0:38:49"),
    ("0:55:03", "0:55:15"),
    ("0:55:57", "0:56:06"),
    ("1:51:41", "1:52:23"),
]


def parse_timestamp(value: str) -> float:
    parts = [int(part) for part in value.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds
    hours, minutes, seconds = parts
    return hours * 3600 + minutes * 60 + seconds


@dataclass(slots=True)
class IntervalEvaluation:
    old_start: float
    old_end: float
    projected_new_start: float
    projected_new_end: float
    matched: bool

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_changed_coverage(
    segments: list[Segment],
    projector,
) -> dict:
    changed_segments = [segment for segment in segments if segment.label == "changed"]
    interval_results: list[IntervalEvaluation] = []
    matched_count = 0
    for start_text, end_text in SAMPLE_V2_CHANGED_INTERVALS:
        old_start = parse_timestamp(start_text)
        old_end = parse_timestamp(end_text)
        projected_new_start = float(projector(old_start))
        projected_new_end = float(projector(old_end))
        matched = any(
            overlaps(projected_new_start, projected_new_end, segment.new_start, segment.new_end)
            for segment in changed_segments
        )
        matched_count += int(matched)
        interval_results.append(
            IntervalEvaluation(
                old_start=old_start,
                old_end=old_end,
                projected_new_start=projected_new_start,
                projected_new_end=projected_new_end,
                matched=matched,
            )
        )
    return {
        "required_changed_intervals": [item.to_dict() for item in interval_results],
        "num_required_intervals": len(interval_results),
        "num_matched_intervals": matched_count,
        "all_matched": matched_count == len(interval_results),
    }


def overlaps(start_a: float, end_a: float, start_b: float, end_b: float) -> bool:
    return max(start_a, start_b) < min(end_a, end_b)
