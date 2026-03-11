from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from takediff.models import Segment


@dataclass(slots=True)
class FrameDecision:
    new_time: float
    old_time: float | None
    score: float
    confidence: float
    label: str
    reason: list[str]


def label_frames(
    query_times: np.ndarray,
    mapped_old_times: np.ndarray,
    scores: np.ndarray,
    instability: np.ndarray,
    same_threshold: float,
    changed_threshold: float,
) -> list[FrameDecision]:
    decisions: list[FrameDecision] = []
    for new_time, old_time, score, unstable in zip(
        query_times, mapped_old_times, scores, instability, strict=False
    ):
        reasons: list[str] = []
        if unstable >= 0.35:
            label = "uncertain"
            reasons.append("alignment_uncertain")
        elif score <= same_threshold:
            label = "same"
            reasons.append("low_feature_distance")
        elif score >= changed_threshold:
            label = "changed"
            reasons.append("high_feature_distance")
        else:
            label = "uncertain"
            reasons.append("distance_uncertain")
        confidence = float(max(0.0, min(1.0, abs(score - (same_threshold + changed_threshold) / 2.0) * 3.0)))
        decisions.append(
            FrameDecision(
                new_time=float(new_time),
                old_time=float(old_time),
                score=float(score),
                confidence=confidence,
                label=label,
                reason=reasons,
            )
        )
    return decisions


def decisions_to_segments(decisions: list[FrameDecision], hop_sec: float, min_duration_sec: float) -> list[Segment]:
    if not decisions:
        return []
    segments: list[Segment] = []
    start = 0
    for index in range(1, len(decisions) + 1):
        boundary = index == len(decisions) or decisions[index].label != decisions[start].label
        if not boundary:
            continue
        block = decisions[start:index]
        segment = Segment(
            old_start=block[0].old_time,
            old_end=(block[-1].old_time + hop_sec) if block[-1].old_time is not None else None,
            new_start=block[0].new_time,
            new_end=block[-1].new_time + hop_sec,
            label=block[0].label,
            score=float(np.mean([item.score for item in block])),
            confidence=float(np.mean([item.confidence for item in block])),
            reason=sorted({reason for item in block for reason in item.reason}),
        )
        segments.append(segment)
        start = index
    return merge_short_segments(segments, min_duration_sec)


def merge_short_segments(segments: list[Segment], min_duration_sec: float) -> list[Segment]:
    if not segments:
        return []
    merged: list[Segment] = [segments[0]]
    for segment in segments[1:]:
        last = merged[-1]
        duration = last.new_end - last.new_start
        if duration < min_duration_sec and last.label == segment.label:
            last.new_end = segment.new_end
            last.old_end = segment.old_end
            last.score = float((last.score + segment.score) / 2.0)
            last.confidence = float((last.confidence + segment.confidence) / 2.0)
            last.reason = sorted(set(last.reason + segment.reason))
            continue
        if duration < min_duration_sec:
            last.new_end = segment.new_end
            last.old_end = segment.old_end
            last.label = segment.label
            last.score = float((last.score + segment.score) / 2.0)
            last.confidence = float((last.confidence + segment.confidence) / 2.0)
            last.reason = sorted(set(last.reason + segment.reason))
            continue
        merged.append(segment)
    return merged
