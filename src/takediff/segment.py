from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from takediff.models import Segment


@dataclass(slots=True)
class FrameDecision:
    new_time: float
    old_time: float | None
    score: float
    offset_sec: float
    offset_delta_sec: float
    instability: float
    confidence: float
    label: str
    reason: list[str]


def label_frames(
    query_times: np.ndarray,
    mapped_old_times: np.ndarray,
    scores: np.ndarray,
    instability: np.ndarray,
    offsets: np.ndarray,
    offset_deltas: np.ndarray,
    same_threshold: float,
    changed_threshold: float,
    offset_change_threshold_sec: float,
    offset_large_threshold_sec: float,
) -> list[FrameDecision]:
    decisions: list[FrameDecision] = []
    for new_time, old_time, score, unstable, offset_sec, offset_delta_sec in zip(
        query_times,
        mapped_old_times,
        scores,
        instability,
        offsets,
        offset_deltas,
        strict=False,
    ):
        reasons: list[str] = []
        alignment_shift = abs(offset_delta_sec) >= offset_change_threshold_sec
        large_offset = abs(offset_sec) >= offset_large_threshold_sec
        if alignment_shift and score >= same_threshold:
            label = "changed"
            reasons.extend(
                [
                    "alignment_shift",
                    "high_feature_distance" if score >= changed_threshold else "alignment_supported_change",
                ]
            )
        elif unstable >= 0.35 or (large_offset and score > same_threshold):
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
                offset_sec=float(offset_sec),
                offset_delta_sec=float(offset_delta_sec),
                instability=float(unstable),
                confidence=confidence,
                label=label,
                reason=reasons,
            )
        )
    return decisions


def refine_changed_regions(
    decisions: list[FrameDecision],
    hop_sec: float,
    changed_threshold: float,
    offset_change_threshold_sec: float,
) -> list[FrameDecision]:
    if not decisions:
        return decisions
    peak_indices = find_changed_peak_indices(decisions, changed_threshold, offset_change_threshold_sec)
    if not peak_indices:
        return decisions
    peak_radius = max(1, int(round(1.0 / hop_sec)))
    protected = np.zeros(len(decisions), dtype=bool)
    for peak_index in peak_indices:
        start = max(0, peak_index - peak_radius)
        end = min(len(decisions), peak_index + peak_radius + 1)
        protected[start:end] = True
    refined: list[FrameDecision] = []
    for index, decision in enumerate(decisions):
        if decision.label != "changed":
            refined.append(decision)
            continue
        if protected[index] or decision.score >= changed_threshold + 0.12:
            refined.append(decision)
            continue
        reasons = [reason for reason in decision.reason if reason != "alignment_shift"]
        if "alignment_uncertain" not in reasons:
            reasons.append("alignment_uncertain")
        refined.append(
            FrameDecision(
                new_time=decision.new_time,
                old_time=decision.old_time,
                score=decision.score,
                offset_sec=decision.offset_sec,
                offset_delta_sec=decision.offset_delta_sec,
                instability=decision.instability,
                confidence=decision.confidence,
                label="uncertain",
                reason=sorted(set(reasons)),
            )
        )
    return refined


def find_changed_peak_indices(
    decisions: list[FrameDecision],
    changed_threshold: float,
    offset_change_threshold_sec: float,
) -> list[int]:
    peaks: list[int] = []
    for index, decision in enumerate(decisions):
        if decision.label != "changed":
            continue
        strong_score = decision.score >= changed_threshold + 0.08
        strong_shift = abs(decision.offset_delta_sec) >= offset_change_threshold_sec
        if not (strong_score or strong_shift):
            continue
        left = decisions[index - 1].offset_delta_sec if index > 0 else -np.inf
        right = decisions[index + 1].offset_delta_sec if index + 1 < len(decisions) else -np.inf
        local_peak = decision.offset_delta_sec >= left and decision.offset_delta_sec >= right
        if strong_score or local_peak:
            peaks.append(index)
    return peaks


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
