from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d

from takediff.models import AlignmentPoint


def compute_alignment(
    old_features: np.ndarray,
    old_times: np.ndarray,
    new_features: np.ndarray,
    new_times: np.ndarray,
) -> list[AlignmentPoint]:
    if old_features.shape[1] == 0 or new_features.shape[1] == 0:
        return [AlignmentPoint(old_time=0.0, new_time=0.0)]
    similarity = np.clip(old_features.T @ new_features, -1.0, 1.0)
    best_old_for_new = np.argmax(similarity, axis=0).astype(np.int32)
    best_old_for_new = smooth_monotonic_indices(best_old_for_new, old_features.shape[1] - 1)
    points = [AlignmentPoint(old_time=0.0, new_time=0.0)]
    last_old_index = -1
    for new_index, old_index in enumerate(best_old_for_new):
        if old_index == last_old_index:
            continue
        points.append(
            AlignmentPoint(
                old_time=float(old_times[int(old_index)]),
                new_time=float(new_times[int(new_index)]),
            )
        )
        last_old_index = int(old_index)
    points.append(
        AlignmentPoint(
            old_time=float(old_times[-1]),
            new_time=float(new_times[-1]),
        )
    )
    points = sanitize_alignment_points(points)
    return points


def smooth_monotonic_indices(indices: np.ndarray, max_index: int) -> np.ndarray:
    if indices.size == 0:
        return indices
    padded = np.pad(indices, (2, 2), mode="edge")
    smoothed = np.empty_like(indices)
    for idx in range(indices.size):
        smoothed[idx] = int(np.median(padded[idx : idx + 5]))
    smoothed = np.maximum.accumulate(smoothed)
    return np.clip(smoothed, 0, max_index)


def sanitize_alignment_points(points: list[AlignmentPoint]) -> list[AlignmentPoint]:
    deduped: list[AlignmentPoint] = []
    for point in points:
        if deduped and point.old_time == deduped[-1].old_time and point.new_time == deduped[-1].new_time:
            continue
        if deduped and (point.old_time <= deduped[-1].old_time or point.new_time <= deduped[-1].new_time):
            continue
        deduped.append(point)
    if len(deduped) == 1:
        deduped.append(
            AlignmentPoint(
                old_time=deduped[0].old_time + 1e-3,
                new_time=deduped[0].new_time + 1e-3,
            )
        )
    return deduped


def build_time_mapper(points: list[AlignmentPoint]) -> tuple[interp1d, interp1d]:
    old_times = np.array([point.old_time for point in points], dtype=np.float32)
    new_times = np.array([point.new_time for point in points], dtype=np.float32)
    old_from_new = interp1d(
        new_times,
        old_times,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        assume_sorted=True,
    )
    new_from_old = interp1d(
        old_times,
        new_times,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        assume_sorted=True,
    )
    return old_from_new, new_from_old


def estimate_alignment_instability(points: list[AlignmentPoint], query_times: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.zeros_like(query_times, dtype=np.float32)
    old_times = np.array([point.old_time for point in points], dtype=np.float32)
    new_times = np.array([point.new_time for point in points], dtype=np.float32)
    slopes = np.diff(old_times) / np.maximum(np.diff(new_times), 1e-4)
    slope_times = (new_times[:-1] + new_times[1:]) / 2.0
    if slopes.size < 2:
        return np.zeros_like(query_times, dtype=np.float32)
    slope_change = np.abs(np.diff(slopes, prepend=slopes[0]))
    interpolator = interp1d(
        slope_times,
        slope_change,
        kind="nearest",
        bounds_error=False,
        fill_value=float(slope_change[-1]),
        assume_sorted=True,
    )
    return np.asarray(interpolator(query_times), dtype=np.float32)


def compute_alignment_slopes(points: list[AlignmentPoint]) -> tuple[np.ndarray, np.ndarray]:
    if len(points) < 2:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    old_times = np.array([point.old_time for point in points], dtype=np.float32)
    new_times = np.array([point.new_time for point in points], dtype=np.float32)
    delta_new = np.diff(new_times)
    safe_delta_new = np.maximum(delta_new, 1e-4)
    slopes = np.diff(old_times) / safe_delta_new
    slope_times = (new_times[:-1] + new_times[1:]) / 2.0
    return slope_times.astype(np.float32), slopes.astype(np.float32)
