from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from takediff.align import (
    build_time_mapper,
    compute_alignment,
    compute_alignment_slopes,
    estimate_alignment_instability,
)
from takediff.config import AnalysisConfig, AnalysisInputs
from takediff.evaluation import evaluate_changed_coverage
from takediff.features import (
    aggregate_features,
    compute_log_mel,
    load_wav_mono,
    moving_average,
    seconds_to_frames,
)
from takediff.ffmpeg import convert_to_wav, probe_duration
from takediff.report import write_outputs
from takediff.segment import decisions_to_segments, label_frames, refine_changed_regions


def run_analysis(inputs: AnalysisInputs, config: AnalysisConfig) -> dict:
    config.validate()
    inputs.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = inputs.out_dir / "work"
    old_wav = work_dir / "old.wav"
    new_wav = work_dir / "new.wav"
    convert_to_wav(inputs.old_file, old_wav, config.sample_rate)
    convert_to_wav(inputs.new_file, new_wav, config.sample_rate)

    old_duration = probe_duration(inputs.old_file)
    new_duration = probe_duration(inputs.new_file)

    old_samples, sample_rate = load_wav_mono(old_wav)
    new_samples, _ = load_wav_mono(new_wav)
    old_features, old_frame_times = compute_log_mel(
        old_samples,
        sample_rate,
        config.frame_length_sec,
        config.hop_length_sec,
        config.n_mels,
    )
    new_features, new_frame_times = compute_log_mel(
        new_samples,
        sample_rate,
        config.frame_length_sec,
        config.hop_length_sec,
        config.n_mels,
    )

    old_coarse, old_coarse_times = aggregate_features(
        old_features,
        old_frame_times,
        config.coarse_window_sec,
        config.coarse_hop_sec,
    )
    new_coarse, new_coarse_times = aggregate_features(
        new_features,
        new_frame_times,
        config.coarse_window_sec,
        config.coarse_hop_sec,
    )
    alignment_points = compute_alignment(old_coarse, old_coarse_times, new_coarse, new_coarse_times)
    old_from_new, new_from_old = build_time_mapper(alignment_points)

    decision_times = np.arange(0.0, new_duration, config.decision_hop_sec, dtype=np.float32)
    mapped_old_times = np.asarray(old_from_new(decision_times), dtype=np.float32)
    offsets = mapped_old_times - decision_times
    offset_deltas = compute_offset_deltas(offsets, config.decision_hop_sec, config.smoothing_sec)
    score_series = compute_score_series(
        old_features,
        old_frame_times,
        new_features,
        new_frame_times,
        decision_times,
        mapped_old_times,
        config.decision_window_sec,
    )
    score_series = moving_average(
        score_series,
        seconds_to_frames(config.smoothing_sec, config.decision_hop_sec),
    )
    instability = estimate_alignment_instability(alignment_points, decision_times)
    decisions = label_frames(
        decision_times,
        mapped_old_times,
        score_series,
        instability,
        offsets,
        offset_deltas,
        config.same_threshold,
        config.changed_threshold,
        config.offset_change_threshold_sec,
        config.offset_large_threshold_sec,
    )
    decisions = refine_changed_regions(
        decisions,
        hop_sec=config.decision_hop_sec,
        changed_threshold=config.changed_threshold,
        offset_change_threshold_sec=config.offset_change_threshold_sec,
    )
    segments = decisions_to_segments(decisions, config.decision_hop_sec, config.min_segment_duration_sec)
    evaluation = evaluate_changed_coverage(segments, new_from_old) if inputs.evaluate_sample else None
    diagnostics = build_diagnostics(
        alignment_points=alignment_points,
        decision_times=decision_times,
        mapped_old_times=mapped_old_times,
        offsets=offsets,
        offset_deltas=offset_deltas,
        scores=score_series,
        instability=instability,
        config=config,
        old_duration=old_duration,
        new_duration=new_duration,
    )
    summary = build_summary(
        config=config,
        old_duration=old_duration,
        new_duration=new_duration,
        alignment_points=alignment_points,
        segments=segments,
        evaluation=evaluation,
        diagnostics=diagnostics,
    )
    write_outputs(inputs.out_dir, summary, segments, alignment_points, evaluation, diagnostics)
    return {"summary": summary, "evaluation": evaluation}


def compute_score_series(
    old_features: np.ndarray,
    old_times: np.ndarray,
    new_features: np.ndarray,
    new_times: np.ndarray,
    decision_times: np.ndarray,
    mapped_old_times: np.ndarray,
    window_sec: float,
) -> np.ndarray:
    old_interp = build_feature_interpolator(old_features, old_times)
    new_interp = build_feature_interpolator(new_features, new_times)
    scores = np.zeros(decision_times.shape[0], dtype=np.float32)
    sample_offsets = np.linspace(-window_sec / 2.0, window_sec / 2.0, num=5, dtype=np.float32)
    for index, (new_time, old_time) in enumerate(zip(decision_times, mapped_old_times, strict=False)):
        old_window = np.column_stack([old_interp(old_time + offset) for offset in sample_offsets])
        new_window = np.column_stack([new_interp(new_time + offset) for offset in sample_offsets])
        old_vec = old_window.mean(axis=1)
        new_vec = new_window.mean(axis=1)
        similarity = float(np.dot(old_vec, new_vec) / (np.linalg.norm(old_vec) * np.linalg.norm(new_vec) + 1e-6))
        scores[index] = np.clip((1.0 - similarity) / 2.0, 0.0, 1.0)
    return scores


def build_feature_interpolator(features: np.ndarray, times: np.ndarray):
    return interp1d(
        times,
        features,
        kind="linear",
        axis=1,
        bounds_error=False,
        fill_value="extrapolate",
        assume_sorted=True,
    )


def build_summary(
    config: AnalysisConfig,
    old_duration: float,
    new_duration: float,
    alignment_points,
    segments,
    evaluation: dict | None,
    diagnostics: dict,
) -> dict:
    aligned_coverage_ratio = min(1.0, alignment_points[-1].new_time / max(new_duration, 1e-6))
    totals = {"same": 0.0, "changed": 0.0, "uncertain": 0.0}
    for segment in segments:
        totals[segment.label] += segment.new_end - segment.new_start
    summary = {
        "old_duration_sec": old_duration,
        "new_duration_sec": new_duration,
        "aligned_coverage_ratio": aligned_coverage_ratio,
        "same_ratio": totals["same"] / max(new_duration, 1e-6),
        "changed_ratio": totals["changed"] / max(new_duration, 1e-6),
        "uncertain_ratio": totals["uncertain"] / max(new_duration, 1e-6),
        "num_changed_segments": sum(1 for segment in segments if segment.label == "changed"),
        "num_uncertain_segments": sum(1 for segment in segments if segment.label == "uncertain"),
        "parameters": config.to_dict(),
        "diagnostics_summary": diagnostics["summary"],
    }
    if evaluation is not None:
        summary["evaluation"] = evaluation
    return summary


def build_diagnostics(
    alignment_points,
    decision_times: np.ndarray,
    mapped_old_times: np.ndarray,
    offsets: np.ndarray,
    offset_deltas: np.ndarray,
    scores: np.ndarray,
    instability: np.ndarray,
    config: AnalysisConfig,
    old_duration: float,
    new_duration: float,
) -> dict:
    slope_times, slopes = compute_alignment_slopes(alignment_points)
    suspicious_regions = summarize_suspicious_regions(
        decision_times=decision_times,
        scores=scores,
        instability=instability,
        offsets=offsets,
        offset_deltas=offset_deltas,
        config=config,
    )
    return {
        "summary": {
            "alignment_point_count": len(alignment_points),
            "max_abs_offset_sec": float(np.max(np.abs(offsets))) if offsets.size else 0.0,
            "median_abs_offset_sec": float(np.median(np.abs(offsets))) if offsets.size else 0.0,
            "max_abs_offset_delta_sec": float(np.max(np.abs(offset_deltas))) if offset_deltas.size else 0.0,
            "max_score": float(np.max(scores)) if scores.size else 0.0,
            "p95_score": float(np.percentile(scores, 95)) if scores.size else 0.0,
            "max_instability": float(np.max(instability)) if instability.size else 0.0,
            "p95_instability": float(np.percentile(instability, 95)) if instability.size else 0.0,
            "old_duration_sec": old_duration,
            "new_duration_sec": new_duration,
        },
        "alignment_curve": [
            point.to_dict() for point in downsample_alignment_points(alignment_points, max_points=2000)
        ],
        "decision_trace": [
            {
                "new_time": float(new_time),
                "old_time": float(old_time),
                "offset_sec": float(offset),
                "offset_delta_sec": float(offset_delta),
                "score": float(score),
                "instability": float(unstable),
            }
            for new_time, old_time, offset, offset_delta, score, unstable in zip(
                decision_times,
                mapped_old_times,
                offsets,
                offset_deltas,
                scores,
                instability,
                strict=False,
            )
        ],
        "alignment_slopes": [
            {"new_time": float(time), "old_per_new": float(slope)}
            for time, slope in zip(slope_times, slopes, strict=False)
        ],
        "suspicious_regions": suspicious_regions,
    }


def summarize_suspicious_regions(
    decision_times: np.ndarray,
    scores: np.ndarray,
    instability: np.ndarray,
    offsets: np.ndarray,
    offset_deltas: np.ndarray,
    config: AnalysisConfig,
) -> list[dict]:
    flags = (
        (scores >= config.changed_threshold)
        | (instability >= 0.35)
        | (np.abs(offset_deltas) >= config.offset_change_threshold_sec)
        | (
            np.abs(offsets - np.median(offsets if offsets.size else np.array([0.0])))
            >= config.offset_large_threshold_sec
        )
    )
    regions: list[dict] = []
    start: int | None = None
    for index, flagged in enumerate(flags):
        if flagged and start is None:
            start = index
        elif not flagged and start is not None:
            regions.append(build_region(decision_times, scores, instability, offsets, offset_deltas, start, index))
            start = None
    if start is not None:
        regions.append(build_region(decision_times, scores, instability, offsets, offset_deltas, start, len(flags)))
    return sorted(regions, key=lambda item: item["priority"], reverse=True)[:20]


def build_region(
    decision_times: np.ndarray,
    scores: np.ndarray,
    instability: np.ndarray,
    offsets: np.ndarray,
    offset_deltas: np.ndarray,
    start: int,
    end: int,
) -> dict:
    region_slice = slice(start, end)
    region_scores = scores[region_slice]
    region_instability = instability[region_slice]
    region_offsets = offsets[region_slice]
    region_offset_deltas = offset_deltas[region_slice]
    return {
        "new_start": float(decision_times[start]),
        "new_end": float(decision_times[end - 1] + (decision_times[1] - decision_times[0] if decision_times.size > 1 else 0.5)),
        "mean_score": float(np.mean(region_scores)),
        "max_score": float(np.max(region_scores)),
        "mean_instability": float(np.mean(region_instability)),
        "max_instability": float(np.max(region_instability)),
        "mean_offset_sec": float(np.mean(region_offsets)),
        "max_abs_offset_delta_sec": float(np.max(np.abs(region_offset_deltas))),
        "priority": float(np.max(region_scores) + np.max(region_instability) + np.max(np.abs(region_offset_deltas))),
    }


def downsample_alignment_points(alignment_points, max_points: int) -> list:
    if len(alignment_points) <= max_points:
        return alignment_points
    indices = np.linspace(0, len(alignment_points) - 1, num=max_points, dtype=int)
    return [alignment_points[index] for index in indices]


def compute_offset_deltas(offsets: np.ndarray, hop_sec: float, smoothing_sec: float) -> np.ndarray:
    if offsets.size == 0:
        return offsets
    deltas = np.diff(offsets, prepend=offsets[0])
    width = seconds_to_frames(max(hop_sec, smoothing_sec / 2.0), hop_sec)
    return moving_average(np.abs(deltas), width)
