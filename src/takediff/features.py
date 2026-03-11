from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.signal import stft
from scipy.io import wavfile


def load_wav_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    sample_rate, samples = wavfile.read(wav_path)
    original_dtype = samples.dtype
    samples = samples.astype(np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if original_dtype.kind in {"i", "u"}:
        samples /= max(abs(np.iinfo(original_dtype).min), np.iinfo(original_dtype).max)
    peak = np.max(np.abs(samples)) or 1.0
    return (samples / peak).astype(np.float32), int(sample_rate)


def compute_log_mel(
    samples: np.ndarray,
    sample_rate: int,
    frame_length_sec: float,
    hop_length_sec: float,
    n_mels: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_fft = max(256, int(round(sample_rate * frame_length_sec)))
    hop_length = int(round(sample_rate * hop_length_sec))
    _, frame_times, spectrum = stft(
        samples,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        nfft=n_fft,
        padded=True,
        boundary="zeros",
    )
    power = np.abs(spectrum).astype(np.float32) ** 2
    mel_filterbank = build_mel_filterbank(sample_rate, n_fft, n_mels)
    mel = mel_filterbank @ power
    log_mel = 10.0 * np.log10(mel + 1e-10)
    log_mel = (log_mel - log_mel.mean(axis=1, keepdims=True)) / (
        log_mel.std(axis=1, keepdims=True) + 1e-6
    )
    return log_mel.astype(np.float32), frame_times.astype(np.float32)


def build_mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1, dtype=np.float32)
    mel_min = hz_to_mel(0.0)
    mel_max = hz_to_mel(sample_rate / 2.0)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float32)
    hz_points = mel_to_hz(mel_points)
    filters = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for index in range(n_mels):
        left = hz_points[index]
        center = hz_points[index + 1]
        right = hz_points[index + 2]
        left_slope = (freqs - left) / max(center - left, 1e-6)
        right_slope = (right - freqs) / max(right - center, 1e-6)
        filters[index] = np.maximum(0.0, np.minimum(left_slope, right_slope))
    filters /= np.maximum(filters.sum(axis=1, keepdims=True), 1e-6)
    return filters


def hz_to_mel(value: float | np.ndarray) -> float | np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(value) / 700.0)


def mel_to_hz(value: float | np.ndarray) -> float | np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(value) / 2595.0) - 1.0)


def aggregate_features(
    features: np.ndarray,
    frame_times: np.ndarray,
    window_sec: float,
    hop_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    if frame_times.size == 0:
        return np.empty((features.shape[0], 0), dtype=np.float32), np.empty(0, dtype=np.float32)
    duration = float(frame_times[-1])
    centers = np.arange(0.0, duration + hop_sec, hop_sec, dtype=np.float32)
    aggregated = np.zeros((features.shape[0], centers.size), dtype=np.float32)
    half_window = window_sec / 2.0
    for index, center in enumerate(centers):
        start = center - half_window
        end = center + half_window
        mask = (frame_times >= start) & (frame_times <= end)
        if not np.any(mask):
            nearest = int(np.clip(np.searchsorted(frame_times, center), 0, frame_times.size - 1))
            aggregated[:, index] = features[:, nearest]
        else:
            aggregated[:, index] = features[:, mask].mean(axis=1)
    norms = np.linalg.norm(aggregated, axis=0, keepdims=True)
    aggregated /= np.maximum(norms, 1e-6)
    return aggregated, centers


def moving_average(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return values.copy()
    kernel = np.ones(width, dtype=np.float32) / float(width)
    return np.convolve(values, kernel, mode="same")


def seconds_to_frames(seconds: float, hop_sec: float) -> int:
    return max(1, int(math.ceil(seconds / hop_sec)))
