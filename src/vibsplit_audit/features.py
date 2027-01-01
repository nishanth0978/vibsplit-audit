"""Explainable, per-window acceleration and spectrum features."""

from dataclasses import dataclass

import numpy as np

from .data import Run

FEATURES = (
    "rms", "crest_factor", "excess_kurtosis", "dominant_hz", "centroid_hz",
    "power_below_10pct_nyquist", "power_above_30pct_nyquist",
)


@dataclass(frozen=True)
class Windows:
    features: np.ndarray
    labels: np.ndarray
    run_ids: np.ndarray
    starts: np.ndarray

    def take(self, indices: np.ndarray) -> "Windows":
        return Windows(
            self.features[indices], self.labels[indices], self.run_ids[indices],
            self.starts[indices],
        )


def _features(windows: np.ndarray, rate: float) -> np.ndarray:
    """Center windows and reject signals without measurable variation."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        centered = windows - windows.mean(axis=1, keepdims=True)
        peak = np.max(np.abs(centered), axis=1)
        if np.any(peak == 0):
            raise ValueError("constant window")
        normalized = centered / peak[:, None]
        mean_square = np.mean(normalized ** 2, axis=1)
        rms = peak * np.sqrt(mean_square)
        crest = 1 / np.sqrt(mean_square)
        kurtosis = np.mean(normalized ** 4, axis=1) / mean_square ** 2 - 3

        size = windows.shape[1]
        tapered = normalized * np.hanning(size)
        # One-sided energy weights account for the omitted negative frequencies.
        power = np.abs(np.fft.rfft(tapered, axis=1)) ** 2
        power[:, 1:] *= 2
        if size % 2 == 0:
            power[:, -1] /= 2
        power[:, 0] = 0
        frequencies = np.fft.rfftfreq(size, d=1.0 / rate)
        total = power.sum(axis=1)
        if np.any(total == 0):
            raise ValueError("window has no non-DC Hann-tapered spectral energy")
        fractions = power / total[:, None]
        # Bin k has frequency k * rate / size. Compare against 1/20 and
        # 3/20 of rate exactly, so Hz rounding cannot move an edge bin.
        scaled_bins = 20 * np.arange(power.shape[1])
        result = np.column_stack((
            rms, crest, kurtosis, frequencies[power.argmax(axis=1)],
            fractions @ frequencies, fractions[:, scaled_bins < size].sum(axis=1),
            fractions[:, scaled_bins >= 3 * size].sum(axis=1),
        ))
    if not np.isfinite(result).all():
        raise ValueError("feature calculation produced non-finite values")
    return result


def window_runs(runs: list[Run], size: int, hop: int) -> Windows:
    matrices = []
    labels = []
    run_ids = []
    starts = []
    for run in runs:
        views = np.lib.stride_tricks.sliding_window_view(run.samples, size)[::hop]
        # Bound temporary arrays even when the requested window size is large.
        batch = min(256, max(1, 131_072 // size))
        try:
            for start in range(0, len(views), batch):
                matrices.append(_features(views[start:start + batch], run.sample_rate_hz))
        except ValueError as exc:
            raise ValueError(f"run {run.run_id!r}: {exc}") from exc
        labels.extend([run.label] * len(views))
        run_ids.extend([run.run_id] * len(views))
        starts.extend(range(0, len(views) * hop, hop))
    return Windows(np.vstack(matrices), np.array(labels), np.array(run_ids), np.array(starts))
