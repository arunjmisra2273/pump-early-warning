from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from scipy.signal import oaconvolve


def compute_rolling_slope(values: np.ndarray, window: int) -> np.ndarray:
    """Exact causal rolling OLS slope (units per minute) via overlap-add FFT convolution.

    Edge rows (< window - 1) are left-padded with the initial reading so standalone live
    CSV uploads warm up smoothly from 0.0 without noisy 2-point derivative spikes.
    For rows >= window - 1, output matches exact OLS slope on values[t-window+1 : t+1].
    """
    n_rows, n_cols = values.shape
    t = np.arange(window, dtype=np.float64)
    w = t - 0.5 * (window - 1)
    denom = float(np.sum(w * w))
    # Reversed kernel aligns w[-1] (positive) with newest observation values[t]
    kernel = w[::-1] / denom

    pad = np.repeat(values[0:1, :], window - 1, axis=0)
    padded = np.vstack([pad, values])

    slopes = np.empty((n_rows, n_cols), dtype=np.float64)
    for j in range(n_cols):
        slopes[:, j] = oaconvolve(padded[:, j], kernel, mode="valid")
    return slopes


def build_rolling_features(
    imputed_df: pd.DataFrame,
    sensor_cols: list[str],
    windows: list[int] | tuple[int, ...] = (15, 60, 360),
    trim_prefix: int = 0,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Compute causal rolling (mean, std, slope, range) across all sensors and windows.

    Returns:
        X: float32 array of shape (len(imputed_df) - trim_prefix, len(sensor_cols) * len(windows) * 4)
        feature_names: ordered list of "<sensor>__w<window>__<stat>"
        feature_sensor_idx: int32 array mapping each feature column to its index in sensor_cols
    """
    df_num = imputed_df[sensor_cols].astype(np.float64)
    raw_vals = df_num.to_numpy(dtype=np.float64, copy=False)

    blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    feature_sensor_idx: list[int] = []
    n_sensors = len(sensor_cols)

    for w in windows:
        roll = df_num.rolling(window=w, min_periods=1)
        mean_arr = roll.mean().to_numpy(dtype=np.float64)
        std_arr = roll.std(ddof=0).to_numpy(dtype=np.float64)
        range_arr = (roll.max() - roll.min()).to_numpy(dtype=np.float64)
        slope_arr = compute_rolling_slope(raw_vals, window=w)

        for stat_name, arr in (
            ("mean", mean_arr),
            ("std", std_arr),
            ("slope", slope_arr),
            ("range", range_arr),
        ):
            sliced = arr[trim_prefix:] if trim_prefix > 0 else arr
            blocks.append(sliced.astype(np.float32))
            for s_idx, col in enumerate(sensor_cols):
                feature_names.append(f"{col}__w{w}__{stat_name}")
                feature_sensor_idx.append(s_idx)

    X = np.hstack(blocks).astype(np.float32, copy=False)
    return X, feature_names, np.asarray(feature_sensor_idx, dtype=np.int32)


def iter_sequence_batches(
    scaled_raw: np.ndarray,
    window_len: int = 60,
    batch_size: int = 512,
    trim_prefix: int = 0,
    channel_first: bool = True,
) -> Iterator[np.ndarray]:
    """Memory-safe causal sliding-window generator for 1D-CNN inference (FastAPI & Eval).

    If trim_prefix >= window_len - 1, every yielded window uses real historical rows.
    If trim_prefix == 0 (standalone CSV upload), rows < window_len - 1 are left-padded
    with the first reading so output aligns 1-to-1 with every input timestamp.
    """
    n_total, n_sensors = scaled_raw.shape
    if trim_prefix >= window_len - 1:
        # We only need window_len - 1 rows before the target start
        start_offset = trim_prefix - (window_len - 1)
        source = scaled_raw[start_offset:]
        n_targets = n_total - trim_prefix
    else:
        pad_needed = (window_len - 1) - trim_prefix
        pad = np.repeat(scaled_raw[0:1, :], pad_needed, axis=0)
        source = np.vstack([pad, scaled_raw])
        n_targets = n_total - trim_prefix

    # Zero-copy view of shape (n_targets, window_len, n_sensors)
    windows = np.lib.stride_tricks.sliding_window_view(source, window_shape=window_len, axis=0)
    # sliding_window_view places window axis last -> shape (n_targets, n_sensors, window_len)
    for start in range(0, n_targets, batch_size):
        chunk = windows[start : start + batch_size]
        if channel_first:
            yield np.ascontiguousarray(chunk, dtype=np.float32)  # (B, C, L)
        else:
            yield np.ascontiguousarray(np.transpose(chunk, (0, 2, 1)), dtype=np.float32)  # (B, L, C)