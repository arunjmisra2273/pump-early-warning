from __future__ import annotations

import numpy as np
import pandas as pd

from pump_engine.config import PipelineConfig


def extract_breakdown_windows(df: pd.DataFrame) -> list[dict]:
    """Extract BROKEN timestamps and corresponding RECOVERING end indices within a DataFrame."""
    broken_positions = np.where(df["machine_status"].to_numpy() == "BROKEN")[0]
    status_arr = df["machine_status"].to_numpy()
    ts_arr = df["timestamp"].to_numpy()
    events = []

    for i, pos in enumerate(broken_positions, start=1):
        j = int(pos) + 1
        while j < len(df) and status_arr[j] != "NORMAL":
            j += 1
        rec_end = j - 1
        events.append(
            {
                "local_event_id": i,
                "broken_pos": int(pos),
                "broken_timestamp": str(pd.Timestamp(ts_arr[pos])),
                "recovery_end_pos": int(rec_end),
                "recovery_end_timestamp": str(pd.Timestamp(ts_arr[rec_end])),
                "recovery_minutes": int(rec_end - pos),
            }
        )
    return events


def build_clean_train_masks(train_df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, np.ndarray]:
    """Build strictly leak-free masks for fitting scalers, ML models, and DL early-stopping.

    Excludes:
      - All BROKEN and RECOVERING rows
      - Pre-failure buffer (default 24h before each BROKEN timestamp)
      - Post-recovery settling buffer (default 6h after each RECOVERING ends)
      - Initial warm-up rows so every rolling/sequence training sample is 100% full-window clean
    """
    n = len(train_df)
    clean_point = (train_df["machine_status"].to_numpy() == "NORMAL").copy()
    events = extract_breakdown_windows(train_df)

    for ev in events:
        b = ev["broken_pos"]
        r = ev["recovery_end_pos"]
        pre_start = max(0, b - cfg.pre_failure_buffer_min)
        post_end = min(n, r + 1 + cfg.post_recovery_buffer_min)
        clean_point[pre_start:post_end] = False

    # 1. Rolling-feature clean mask: row t is valid iff t >= max_window - 1 and ALL lookback rows
    #    in [t - max_window + 1 .. t] are clean_point (guarantees zero RECOVERING contamination).
    w_roll = cfg.max_rolling_window
    csum = np.concatenate(([0], np.cumsum(clean_point.astype(np.int32))))
    win_sum_roll = csum[w_roll:] - csum[:-w_roll]
    clean_rolling = np.zeros(n, dtype=bool)
    clean_rolling[w_roll - 1 :] = win_sum_roll == w_roll

    # 2. Sequence-window clean mask: row t is valid iff all seq_window_len rows ending at t are clean.
    w_seq = cfg.seq_window_len
    win_sum_seq = csum[w_seq:] - csum[:-w_seq]
    clean_seq = np.zeros(n, dtype=bool)
    clean_seq[w_seq - 1 :] = win_sum_seq == w_seq

    # Chronological DL early-stopping cutoff determined on clean_rolling indices (shared cutoff)
    clean_idx = np.where(clean_rolling)[0]
    split_pos = int(round(len(clean_idx) * (1.0 - cfg.dl_earlystop_frac)))
    es_cut_row = int(clean_idx[split_pos])

    dl_rolling_fit = clean_rolling.copy()
    dl_rolling_fit[es_cut_row:] = False
    dl_rolling_es = clean_rolling.copy()
    dl_rolling_es[:es_cut_row] = False

    dl_seq_fit = clean_seq.copy()
    dl_seq_fit[es_cut_row:] = False
    dl_seq_es = clean_seq.copy()
    dl_seq_es[:es_cut_row] = False

    return {
        "clean_point": clean_point,
        "clean_rolling": clean_rolling,
        "clean_seq": clean_seq,
        "dl_rolling_fit": dl_rolling_fit,
        "dl_rolling_es": dl_rolling_es,
        "dl_seq_fit": dl_seq_fit,
        "dl_seq_es": dl_seq_es,
        "es_cut_row": np.array([es_cut_row], dtype=np.int64),
    }


def slice_chronological_splits(
    df: pd.DataFrame, cfg: PipelineConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Slice raw DataFrame into Train, Val, Locked Test plus causal 6h raw prefixes for Val/Test."""
    t_cut = pd.Timestamp(cfg.train_val_cut)
    v_cut = pd.Timestamp(cfg.val_test_cut)
    prefix_len = cfg.max_rolling_window

    train_df = df[df["timestamp"] < t_cut].reset_index(drop=True)
    val_df = df[(df["timestamp"] >= t_cut) & (df["timestamp"] < v_cut)].reset_index(drop=True)
    test_df = df[df["timestamp"] >= v_cut].reset_index(drop=True)

    # Strictly past 360-minute raw prefix preceding Val and Test
    val_prefix = train_df.iloc[-prefix_len:].reset_index(drop=True)
    test_prefix = val_df.iloc[-prefix_len:].reset_index(drop=True)

    return train_df, val_df, test_df, val_prefix, test_prefix