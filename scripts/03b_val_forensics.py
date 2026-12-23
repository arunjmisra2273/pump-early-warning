"""
Why Did All 3 Rolling Models Miss B4? (Check Before Locking)
Before freezing all 4 models for the single-shot Locked Test run, we should run a 5-second Validation-only forensic check (still 100% blind to Test) to answer three concrete questions:

Was B4 a genuine waveform-only fault, or a z >= 1.5 / heavy-tail scale artifact? Our calibration grid imposed a floor of z_alert >= 1.5, and MLP-DAE had a noticeably higher early-stop MSE (5.45 vs. 0.81 for the 1D-CNN), which hints that right-skewed rolling std/range spikes may be stretching p95 - p50 and compressing B4's z-score.

Did the rolling models see B4 inside the final 60 minutes (< 1h before BROKEN)? If they only woke up 20 minutes before failure, that proves a genuine lead-time advantage for the 1D-CNN rather than a calibration bug.

What are DL-2's 4 Validation false-alarm episodes? Checking their timestamps and Top-3 sensors tells us whether they cluster right before the 72h boundary (early degradation starting at ~80–120h) or represent random operational noise.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pump_engine.config import PipelineConfig
from pump_engine.runners import IForestRunner, ONNXFeatureAERunner, ONNXSeqAERunner, PCARunner
from pump_engine.scoring import HealthScoreCalibrator, causal_ema
from pump_engine.splits import extract_breakdown_windows


CACHE_DIR = Path("data/cache")
CANDIDATES_DIR = Path("artifacts/candidates")
VAL_REPORT = Path("reports/validation/val_benchmark.json")


def rolling_min(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=w).min().to_numpy()


def main() -> None:
    preproc = json.loads((CACHE_DIR / "preprocessing.json").read_text())
    cfg = PipelineConfig(**preproc["config"])
    val_bench = json.loads(VAL_REPORT.read_text())
    sensor_names = cfg.active_sensors
    feature_names = preproc["feature_names"]
    feat_sensor_idx = np.load(CACHE_DIR / "feature_sensor_idx.npy")

    X_val = np.load(CACHE_DIR / "X_val_feat.npy")
    S_val_pref = np.load(CACHE_DIR / "S_val_with_prefix.npy")
    val_meta = pd.read_csv(CACHE_DIR / "val_meta.csv")
    events = extract_breakdown_windows(val_meta)
    prefix_len = cfg.max_rolling_window

    runners = {
        "ml1_pca": PCARunner.load(CANDIDATES_DIR / "ml1_pca"),
        "ml2_iforest": IForestRunner.load(CANDIDATES_DIR / "ml2_iforest"),
        "dl1_mlp_dae": ONNXFeatureAERunner.load(CANDIDATES_DIR / "dl1_mlp_dae"),
        "dl2_cnn1d_ae": ONNXSeqAERunner.load(CANDIDATES_DIR / "dl2_cnn1d_ae"),
    }

    print("=== 1. B4 & B5 SIGNAL DIAGNOSTICS (MAX 30m-SUSTAINED z-SCORE BY WINDOW) ===")
    for key, runner in runners.items():
        cal = HealthScoreCalibrator.from_dict(val_bench[key]["calibrator"])
        if runner.input_mode == "rolling_features":
            raw = runner.score_raw(X_val)
        else:
            raw = runner.score_raw(S_val_pref, trim_prefix=prefix_len)
        z = causal_ema(cal.raw_to_z(raw), span=cal.ema_span_min)
        z_sust30 = rolling_min(z, 30)

        print(f"\n[{val_bench[key]['display_name']}] (calibrated z_alert={cal.z_alert_:.2f}, p50={cal.p50_:.3f}, scale={cal.scale_:.3f})")
        for ev in events:
            b = ev["broken_pos"]
            ts_b = ev["broken_timestamp"]
            w_72_1 = slice(max(0, b - 72 * 60), max(0, b - 60) + 1)
            w_1_0 = slice(max(0, b - 60), b + 1)
            peak_72_1 = float(np.nanmax(z[w_72_1]))
            sust30_72_1 = float(np.nanmax(z_sust30[w_72_1]))
            peak_1_0 = float(np.nanmax(z[w_1_0]))
            # Outside horizon & NORMAL 99th percentile for context
            print(
                f"  Event {ev['local_event_id']} ({ts_b}): "
                f"[72h..1h] peak_z={peak_72_1:>7.2f}, max_30m_sustained_z={sust30_72_1:>7.2f} | "
                f"[last 1h] peak_z={peak_1_0:>7.2f}"
            )

        # Print Top-3 sensors at DL-2's B4/B5 catches and FA episodes
        if key == "dl2_cnn1d_ae":
            m = val_bench[key]["val_metrics"]
            print("\n=== 2. DL-2 (1D-CNN AE) VALIDATION ALERT & FALSE-ALARM FORENSICS ===")
            for bd in m["breakdown_details"]:
                pos = bd["first_alert_pos"]
                if pos is not None:
                    top3 = runner.explain_positions(S_val_pref, [pos], sensor_names, trim_prefix=prefix_len)[0]
                    s_str = ", ".join(f"{x['sensor']} ({x['share_pct']}%)" for x in top3)
                    print(
                        f"  CATCH Event {bd['local_event_id']} @ {bd['first_alert_timestamp']} "
                        f"(lead {bd['lead_time_hours']}h) -> Top-3: {s_str}"
                    )
            for i, fa in enumerate(m["false_alarm_episode_windows"], start=1):
                pos = fa["start_pos"]
                # Distance to next breakdown
                next_b = [ev["broken_pos"] - pos for ev in events if ev["broken_pos"] > pos]
                dist_str = f"{next_b[0]/60:.1f}h before next B" if next_b else "after B5"
                top3 = runner.explain_positions(S_val_pref, [pos], sensor_names, trim_prefix=prefix_len)[0]
                s_str = ", ".join(f"{x['sensor']} ({x['share_pct']}%)" for x in top3)
                print(
                    f"  FA #{i} @ {fa['start_ts']} -> {fa['end_ts']} ({fa['duration_min']}m, {dist_str}) "
                    f"-> Top-3: {s_str}"
                )


if __name__ == "__main__":
    main()

# python scripts/03b_val_forensics.py