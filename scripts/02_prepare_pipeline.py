"""
This script:

Runs an automated unit check on compute_rolling_slope against np.polyfit (must agree to < 1e-10).

Verifies zero timestamp overlap and 100% NORMAL status in both causal prefixes.

Fits CausalImputer, RobustFeatureScaler (588 rolling features), and RobustFeatureScaler (49 raw sensors) strictly on clean Train NORMAL.

Caches the Train / Val / Locked Test arrays into data/cache/ for fast Step 3 training across all 4 models.

Exports the locked unseen Test CSV to data/processed/pump_test_unseen.csv and writes a clean audit manifest to reports/pipeline/split_manifest.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pump_engine.config import PipelineConfig
from pump_engine.features import build_rolling_features, compute_rolling_slope
from pump_engine.preprocessing import CausalImputer, RobustFeatureScaler
from pump_engine.splits import (
    build_clean_train_masks,
    extract_breakdown_windows,
    slice_chronological_splits,
)


RAW_CSV = Path("data/raw/sensor.csv")
CACHE_DIR = Path("data/cache")
PROCESSED_DIR = Path("data/processed")
REPORT_DIR = Path("reports/pipeline")


def verify_rolling_slope_math() -> None:
    """Assert vectorized FFT rolling slope matches exact np.polyfit to floating-point precision."""
    rng = np.random.default_rng(42)
    x = rng.normal(loc=50.0, scale=12.0, size=(1200, 4))
    for w in (15, 60, 360):
        got = compute_rolling_slope(x, window=w)
        t = np.arange(w, dtype=np.float64)
        for row in (w - 1, w + 17, 999):
            for col in range(4):
                expected = np.polyfit(t, x[row - w + 1 : row + 1, col], deg=1)[0]
                err = abs(got[row, col] - expected)
                assert err < 1e-10, f"Slope mismatch w={w}, row={row}, col={col}: err={err}"
        assert np.allclose(got[0], 0.0, atol=1e-12), f"Row 0 slope must be 0.0 for w={w}"
    print("[PASS] Vectorized rolling slope verified against np.polyfit (<1e-10 error).")


def main() -> None:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    verify_rolling_slope_math()

    cfg = PipelineConfig()
    df = pd.read_csv(RAW_CSV)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 1. Strict chronological split + 6h causal prefixes
    train_df, val_df, test_df, val_prefix, test_prefix = slice_chronological_splits(df, cfg)

    # Leakage assertions
    assert train_df["timestamp"].max() < val_df["timestamp"].min()
    assert val_df["timestamp"].max() < test_df["timestamp"].min()
    assert (val_prefix["machine_status"] == "NORMAL").all(), "Val 6h prefix contains non-NORMAL rows!"
    assert (test_prefix["machine_status"] == "NORMAL").all(), "Test 6h prefix contains non-NORMAL rows!"
    print("[PASS] Split boundaries strictly monotonic; Val & Test 6h causal prefixes are 100% NORMAL.")

    # Export raw downloadable unseen Test CSV (all 52 sensors + timestamp + status, untouched)
    test_csv_path = PROCESSED_DIR / "pump_test_unseen.csv"
    test_df.to_csv(test_csv_path, index=False)
    print(f"[EXPORT] Locked unseen Test CSV -> {test_csv_path} ({len(test_df):,} rows)")

    # 2. Build clean Train NORMAL masks
    masks = build_clean_train_masks(train_df, cfg)
    es_cut_row = int(masks["es_cut_row"][0])
    es_cut_ts = str(train_df["timestamp"].iloc[es_cut_row])

    # 3. Fit CausalImputer strictly on clean Train NORMAL point rows
    imputer = CausalImputer(sensor_cols=cfg.active_sensors, ffill_limit=cfg.ffill_limit)
    imputer.fit(train_df.loc[masks["clean_point"]])

    train_imp = imputer.transform(train_df)
    val_with_prefix_imp = imputer.transform(pd.concat([val_prefix, val_df], ignore_index=True))
    test_with_prefix_imp = imputer.transform(pd.concat([test_prefix, test_df], ignore_index=True))

    # 4. Build 588 rolling features (Val/Test computed with 360-min causal prefix, then trimmed)
    prefix_len = cfg.max_rolling_window
    X_train_raw_feat, feat_names, feat_sensor_idx = build_rolling_features(
        train_imp, cfg.active_sensors, windows=cfg.rolling_windows, trim_prefix=0
    )
    X_val_raw_feat, _, _ = build_rolling_features(
        val_with_prefix_imp, cfg.active_sensors, windows=cfg.rolling_windows, trim_prefix=prefix_len
    )
    X_test_raw_feat, _, _ = build_rolling_features(
        test_with_prefix_imp, cfg.active_sensors, windows=cfg.rolling_windows, trim_prefix=prefix_len
    )

    # 5. Fit RobustFeatureScalers strictly on clean Train NORMAL
    feat_scaler = RobustFeatureScaler(clip_bound=cfg.clip_bound).fit(
        X_train_raw_feat[masks["clean_rolling"]]
    )
    X_train_feat = feat_scaler.transform(X_train_raw_feat)
    X_val_feat = feat_scaler.transform(X_val_raw_feat)
    X_test_feat = feat_scaler.transform(X_test_raw_feat)

    raw_scaler = RobustFeatureScaler(clip_bound=cfg.clip_bound).fit(
        train_imp.loc[masks["clean_point"]].to_numpy(dtype=np.float64)
    )
    # Keep prefix attached for Val/Test raw sequences so DL-2 gets exact 60-min causal lookback
    S_train = raw_scaler.transform(train_imp.to_numpy(dtype=np.float64))
    S_val_with_prefix = raw_scaler.transform(val_with_prefix_imp.to_numpy(dtype=np.float64))
    S_test_with_prefix = raw_scaler.transform(test_with_prefix_imp.to_numpy(dtype=np.float64))

    # Finite & shape integrity checks
    for name, arr in (
        ("X_train_feat", X_train_feat),
        ("X_val_feat", X_val_feat),
        ("X_test_feat", X_test_feat),
        ("S_train", S_train),
        ("S_val_with_prefix", S_val_with_prefix),
        ("S_test_with_prefix", S_test_with_prefix),
    ):
        assert np.isfinite(arr).all(), f"Non-finite values detected in {name}!"

    assert X_val_feat.shape == (len(val_df), len(feat_names))
    assert X_test_feat.shape == (len(test_df), len(feat_names))
    print(f"[PASS] All feature & sequence matrices finite. Feature dim = {len(feat_names)}.")

    # 6. Save cached arrays & portable JSON preprocessing artifacts
    np.save(CACHE_DIR / "X_train_feat.npy", X_train_feat)
    np.save(CACHE_DIR / "X_val_feat.npy", X_val_feat)
    np.save(CACHE_DIR / "X_test_feat.npy", X_test_feat)
    np.save(CACHE_DIR / "S_train.npy", S_train)
    np.save(CACHE_DIR / "S_val_with_prefix.npy", S_val_with_prefix)
    np.save(CACHE_DIR / "S_test_with_prefix.npy", S_test_with_prefix)
    np.save(CACHE_DIR / "feature_sensor_idx.npy", feat_sensor_idx)
    np.savez(CACHE_DIR / "train_masks.npz", **masks)

    # Save timestamps & status labels per split for evaluation harness
    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        split_df[["timestamp", "machine_status"]].to_parquet(
            CACHE_DIR / f"{split_name}_meta.parquet", index=False
        ) if False else split_df[["timestamp", "machine_status"]].to_csv(
            CACHE_DIR / f"{split_name}_meta.csv", index=False
        )

    preproc_bundle = {
        "config": cfg.model_dump(),
        "feature_names": feat_names,
        "feature_sensor_idx": feat_sensor_idx.tolist(),
        "imputer": imputer.to_dict(),
        "feature_scaler": feat_scaler.to_dict(),
        "raw_scaler": raw_scaler.to_dict(),
    }
    (CACHE_DIR / "preprocessing.json").write_text(json.dumps(preproc_bundle))

    # 7. Save tracked split manifest in reports/pipeline/
    manifest = {
        "config": cfg.model_dump(),
        "feature_count": len(feat_names),
        "raw_sensor_count": len(cfg.active_sensors),
        "scaler_fallbacks": {
            "feature_scaler_std_fallbacks": feat_scaler.fallback_std_count_,
            "feature_scaler_unit_fallbacks": feat_scaler.fallback_unit_count_,
            "raw_scaler_std_fallbacks": raw_scaler.fallback_std_count_,
            "raw_scaler_unit_fallbacks": raw_scaler.fallback_unit_count_,
        },
        "train_clean_counts": {
            "total_rows": int(len(train_df)),
            "clean_point_rows": int(masks["clean_point"].sum()),
            "clean_rolling_rows": int(masks["clean_rolling"].sum()),
            "dl_rolling_fit_rows": int(masks["dl_rolling_fit"].sum()),
            "dl_rolling_es_rows": int(masks["dl_rolling_es"].sum()),
            "clean_seq_rows": int(masks["clean_seq"].sum()),
            "dl_seq_fit_rows": int(masks["dl_seq_fit"].sum()),
            "dl_seq_es_rows": int(masks["dl_seq_es"].sum()),
            "dl_earlystop_cutoff_timestamp": es_cut_ts,
        },
        "splits": {
            "train": {
                "start": str(train_df["timestamp"].iloc[0]),
                "end": str(train_df["timestamp"].iloc[-1]),
                "rows": int(len(train_df)),
                "breakdowns": extract_breakdown_windows(train_df),
            },
            "val": {
                "start": str(val_df["timestamp"].iloc[0]),
                "end": str(val_df["timestamp"].iloc[-1]),
                "rows": int(len(val_df)),
                "breakdowns": extract_breakdown_windows(val_df),
            },
            "test": {
                "start": str(test_df["timestamp"].iloc[0]),
                "end": str(test_df["timestamp"].iloc[-1]),
                "rows": int(len(test_df)),
                "breakdowns": extract_breakdown_windows(test_df),
            },
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (REPORT_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2))

    print("\n=== STEP 2 PIPELINE SUMMARY ===")
    print(f"Elapsed                : {manifest['elapsed_seconds']}s")
    print(f"Train total / clean    : {len(train_df):,} total | {masks['clean_rolling'].sum():,} clean rolling | {masks['clean_seq'].sum():,} clean 60m seq")
    print(f"DL early-stop split    : fit={masks['dl_rolling_fit'].sum():,} | es={masks['dl_rolling_es'].sum():,} (cutoff {es_cut_ts})")
    print(f"Val / Test rows        : val={len(val_df):,} (B4–B5) | test={len(test_df):,} (B6–B7)")
    print(f"Scaler fallbacks (588) : std={feat_scaler.fallback_std_count_}, unit={feat_scaler.fallback_unit_count_}")
    print(f"Scaler fallbacks (49)  : std={raw_scaler.fallback_std_count_}, unit={raw_scaler.fallback_unit_count_}")
    print(f"[SAVED] Cache -> {CACHE_DIR} | Manifest -> {REPORT_DIR / 'split_manifest.json'}")


if __name__ == "__main__":
    main()

# python scripts/02_prepare_pipeline.py