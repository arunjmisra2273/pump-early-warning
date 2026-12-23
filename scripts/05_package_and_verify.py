"""
This script:

Packages the winning DL-2: 1D-CNN AE into a minimal, self-contained bundle at artifacts/pump_cnn1d_v1/ (~330 KB total—stripped of the unused 588-feature scaler).

Generates the 15 simulated CMMS pump repair & inspection logs (data/processed/sample_pump_repair_logs.csv & .json, also copied into artifacts/pump_cnn1d_v1/demo_data/) grounded in all 7 real breakdowns (B1–B7), actual EDA sensor clusters, and real telemetry anomalies (including the 2018-07-17 all-model upset and sensor_50/sensor_51 telemetry-card outages), with explicit synthetic disclaimers.

Runs an end-to-end zero-PyTorch verification of PumpEarlyWarningEngine.from_local("artifacts/pump_cnn1d_v1") directly on data/processed/pump_test_unseen.csv (both batch replay and live streaming single-window mode) and asserts "torch" not in sys.modules.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from pump_engine import PumpEarlyWarningEngine


CACHE_DIR = Path("data/cache")
CANDIDATE_WIN = Path("artifacts/candidates/dl2_cnn1d_ae")
BENCH_JSON = Path("reports/benchmark/locked_test_results.json")
EDA_JSON = Path("reports/eda/eda_summary.json")
BUNDLE_DIR = Path("artifacts/pump_cnn1d_v1")
PROCESSED_DIR = Path("data/processed")
TEST_CSV = PROCESSED_DIR / "pump_test_unseen.csv"


def build_grounded_cmms_logs() -> list[dict]:
    """Build 15 simulated CMMS maintenance & inspection logs grounded in real dataset events & clusters.

    DISCLAIMER: The Kaggle pump-sensor-data dataset provides anonymized sensor channels without
    official maintenance tickets. These 15 logs are simulated CMMS records anchored to the exact
    historical breakdown timestamps, recovery durations, sensor outages, and anomaly episodes
    observed in EDA and model forensics for demo replay context.
    """
    logs = [
        {
            "log_id": "WO-2018-001",
            "timestamp": "2018-04-12 22:15:00",
            "event_ref": "Breakdown B1 (2018-04-12 21:55)",
            "work_type": "Corrective Breakdown",
            "downtime_hours": 15.73,
            "primary_sensors": "sensor_00, sensor_04, sensor_11",
            "subsystem": "Primary Drive / Suction Stage",
            "symptom_summary": "Unplanned pump trip following sustained drive-end vibration drift and pressure drop.",
            "action_taken": "Isolated unit, replaced worn mechanical shaft seal, realigned coupling, restarted after leak check.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-002",
            "timestamp": "2018-04-18 01:00:00",
            "event_ref": "Breakdown B2 (2018-04-18 00:30)",
            "work_type": "Corrective Breakdown",
            "downtime_hours": 51.83,
            "primary_sensors": "sensor_00, sensor_06, sensor_07, sensor_08, sensor_09",
            "subsystem": "Motor Stator / Bearing Assembly",
            "symptom_summary": "Major trip 4.5 days post-B1; multiple motor/bearing telemetry channels dropped offline during shutdown.",
            "action_taken": "Pulled rotor assembly, replaced inboard & outboard roller bearings, flushed bearing housing oil sump.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-003",
            "timestamp": "2018-05-02 09:30:00",
            "event_ref": "Routine PM (Train Window)",
            "work_type": "Preventive Inspection",
            "downtime_hours": 0.0,
            "primary_sensors": "sensor_14, sensor_16, sensor_17, sensor_25",
            "subsystem": "Cluster-7 Impeller / Casing Array",
            "symptom_summary": "Scheduled 14-day post-bearing-replacement walkdown; operating temperatures and vibration nominal.",
            "action_taken": "Sampled lube oil (clean), verified bolt torque on baseplate, logged baseline readings.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-004",
            "timestamp": "2018-05-19 03:40:00",
            "event_ref": "Breakdown B3 (2018-05-19 03:18)",
            "work_type": "Corrective Breakdown",
            "downtime_hours": 21.87,
            "primary_sensors": "sensor_27, sensor_28, sensor_29, sensor_30",
            "subsystem": "Cluster-6 Hydraulic Discharge / Valve Train",
            "symptom_summary": "Sudden discharge instability and cavitation signature after 29 days of continuous NORMAL run.",
            "action_taken": "Cleared debris from intake strainer, replaced sticking non-return check valve seat, bled discharge header.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-005",
            "timestamp": "2018-05-25 01:05:00",
            "event_ref": "Breakdown B4 (2018-05-25 00:30 — Val Event 1)",
            "work_type": "Corrective Breakdown",
            "downtime_hours": 10.08,
            "primary_sensors": "sensor_47, sensor_38, sensor_11",
            "subsystem": "Cluster-4 Auxiliary Cooling / Seal Flush Loop",
            "symptom_summary": "Localized Cluster-4 drift preceded trip by ~58 hours before sharp final-hour escalation.",
            "action_taken": "Replaced clogged seal-flush heat exchanger cartridge and recalibrated auxiliary pressure regulator.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-006",
            "timestamp": "2018-06-02 20:15:00",
            "event_ref": "Validation Anomaly Alert (2018-06-02 18:54)",
            "work_type": "Condition-Based Inspection",
            "downtime_hours": 0.0,
            "primary_sensors": "sensor_00, sensor_04, sensor_06",
            "subsystem": "Primary Drive / Bearing Monitor",
            "symptom_summary": "51-minute transient Health Score dip triggered condition-based check; pump stayed online.",
            "action_taken": "Observed temporary municipal water demand surge; tightened loose accelerometer cable gland on sensor_04.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-007",
            "timestamp": "2018-06-10 11:00:00",
            "event_ref": "Validation Anomaly Alert (2018-06-10 10:01)",
            "work_type": "Instrumentation Check",
            "downtime_hours": 0.0,
            "primary_sensors": "sensor_09, sensor_08, sensor_11",
            "subsystem": "Motor Thermal / Sensor Bus",
            "symptom_summary": "35-minute isolated spike concentrated on sensor_09 (67.6% attribution share).",
            "action_taken": "Cleaned oxidized RTD junction terminal on sensor_09; readings returned immediately to nominal band.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-008",
            "timestamp": "2018-06-18 14:00:00",
            "event_ref": "Telemetry Outage Audit (sensor_50 / sensor_51)",
            "work_type": "Instrumentation / SCADA Ticket",
            "downtime_hours": 0.0,
            "primary_sensors": "sensor_15, sensor_50, sensor_51",
            "subsystem": "SCADA Remote I/O Module #4",
            "symptom_summary": "sensor_50 and sensor_51 began prolonged NaN telemetry dropouts; sensor_15 remains permanently unpopulated.",
            "action_taken": "Logged defective PLC analog input card for replacement; excluded channels 15/50/51 from automated health scoring.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-009",
            "timestamp": "2018-06-28 22:30:00",
            "event_ref": "Breakdown B5 (2018-06-28 22:00 — Val Event 2)",
            "work_type": "Major Overhaul",
            "downtime_hours": 139.83,
            "primary_sensors": "sensor_11, sensor_00, sensor_04",
            "subsystem": "Full Pump Wet-End & Drive Train",
            "symptom_summary": "Severe multi-subsystem degradation starting >56h prior to trip; required nearly 6-day major overhaul.",
            "action_taken": "Rebuilt impeller wear rings, machined shaft sleeve, replaced mechanical seal & couplings; returned to service 2018-07-04 17:50.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-010",
            "timestamp": "2018-07-05 08:30:00",
            "event_ref": "Post-Overhaul Early Warning (B6 Precursor)",
            "work_type": "Early-Warning Triage",
            "downtime_hours": 0.0,
            "primary_sensors": "sensor_44, sensor_00, sensor_47",
            "subsystem": "Cluster-5 Packing / Auxiliary Drive",
            "symptom_summary": "Early-warning engine flagged persistent elevated residual 71.7h prior to B6 immediately after B5 overhaul restart.",
            "action_taken": "Scheduled laser shaft-alignment verification and packing-gland adjustment; monitored closely across weekend shift.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-011",
            "timestamp": "2018-07-08 00:15:00",
            "event_ref": "Breakdown B6 (2018-07-08 00:11 — Locked Test Event 1)",
            "work_type": "Corrective Breakdown",
            "downtime_hours": 0.68,
            "primary_sensors": "sensor_44, sensor_00, sensor_47",
            "subsystem": "Cluster-5 Auxiliary / Post-Overhaul Commissioning",
            "symptom_summary": "Brief protective trip 3.26 days post-B5 overhaul matching Cluster-5/Cluster-4 early warning signature.",
            "action_taken": "Reset overcurrent trip relay, adjusted mechanical seal spring tension and coupling shim, resumed service in 41 minutes.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-012",
            "timestamp": "2018-07-17 16:30:00",
            "event_ref": "Plant-Wide Near-Miss Upset (2018-07-17 15:58)",
            "work_type": "Process Upset Investigation",
            "downtime_hours": 0.0,
            "primary_sensors": "sensor_00, sensor_04, sensor_44, sensor_47",
            "subsystem": "Intake Header / Process Load",
            "symptom_summary": "Multi-hour process disturbance flagged simultaneously by all four anomaly models without triggering a hard trip.",
            "action_taken": "Identified upstream reservoir valve switching event causing transient low suction head; throttled bypass until pressure stabilized.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-013",
            "timestamp": "2018-07-24 08:00:00",
            "event_ref": "Early-Warning Triage (B7 Precursor @ -39.5h)",
            "work_type": "Predictive Maintenance Dispatch",
            "downtime_hours": 0.0,
            "primary_sensors": "sensor_45, sensor_44, sensor_47",
            "subsystem": "Cluster-5 Auxiliary Lubrication / Seal Subsystem",
            "symptom_summary": "1D-CNN early-warning alert fired 39.45h ahead of B7 with sustained Cluster-5 attribution (sensor_45/44).",
            "action_taken": "Pre-staged spare seal flush kit and auxiliary coupling bushings for controlled intervention window.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-014",
            "timestamp": "2018-07-25 14:10:00",
            "event_ref": "Breakdown B7 (2018-07-25 14:00 — Locked Test Event 2)",
            "work_type": "Corrective Breakdown",
            "downtime_hours": 1.25,
            "primary_sensors": "sensor_45, sensor_44, sensor_47",
            "subsystem": "Cluster-5 Auxiliary / Seal Subsystem",
            "symptom_summary": "Short corrective outage (75 min) following 39.45h advance warning; pre-staged parts minimized downtime.",
            "action_taken": "Swapped degraded seal-flush solenoid and auxiliary coupling bushing; verified clean restart across all 49 active sensors.",
            "synthetic_cmms_demo_record": True,
        },
        {
            "log_id": "WO-2018-015",
            "timestamp": "2018-08-15 10:00:00",
            "event_ref": "August Baseline Drift Audit (Healthy Tail)",
            "work_type": "Model Calibration Review",
            "downtime_hours": 0.0,
            "primary_sensors": "sensor_00, sensor_44, sensor_45, sensor_47",
            "subsystem": "Post-Overhaul Operating Regime",
            "symptom_summary": "Zero breakdowns across 37-day post-B7 run, but post-overhaul/summer baseline shift lowered median Health Score to ~83.6.",
            "action_taken": "Verified healthy mechanical condition via handheld vibrometer; logged recommendation to refresh normal scaler baseline after major overhauls.",
            "synthetic_cmms_demo_record": True,
        },
    ]
    return logs


def package_winner_bundle() -> None:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    preproc_full = json.loads((CACHE_DIR / "preprocessing.json").read_text())
    bench = json.loads(BENCH_JSON.read_text())
    winner_bench = bench["dl2_cnn1d_ae"]

    # Slim preprocessing.json: CNN only needs config + imputer + raw_scaler (49 sensors, not 588 rolling stats)
    slim_preproc = {
        "config": preproc_full["config"],
        "imputer": preproc_full["imputer"],
        "raw_scaler": preproc_full["raw_scaler"],
    }
    (BUNDLE_DIR / "preprocessing.json").write_text(json.dumps(slim_preproc, indent=2))

    # Copy ONNX weights, model_meta, and calibrator
    for fname in ("model.onnx", "model_meta.json", "calibrator.json"):
        shutil.copy2(CANDIDATE_WIN / fname, BUNDLE_DIR / fname)

    # Write versioned manifest.json
    manifest = {
        "schema_version": "1.0.0",
        "model_id": "pump-early-warning-cnn1d-v1",
        "model_type": "cnn1d_ae_onnx",
        "selected_on": "validation_split_b4_b5",
        "dataset": "kaggle:nphantawee/pump-sensor-data",
        "active_sensor_count": len(preproc_full["config"]["active_sensors"]),
        "dropped_sensors": preproc_full["config"]["dropped_sensors"],
        "window_len_minutes": preproc_full["config"]["seq_window_len"],
        "operating_point": {
            "alert_threshold": winner_bench["calibrator"]["alert_threshold"],
            "ema_span_min": winner_bench["calibrator"]["ema_span_min"],
            "persistence_min": winner_bench["calibrator"]["persistence_min"],
        },
        "benchmark_summary": {
            "val_caught": f"{winner_bench['val_metrics']['breakdowns_caught']}/{winner_bench['val_metrics']['breakdowns_total']}",
            "val_fa_per_week": winner_bench["val_metrics"]["false_alarms_per_week"],
            "val_steady_fa_per_week": winner_bench["val_steady_fa_per_week"],
            "test_caught": f"{winner_bench['test_metrics']['breakdowns_caught']}/{winner_bench['test_metrics']['breakdowns_total']}",
            "test_b6_lead_hours": winner_bench["test_metrics"]["breakdown_details"][0]["lead_time_hours"],
            "test_b7_lead_hours": winner_bench["test_metrics"]["breakdown_details"][1]["lead_time_hours"],
            "test_fa_per_week": winner_bench["test_metrics"]["false_alarms_per_week"],
            "test_steady_fa_per_week": winner_bench["test_steady_fa_per_week"],
            "test_58d_cpu_seconds": winner_bench["test_cpu_infer_seconds"],
        },
    }
    (BUNDLE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Export 15 grounded CMMS logs to data/processed/ AND bundle demo_data/
    logs = build_grounded_cmms_logs()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    demo_dir = BUNDLE_DIR / "demo_data"
    demo_dir.mkdir(parents=True, exist_ok=True)

    logs_df = pd.DataFrame(logs)
    logs_df.to_csv(PROCESSED_DIR / "sample_pump_repair_logs.csv", index=False)
    (PROCESSED_DIR / "sample_pump_repair_logs.json").write_text(json.dumps(logs, indent=2))
    shutil.copy2(PROCESSED_DIR / "sample_pump_repair_logs.csv", demo_dir / "sample_pump_repair_logs.csv")
    shutil.copy2(PROCESSED_DIR / "sample_pump_repair_logs.json", demo_dir / "sample_pump_repair_logs.json")
    if TEST_CSV.exists():
        shutil.copy2(TEST_CSV, demo_dir / "pump_test_unseen.csv")

    core_files = ["manifest.json", "preprocessing.json", "calibrator.json", "model_meta.json", "model.onnx"]
    core_kb = sum((BUNDLE_DIR / f).stat().st_size for f in core_files) / 1024.0
    print(f"[PACKAGED] {BUNDLE_DIR} | Core serving bundle = {core_kb:.1f} KB (5 files) + demo_data/")


def verify_zero_torch_fastapi_flow() -> None:
    """Verify standalone FastAPI batch CSV replay & streaming window scoring without importing PyTorch."""
    assert "torch" not in sys.modules, "PyTorch should NOT be imported in serving verification!"

    engine = PumpEarlyWarningEngine.from_local(BUNDLE_DIR)

    # 1. Batch CSV replay using raw bytes (exact FastAPI UploadFile.read() path)
    raw_bytes = TEST_CSV.read_bytes()
    resp = engine.replay_csv(raw_bytes, downsample_minutes=15)

    # Verify JSON serialization round-trip (FastAPI response_model check)
    payload_json = resp.model_dump_json()
    assert len(payload_json) > 1000
    assert "torch" not in sys.modules, "PyTorch leaked into inference path!"

    # 2. Streaming single-window check (last 60 min leading into B7 alert onset)
    df_test = pd.read_csv(TEST_CSV)
    b7_onset_idx = df_test.index[df_test["timestamp"] == "2018-07-23 22:33:00"][0]
    stream_resp = engine.score_latest_window(df_test.iloc[b7_onset_idx - 59 : b7_onset_idx + 1])

    print("\n=== STEP 5A ZERO-PYTORCH SERVING VERIFICATION ===")
    print(f"[PASS] PyTorch imported   : {'torch' in sys.modules}")
    print(f"[PASS] Batch Replay (raw standalone CSV, 15m chart points): {resp.summary.rows_processed:,} rows in {resp.summary.elapsed_seconds}s")
    print(f"       Episodes detected  : {resp.summary.alert_episodes_count} | Series points returned: {len(resp.series):,}")
    print(f"       Min / Median Health: {resp.summary.min_health_score} / {resp.summary.median_health_score}")
    for ep in resp.episodes[:3]:
        top_str = ", ".join(f"{s.sensor} ({s.share_pct}%)" for s in ep.onset_top_sensors)
        print(f"       Ep #{ep.episode_id}: {ep.start_timestamp} -> {ep.end_timestamp} ({ep.duration_minutes}m, minH={ep.min_health_score}) | {top_str}")

    s_top = ", ".join(f"{s.sensor} ({s.share_pct}%)" for s in stream_resp.top_sensors)
    print(
        f"[PASS] Streaming 60m check @ {stream_resp.timestamp}: "
        f"health={stream_resp.health_score}, below_thr={stream_resp.is_below_threshold} | Top-3: {s_top}"
    )


def main() -> None:
    package_winner_bundle()
    verify_zero_torch_fastapi_flow()


if __name__ == "__main__":
    main()

# python scripts/05_package_and_verify.py