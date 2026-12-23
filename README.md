# Water Pump Early-Warning Anomaly Detection (`pump-engine`)

Leakage-free predictive maintenance benchmark and portable **zero-PyTorch ONNX** inference package built on the [Kaggle Water Pump Sensor dataset](https://www.kaggle.com/nphantawee/pump-sensor-data) (`220,320` minute-level rows across `52` sensors and `7` real breakdowns).

Designed for **Style A (Early-Warning Replay)** and live streaming integration inside FastAPI backends—producing a calibrated **0–100 Health Score**, persistence-gated alerts, and instant **Top-3 per-sensor root-cause attributions**.

- **Selected Production Model:** `DL-2: 1D-CNN Autoencoder (Raw 60m)` (`319.4 KB` ONNX / `326.1 KB` full 5-file bundle)
- **Hugging Face Model & Demo Dataset:** `https://huggingface.co/arunjmisra2273/pump-early-warning-cnn1d`
- **Unseen Breakdown Recall:** **4 / 4 (100%)** across Validation (`B4`, `B5`) and Locked Test (`B6`, `B7`) with **39.5–71.7 hours** of advance warning

---

## 1. Chronological Split & Leakage Prevention

All scalers, imputers, models, and thresholds follow a strict **3-way chronological split (Option B)** with zero peeking into the Locked Test set:

| Split | Date Range | Rows | Breakdowns | Purpose |
| --- | --- | --- | --- | --- |
| **Train** | `2018-04-01 00:00` → `2018-05-20 23:59` | `72,000` (`59,795` clean rolling / `60,995` clean 60m seq) | `B1–B3` | Fit `CausalImputer`, `RobustFeatureScaler`, and unsupervised models strictly on clean `NORMAL` rows (excluding `BROKEN`, `RECOVERING`, `24h` pre-`BROKEN`, and `6h` post-`RECOVERING` buffers). Last `15%` chronological block (`>= 2018-05-12 08:39`) used for DL early stopping. |
| **Validation** | `2018-05-21 00:00` → `2018-07-04 23:59` | `64,800` | `B4–B5` | Calibrate `0–100` Health Score decay (`alert_threshold = 65`), causal EMA span, persistence window, and select the champion model. |
| **Locked Test** | `2018-07-05 00:00` → `2018-08-31 23:59` | `83,520` | `B6–B7` + `37.4d` healthy tail | Single-shot frozen benchmark & downloadable raw live-demo CSV (`pump_test_unseen.csv`). |

**Dead-Channel & Imputation Audit (`reports/eda/sensor_audit.csv`):**
- **Dropped (`3`):** `sensor_15` (`100%` null), `sensor_50` (`69.9%` null in second half, `1,283h` continuous outage), `sensor_51` (`13.9%` null in second half, `256h` outage).
- **Retained (`49`):** Channels such as `sensor_00`, `sensor_06`–`sensor_09` are `99.993%` populated during `NORMAL` runs and only drop out during `RECOVERING` shutdowns—retained and handled via strictly causal `ffill(limit=15)` with Train `NORMAL` median fallback.

![Timeline & Sensor Dropouts](reports/eda/timeline_breakdowns.png)

---

## 2. Exhaustive 4-Model Benchmark (Validation vs. Single-Shot Locked Test)

All four models were trained strictly on clean Train `NORMAL`, calibrated strictly on Validation (`B4–B5`), and evaluated **once** on Locked Test (`B6–B7`).

- **Early-Warning Horizon:** Persistent alert firing within **`1h` to `72h`** before `BROKEN` counts as a true early catch.
- **False Alarms / Week:** Distinct alert episodes (`6h` cooldown) during eligible `NORMAL` time outside `[BROKEN - 72h, BROKEN]` and outside `RECOVERING`. **Steady-State FA/wk** additionally excludes immediate post-recovery restart transients (`<= 6h` after `RECOVERING` ends).

| Model | Val Caught (B4–B5) | Val FA/wk (Steady) | Test Caught (B6–B7) | B6 Lead (h) | B7 Lead (h) | Test FA/wk (Steady) | Test FA Eps | Top-1 Stab | 58d CPU (s) | Artifact Size (KB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ML-1: PCA (SPE + T²) | 1/2 | 0.21 (0.00) | 0/2 | MISS | MISS | 0.54 (0.27) | 4 | - | 0.70 | 1,449.7 |
| ML-2: Isolation Forest | 1/2 | 0.00 (0.00) | 0/2 | MISS | MISS | 0.27 (0.14) | 2 | - | 93.95 | 2,676.1 |
| DL-1: MLP Denoising AE | 1/2 | 0.00 (0.00) | 0/2 | MISS | MISS | 0.27 (0.14) | 2 | - | 0.56 | 1,482.1 |
| **DL-2: 1D-CNN AE (Raw 60m)** | **2/2** | **0.85 (0.43)** | **2/2** | **71.70** | **39.45** | **2.43 (2.16)** | **18** | **0.40** | **7.18** | **319.4** |

### Key Empirical Findings
1. **Waveform modeling vs. 588 rolling summaries (`4/4` vs `1/4`):** `PCA`, `Isolation Forest`, and `MLP-DAE` all missed `B4`, `B6`, and `B7` in the `[72h..1h]` horizon—rolling aggregation diluted localized multi-sensor degradation until the final hour before trip. The `85k`-parameter `1D-CNN AE` caught every unseen breakdown (`B4: 58.55h`, `B5: 56.15h`, `B6: 71.70h`, `B7: 39.45h`) with **`0.002s`** per-episode Top-3 attribution latency.
2. **Unlabeled near-miss confirmed by all 4 models:** Every model independently flagged a multi-hour disturbance starting at `2018-07-17 15:58` that did not flip `machine_status` to `BROKEN`.
3. **Post-overhaul regime drift (documented limitation):** `B5` required a `139.8h` (~6-day) major overhaul ending `2018-07-04 17:50`. Across July–August, the pump's steady-state operating baseline shifted, lowering `DL-2`'s normal median Health Score from `~95` to `83.57` (`p05 = 67.1`, near the `65` threshold) and producing `2.43` FA/wk across the 58-day test window. Production deployments should refresh the `RobustFeatureScaler` reference after major mechanical overhauls.

![Locked Test Early-Warning Zoom: 1D-CNN AE vs PCA](reports/benchmark/test_breakdown_zoom.png)

![Locked Test 58-Day 4-Model Comparison](reports/benchmark/test_health_comparison.png)

---

## 3. Portable FastAPI Usage (Zero PyTorch Dependency)

`pump-engine` separates training (`requirements-train.txt`) from serving (`requirements-serve.txt`). Downstream FastAPI projects run purely on **ONNX Runtime CPU + NumPy/Pandas**—no PyTorch required.

### Install in Any FastAPI Project
```bash
pip install "git+https://github.com/arunjmisra2273/pump-early-warning.git"
```

### Load Once at FastAPI Startup (from Hugging Face or Local Folder)
```python
from pump_engine import PumpEarlyWarningEngine

# Option A: Pull the 326 KB versioned bundle directly from Hugging Face Hub
engine = PumpEarlyWarningEngine.from_pretrained("arunjmisra2273/pump-early-warning-cnn1d")

# Option B: Load a local bundle directory
# engine = PumpEarlyWarningEngine.from_local("artifacts/pump_cnn1d_v1")
```

### Batch CSV Replay (`UploadFile` -> `ReplayResponse`)
```python
raw_bytes = await upload_file.read()
result = engine.replay_csv(raw_bytes, downsample_minutes=15)

print(result.summary.alert_episodes_count, result.summary.elapsed_seconds)
for ep in result.episodes:
    print(ep.start_timestamp, ep.min_health_score, ep.onset_top_sensors)
```

### Live Streaming 60-Minute Window Scoring
```python
# Pass the most recent <=60 minute-level rows as a DataFrame
score = engine.score_latest_window(recent_60m_df)
print(score.health_score, score.is_below_threshold, score.top_sensors)
```

See [`examples/fastapi_app.py`](examples/fastapi_app.py) for a complete runnable FastAPI service with `lifespan`, `/pump/replay`, and `/pump/score-window`.

---

## 4. Demo Assets & Grounded CMMS Logs

- **15 Sample Pump Repair Logs:** [`data/processed/sample_pump_repair_logs.csv`](data/processed/sample_pump_repair_logs.csv) & [`.json`](data/processed/sample_pump_repair_logs.json) — *simulated CMMS maintenance tickets explicitly tagged with `synthetic_cmms_demo_record = true`*, anchored to the real `B1–B7` timestamps, recovery durations, EDA sensor clusters, and the `2018-07-17` near-miss.
- **Locked Unseen Test CSV (`83,520` rows, ~45 MB):** Hosted in the Hugging Face model repository under `demo_data/pump_test_unseen.csv` for direct download and live Style A upload/replay.

---

## 5. Reproducing the Pipeline End-to-End

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch                  # CUDA or CPU wheel
pip install -r requirements-train.txt
pip install -e .

python scripts/00_download_data.py        # Fetch Kaggle sensor.csv
python scripts/01_eda_audit.py            # Audit timestamps, missingness, sensor clusters
python scripts/02_prepare_pipeline.py     # Leakage-free splits, scalers, 588 rolling features + raw sequences
python scripts/03_train_and_calibrate.py  # Train all 4 models & calibrate on Validation (B4–B5)
python scripts/03b_val_forensics.py       # Validation B4/B5 & FA forensics
python scripts/04_evaluate_locked_test.py # Single-shot Locked Test evaluation (B6–B7)
python scripts/05_package_and_verify.py   # Package 326 KB ONNX bundle + zero-PyTorch serving check
```

## Repository Layout
```text
├── examples/fastapi_app.py               # Copy-paste FastAPI integration reference
├── src/pump_engine/                      # Portable zero-PyTorch inference & feature package
│   ├── config.py                         # Locked sensor list, cutpoints, evaluation contract
│   ├── preprocessing.py                  # CausalImputer + JSON-serializable RobustFeatureScaler
│   ├── features.py                       # Vectorized FFT rolling slopes & sliding-window generator
│   ├── scoring.py                        # 0–100 HealthScoreCalibrator, persistence & episode metrics
│   ├── runners.py                        # NumPy PCA, IForest, and CPU ONNX runners
│   ├── schemas.py                        # Pydantic v2 FastAPI response contracts
│   └── engine.py                         # Public PumpEarlyWarningEngine (from_local / from_pretrained)
├── scripts/                              # Reproducible numbered pipeline + HF publisher
├── data/processed/                       # 15 grounded sample CMMS repair logs (CSV + JSON)
└── reports/                              # EDA summaries, benchmark CSV/MD tables & plots
```
