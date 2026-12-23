from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi


BUNDLE_DIR = Path("artifacts/pump_cnn1d_v1")
ASSETS_DIR = BUNDLE_DIR / "assets"

PLOT_SOURCES = [
    Path("reports/eda/timeline_breakdowns.png"),
    Path("reports/eda/sensor_correlation_clusters.png"),
    Path("reports/validation/val_health_comparison.png"),
    Path("reports/benchmark/test_breakdown_zoom.png"),
    Path("reports/benchmark/test_health_comparison.png"),
]


def build_model_card(repo_id: str, github_url: str) -> str:
    return f"""---
license: mit
library_name: onnxruntime
tags:
  - anomaly-detection
  - predictive-maintenance
  - time-series
  - industrial-iot
  - autoencoder
  - conv1d
  - onnx
  - fastapi
metrics:
  - recall
---

# Water Pump Early-Warning 1D-CNN Autoencoder (`{repo_id}`)

Compact **1D-CNN Autoencoder (`~85k` parameters, `319.4 KB` ONNX)** trained strictly on healthy `NORMAL` minute-level telemetry from the [Kaggle Water Pump Sensor dataset](https://www.kaggle.com/nphantawee/pump-sensor-data) (`49` active sensors × `60`-minute sliding windows).

Promoted as the winner of a leakage-free **4-model chronological benchmark** (PCA SPE+T², Isolation Forest, MLP Denoising Autoencoder, and 1D-CNN Autoencoder) for **Style A (Early-Warning Replay)** and live FastAPI serving—with **zero PyTorch dependency at inference time**.

- **Source Code & Full Pipeline:** {github_url}
- **Core Serving Bundle (`5` files, `326.1 KB`):** `model.onnx`, `manifest.json`, `preprocessing.json`, `calibrator.json`, `model_meta.json`
- **Included Demo Assets (`demo_data/`):** `pump_test_unseen.csv` (`83,520` raw unseen test rows, `2018-07-05` -> `2018-08-31`) + `sample_pump_repair_logs.csv` / `.json` (`15` simulated CMMS tickets grounded in real breakdown timestamps)

---

## 1. Chronological Split & Sensor Audit

Split strictly chronologically (**Option B**) with zero test leakage:
- **Train (`2018-04-01` -> `2018-05-20`):** `60,995` clean `NORMAL` 60-minute sequences (`B1–B3` + `24h` pre-failure & `6h` post-recovery buffers excluded). Early stopping on final `15%` chronological clean block.
- **Validation (`2018-05-21` -> `2018-07-04`, `B4–B5`):** Calibrated `0–100` Health Score decay (`threshold = 65.0`, `ema_span = 10m`, `persistence = 30m`) and selected the champion model.
- **Locked Test (`2018-07-05` -> `2018-08-31`, `B6–B7` + `37.4d` healthy tail):** Single-shot frozen evaluation.

![Timeline & High-Missingness Sensor Dropouts](assets/timeline_breakdowns.png)

---

## 2. Exhaustive 4-Model Evaluation (Validation vs. Locked Test)

| Model | Val Caught (B4–B5) | Val FA/wk (Steady) | Test Caught (B6–B7) | B6 Lead (h) | B7 Lead (h) | Test FA/wk (Steady) | 58d CPU (s) | Size (KB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ML-1: PCA (SPE + T²) | 1/2 | 0.21 (0.00) | 0/2 | MISS | MISS | 0.54 (0.27) | 0.70 | 1,449.7 |
| ML-2: Isolation Forest | 1/2 | 0.00 (0.00) | 0/2 | MISS | MISS | 0.27 (0.14) | 93.95 | 2,676.1 |
| DL-1: MLP Denoising AE | 1/2 | 0.00 (0.00) | 0/2 | MISS | MISS | 0.27 (0.14) | 0.56 | 1,482.1 |
| **DL-2: 1D-CNN AE (This Model)** | **2/2** | **0.85 (0.43)** | **2/2** | **71.70** | **39.45** | **2.43 (2.16)** | **7.18** | **319.4** |

### Locked Test Early-Warning Replay (`B6` & `B7`)
![Locked Test Early-Warning Zoom: 1D-CNN AE vs PCA](assets/test_breakdown_zoom.png)

### Locked Test 58-Day 4-Model Comparison
![Locked Test 58-Day Comparison](assets/test_health_comparison.png)

### Validation 45-Day 4-Model Comparison (`B4` & `B5`)
![Validation 45-Day Comparison](assets/val_health_comparison.png)

---

## 3. Quick Start (Python & FastAPI)

### Install `pump-engine` (Zero PyTorch)
```bash
pip install "git+{github_url}.git"
```

### Batch CSV Replay (Style A Demo)
```python
from pump_engine import PumpEarlyWarningEngine

engine = PumpEarlyWarningEngine.from_pretrained("{repo_id}")
result = engine.replay_csv("pump_test_unseen.csv", downsample_minutes=15)

print(result.summary.model_dump())
for ep in result.episodes[:3]:
    print(ep.start_timestamp, ep.min_health_score, [s.sensor for s in ep.onset_top_sensors])
```

### Live Streaming 60-Minute Window (FastAPI Endpoint)
```python
from pump_engine import PumpEarlyWarningEngine

engine = PumpEarlyWarningEngine.from_pretrained("{repo_id}")
# Pass a DataFrame containing the latest <=60 minute-level rows (49 active sensor columns)
resp = engine.score_latest_window(recent_60m_df)
print(resp.model_dump())
```

### Standalone ONNX Runtime Usage (Without `pump-engine`)
- **Input tensor:** `input` of shape `(batch, 49, 60)` (`float32`), scaled via `preprocessing.json["raw_scaler"]` (median/IQR, clipped to `[-50, 50]`) after `ffill(limit=15)` and median fallback (`preprocessing.json["imputer"]`).
- **Output tensor:** `output` of shape `(batch, 49, 60)` (`float32`) reconstructed window.
- **Anomaly score:** Mean squared reconstruction error across `(49, 60)`, mapped to `0–100` Health Score via `calibrator.json` (`z = (mse - p50) / scale`, causal EMA `span=10`, `health = 100 * exp(-k * max(0, z_smooth))`, alert when `health < 65` for `30` consecutive minutes).
- **Top-3 Root-Cause Attribution:** Per-sensor MSE averaged across the `60`-minute axis (`(batch, 49)`).

---

## 4. Limitations & Operational Notes
- **Dropped channels:** `sensor_15` (`100%` null), `sensor_50`, and `sensor_51` (multi-week outages) are ignored automatically if present in uploaded CSVs.
- **Post-overhaul drift:** Breakdown `B5` (`2018-06-28`) required a `139.8h` major overhaul immediately before the Test window. Baseline shift across July–August lowered median normal Health Score from `~95` to `83.57`, driving `2.43` FA/wk (`2.16` steady-state). In production, re-fit `raw_scaler` and `calibrator` normal percentiles (`p50`, `scale`) on fresh post-overhaul `NORMAL` telemetry.
- **Simulated CMMS logs:** `demo_data/sample_pump_repair_logs.csv` contains synthetic maintenance tickets (`synthetic_cmms_demo_record = true`) anchored to real dataset timestamps for UI storytelling; the original Kaggle dataset does not include maintenance work orders.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HF Model Card and publish pump_cnn1d_v1 to Hugging Face Hub.")
    parser.add_argument("--repo-id", required=True, help="Target HF repo ID, e.g. username/pump-early-warning-cnn1d")
    parser.add_argument(
        "--github-url",
        default="https://github.com/<YOUR_GITHUB_USER>/pump-early-warning",
        help="GitHub repository URL linked in the Model Card",
    )
    parser.add_argument("--private", action="store_true", help="Create the Hugging Face repo as private")
    parser.add_argument("--dry-run", action="store_true", help="Generate Model Card & assets locally without uploading")
    args = parser.parse_args()

    if not (BUNDLE_DIR / "model.onnx").exists():
        raise FileNotFoundError(f"Missing {BUNDLE_DIR / 'model.onnx'}. Run scripts/05_package_and_verify.py first.")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for src in PLOT_SOURCES:
        if src.exists():
            shutil.copy2(src, ASSETS_DIR / src.name)
        else:
            print(f"[WARN] Missing plot: {src}")

    card_text = build_model_card(repo_id=args.repo_id, github_url=args.github_url.rstrip("/"))
    (BUNDLE_DIR / "README.md").write_text(card_text)
    print(f"[READY] Generated {BUNDLE_DIR / 'README.md'} and copied {len(list(ASSETS_DIR.glob('*.png')))} plots to {ASSETS_DIR}")

    total_mb = sum(p.stat().st_size for p in BUNDLE_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[INFO] Bundle contents ({total_mb:.2f} MB total including demo_data/pump_test_unseen.csv):")
    for p in sorted(BUNDLE_DIR.rglob("*")):
        if p.is_file():
            rel = p.relative_to(BUNDLE_DIR)
            print(f"  - {str(rel):<45} ({p.stat().st_size / 1024:>8.1f} KB)")

    if args.dry_run:
        print("\n[DRY-RUN] Skipping upload. Inspect artifacts/pump_cnn1d_v1/README.md, then re-run without --dry-run.")
        return

    api = HfApi()
    whoami = api.whoami()
    print(f"\n[AUTH] Logged into Hugging Face as: {whoami.get('name') or whoami.get('fullname')}")

    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(BUNDLE_DIR),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload pump-early-warning-cnn1d v1 ONNX bundle, evaluation plots, and demo data",
    )
    print(f"[LIVE] Published to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
