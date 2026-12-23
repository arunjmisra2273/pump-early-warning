# Water Pump Early-Warning Anomaly Detection (`pump-engine`)

Early-warning predictive maintenance pipeline and portable inference engine built on the Kaggle Water Pump Sensor dataset (`nphantawee/pump-sensor-data`, 52 sensors, 220,320 minute-level readings, 7 breakdowns).

## Project Goals
- **Leakage-free 3-way chronological benchmark** (Train / Validation / Locked Test) across 4 candidates:
  - ML-1: PCA (SPE / $Q$-statistic + Hotelling's $T^2$)
  - ML-2: Isolation Forest + alert-episode TreeSHAP
  - DL-1: MLP Denoising Autoencoder (rolling engineered features)
  - DL-2: 1D-CNN Autoencoder (raw sliding sensor windows)
- **Calibrated 0–100 Health Score** with persistence alerting and per-sensor Top-3 root-cause attribution.
- **Portable serving package (`pump_engine`)** designed for drop-in reuse across FastAPI services (zero PyTorch serving dependency via ONNX / NumPy artifacts).

## Status
- [x] Step 0: Environment setup, package scaffold, dataset verification
- [ ] Step 1: Deep EDA, missingness audit, sensor clustering & chronological split lock
- [ ] Step 2: Leakage-free feature & sliding-window pipeline
- [ ] Step 3: 4-model training & validation calibration
- [ ] Step 4: Locked test evaluation & exhaustive benchmark comparison
- [ ] Step 5: Model bundle export, Hugging Face upload & full documentation
