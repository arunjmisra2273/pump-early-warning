"""
Fits all 4 contenders strictly on clean Train NORMAL, calibrates each model's Health Score < 65 curve and persistence window strictly on Validation (B4–B5), saves candidate bundles under artifacts/candidates/, and writes the Validation leaderboard + plot to reports/validation/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

# Allow importing scripts/dl_architectures.py cleanly
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_architectures import Conv1DAutoencoder, MLPDenoisingAE, export_and_verify_onnx

from pump_engine.config import PipelineConfig
from pump_engine.runners import IForestRunner, ONNXFeatureAERunner, ONNXSeqAERunner, PCARunner
from pump_engine.scoring import calibrate_on_validation


CACHE_DIR = Path("data/cache")
CANDIDATES_DIR = Path("artifacts/candidates")
REPORT_DIR = Path("reports/validation")
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SequenceWindowDataset(Dataset):
    """Zero-copy sliding-window dataset indexing clean end positions in S_train."""

    def __init__(self, scaled_raw: np.ndarray, end_indices: np.ndarray, window_len: int = 60) -> None:
        self.data = scaled_raw
        self.end_indices = end_indices.astype(np.int64)
        self.window_len = int(window_len)

    def __len__(self) -> int:
        return len(self.end_indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        end = int(self.end_indices[idx])
        win = self.data[end - self.window_len + 1 : end + 1].T  # (C, L)
        return torch.from_numpy(np.ascontiguousarray(win, dtype=np.float32))


def train_mlp_dae(
    X_fit: np.ndarray,
    X_es: np.ndarray,
    device: torch.device,
    max_epochs: int = 50,
    patience: int = 7,
    noise_std: float = 0.15,
) -> tuple[MLPDenoisingAE, dict]:
    model = MLPDenoisingAE(in_dim=X_fit.shape[1], latent_dim=32, dropout=0.1).to(device)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_fit)), batch_size=256, shuffle=True, drop_last=False)
    es_loader = DataLoader(TensorDataset(torch.from_numpy(X_es)), batch_size=512, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.MSELoss()

    best_es = float("inf")
    best_state = None
    bad_epochs = 0
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for (xb,) in train_loader:
            xb = xb.to(device, non_blocking=True)
            noisy = xb + noise_std * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            recon = model(noisy)
            loss = loss_fn(recon, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item()) * len(xb)
            tr_n += len(xb)
        sched.step()

        model.eval()
        es_loss_sum, es_n = 0.0, 0
        with torch.no_grad():
            for (xb,) in es_loader:
                xb = xb.to(device, non_blocking=True)
                es_loss_sum += float(loss_fn(model(xb), xb).item()) * len(xb)
                es_n += len(xb)
        es_loss = es_loss_sum / es_n

        if es_loss < best_es - 1e-5:
            best_es = es_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return model, {"best_epoch": best_epoch, "best_es_mse": round(best_es, 6), "params": int(n_params)}


def train_cnn1d_ae(
    S_train: np.ndarray,
    fit_idx: np.ndarray,
    es_idx: np.ndarray,
    window_len: int,
    device: torch.device,
    max_epochs: int = 40,
    patience: int = 7,
    noise_std: float = 0.10,
) -> tuple[Conv1DAutoencoder, dict]:
    model = Conv1DAutoencoder(n_channels=S_train.shape[1]).to(device)
    train_loader = DataLoader(
        SequenceWindowDataset(S_train, fit_idx, window_len=window_len),
        batch_size=256,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    es_loader = DataLoader(
        SequenceWindowDataset(S_train, es_idx, window_len=window_len),
        batch_size=512,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.MSELoss()

    best_es = float("inf")
    best_state = None
    bad_epochs = 0
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb in train_loader:
            xb = xb.to(device, non_blocking=True)
            noisy = xb + noise_std * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(noisy), xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        es_loss_sum, es_n = 0.0, 0
        with torch.no_grad():
            for xb in es_loader:
                xb = xb.to(device, non_blocking=True)
                es_loss_sum += float(loss_fn(model(xb), xb).item()) * len(xb)
                es_n += len(xb)
        es_loss = es_loss_sum / es_n

        if es_loss < best_es - 1e-5:
            best_es = es_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return model, {"best_epoch": best_epoch, "best_es_mse": round(best_es, 6), "params": int(n_params)}


def plot_validation_comparison(
    val_meta: pd.DataFrame,
    val_curves: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    ts = pd.to_datetime(val_meta["timestamp"])
    status = val_meta["machine_status"].to_numpy()
    broken_ts = ts[status == "BROKEN"].tolist()

    # Downsample to 15-min min-health for crisp visual rendering across 45 days
    step = 15
    ts_ds = ts.iloc[::step]
    rec_ds = (status == "RECOVERING")[::step]

    fig, axes = plt.subplots(len(val_curves), 1, figsize=(15, 11), sharex=True)
    colors = ["#2563eb", "#059669", "#7c3aed", "#db2777"]

    for ax, (name, (health, alert)), col in zip(axes, val_curves.items(), colors):
        h_ds = pd.Series(health).rolling(step, min_periods=1).min().to_numpy()[::step]
        a_ds = pd.Series(alert.astype(int)).rolling(step, min_periods=1).max().to_numpy()[::step] > 0

        ax.plot(ts_ds, h_ds, color=col, linewidth=1.1, label=f"{name} Health Score")
        ax.axhline(65.0, color="#ef4444", linestyle=":", linewidth=1.0, label="Alert Threshold (65)")
        ax.fill_between(ts_ds, 0, 100, where=rec_ds, color="#f59e0b", alpha=0.18, label="RECOVERING")
        ax.scatter(ts_ds[a_ds], h_ds[a_ds], color="#dc2626", s=10, zorder=5, label="Persistent Alert")

        for b_ts in broken_ts:
            ax.axvline(b_ts, color="#991b1b", linestyle="--", linewidth=1.4)
            ax.axvspan(b_ts - pd.Timedelta(hours=72), b_ts, color="#ef4444", alpha=0.07)

        ax.set_ylim(-3, 105)
        ax.set_ylabel("Health")
        ax.set_title(name, loc="left", fontsize=10, fontweight="bold")
        ax.legend(loc="lower left", fontsize=8, ncol=4)

    axes[0].set_title(
        "Validation Set (B4 & B5): 0–100 Health Score & Persistent Alerts (Shaded Red = 72h Early-Warning Window)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training device for DL models: {device} (all inference & timing benchmarked on CPU)")

    # Load Train & Validation ONLY (Locked Test is never loaded here)
    preproc = json.loads((CACHE_DIR / "preprocessing.json").read_text())
    cfg = PipelineConfig(**preproc["config"])
    sensor_names = cfg.active_sensors
    feature_names = preproc["feature_names"]
    feature_sensor_idx = np.load(CACHE_DIR / "feature_sensor_idx.npy")

    X_train = np.load(CACHE_DIR / "X_train_feat.npy")
    X_val = np.load(CACHE_DIR / "X_val_feat.npy")
    S_train = np.load(CACHE_DIR / "S_train.npy")
    S_val_with_prefix = np.load(CACHE_DIR / "S_val_with_prefix.npy")
    masks = np.load(CACHE_DIR / "train_masks.npz")
    val_meta = pd.read_csv(CACHE_DIR / "val_meta.csv")

    clean_rolling = masks["clean_rolling"]
    dl_rolling_fit = masks["dl_rolling_fit"]
    dl_rolling_es = masks["dl_rolling_es"]
    clean_seq = masks["clean_seq"]
    dl_seq_fit_idx = np.where(masks["dl_seq_fit"])[0]
    dl_seq_es_idx = np.where(masks["dl_seq_es"])[0]
    prefix_len = cfg.max_rolling_window

    results: dict[str, dict] = {}
    val_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def finalize_candidate(
        key: str,
        display_name: str,
        train_raw: np.ndarray,
        val_raw: np.ndarray,
        train_sec: float,
        val_infer_sec: float,
        extra: dict,
        cand_dir: Path,
    ) -> None:
        cal, val_metrics = calibrate_on_validation(
            train_normal_raw_scores=train_raw,
            val_raw_scores=val_raw,
            val_meta_df=val_meta,
            early_min_hours=cfg.early_warning_min_hours,
            early_max_hours=cfg.early_warning_max_hours,
            cooldown_hours=cfg.alert_cooldown_hours,
        )
        health_val, alert_val = cal.transform(val_raw)
        val_curves[display_name] = (health_val, alert_val)
        (cand_dir / "calibrator.json").write_text(json.dumps(cal.to_dict(), indent=2))

        artifact_kb = sum(p.stat().st_size for p in cand_dir.rglob("*") if p.is_file()) / 1024.0
        results[key] = {
            "display_name": display_name,
            "train_seconds": round(train_sec, 2),
            "val_cpu_infer_seconds": round(val_infer_sec, 2),
            "artifact_size_kb": round(artifact_kb, 1),
            "calibrator": cal.to_dict(),
            "val_metrics": val_metrics,
            **extra,
        }
        print(
            f"[DONE] {display_name:<26} | Caught: {val_metrics['breakdowns_caught']}/{val_metrics['breakdowns_total']} | "
            f"FA/wk: {val_metrics['false_alarms_per_week']:<5.3f} | "
            f"Min/Med Lead: {val_metrics['min_lead_time_hours']}/{val_metrics['median_lead_time_hours']}h | "
            f"z_alert={cal.z_alert_:.2f} ema={cal.ema_span_min}m pers={cal.persistence_min}m | "
            f"CPU infer: {val_infer_sec:.2f}s | Size: {artifact_kb:.0f} KB"
        )

    # ------------------------------------------------------------------
    # ML-1: PCA (SPE + Hotelling's T^2)
    # ------------------------------------------------------------------
    print("\n--- [1/4] Training ML-1: PCA (SPE + T^2) ---")
    t0 = time.perf_counter()
    pca_runner = PCARunner.fit(X_train[clean_rolling], variance_ratio=0.95)
    t_train = time.perf_counter() - t0
    pca_dir = CANDIDATES_DIR / "ml1_pca"
    pca_runner.save(pca_dir)

    tr_scores = pca_runner.score_raw(X_train[clean_rolling])
    t1 = time.perf_counter()
    val_scores = pca_runner.score_raw(X_val)
    t_infer = time.perf_counter() - t1

    # Smoke-test Top-3 attribution
    _ = pca_runner.explain_rows(X_val[:5], feature_sensor_idx, sensor_names, feature_names)
    finalize_candidate(
        "ml1_pca",
        "ML-1: PCA (SPE + T^2)",
        tr_scores,
        val_scores,
        t_train,
        t_infer,
        {"n_components": int(pca_runner.components_T.shape[1])},
        pca_dir,
    )

    # ------------------------------------------------------------------
    # ML-2: Isolation Forest
    # ------------------------------------------------------------------
    print("\n--- [2/4] Training ML-2: Isolation Forest ---")
    t0 = time.perf_counter()
    if_runner = IForestRunner.fit(X_train[clean_rolling], random_state=SEED)
    t_train = time.perf_counter() - t0
    if_dir = CANDIDATES_DIR / "ml2_iforest"
    if_runner.save(if_dir)

    tr_scores = if_runner.score_raw(X_train[clean_rolling])
    t1 = time.perf_counter()
    val_scores = if_runner.score_raw(X_val)
    t_infer = time.perf_counter() - t1

    # Smoke-test alert-only TreeSHAP on 5 rows
    t_shap0 = time.perf_counter()
    _ = if_runner.explain_rows(X_val[:5], feature_sensor_idx, sensor_names, feature_names)
    shap_5row_sec = round(time.perf_counter() - t_shap0, 3)
    print(f"  [PASS] TreeSHAP verified (5 rows in {shap_5row_sec}s).")

    finalize_candidate(
        "ml2_iforest",
        "ML-2: Isolation Forest",
        tr_scores,
        val_scores,
        t_train,
        t_infer,
        {"shap_5row_seconds": shap_5row_sec},
        if_dir,
    )

    # ------------------------------------------------------------------
    # DL-1: MLP Denoising Autoencoder -> ONNX
    # ------------------------------------------------------------------
    print("\n--- [3/4] Training DL-1: MLP Denoising Autoencoder ---")
    t0 = time.perf_counter()
    mlp_model, mlp_info = train_mlp_dae(X_train[dl_rolling_fit], X_train[dl_rolling_es], device=device)
    t_train = time.perf_counter() - t0

    mlp_dir = CANDIDATES_DIR / "dl1_mlp_dae"
    max_diff = export_and_verify_onnx(mlp_model, (X_train.shape[1],), mlp_dir / "model.onnx")
    (mlp_dir / "model_meta.json").write_text(
        json.dumps({"model_type": "mlp_dae_onnx", "input_mode": "rolling_features", **mlp_info}, indent=2)
    )
    print(f"  [PASS] Exported ONNX (epoch={mlp_info['best_epoch']}, es_mse={mlp_info['best_es_mse']}, max_diff={max_diff:.2e}).")

    mlp_runner = ONNXFeatureAERunner.load(mlp_dir)
    tr_scores = mlp_runner.score_raw(X_train[clean_rolling])
    t1 = time.perf_counter()
    val_scores = mlp_runner.score_raw(X_val)
    t_infer = time.perf_counter() - t1
    _ = mlp_runner.explain_rows(X_val[:5], feature_sensor_idx, sensor_names, feature_names)

    finalize_candidate(
        "dl1_mlp_dae",
        "DL-1: MLP Denoising AE",
        tr_scores,
        val_scores,
        t_train,
        t_infer,
        {**mlp_info, "onnx_max_diff": max_diff},
        mlp_dir,
    )

    # ------------------------------------------------------------------
    # DL-2: 1D-CNN Autoencoder -> ONNX
    # ------------------------------------------------------------------
    print("\n--- [4/4] Training DL-2: 1D-CNN Autoencoder (60m raw windows) ---")
    t0 = time.perf_counter()
    cnn_model, cnn_info = train_cnn1d_ae(
        S_train, dl_seq_fit_idx, dl_seq_es_idx, window_len=cfg.seq_window_len, device=device
    )
    t_train = time.perf_counter() - t0

    cnn_dir = CANDIDATES_DIR / "dl2_cnn1d_ae"
    max_diff = export_and_verify_onnx(cnn_model, (S_train.shape[1], cfg.seq_window_len), cnn_dir / "model.onnx")
    (cnn_dir / "model_meta.json").write_text(
        json.dumps(
            {"model_type": "cnn1d_ae_onnx", "input_mode": "raw_sequences", "window_len": cfg.seq_window_len, **cnn_info},
            indent=2,
        )
    )
    print(f"  [PASS] Exported ONNX (epoch={cnn_info['best_epoch']}, es_mse={cnn_info['best_es_mse']}, max_diff={max_diff:.2e}).")

    cnn_runner = ONNXSeqAERunner.load(cnn_dir)
    tr_all_scores = cnn_runner.score_raw(S_train, trim_prefix=0)
    tr_scores = tr_all_scores[clean_seq]
    t1 = time.perf_counter()
    val_scores = cnn_runner.score_raw(S_val_with_prefix, trim_prefix=prefix_len)
    t_infer = time.perf_counter() - t1
    _ = cnn_runner.explain_positions(S_val_with_prefix, [0, 100], sensor_names, trim_prefix=prefix_len)

    finalize_candidate(
        "dl2_cnn1d_ae",
        "DL-2: 1D-CNN AE (Raw 60m)",
        tr_scores,
        val_scores,
        t_train,
        t_infer,
        {**cnn_info, "onnx_max_diff": max_diff},
        cnn_dir,
    )

    # ------------------------------------------------------------------
    # Validation Leaderboard & Visual Comparison
    # ------------------------------------------------------------------
    rows = []
    for k, r in results.items():
        m = r["val_metrics"]
        c = r["calibrator"]
        b4 = m["breakdown_details"][0]["lead_time_hours"]
        b5 = m["breakdown_details"][1]["lead_time_hours"]
        rows.append(
            {
                "key": k,
                "model": r["display_name"],
                "caught": f"{m['breakdowns_caught']}/{m['breakdowns_total']}",
                "fa_per_wk": m["false_alarms_per_week"],
                "fa_eps": m["false_alarm_episodes"],
                "b4_lead_h": b4,
                "b5_lead_h": b5,
                "ema_m": c["ema_span_min"],
                "pers_m": c["persistence_min"],
                "z_alert": round(c["z_alert"], 2),
                "cpu_s": r["val_cpu_infer_seconds"],
                "size_kb": r["artifact_size_kb"],
            }
        )

    lb = pd.DataFrame(rows).sort_values(
        by=["caught", "fa_per_wk", "cpu_s"], ascending=[False, True, True]
    )
    print("\n=== VALIDATION LEADERBOARD (B4 & B5 — LOCKED TEST UNTOUCHED) ===")
    print(lb.drop(columns=["key"]).to_string(index=False))

    (REPORT_DIR / "val_benchmark.json").write_text(json.dumps(results, indent=2))
    lb.to_csv(REPORT_DIR / "val_leaderboard.csv", index=False)
    plot_validation_comparison(val_meta, val_curves, REPORT_DIR / "val_health_comparison.png")
    print(f"\n[SAVED] {REPORT_DIR / 'val_benchmark.json'}, val_leaderboard.csv, val_health_comparison.png")


if __name__ == "__main__":
    main()

# python scripts/03_train_and_calibrate.py