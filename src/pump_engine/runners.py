"""
Zero-PyTorch serving runners (PCARunner, IForestRunner, ONNXFeatureAERunner, ONNXSeqAERunner), chunked for low memory inside FastAPI containers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort

from pump_engine.features import iter_sequence_batches
from pump_engine.scoring import rollup_feature_attributions, top_k_sensor_attributions


class PCARunner:
    """Pure-NumPy PCA (SPE + Hotelling's T^2) with exact Alcala-Qin complete decomposition."""

    model_type = "pca_spe_t2"
    input_mode = "rolling_features"

    def __init__(
        self,
        mean: np.ndarray,
        components_T: np.ndarray,
        m_half: np.ndarray,
        spe_p95: float,
        t2_p95: float,
        w_spe: float = 0.5,
        w_t2: float = 0.5,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.components_T = np.asarray(components_T, dtype=np.float32)  # (D, K)
        self.m_half = np.asarray(m_half, dtype=np.float32)              # (D, D)
        self.spe_p95 = max(float(spe_p95), 1e-6)
        self.t2_p95 = max(float(t2_p95), 1e-6)
        self.w_spe = float(w_spe)
        self.w_t2 = float(w_t2)

    @classmethod
    def fit(cls, X_train_clean: np.ndarray, variance_ratio: float = 0.95) -> "PCARunner":
        from sklearn.decomposition import PCA

        pca = PCA(n_components=variance_ratio, svd_solver="full")
        pca.fit(X_train_clean.astype(np.float64))

        mean = pca.mean_.astype(np.float64)
        V_k = pca.components_.T.astype(np.float64)  # (D, K)
        eigvals = np.maximum(pca.explained_variance_.astype(np.float64), 1e-8)
        m_half = (V_k * (1.0 / np.sqrt(eigvals))) @ V_k.T  # (D, D)

        # Compute Train NORMAL 95th percentiles for balanced SPE + T^2 weighting
        tmp = cls(mean, V_k, m_half, spe_p95=1.0, t2_p95=1.0)
        spe_tr, t2_tr = tmp._score_components(X_train_clean)
        return cls(
            mean=mean,
            components_T=V_k,
            m_half=m_half,
            spe_p95=float(np.percentile(spe_tr, 95.0)),
            t2_p95=float(np.percentile(t2_tr, 95.0)),
        )

    def _score_components(self, X: np.ndarray, batch_size: int = 8192) -> tuple[np.ndarray, np.ndarray]:
        n = len(X)
        spe = np.empty(n, dtype=np.float64)
        t2 = np.empty(n, dtype=np.float64)
        for i in range(0, n, batch_size):
            Xc = X[i : i + batch_size].astype(np.float32) - self.mean
            proj = Xc @ self.components_T
            recon = proj @ self.components_T.T
            spe[i : i + batch_size] = np.sum((Xc - recon) ** 2, axis=1, dtype=np.float64)
            t2_proj = Xc @ self.m_half
            t2[i : i + batch_size] = np.sum(t2_proj ** 2, axis=1, dtype=np.float64)
        return spe, t2

    def score_raw(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        spe, t2 = self._score_components(X, batch_size=batch_size)
        return self.w_spe * (spe / self.spe_p95) + self.w_t2 * (t2 / self.t2_p95)

    def explain_rows(
        self,
        X_rows: np.ndarray,
        feature_sensor_idx: np.ndarray,
        sensor_names: list[str],
        feature_names: list[str],
        top_k: int = 3,
    ) -> list[list[dict[str, Any]]]:
        Xc = X_rows.astype(np.float32) - self.mean
        recon = (Xc @ self.components_T) @ self.components_T.T
        spe_feat = (Xc - recon) ** 2
        t2_feat = (Xc @ self.m_half) ** 2
        combined = self.w_spe * (spe_feat / self.spe_p95) + self.w_t2 * (t2_feat / self.t2_p95)
        return rollup_feature_attributions(combined, feature_sensor_idx, sensor_names, feature_names, top_k=top_k)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "pca_weights.npz",
            mean=self.mean,
            components_T=self.components_T,
            m_half=self.m_half,
        )
        meta = {
            "model_type": self.model_type,
            "input_mode": self.input_mode,
            "n_components": int(self.components_T.shape[1]),
            "spe_p95": self.spe_p95,
            "t2_p95": self.t2_p95,
            "w_spe": self.w_spe,
            "w_t2": self.w_t2,
        }
        (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, model_dir: Path) -> "PCARunner":
        meta = json.loads((model_dir / "model_meta.json").read_text())
        w = np.load(model_dir / "pca_weights.npz")
        return cls(
            mean=w["mean"],
            components_T=w["components_T"],
            m_half=w["m_half"],
            spe_p95=meta["spe_p95"],
            t2_p95=meta["t2_p95"],
            w_spe=meta["w_spe"],
            w_t2=meta["w_t2"],
        )


class IForestRunner:
    """Isolation Forest baseline with on-demand alert-only TreeSHAP attribution."""

    model_type = "isolation_forest"
    input_mode = "rolling_features"

    def __init__(self, model: Any) -> None:
        self.model = model
        self._explainer = None

    @classmethod
    def fit(cls, X_train_clean: np.ndarray, random_state: int = 42) -> "IForestRunner":
        from sklearn.ensemble import IsolationForest

        clf = IsolationForest(
            n_estimators=300,
            max_samples=2048,
            max_features=0.5,
            contamination="auto",
            random_state=random_state,
            n_jobs=-1,
        )
        clf.fit(X_train_clean)
        return cls(clf)

    def score_raw(self, X: np.ndarray, batch_size: int = 16384) -> np.ndarray:
        n = len(X)
        scores = np.empty(n, dtype=np.float64)
        for i in range(0, n, batch_size):
            # score_samples is higher for inliers -> negate so higher = more anomalous
            scores[i : i + batch_size] = -self.model.score_samples(X[i : i + batch_size])
        return scores

    def explain_rows(
        self,
        X_rows: np.ndarray,
        feature_sensor_idx: np.ndarray,
        sensor_names: list[str],
        feature_names: list[str],
        top_k: int = 3,
    ) -> list[list[dict[str, Any]]]:
        import shap

        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.model)
        sv = np.asarray(self._explainer.shap_values(X_rows.astype(np.float32)), dtype=np.float64)
        # Negative SHAP pushes IsolationForest decision_function lower (more anomalous)
        anom_push = np.maximum(-sv, 0.0)
        # Safety fallback if a row has zero negative push
        zero_rows = anom_push.sum(axis=1) <= 0.0
        if np.any(zero_rows):
            anom_push[zero_rows] = np.abs(sv[zero_rows])
        return rollup_feature_attributions(anom_push, feature_sensor_idx, sensor_names, feature_names, top_k=top_k)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, out_dir / "iforest.joblib", compress=3)
        meta = {
            "model_type": self.model_type,
            "input_mode": self.input_mode,
            "n_estimators": int(self.model.n_estimators),
            "max_samples": int(self.model.max_samples_),
        }
        (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, model_dir: Path) -> "IForestRunner":
        return cls(joblib.load(model_dir / "iforest.joblib"))


def _make_cpu_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


class ONNXFeatureAERunner:
    """CPU ONNX runner for DL-1 (MLP Denoising Autoencoder on 588 rolling features)."""

    model_type = "mlp_dae_onnx"
    input_mode = "rolling_features"

    def __init__(self, onnx_path: Path) -> None:
        self.onnx_path = Path(onnx_path)
        self.session = _make_cpu_session(self.onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def score_raw(self, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        n = len(X)
        mse = np.empty(n, dtype=np.float64)
        for i in range(0, n, batch_size):
            xb = np.ascontiguousarray(X[i : i + batch_size], dtype=np.float32)
            recon = self.session.run([self.output_name], {self.input_name: xb})[0]
            mse[i : i + batch_size] = np.mean((xb - recon) ** 2, axis=1, dtype=np.float64)
        return mse

    def explain_rows(
        self,
        X_rows: np.ndarray,
        feature_sensor_idx: np.ndarray,
        sensor_names: list[str],
        feature_names: list[str],
        top_k: int = 3,
    ) -> list[list[dict[str, Any]]]:
        xb = np.ascontiguousarray(X_rows, dtype=np.float32)
        recon = self.session.run([self.output_name], {self.input_name: xb})[0]
        sq_err = (xb - recon) ** 2
        return rollup_feature_attributions(sq_err, feature_sensor_idx, sensor_names, feature_names, top_k=top_k)

    @classmethod
    def load(cls, model_dir: Path) -> "ONNXFeatureAERunner":
        return cls(model_dir / "model.onnx")


class ONNXSeqAERunner:
    """CPU ONNX runner for DL-2 (1D-CNN Autoencoder on raw 60-min x 49-sensor windows)."""

    model_type = "cnn1d_ae_onnx"
    input_mode = "raw_sequences"

    def __init__(self, onnx_path: Path, window_len: int = 60) -> None:
        self.onnx_path = Path(onnx_path)
        self.window_len = int(window_len)
        self.session = _make_cpu_session(self.onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def score_raw(self, scaled_raw: np.ndarray, trim_prefix: int = 0, batch_size: int = 512) -> np.ndarray:
        n_targets = len(scaled_raw) - trim_prefix
        mse = np.empty(n_targets, dtype=np.float64)
        cursor = 0
        for batch in iter_sequence_batches(
            scaled_raw, window_len=self.window_len, batch_size=batch_size, trim_prefix=trim_prefix, channel_first=True
        ):
            recon = self.session.run([self.output_name], {self.input_name: batch})[0]
            b_len = len(batch)
            mse[cursor : cursor + b_len] = np.mean((batch - recon) ** 2, axis=(1, 2), dtype=np.float64)
            cursor += b_len
        return mse

    def explain_positions(
        self,
        scaled_raw: np.ndarray,
        positions: list[int] | np.ndarray,
        sensor_names: list[str],
        trim_prefix: int = 0,
        top_k: int = 3,
    ) -> list[list[dict[str, Any]]]:
        """Explain specific target positions (indexed after trim_prefix)."""
        windows = []
        for pos in positions:
            raw_end = int(pos) + trim_prefix
            raw_start = raw_end - self.window_len + 1
            if raw_start >= 0:
                win = scaled_raw[raw_start : raw_end + 1]
            else:
                pad = np.repeat(scaled_raw[0:1, :], -raw_start, axis=0)
                win = np.vstack([pad, scaled_raw[: raw_end + 1]])
            windows.append(win.T)  # (C, L)
        batch = np.ascontiguousarray(np.stack(windows, axis=0), dtype=np.float32)
        recon = self.session.run([self.output_name], {self.input_name: batch})[0]
        per_sensor_mse = np.mean((batch - recon) ** 2, axis=2)  # (B, C)
        return top_k_sensor_attributions(per_sensor_mse, sensor_names, top_k=top_k)

    @classmethod
    def load(cls, model_dir: Path) -> "ONNXSeqAERunner":
        meta = json.loads((model_dir / "model_meta.json").read_text())
        return cls(model_dir / "model.onnx", window_len=meta.get("window_len", 60))