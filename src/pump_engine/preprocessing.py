from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class CausalImputer:
    """Strictly causal forward-fill (capped) with Train NORMAL median fallback."""

    def __init__(self, sensor_cols: list[str], ffill_limit: int = 15) -> None:
        self.sensor_cols = list(sensor_cols)
        self.ffill_limit = int(ffill_limit)
        self.medians_: dict[str, float] = {}

    def fit(self, clean_normal_df: pd.DataFrame) -> "CausalImputer":
        med = clean_normal_df[self.sensor_cols].median(axis=0)
        if med.isna().any():
            bad = med[med.isna()].index.tolist()
            raise ValueError(f"NaN median encountered during fit for sensors: {bad}")
        self.medians_ = {col: float(med[col]) for col in self.sensor_cols}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.medians_:
            raise RuntimeError("CausalImputer must be fitted before calling transform().")
        missing_cols = [c for c in self.sensor_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Input telemetry missing required sensor columns: {missing_cols[:5]}")

        out = df[self.sensor_cols].astype(np.float64, copy=True)
        out = out.ffill(limit=self.ffill_limit)
        out = out.fillna(self.medians_)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_cols": self.sensor_cols,
            "ffill_limit": self.ffill_limit,
            "medians": self.medians_,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CausalImputer":
        obj = cls(sensor_cols=payload["sensor_cols"], ffill_limit=payload["ffill_limit"])
        obj.medians_ = {k: float(v) for k, v in payload["medians"].items()}
        return obj


class RobustFeatureScaler:
    """Pure-NumPy median/IQR scaler with safe zero-IQR fallback and extreme-value clipping.

    Serializes to plain JSON/NumPy so serving containers never hit sklearn pickle drift.
    """

    def __init__(self, clip_bound: float | None = 50.0, eps: float = 1e-6) -> None:
        self.clip_bound = clip_bound
        self.eps = float(eps)
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.fallback_std_count_: int = 0
        self.fallback_unit_count_: int = 0

    def fit(self, X: np.ndarray) -> "RobustFeatureScaler":
        X64 = np.asarray(X, dtype=np.float64)
        center = np.median(X64, axis=0)
        q75, q25 = np.percentile(X64, [75.0, 25.0], axis=0)
        scale = q75 - q25

        low_iqr = scale < self.eps
        if np.any(low_iqr):
            stds = np.std(X64[:, low_iqr], axis=0)
            use_std = stds >= self.eps
            fallback_vals = np.where(use_std, stds, 1.0)
            scale[low_iqr] = fallback_vals
            self.fallback_std_count_ = int(np.sum(use_std))
            self.fallback_unit_count_ = int(np.sum(~use_std))

        self.center_ = center.astype(np.float64)
        self.scale_ = scale.astype(np.float64)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("RobustFeatureScaler must be fitted before calling transform().")
        Z = (np.asarray(X, dtype=np.float64) - self.center_) / self.scale_
        if self.clip_bound is not None:
            Z = np.clip(Z, -self.clip_bound, self.clip_bound)
        return Z.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("Cannot serialize unfitted RobustFeatureScaler.")
        return {
            "clip_bound": self.clip_bound,
            "eps": self.eps,
            "center": self.center_.tolist(),
            "scale": self.scale_.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RobustFeatureScaler":
        obj = cls(clip_bound=payload["clip_bound"], eps=payload["eps"])
        obj.center_ = np.asarray(payload["center"], dtype=np.float64)
        obj.scale_ = np.asarray(payload["scale"], dtype=np.float64)
        return obj