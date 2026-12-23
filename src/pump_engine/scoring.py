"""
Pure-NumPy Health Score calibrator, causal EMA, persistence alerting, episode-level operational evaluator, and Top-3 per-sensor rollup.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pump_engine.splits import extract_breakdown_windows


def causal_ema(values: np.ndarray, span: int) -> np.ndarray:
    """Strictly causal exponential moving average (span <= 1 returns copy unchanged)."""
    arr = np.asarray(values, dtype=np.float64)
    if span <= 1 or len(arr) == 0:
        return arr.copy()
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr)
    out[0] = arr[0]
    one_minus = 1.0 - alpha
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + one_minus * out[i - 1]
    return out


class HealthScoreCalibrator:
    """Maps raw anomaly scores (higher = more anomalous) onto a smooth 0–100 Health Score.

    Standardization (p50, scale) is fitted strictly on clean Train NORMAL scores.
    Operating threshold (z_alert -> Health Score 65.0), EMA span, and persistence
    are calibrated strictly on Validation.
    """

    def __init__(
        self,
        alert_threshold: float = 65.0,
        ema_span_min: int = 5,
        persistence_min: int = 30,
    ) -> None:
        self.alert_threshold = float(alert_threshold)
        self.ema_span_min = int(ema_span_min)
        self.persistence_min = int(persistence_min)
        self.p50_: float = 0.0
        self.scale_: float = 1.0
        self.z_alert_: float = 3.0
        self.k_: float = float(-np.log(self.alert_threshold / 100.0) / self.z_alert_)

    def fit_normal_reference(self, train_normal_raw_scores: np.ndarray) -> "HealthScoreCalibrator":
        scores = np.asarray(train_normal_raw_scores, dtype=np.float64)
        p50 = float(np.percentile(scores, 50.0))
        p95 = float(np.percentile(scores, 95.0))
        mad_scale = float(np.median(np.abs(scores - p50)) * 1.4826)
        self.p50_ = p50
        self.scale_ = max(p95 - p50, mad_scale, 1e-6)
        return self

    def raw_to_z(self, raw_scores: np.ndarray) -> np.ndarray:
        return (np.asarray(raw_scores, dtype=np.float64) - self.p50_) / self.scale_

    def set_operating_point(self, z_alert: float, ema_span_min: int, persistence_min: int) -> None:
        self.z_alert_ = max(float(z_alert), 1e-3)
        self.ema_span_min = int(ema_span_min)
        self.persistence_min = int(persistence_min)
        # Guarantee H(z_alert) == alert_threshold (65.0)
        self.k_ = float(-np.log(self.alert_threshold / 100.0) / self.z_alert_)

    def transform(self, raw_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (health_score [0..100], alert_active [bool])."""
        z = self.raw_to_z(raw_scores)
        z_smooth = causal_ema(z, span=self.ema_span_min)
        excess = np.maximum(0.0, z_smooth)
        health = 100.0 * np.exp(-self.k_ * excess)
        health = np.clip(health, 0.0, 100.0)
        alert = apply_persistence(health < self.alert_threshold, self.persistence_min)
        return health.astype(np.float32), alert

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_threshold": self.alert_threshold,
            "ema_span_min": self.ema_span_min,
            "persistence_min": self.persistence_min,
            "p50": self.p50_,
            "scale": self.scale_,
            "z_alert": self.z_alert_,
            "k": self.k_,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HealthScoreCalibrator":
        obj = cls(
            alert_threshold=payload["alert_threshold"],
            ema_span_min=payload["ema_span_min"],
            persistence_min=payload["persistence_min"],
        )
        obj.p50_ = float(payload["p50"])
        obj.scale_ = float(payload["scale"])
        obj.z_alert_ = float(payload["z_alert"])
        obj.k_ = float(payload["k"])
        return obj


def apply_persistence(breach_mask: np.ndarray, persistence_min: int) -> np.ndarray:
    """Return True at index t iff breach_mask is True for persistence_min consecutive rows ending at t."""
    b = np.asarray(breach_mask, dtype=np.int32)
    n = len(b)
    if persistence_min <= 1:
        return b.astype(bool)
    out = np.zeros(n, dtype=bool)
    if n < persistence_min:
        return out
    csum = np.concatenate(([0], np.cumsum(b)))
    out[persistence_min - 1 :] = (csum[persistence_min:] - csum[:-persistence_min]) == persistence_min
    return out


def group_episodes(indices: np.ndarray, cooldown_min: int) -> list[tuple[int, int]]:
    """Group sorted row indices into (start_pos, end_pos) episodes separated by > cooldown_min."""
    if len(indices) == 0:
        return []
    episodes: list[tuple[int, int]] = []
    start = int(indices[0])
    prev = start
    for idx in indices[1:]:
        cur = int(idx)
        if cur - prev > cooldown_min:
            episodes.append((start, prev))
            start = cur
        prev = cur
    episodes.append((start, prev))
    return episodes


def evaluate_predictions(
    meta_df: pd.DataFrame,
    health_scores: np.ndarray,
    alert_active: np.ndarray,
    early_min_hours: float = 1.0,
    early_max_hours: float = 72.0,
    cooldown_hours: float = 6.0,
) -> dict[str, Any]:
    """Compute operational early-warning & episode-level false-alarm metrics on a chronological split."""
    n = len(meta_df)
    status = meta_df["machine_status"].to_numpy()
    ts = pd.to_datetime(meta_df["timestamp"])
    events = extract_breakdown_windows(meta_df)

    min_lead_min = int(round(early_min_hours * 60))
    max_lead_min = int(round(early_max_hours * 60))
    cooldown_min = int(round(cooldown_hours * 60))

    in_horizon_mask = np.zeros(n, dtype=bool)
    breakdown_results: list[dict[str, Any]] = []

    for ev in events:
        b = ev["broken_pos"]
        h_start = max(0, b - max_lead_min)
        h_end = max(0, b - min_lead_min)  # inclusive upper bound for >= 1h advance warning
        in_horizon_mask[h_start : b + 1] = True

        window_alerts = np.where(alert_active[h_start : h_end + 1])[0]
        if len(window_alerts) > 0:
            first_hit = h_start + int(window_alerts[0])
            lead_hours = round((b - first_hit) / 60.0, 2)
            # Check if alert was already continuously active before the 72h boundary
            started_before_horizon = bool(first_hit == h_start and h_start > 0 and alert_active[h_start - 1])
            caught = True
            first_hit_ts = str(ts.iloc[first_hit])
        else:
            first_hit = None
            lead_hours = None
            started_before_horizon = False
            caught = False
            first_hit_ts = None

        breakdown_results.append(
            {
                "local_event_id": ev["local_event_id"],
                "broken_pos": b,
                "broken_timestamp": ev["broken_timestamp"],
                "caught": caught,
                "first_alert_pos": first_hit,
                "first_alert_timestamp": first_hit_ts,
                "lead_time_hours": lead_hours,
                "started_before_72h_horizon": started_before_horizon,
                "min_health_in_horizon": round(float(np.min(health_scores[h_start : b + 1])), 2),
            }
        )

    # Eligible NORMAL mask for false alarm counting: strictly NORMAL and outside [BROKEN-72h, BROKEN]
    eligible_normal = (status == "NORMAL") & (~in_horizon_mask)
    fa_rows = np.where(alert_active & eligible_normal)[0]
    fa_episodes = group_episodes(fa_rows, cooldown_min=cooldown_min)

    eligible_weeks = float(eligible_normal.sum()) / (60.0 * 24.0 * 7.0)
    fa_per_week = len(fa_episodes) / eligible_weeks if eligible_weeks > 0 else 0.0

    caught_leads = [r["lead_time_hours"] for r in breakdown_results if r["caught"] and r["lead_time_hours"] is not None]
    n_breakdowns = len(breakdown_results)
    n_caught = len(caught_leads)

    normal_health = health_scores[eligible_normal]

    return {
        "breakdowns_total": n_breakdowns,
        "breakdowns_caught": n_caught,
        "catch_rate": round(n_caught / n_breakdowns, 4) if n_breakdowns > 0 else 0.0,
        "false_alarm_episodes": len(fa_episodes),
        "false_alarm_minutes": int(len(fa_rows)),
        "eligible_normal_weeks": round(eligible_weeks, 3),
        "false_alarms_per_week": round(fa_per_week, 3),
        "median_lead_time_hours": round(float(np.median(caught_leads)), 2) if caught_leads else None,
        "min_lead_time_hours": round(float(np.min(caught_leads)), 2) if caught_leads else None,
        "max_lead_time_hours": round(float(np.max(caught_leads)), 2) if caught_leads else None,
        "normal_health_median": round(float(np.median(normal_health)), 2) if len(normal_health) else None,
        "normal_health_p05": round(float(np.percentile(normal_health, 5.0)), 2) if len(normal_health) else None,
        "breakdown_details": breakdown_results,
        "false_alarm_episode_windows": [
            {
                "start_pos": s,
                "end_pos": e,
                "start_ts": str(ts.iloc[s]),
                "end_ts": str(ts.iloc[e]),
                "duration_min": int(e - s + 1),
            }
            for s, e in fa_episodes
        ],
    }


def calibrate_on_validation(
    train_normal_raw_scores: np.ndarray,
    val_raw_scores: np.ndarray,
    val_meta_df: pd.DataFrame,
    ema_grid: tuple[int, ...] = (5, 10),
    persistence_grid: tuple[int, ...] = (30, 60),
    early_min_hours: float = 1.0,
    early_max_hours: float = 72.0,
    cooldown_hours: float = 6.0,
) -> tuple[HealthScoreCalibrator, dict[str, Any]]:
    """Grid-search (z_alert, ema_span, persistence) strictly on Validation using our locked hierarchy."""
    cal = HealthScoreCalibrator(alert_threshold=65.0).fit_normal_reference(train_normal_raw_scores)
    z_train = cal.raw_to_z(train_normal_raw_scores)
    z_val = cal.raw_to_z(val_raw_scores)

    # Build adaptive candidate thresholds covering both bounded (IForest) & heavy-tailed (PCA/AE) scores
    train_q = np.percentile(z_train, [98.0, 99.0, 99.5, 99.8, 99.9, 99.95])
    val_q = np.percentile(z_val, np.linspace(80.0, 99.8, 25))
    hi = max(float(np.percentile(z_val, 99.95)), float(train_q[-1]) * 5.0, 4.0)
    log_grid = np.geomspace(1.5, hi, 35)
    z_candidates = np.unique(np.round(np.concatenate([train_q, val_q, log_grid]), 4))
    z_candidates = z_candidates[z_candidates >= 1.5]

    best_key = None
    best_params = None
    best_metrics = None

    for ema_span in ema_grid:
        z_smooth = causal_ema(z_val, span=ema_span)
        for pers in persistence_grid:
            for z_alert in z_candidates:
                k = float(-np.log(0.65) / z_alert)
                health = np.clip(100.0 * np.exp(-k * np.maximum(0.0, z_smooth)), 0.0, 100.0).astype(np.float32)
                alert = apply_persistence(health < 65.0, pers)
                metrics = evaluate_predictions(
                    val_meta_df,
                    health,
                    alert,
                    early_min_hours=early_min_hours,
                    early_max_hours=early_max_hours,
                    cooldown_hours=cooldown_hours,
                )

                # Locked ranking hierarchy:
                # 1. Maximize breakdowns caught (Gate 1)
                # 2. Minimize false_alarms_per_week (Primary)
                # 3. Prefer clean lead time inside [6h, 48h] (or higher min lead time)
                # 4. Prefer higher z_alert (wider healthy margin) & shorter persistence for responsiveness
                caught = metrics["breakdowns_caught"]
                fa_wk = metrics["false_alarms_per_week"]
                min_lead = metrics["min_lead_time_hours"] or 0.0
                med_lead = metrics["median_lead_time_hours"] or 0.0
                # Reward actionable lead time (capped at 48h so 71h doesn't beat a tighter 24h warning)
                actionable_lead = min(min_lead, 48.0) + 0.1 * min(med_lead, 48.0)

                rank_key = (
                    caught,
                    -round(fa_wk, 3),
                    round(actionable_lead, 2),
                    round(float(z_alert), 4),
                    -pers,
                )
                if best_key is None or rank_key > best_key:
                    best_key = rank_key
                    best_params = (float(z_alert), int(ema_span), int(pers))
                    best_metrics = metrics

    assert best_params is not None and best_metrics is not None
    cal.set_operating_point(*best_params)
    return cal, best_metrics


def rollup_feature_attributions(
    feature_scores: np.ndarray,
    feature_sensor_idx: np.ndarray,
    sensor_names: list[str],
    feature_names: list[str] | None = None,
    top_k: int = 3,
) -> list[list[dict[str, Any]]]:
    """Roll up non-negative per-feature attributions (B, F) into Top-K raw sensors per row."""
    scores = np.maximum(np.asarray(feature_scores, dtype=np.float64), 0.0)
    n_rows, _ = scores.shape
    n_sensors = len(sensor_names)
    sensor_totals = np.zeros((n_rows, n_sensors), dtype=np.float64)
    np.add.at(sensor_totals, (slice(None), feature_sensor_idx), scores)

    results: list[list[dict[str, Any]]] = []
    for i in range(n_rows):
        row_tot = float(sensor_totals[i].sum())
        top_idx = np.argsort(sensor_totals[i])[::-1][:top_k]
        row_items = []
        for s_idx in top_idx:
            val = float(sensor_totals[i, s_idx])
            share_pct = round(100.0 * val / row_tot, 1) if row_tot > 0 else 0.0
            driver_feat = None
            if feature_names is not None:
                f_mask = np.where(feature_sensor_idx == s_idx)[0]
                best_f = f_mask[int(np.argmax(scores[i, f_mask]))]
                driver_feat = feature_names[best_f]
            row_items.append(
                {
                    "sensor": sensor_names[int(s_idx)],
                    "share_pct": share_pct,
                    "score": round(val, 4),
                    "top_feature": driver_feat,
                }
            )
        results.append(row_items)
    return results


def top_k_sensor_attributions(
    sensor_scores: np.ndarray,
    sensor_names: list[str],
    top_k: int = 3,
) -> list[list[dict[str, Any]]]:
    """Extract Top-K raw sensors directly from per-sensor non-negative scores (B, S)."""
    scores = np.maximum(np.asarray(sensor_scores, dtype=np.float64), 0.0)
    results: list[list[dict[str, Any]]] = []
    for i in range(len(scores)):
        row_tot = float(scores[i].sum())
        top_idx = np.argsort(scores[i])[::-1][:top_k]
        results.append(
            [
                {
                    "sensor": sensor_names[int(s_idx)],
                    "share_pct": round(100.0 * float(scores[i, s_idx]) / row_tot, 1) if row_tot > 0 else 0.0,
                    "score": round(float(scores[i, s_idx]), 4),
                    "top_feature": f"{sensor_names[int(s_idx)]}__60m_waveform",
                }
                for s_idx in top_idx
            ]
        )
    return results