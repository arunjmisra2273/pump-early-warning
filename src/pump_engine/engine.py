from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pump_engine.config import PipelineConfig
from pump_engine.preprocessing import CausalImputer, RobustFeatureScaler
from pump_engine.runners import ONNXSeqAERunner
from pump_engine.schemas import (
    AlertEpisode,
    ReplayResponse,
    ReplaySummary,
    SensorAttribution,
    TelemetryPoint,
    WindowScoreResponse,
)
from pump_engine.scoring import HealthScoreCalibrator, apply_persistence, group_episodes


class PumpEarlyWarningEngine:
    """Portable, zero-PyTorch inference engine for FastAPI batch replay and live telemetry scoring.

    Load once at FastAPI startup (e.g. inside lifespan) via:
        engine = PumpEarlyWarningEngine.from_local("artifacts/pump_cnn1d_v1")
        # or
        engine = PumpEarlyWarningEngine.from_pretrained("<hf-user>/pump-early-warning-cnn1d")
    """

    def __init__(
        self,
        manifest: dict[str, Any],
        cfg: PipelineConfig,
        imputer: CausalImputer,
        raw_scaler: RobustFeatureScaler,
        calibrator: HealthScoreCalibrator,
        runner: ONNXSeqAERunner,
    ) -> None:
        self.manifest = manifest
        self.cfg = cfg
        self.imputer = imputer
        self.raw_scaler = raw_scaler
        self.calibrator = calibrator
        self.runner = runner

    @classmethod
    def from_local(cls, bundle_dir: str | Path) -> "PumpEarlyWarningEngine":
        root = Path(bundle_dir)
        manifest = json.loads((root / "manifest.json").read_text())
        preproc = json.loads((root / "preprocessing.json").read_text())
        cal_payload = json.loads((root / "calibrator.json").read_text())

        cfg = PipelineConfig(**preproc["config"])
        imputer = CausalImputer.from_dict(preproc["imputer"])
        raw_scaler = RobustFeatureScaler.from_dict(preproc["raw_scaler"])
        calibrator = HealthScoreCalibrator.from_dict(cal_payload)
        runner = ONNXSeqAERunner.load(root)

        return cls(
            manifest=manifest,
            cfg=cfg,
            imputer=imputer,
            raw_scaler=raw_scaler,
            calibrator=calibrator,
            runner=runner,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | None = None,
    ) -> "PumpEarlyWarningEngine":
        """Download and load a versioned bundle directly from Hugging Face Hub."""
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required for from_pretrained(). Install with: pip install huggingface_hub"
            ) from exc

        local_dir = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir else None,
            token=token,
            allow_patterns=[
                "manifest.json",
                "preprocessing.json",
                "calibrator.json",
                "model_meta.json",
                "model.onnx",
            ],
        )
        return cls.from_local(local_dir)

    def _prepare_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        work = df.copy()
        if "Unnamed: 0" in work.columns:
            work = work.drop(columns=["Unnamed: 0"])
        if "timestamp" in work.columns:
            work["timestamp"] = pd.to_datetime(work["timestamp"])
            work = work.sort_values("timestamp").reset_index(drop=True)
        else:
            work["timestamp"] = pd.date_range("2018-01-01", periods=len(work), freq="1min")

        imputed = self.imputer.transform(work)
        scaled = self.raw_scaler.transform(imputed.to_numpy(dtype=np.float64))
        return work, scaled

    def replay_dataframe(
        self,
        df: pd.DataFrame,
        alert_threshold: float | None = None,
        persistence_minutes: int | None = None,
        cooldown_hours: float | None = None,
        downsample_minutes: int = 1,
        top_k: int = 3,
    ) -> ReplayResponse:
        """Run full Style A early-warning replay over a telemetry DataFrame."""
        t0 = time.perf_counter()
        work, scaled = self._prepare_dataframe(df)
        raw_scores = self.runner.score_raw(scaled, trim_prefix=0)
        health, _ = self.calibrator.transform(raw_scores)

        thr = float(self.calibrator.alert_threshold if alert_threshold is None else alert_threshold)
        pers = int(self.calibrator.persistence_min if persistence_minutes is None else persistence_minutes)
        cool_h = float(self.cfg.alert_cooldown_hours if cooldown_hours is None else cooldown_hours)
        alert = apply_persistence(health < thr, pers)

        # Group alert episodes & compute instant ONNX Top-3 attributions at each onset
        alert_idx = np.where(alert)[0]
        ep_spans = group_episodes(alert_idx, cooldown_min=int(round(cool_h * 60)))
        episodes: list[AlertEpisode] = []

        if ep_spans:
            onset_positions = [s for s, _ in ep_spans]
            onset_attrs = self.runner.explain_positions(
                scaled, onset_positions, self.cfg.active_sensors, trim_prefix=0, top_k=top_k
            )
            ts_series = work["timestamp"]
            for ep_num, ((s, e), attr_list) in enumerate(zip(ep_spans, onset_attrs), start=1):
                episodes.append(
                    AlertEpisode(
                        episode_id=ep_num,
                        start_timestamp=str(ts_series.iloc[s]),
                        end_timestamp=str(ts_series.iloc[e]),
                        duration_minutes=int(e - s + 1),
                        min_health_score=round(float(np.min(health[s : e + 1])), 2),
                        onset_top_sensors=[SensorAttribution(**a) for a in attr_list],
                    )
                )

        # Optional downsampling for lightweight UI chart payloads (preserves min health & any alert)
        step = max(1, int(downsample_minutes))
        has_status = "machine_status" in work.columns
        if step == 1:
            series = [
                TelemetryPoint(
                    timestamp=str(work["timestamp"].iloc[i]),
                    health_score=round(float(health[i]), 2),
                    alert_active=bool(alert[i]),
                    machine_status=str(work["machine_status"].iloc[i]) if has_status else None,
                )
                for i in range(len(work))
            ]
        else:
            h_min = pd.Series(health).rolling(step, min_periods=1).min().to_numpy()[::step]
            a_any = pd.Series(alert.astype(int)).rolling(step, min_periods=1).max().to_numpy()[::step] > 0
            idx_ds = np.arange(0, len(work), step)
            series = [
                TelemetryPoint(
                    timestamp=str(work["timestamp"].iloc[i]),
                    health_score=round(float(h_min[k]), 2),
                    alert_active=bool(a_any[k]),
                    machine_status=str(work["machine_status"].iloc[i]) if has_status else None,
                )
                for k, i in enumerate(idx_ds)
            ]

        elapsed = round(time.perf_counter() - t0, 3)
        summary = ReplaySummary(
            model_id=self.manifest["model_id"],
            model_type=self.manifest["model_type"],
            rows_processed=int(len(work)),
            downsample_minutes=step,
            elapsed_seconds=elapsed,
            alert_threshold=thr,
            persistence_minutes=pers,
            alert_episodes_count=len(episodes),
            total_alert_minutes=int(alert.sum()),
            min_health_score=round(float(np.min(health)), 2) if len(health) else 100.0,
            median_health_score=round(float(np.median(health)), 2) if len(health) else 100.0,
        )
        return ReplayResponse(summary=summary, episodes=episodes, series=series)

    def replay_csv(self, source: str | Path | bytes, **kwargs: Any) -> ReplayResponse:
        """Accept a CSV file path or raw uploaded bytes (FastAPI UploadFile.read())."""
        if isinstance(source, (bytes, bytearray)):
            df = pd.read_csv(BytesIO(source))
        else:
            df = pd.read_csv(source)
        return self.replay_dataframe(df, **kwargs)

    def score_latest_window(
        self,
        recent_df: pd.DataFrame,
        alert_threshold: float | None = None,
        top_k: int = 3,
    ) -> WindowScoreResponse:
        """Score a real-time rolling buffer (up to last 60 minutes) for streaming FastAPI endpoints."""
        if len(recent_df) == 0:
            raise ValueError("recent_df must contain at least 1 telemetry row.")
        tail = recent_df.iloc[-self.runner.window_len :].copy()
        work, scaled = self._prepare_dataframe(tail)
        last_pos = len(scaled) - 1

        # Score the final window ending at last_pos
        raw_scores = self.runner.score_raw(scaled, trim_prefix=0)
        health, _ = self.calibrator.transform(raw_scores)
        thr = float(self.calibrator.alert_threshold if alert_threshold is None else alert_threshold)
        attrs = self.runner.explain_positions(
            scaled, [last_pos], self.cfg.active_sensors, trim_prefix=0, top_k=top_k
        )[0]

        h_val = round(float(health[last_pos]), 2)
        return WindowScoreResponse(
            timestamp=str(work["timestamp"].iloc[last_pos]),
            health_score=h_val,
            raw_anomaly_score=round(float(raw_scores[last_pos]), 6),
            is_below_threshold=bool(h_val < thr),
            alert_threshold=thr,
            top_sensors=[SensorAttribution(**a) for a in attrs],
        )