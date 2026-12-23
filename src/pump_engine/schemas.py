from __future__ import annotations

from pydantic import BaseModel, Field


class SensorAttribution(BaseModel):
    sensor: str
    share_pct: float
    score: float
    top_feature: str | None = None


class AlertEpisode(BaseModel):
    episode_id: int
    start_timestamp: str
    end_timestamp: str
    duration_minutes: int
    min_health_score: float
    onset_top_sensors: list[SensorAttribution]


class TelemetryPoint(BaseModel):
    timestamp: str
    health_score: float
    alert_active: bool
    machine_status: str | None = None


class ReplaySummary(BaseModel):
    model_id: str
    model_type: str
    rows_processed: int
    downsample_minutes: int
    elapsed_seconds: float
    alert_threshold: float
    persistence_minutes: int
    alert_episodes_count: int
    total_alert_minutes: int
    min_health_score: float
    median_health_score: float


class ReplayResponse(BaseModel):
    summary: ReplaySummary
    episodes: list[AlertEpisode]
    series: list[TelemetryPoint]


class WindowScoreResponse(BaseModel):
    timestamp: str
    health_score: float
    raw_anomaly_score: float
    is_below_threshold: bool
    alert_threshold: float
    top_sensors: list[SensorAttribution] = Field(default_factory=list)