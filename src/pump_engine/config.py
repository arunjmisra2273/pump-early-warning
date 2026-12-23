from __future__ import annotations

from pydantic import BaseModel, Field


DROPPED_SENSORS: tuple[str, ...] = ("sensor_15", "sensor_50", "sensor_51")

ACTIVE_SENSORS: tuple[str, ...] = tuple(
    f"sensor_{i:02d}" for i in range(52) if f"sensor_{i:02d}" not in DROPPED_SENSORS
)

ROLLING_WINDOWS: tuple[int, ...] = (15, 60, 360)  # 15m, 1h, 6h (in 1-min rows)
ROLLING_STATS: tuple[str, ...] = ("mean", "std", "slope", "range")


class PipelineConfig(BaseModel):
    active_sensors: list[str] = Field(default_factory=lambda: list(ACTIVE_SENSORS))
    dropped_sensors: list[str] = Field(default_factory=lambda: list(DROPPED_SENSORS))
    ffill_limit: int = 15
    rolling_windows: list[int] = Field(default_factory=lambda: list(ROLLING_WINDOWS))
    rolling_stats: list[str] = Field(default_factory=lambda: list(ROLLING_STATS))
    seq_window_len: int = 60
    clip_bound: float = 50.0

    # Locked Option B midnight chronological cutpoints
    train_val_cut: str = "2018-05-21 00:00:00"
    val_test_cut: str = "2018-07-05 00:00:00"

    # Clean NORMAL training exclusion buffers (minutes)
    pre_failure_buffer_min: int = 24 * 60
    post_recovery_buffer_min: int = 6 * 60
    dl_earlystop_frac: float = 0.15

    # Operational evaluation contract
    early_warning_min_hours: float = 1.0
    early_warning_max_hours: float = 72.0
    alert_cooldown_hours: float = 6.0

    @property
    def max_rolling_window(self) -> int:
        return max(self.rolling_windows)