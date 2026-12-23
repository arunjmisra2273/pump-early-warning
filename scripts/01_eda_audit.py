"""
It audits five things we need to see before locking any preprocessing or split rules:

1. **Timestamp integrity:** Monotonicity, duplicate timestamps, and any gap != 1 minute.
2. **Breakdown & recovery map:** Exact timestamps of all 7 `BROKEN` rows, duration of each subsequent `RECOVERING` episode, and clean `NORMAL` runtime between events.
3. **Status- & time-conditioned missingness:** Overall `% NaN`, `% NaN` by `machine_status`, `% NaN` in the **24h pre-`BROKEN` window** (to catch sensors that go dark right before failure), `% NaN` across the first half vs. second half of the timeline (to catch late-period dropouts like `sensor_50`), plus max consecutive NaN streak and zero-variance checks.
4. **Subsystem clustering (on clean `NORMAL` rows):** Spearman correlation + hierarchical clustering to see natural sensor groups (which also anchors the 15 CMMS repair logs later).
5. **Candidate 3-way chronological splits:** Exact cutpoints (with clean `NORMAL` margins away from `RECOVERING` and 72-hour pre-failure horizons) comparing breakdown counts and clean `NORMAL` weeks across Train / Val / Locked Test.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform


RAW_CSV = Path("data/raw/sensor.csv")
REPORT_DIR = Path("reports/eda")


def max_nan_streak(is_na: np.ndarray) -> tuple[int, int | None, int | None]:
    if not is_na.any():
        return 0, None, None
    padded = np.concatenate(([False], is_na, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    lengths = ends - starts
    idx = int(np.argmax(lengths))
    return int(lengths[idx]), int(starts[idx]), int(ends[idx] - 1)


def extract_breakdowns(df: pd.DataFrame) -> list[dict]:
    broken_idx = df.index[df["machine_status"] == "BROKEN"].tolist()
    events = []
    prev_recovery_end = df["timestamp"].iloc[0]

    for i, idx in enumerate(broken_idx, start=1):
        b_ts = df["timestamp"].iloc[idx]
        # Walk forward through consecutive BROKEN / RECOVERING rows
        j = idx + 1
        while j < len(df) and df["machine_status"].iloc[j] != "NORMAL":
            j += 1
        rec_end_idx = j - 1
        rec_end_ts = df["timestamp"].iloc[rec_end_idx]
        rec_minutes = int(rec_end_idx - idx)
        normal_since_prev_hrs = (b_ts - prev_recovery_end).total_seconds() / 3600.0

        events.append(
            {
                "event_id": i,
                "broken_row": int(idx),
                "broken_timestamp": str(b_ts),
                "recovery_end_row": int(rec_end_idx),
                "recovery_end_timestamp": str(rec_end_ts),
                "recovery_minutes": rec_minutes,
                "recovery_hours": round(rec_minutes / 60.0, 2),
                "normal_run_before_hours": round(normal_since_prev_hrs, 2),
                "normal_run_before_days": round(normal_since_prev_hrs / 24.0, 2),
            }
        )
        prev_recovery_end = rec_end_ts
    return events


def audit_sensors(df: pd.DataFrame, sensor_cols: list[str], events: list[dict]) -> pd.DataFrame:
    n = len(df)
    mid = n // 2
    status = df["machine_status"]

    # Mask for 24h strictly before each BROKEN timestamp (while labeled NORMAL)
    pre24_mask = np.zeros(n, dtype=bool)
    for ev in events:
        b = ev["broken_row"]
        start = max(0, b - 24 * 60)
        pre24_mask[start:b] = True
    pre24_mask &= (status == "NORMAL").to_numpy()

    normal_mask = (status == "NORMAL").to_numpy()
    rec_mask = (status == "RECOVERING").to_numpy()
    broken_mask = (status == "BROKEN").to_numpy()

    rows = []
    for col in sensor_cols:
        s = df[col]
        na = s.isna().to_numpy()
        streak_len, streak_start, streak_end = max_nan_streak(na)
        norm_streak_len, _, _ = max_nan_streak(na & normal_mask)

        valid = s.dropna()
        std_val = float(valid.std()) if len(valid) > 1 else 0.0
        iqr_val = float(valid.quantile(0.75) - valid.quantile(0.25)) if len(valid) > 0 else 0.0

        rows.append(
            {
                "sensor": col,
                "na_pct_total": round(100.0 * na.mean(), 3),
                "na_pct_first_half": round(100.0 * na[:mid].mean(), 3),
                "na_pct_second_half": round(100.0 * na[mid:].mean(), 3),
                "na_pct_normal": round(100.0 * na[normal_mask].mean(), 3),
                "na_pct_pre24h_normal": round(100.0 * na[pre24_mask].mean(), 3),
                "na_pct_recovering": round(100.0 * na[rec_mask].mean(), 3),
                "na_count_broken": int(na[broken_mask].sum()),
                "max_na_streak_min": streak_len,
                "max_na_streak_hrs": round(streak_len / 60.0, 2),
                "max_na_streak_start": str(df["timestamp"].iloc[streak_start]) if streak_start is not None else "",
                "max_na_streak_end": str(df["timestamp"].iloc[streak_end]) if streak_end is not None else "",
                "max_na_streak_normal_min": norm_streak_len,
                "nunique": int(valid.nunique()),
                "std": round(std_val, 4),
                "iqr": round(iqr_val, 4),
            }
        )
    return pd.DataFrame(rows)


def cluster_sensors(df: pd.DataFrame, active_cols: list[str], out_path: Path) -> dict[str, list[str]]:
    # Use clean NORMAL rows in the first half only to inspect physical clusters without peeking at test
    sub = df.iloc[: len(df) // 2]
    norm = sub.loc[sub["machine_status"] == "NORMAL", active_cols]
    # Subsample every 5 minutes for fast Spearman correlation
    corr = norm.iloc[::5].corr(method="spearman").fillna(0.0)
    dist = 1.0 - corr.abs().to_numpy()
    dist = np.clip((dist + dist.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)

    Z = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(Z)
    ordered_cols = [active_cols[i] for i in order]
    labels = fcluster(Z, t=0.55, criterion="distance")

    clusters: dict[str, list[str]] = {}
    for col, cid in zip(active_cols, labels):
        clusters.setdefault(f"cluster_{int(cid)}", []).append(col)

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        corr.loc[ordered_cols, ordered_cols],
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        cbar_kws={"shrink": 0.75, "label": "Spearman Correlation"},
        ax=ax,
    )
    ax.set_title("Active Sensor Correlation Matrix (Hierarchical Order — First-Half NORMAL Only)", pad=12)
    ax.tick_params(axis="both", labelsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return clusters


def plot_timeline(df: pd.DataFrame, audit_df: pd.DataFrame, events: list[dict], out_path: Path) -> None:
    # Downsample to hourly for clean visual overview
    hourly = df.set_index("timestamp")
    status_code = hourly["machine_status"].map({"NORMAL": 0, "RECOVERING": 1, "BROKEN": 2})
    status_h = status_code.resample("1h").max()

    flagged = audit_df.loc[audit_df["na_pct_total"] > 1.0, "sensor"].tolist()
    if not flagged:
        flagged = ["sensor_00", "sensor_15", "sensor_50", "sensor_51"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})

    # Top panel: Machine status & breakdowns
    axes[0].fill_between(status_h.index, 0, (status_h == 1).astype(int), color="#f59e0b", alpha=0.55, label="RECOVERING")
    for ev in events:
        ts = pd.Timestamp(ev["broken_timestamp"])
        axes[0].axvline(ts, color="#dc2626", linewidth=1.6, linestyle="--")
        axes[0].text(ts, 1.05, f"B{ev['event_id']}", color="#dc2626", fontsize=9, fontweight="bold", ha="center")
    axes[0].set_ylim(0, 1.25)
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["NORMAL", "RECOVERING"])
    axes[0].set_title("Water Pump Timeline: 7 Breakdowns (B1–B7) & High-Missingness Sensor Dropouts")
    axes[0].legend(loc="upper right")

    # Bottom panel: Hourly missingness heatmap for sensors with >1% missingness
    na_hourly = hourly[flagged].isna().resample("6h").mean().T
    im = axes[1].imshow(
        na_hourly.to_numpy(),
        aspect="auto",
        cmap="magma_r",
        vmin=0.0,
        vmax=1.0,
        extent=[
            matplotlib.dates.date2num(na_hourly.columns[0]),
            matplotlib.dates.date2num(na_hourly.columns[-1]),
            len(flagged) - 0.5,
            -0.5,
        ],
    )
    axes[1].set_yticks(range(len(flagged)))
    axes[1].set_yticklabels(flagged, fontsize=8)
    axes[1].xaxis_date()
    axes[1].set_ylabel("Sensors (>1% NaN)")
    cbar = fig.colorbar(im, ax=axes[1], orientation="vertical", pad=0.01)
    cbar.set_label("6h Missing Fraction")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def propose_splits(df: pd.DataFrame, events: list[dict]) -> list[dict]:
    """Build clean 3-way split candidates placing cutpoints safely after recovery and >72h before next failure."""
    proposals = []
    # Candidate A: Train covers B1-B4 (clean NORMAL fit), Val covers B5, Test covers B6-B7
    # Candidate B: Train covers B1-B3, Val covers B4-B5, Test covers B6-B7
    configs = [
        ("Option A (Train: B1-B4 | Val: B5 | Test: B6-B7)", 4, 5),
        ("Option B (Train: B1-B3 | Val: B4-B5 | Test: B6-B7)", 3, 5),
    ]
    for name, train_last_ev, val_last_ev in configs:
        # Cut 24h after recovery end of train_last_ev and val_last_ev
        t_cut = pd.Timestamp(events[train_last_ev - 1]["recovery_end_timestamp"]) + pd.Timedelta(hours=24)
        v_cut = pd.Timestamp(events[val_last_ev - 1]["recovery_end_timestamp"]) + pd.Timedelta(hours=24)

        # Verify >72h margin before next breakdown
        next_val_b = pd.Timestamp(events[train_last_ev]["broken_timestamp"])
        next_test_b = pd.Timestamp(events[val_last_ev]["broken_timestamp"])
        val_lead_margin_h = (next_val_b - t_cut).total_seconds() / 3600.0
        test_lead_margin_h = (next_test_b - v_cut).total_seconds() / 3600.0

        slices = {
            "train": df[df["timestamp"] < t_cut],
            "val": df[(df["timestamp"] >= t_cut) & (df["timestamp"] < v_cut)],
            "test": df[df["timestamp"] >= v_cut],
        }
        stats = {}
        for k, part in slices.items():
            stats[k] = {
                "start": str(part["timestamp"].iloc[0]),
                "end": str(part["timestamp"].iloc[-1]),
                "rows": int(len(part)),
                "days": round(len(part) / 1440.0, 2),
                "normal_days": round(int((part["machine_status"] == "NORMAL").sum()) / 1440.0, 2),
                "recovering_hours": round(int((part["machine_status"] == "RECOVERING").sum()) / 60.0, 2),
                "breakdowns": int((part["machine_status"] == "BROKEN").sum()),
            }
        proposals.append(
            {
                "name": name,
                "train_val_cut": str(t_cut),
                "val_test_cut": str(v_cut),
                "val_first_breakdown_margin_hours": round(val_lead_margin_h, 1),
                "test_first_breakdown_margin_hours": round(test_lead_margin_h, 1),
                "splits": stats,
            }
        )
    return proposals


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_CSV)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]

    # 1. Timestamp integrity
    diffs = df["timestamp"].diff().dropna()
    is_monotonic = bool(df["timestamp"].is_monotonic_increasing)
    n_dupes = int(df["timestamp"].duplicated().sum())
    non_1min = diffs[diffs != pd.Timedelta(minutes=1)]

    print("=== 1. DATASET & TIMESTAMP INTEGRITY ===")
    print(f"Rows       : {len(df):,} | Sensors: {len(sensor_cols)}")
    print(f"Time span  : {df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]} ({len(df)/1440:.1f} days)")
    print(f"Monotonic  : {is_monotonic} | Duplicates: {n_dupes} | Non-1min gaps: {len(non_1min)}")
    print("Status counts:")
    for st, cnt in df["machine_status"].value_counts(dropna=False).items():
        print(f"  {st:<12}: {cnt:>7,} ({100*cnt/len(df):.3f}%)")

    # 2. Breakdowns
    events = extract_breakdowns(df)
    print("\n=== 2. BREAKDOWN & RECOVERY EVENTS ===")
    ev_df = pd.DataFrame(events)
    print(
        ev_df[
            [
                "event_id",
                "broken_timestamp",
                "recovery_hours",
                "normal_run_before_days",
                "recovery_end_timestamp",
            ]
        ].to_string(index=False)
    )

    # Check for orphan RECOVERING episodes not linked to BROKEN
    rec_starts = (df["machine_status"] == "RECOVERING") & (df["machine_status"].shift(1) != "RECOVERING")
    orphan_rec = df.loc[rec_starts & (df["machine_status"].shift(1) != "BROKEN"), "timestamp"].tolist()
    print(f"Orphan RECOVERING starts (not immediately after BROKEN): {len(orphan_rec)}")

    # 3. Missingness & Dead-Channel Audit
    audit_df = audit_sensors(df, sensor_cols, events)
    audit_df.to_csv(REPORT_DIR / "sensor_audit.csv", index=False)

    print("\n=== 3. SENSORS WITH >0.1% MISSINGNESS OR LONG GAPS (>15m) OR ZERO VARIANCE ===")
    notable = audit_df[
        (audit_df["na_pct_total"] > 0.1)
        | (audit_df["max_na_streak_min"] > 15)
        | (audit_df["std"] == 0.0)
    ].sort_values("na_pct_total", ascending=False)
    cols_show = [
        "sensor",
        "na_pct_total",
        "na_pct_first_half",
        "na_pct_second_half",
        "na_pct_normal",
        "na_pct_pre24h_normal",
        "na_pct_recovering",
        "max_na_streak_hrs",
        "std",
    ]
    print(notable[cols_show].to_string(index=False))

    # Provisional active set (strictly for clustering plot; final drop list decided after review)
    provisional_drop = audit_df.loc[
        (audit_df["na_pct_total"] > 5.0) | (audit_df["std"] == 0.0), "sensor"
    ].tolist()
    provisional_active = [c for c in sensor_cols if c not in provisional_drop]
    print(f"\nProvisional drop (>5% NaN or 0 std): {provisional_drop}")
    print(f"Remaining active sensors           : {len(provisional_active)}")

    # 4. Subsystem clustering & timeline visuals
    clusters = cluster_sensors(df, provisional_active, REPORT_DIR / "sensor_correlation_clusters.png")
    plot_timeline(df, audit_df, events, REPORT_DIR / "timeline_breakdowns.png")

    print("\n=== 4. SENSOR CORRELATION CLUSTERS (First-Half NORMAL) ===")
    for cname, members in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
        print(f"  {cname:<12} ({len(members):>2}): {', '.join(members)}")

    # 5. Split proposals
    proposals = propose_splits(df, events)
    print("\n=== 5. CANDIDATE 3-WAY CHRONOLOGICAL SPLITS ===")
    for prop in proposals:
        print(f"\n{prop['name']}")
        print(
            f"  Cutpoints: Train/Val = {prop['train_val_cut']} (margin to next B: {prop['val_first_breakdown_margin_hours']}h) | "
            f"Val/Test = {prop['val_test_cut']} (margin to next B: {prop['test_first_breakdown_margin_hours']}h)"
        )
        for split_name, st in prop["splits"].items():
            print(
                f"    {split_name:<5}: {st['start']} -> {st['end']} | "
                f"{st['days']:>5.1f}d total ({st['normal_days']:>5.1f}d NORMAL, {st['recovering_hours']:>5.1f}h RECOV) | "
                f"Breakdowns: {st['breakdowns']}"
            )

    summary = {
        "rows": int(len(df)),
        "sensors_total": len(sensor_cols),
        "timestamp_monotonic": is_monotonic,
        "timestamp_duplicates": n_dupes,
        "non_1min_gaps": int(len(non_1min)),
        "orphan_recovering_count": len(orphan_rec),
        "provisional_drop_sensors": provisional_drop,
        "provisional_active_count": len(provisional_active),
        "events": events,
        "clusters": clusters,
        "split_proposals": proposals,
    }
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[SAVED] {REPORT_DIR / 'eda_summary.json'}, sensor_audit.csv, timeline_breakdowns.png, sensor_correlation_clusters.png")


if __name__ == "__main__":
    main()

# python scripts/01_eda_audit.py