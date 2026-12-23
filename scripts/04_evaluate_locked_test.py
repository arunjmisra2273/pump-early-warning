from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pump_engine.config import PipelineConfig
from pump_engine.runners import IForestRunner, ONNXFeatureAERunner, ONNXSeqAERunner, PCARunner
from pump_engine.scoring import HealthScoreCalibrator, evaluate_predictions
from pump_engine.splits import extract_breakdown_windows


CACHE_DIR = Path("data/cache")
CANDIDATES_DIR = Path("artifacts/candidates")
VAL_REPORT = Path("reports/validation/val_benchmark.json")
BENCH_DIR = Path("reports/benchmark")


def count_steady_state_fa(
    meta_df: pd.DataFrame,
    metrics: dict[str, Any],
    post_recovery_grace_min: int = 360,
) -> tuple[int, float]:
    """Count false-alarm episodes that do NOT start inside a post-recovery restart grace period."""
    events = extract_breakdown_windows(meta_df)
    steady = 0
    for ep in metrics["false_alarm_episode_windows"]:
        s = ep["start_pos"]
        in_restart = any(0 <= (s - ev["recovery_end_pos"]) <= post_recovery_grace_min for ev in events)
        if not in_restart:
            steady += 1
    weeks = metrics["eligible_normal_weeks"]
    return steady, round(steady / weeks, 3) if weeks > 0 else 0.0


def audit_attribution_stability(
    runner: Any,
    breakdown_details: list[dict[str, Any]],
    X_test: np.ndarray,
    S_test_pref: np.ndarray,
    feature_sensor_idx: np.ndarray,
    sensor_names: list[str],
    feature_names: list[str],
    prefix_len: int,
) -> dict[str, Any]:
    """Evaluate Top-3 sensor attribution & consistency across the first 2h of each caught alert."""
    per_event = []
    top1_scores = []
    jacc_scores = []

    for bd in breakdown_details:
        t0 = bd["first_alert_pos"]
        b = bd["broken_pos"]
        if t0 is None:
            per_event.append(
                {
                    "local_event_id": bd["local_event_id"],
                    "caught": False,
                    "onset_top3": [],
                    "top1_consistency": None,
                    "top3_jaccard": None,
                }
            )
            continue

        offsets = [0, 15, 30, 60, 120]
        positions = [t0 + off for off in offsets if t0 + off < b]
        if runner.input_mode == "rolling_features":
            exps = runner.explain_rows(X_test[positions], feature_sensor_idx, sensor_names, feature_names, top_k=3)
        else:
            exps = runner.explain_positions(S_test_pref, positions, sensor_names, trim_prefix=prefix_len, top_k=3)

        base_top1 = exps[0][0]["sensor"]
        base_set = {item["sensor"] for item in exps[0]}
        top1_cons = float(np.mean([e[0]["sensor"] == base_top1 for e in exps]))
        jacc = float(
            np.mean(
                [
                    len(base_set & {item["sensor"] for item in e}) / len(base_set | {item["sensor"] for item in e})
                    for e in exps
                ]
            )
        )
        top1_scores.append(top1_cons)
        jacc_scores.append(jacc)

        per_event.append(
            {
                "local_event_id": bd["local_event_id"],
                "caught": True,
                "first_alert_timestamp": bd["first_alert_timestamp"],
                "lead_time_hours": bd["lead_time_hours"],
                "sampled_points": len(positions),
                "onset_top3": exps[0],
                "top1_consistency": round(top1_cons, 3),
                "top3_jaccard": round(jacc, 3),
            }
        )

    return {
        "mean_top1_consistency": round(float(np.mean(top1_scores)), 3) if top1_scores else None,
        "mean_top3_jaccard": round(float(np.mean(jacc_scores)), 3) if jacc_scores else None,
        "events": per_event,
    }


def plot_test_overview(
    test_meta: pd.DataFrame,
    test_curves: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    ts = pd.to_datetime(test_meta["timestamp"])
    status = test_meta["machine_status"].to_numpy()
    broken_ts = ts[status == "BROKEN"].tolist()

    step = 15
    ts_ds = ts.iloc[::step]
    rec_ds = (status == "RECOVERING")[::step]

    fig, axes = plt.subplots(len(test_curves), 1, figsize=(15, 11), sharex=True)
    colors = ["#2563eb", "#059669", "#7c3aed", "#db2777"]

    for ax, (name, (health, alert)), col in zip(axes, test_curves.items(), colors):
        h_ds = pd.Series(health).rolling(step, min_periods=1).min().to_numpy()[::step]
        a_ds = pd.Series(alert.astype(int)).rolling(step, min_periods=1).max().to_numpy()[::step] > 0

        ax.plot(ts_ds, h_ds, color=col, linewidth=1.1, label=f"{name} Health Score")
        ax.axhline(65.0, color="#ef4444", linestyle=":", linewidth=1.0, label="Alert Threshold (65)")
        ax.fill_between(ts_ds, 0, 100, where=rec_ds, color="#f59e0b", alpha=0.25, label="RECOVERING")
        ax.scatter(ts_ds[a_ds], h_ds[a_ds], color="#dc2626", s=10, zorder=5, label="Persistent Alert")

        for idx, b_ts in enumerate(broken_ts, start=6):
            ax.axvline(b_ts, color="#991b1b", linestyle="--", linewidth=1.4)
            ax.axvspan(b_ts - pd.Timedelta(hours=72), b_ts, color="#ef4444", alpha=0.07)
            ax.text(b_ts, 101.5, f"B{idx}", color="#991b1b", fontsize=8.5, fontweight="bold", ha="center")

        ax.set_ylim(-3, 108)
        ax.set_ylabel("Health")
        ax.set_title(name, loc="left", fontsize=10, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8, ncol=4)

    axes[0].set_title(
        "Locked Unseen Test Set (B6, B7 & 37-Day Healthy Tail): 0–100 Health Score & Persistent Alerts",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_breakdown_zoom(
    test_meta: pd.DataFrame,
    winner_name: str,
    winner_curve: tuple[np.ndarray, np.ndarray],
    winner_attr: dict[str, Any],
    baseline_name: str,
    baseline_curve: tuple[np.ndarray, np.ndarray],
    out_path: Path,
) -> None:
    ts = pd.to_datetime(test_meta["timestamp"])
    events = extract_breakdown_windows(test_meta)
    w_health, w_alert = winner_curve
    b_health, _ = baseline_curve

    fig, axes = plt.subplots(1, len(events), figsize=(15, 5), sharey=True)
    if len(events) == 1:
        axes = [axes]

    for ax, ev, attr in zip(axes, events, winner_attr["events"]):
        b_pos = ev["broken_pos"]
        start = max(0, b_pos - 78 * 60)
        end = min(len(test_meta), b_pos + 6 * 60)
        sl = slice(start, end)
        rel_hours = (np.arange(start, end) - b_pos) / 60.0

        ax.plot(rel_hours, b_health[sl], color="#94a3b8", linewidth=1.1, alpha=0.85, label=baseline_name)
        ax.plot(rel_hours, w_health[sl], color="#db2777", linewidth=1.6, label=winner_name)
        ax.axhline(65.0, color="#ef4444", linestyle=":", linewidth=1.1, label="Threshold (65)")
        ax.axvline(0.0, color="#991b1b", linestyle="--", linewidth=1.6, label="BROKEN (t=0h)")
        ax.axvspan(-72.0, -1.0, color="#ef4444", alpha=0.06, label="Early-Warning Horizon (-72h..-1h)")

        if attr["caught"] and attr["lead_time_hours"] is not None:
            lead = attr["lead_time_hours"]
            ax.axvline(-lead, color="#16a34a", linestyle="-.", linewidth=1.4, label=f"Alert Onset (-{lead:.1f}h)")
            top3_txt = "\n".join(
                f"#{i}: {s['sensor']} ({s['share_pct']}%)" for i, s in enumerate(attr["onset_top3"], start=1)
            )
            ax.text(
                0.02,
                0.05,
                f"Top-3 Drivers @ Onset:\n{top3_txt}",
                transform=ax.transAxes,
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
            )

        b_num = 5 + ev["local_event_id"]
        ax.set_title(f"Unseen Breakdown B{b_num} ({ev['broken_timestamp']})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Hours Relative to BROKEN")
        ax.set_xlim(-78, 6)
        ax.set_ylim(-3, 105)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("0–100 Health Score")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Locked Test Early-Warning Replay: Validation Champion vs. Linear PCA Baseline", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    preproc = json.loads((CACHE_DIR / "preprocessing.json").read_text())
    cfg = PipelineConfig(**preproc["config"])
    val_bench = json.loads(VAL_REPORT.read_text())

    sensor_names = cfg.active_sensors
    feature_names = preproc["feature_names"]
    feat_sensor_idx = np.load(CACHE_DIR / "feature_sensor_idx.npy")
    prefix_len = cfg.max_rolling_window

    X_test = np.load(CACHE_DIR / "X_test_feat.npy")
    S_test_pref = np.load(CACHE_DIR / "S_test_with_prefix.npy")
    test_meta = pd.read_csv(CACHE_DIR / "test_meta.csv")
    val_meta = pd.read_csv(CACHE_DIR / "val_meta.csv")

    print(
        f"[INFO] Running SINGLE-SHOT Locked Test evaluation on {len(test_meta):,} rows "
        f"({test_meta['timestamp'].iloc[0]} -> {test_meta['timestamp'].iloc[-1]})..."
    )

    specs = [
        ("ml1_pca", PCARunner.load(CANDIDATES_DIR / "ml1_pca")),
        ("ml2_iforest", IForestRunner.load(CANDIDATES_DIR / "ml2_iforest")),
        ("dl1_mlp_dae", ONNXFeatureAERunner.load(CANDIDATES_DIR / "dl1_mlp_dae")),
        ("dl2_cnn1d_ae", ONNXSeqAERunner.load(CANDIDATES_DIR / "dl2_cnn1d_ae")),
    ]

    full_results: dict[str, Any] = {}
    test_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    table_rows: list[dict[str, Any]] = []

    for key, runner in specs:
        vinfo = val_bench[key]
        display_name = vinfo["display_name"]
        cal = HealthScoreCalibrator.from_dict(vinfo["calibrator"])

        # Score Locked Test on CPU and time full 58-day replay
        t0 = time.perf_counter()
        if runner.input_mode == "rolling_features":
            raw_test = runner.score_raw(X_test)
        else:
            raw_test = runner.score_raw(S_test_pref, trim_prefix=prefix_len)
        health_test, alert_test = cal.transform(raw_test)
        infer_sec = time.perf_counter() - t0
        test_curves[display_name] = (health_test, alert_test)

        test_metrics = evaluate_predictions(
            test_meta,
            health_test,
            alert_test,
            early_min_hours=cfg.early_warning_min_hours,
            early_max_hours=cfg.early_warning_max_hours,
            cooldown_hours=cfg.alert_cooldown_hours,
        )
        val_steady_eps, val_steady_wk = count_steady_state_fa(val_meta, vinfo["val_metrics"])
        test_steady_eps, test_steady_wk = count_steady_state_fa(test_meta, test_metrics)

        t_exp0 = time.perf_counter()
        attr_audit = audit_attribution_stability(
            runner=runner,
            breakdown_details=test_metrics["breakdown_details"],
            X_test=X_test,
            S_test_pref=S_test_pref,
            feature_sensor_idx=feat_sensor_idx,
            sensor_names=sensor_names,
            feature_names=feature_names,
            prefix_len=prefix_len,
        )
        explain_sec = time.perf_counter() - t_exp0

        full_results[key] = {
            "display_name": display_name,
            "artifact_size_kb": vinfo["artifact_size_kb"],
            "calibrator": vinfo["calibrator"],
            "val_metrics": vinfo["val_metrics"],
            "val_steady_fa_episodes": val_steady_eps,
            "val_steady_fa_per_week": val_steady_wk,
            "test_cpu_infer_seconds": round(infer_sec, 2),
            "test_explain_seconds": round(explain_sec, 3),
            "test_metrics": test_metrics,
            "test_steady_fa_episodes": test_steady_eps,
            "test_steady_fa_per_week": test_steady_wk,
            "test_attribution_audit": attr_audit,
        }

        vm = vinfo["val_metrics"]
        b6 = test_metrics["breakdown_details"][0]["lead_time_hours"]
        b7 = test_metrics["breakdown_details"][1]["lead_time_hours"]
        table_rows.append(
            {
                "Model": display_name,
                "Val Caught": f"{vm['breakdowns_caught']}/{vm['breakdowns_total']}",
                "Val FA/wk (Steady)": f"{vm['false_alarms_per_week']:.2f} ({val_steady_wk:.2f})",
                "Test Caught": f"{test_metrics['breakdowns_caught']}/{test_metrics['breakdowns_total']}",
                "B6 Lead (h)": b6 if b6 is not None else "MISS",
                "B7 Lead (h)": b7 if b7 is not None else "MISS",
                "Test FA/wk (Steady)": f"{test_metrics['false_alarms_per_week']:.2f} ({test_steady_wk:.2f})",
                "Test FA Eps": test_metrics["false_alarm_episodes"],
                "Top-1 Stab": attr_audit["mean_top1_consistency"] if attr_audit["mean_top1_consistency"] is not None else "-",
                "58d CPU (s)": round(infer_sec, 2),
                "Size (KB)": round(vinfo["artifact_size_kb"], 1),
            }
        )

    df_table = pd.DataFrame(table_rows)
    print("\n=== EXHAUSTIVE 4-MODEL BENCHMARK TABLE (VAL B4–B5 | LOCKED TEST B6–B7) ===")
    print(df_table.to_string(index=False))

    print("\n=== LOCKED TEST PER-EVENT TOP-3 SENSOR ATTRIBUTION & FALSE-ALARM DETAILS ===")
    for key, res in full_results.items():
        print(f"\n[{res['display_name']}] (Test CPU: {res['test_cpu_infer_seconds']}s | Explain: {res['test_explain_seconds']}s)")
        for ev in res["test_attribution_audit"]["events"]:
            b_num = 5 + ev["local_event_id"]
            if ev["caught"]:
                s_str = ", ".join(f"{x['sensor']} ({x['share_pct']}%)" for x in ev["onset_top3"])
                print(
                    f"  B{b_num} CATCH @ {ev['first_alert_timestamp']} (lead {ev['lead_time_hours']}h | "
                    f"top1_stab={ev['top1_consistency']}, jacc={ev['top3_jaccard']}) -> {s_str}"
                )
            else:
                bd = res["test_metrics"]["breakdown_details"][ev["local_event_id"] - 1]
                print(f"  B{b_num} MISS (min health in 72h horizon = {bd['min_health_in_horizon']})")

        fa_list = res["test_metrics"]["false_alarm_episode_windows"]
        print(
            f"  Test FA Episodes: {len(fa_list)} total ({res['test_steady_fa_episodes']} steady-state) | "
            f"Normal Health median={res['test_metrics']['normal_health_median']}, p05={res['test_metrics']['normal_health_p05']}"
        )
        for i, fa in enumerate(fa_list[:5], start=1):
            print(f"    FA #{i}: {fa['start_ts']} -> {fa['end_ts']} ({fa['duration_min']}m)")
        if len(fa_list) > 5:
            print(f"    ... (+{len(fa_list) - 5} more episodes)")

    # Save reports & plots
    (BENCH_DIR / "locked_test_results.json").write_text(json.dumps(full_results, indent=2))
    df_table.to_csv(BENCH_DIR / "full_comparison_table.csv", index=False)

    # Markdown table ready for GitHub README & Hugging Face Model Card
    md_lines = [
        "| " + " | ".join(df_table.columns) + " |",
        "| " + " | ".join(["---"] * len(df_table.columns)) + " |",
    ]
    for _, row in df_table.iterrows():
        md_lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    (BENCH_DIR / "full_comparison_table.md").write_text("\n".join(md_lines) + "\n")

    plot_test_overview(test_meta, test_curves, BENCH_DIR / "test_health_comparison.png")
    plot_breakdown_zoom(
        test_meta=test_meta,
        winner_name="DL-2: 1D-CNN AE (Raw 60m)",
        winner_curve=test_curves["DL-2: 1D-CNN AE (Raw 60m)"],
        winner_attr=full_results["dl2_cnn1d_ae"]["test_attribution_audit"],
        baseline_name="ML-1: PCA (SPE + T^2)",
        baseline_curve=test_curves["ML-1: PCA (SPE + T^2)"],
        out_path=BENCH_DIR / "test_breakdown_zoom.png",
    )
    print(f"\n[SAVED] {BENCH_DIR / 'full_comparison_table.md'}, locked_test_results.json, test_health_comparison.png, test_breakdown_zoom.png")


if __name__ == "__main__":
    main()

# python scripts/04_evaluate_locked_test.py