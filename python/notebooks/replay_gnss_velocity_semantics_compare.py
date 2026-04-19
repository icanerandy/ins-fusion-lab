"""并排对比同一窗口下 dev/dev 与 dev/veh 的 GNSS velocity 预测。

目标很窄：
1. 固定使用 dev/veh 评估里最差的 20s / 30s 窗口
2. 在同一批 GNSS velocity 接入点上，对比两套配置：
   - dev/dev: GNSS position/velocity 都按设备点语义
   - dev/veh: GNSS position 按设备点、velocity 按车辆参考点语义
3. 直接导出：
   - 两边 predicted / measured / innovation
   - predicted delta = dev/veh - dev/dev
   - 两边当前 lever-arm x/y、yaw rate

使用方式：
PYTHONPATH=build_py/bindings:python MPLCONFIGDIR=$PWD/.mpl-cache MPLBACKEND=Agg \
  .venv/bin/python python/notebooks/replay_gnss_velocity_semantics_compare.py
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE_DIR = PROJECT_ROOT / ".mpl-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

from ins_fusion.analysis import (
    _configure_matplotlib_fonts,
    _prepare_matplotlib_cache_dir,
    history_to_dataframe,
    run_log_files,
)
from ins_fusion.stable_replay_config import build_stable_replay_config, describe_replay_config


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")
WINDOWS_CSV = (
    PROJECT_ROOT / "artifacts" / "short_outage_eval_matrix" / "dev_veh" / "short_outage_windows.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "gnss_velocity_semantics_compare"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOCUS_HORIZONS_S = [20.0, 30.0]
WINDOW_PRE_S = 8.0
WINDOW_POST_S = 5.0
GNSS_COMPARE_COLUMNS = [
    "timestamp_ms",
    "time_s",
    "within_outage_eval_window",
    "gnss_vel_attempted",
    "gnss_vel_accepted",
    "measurement_rejected",
    "gnss_vel_measured_n",
    "gnss_vel_measured_e",
    "gnss_vel_measured_d",
    "gnss_vel_predicted_n",
    "gnss_vel_predicted_e",
    "gnss_vel_predicted_d",
    "gnss_vel_measured_speed_xy_mps",
    "gnss_vel_predicted_speed_xy_mps",
    "gnss_vel_innovation_n",
    "gnss_vel_innovation_e",
    "gnss_vel_innovation_d",
    "gnss_vel_innovation_norm",
    "gnss_vel_nis",
    "gnss_vel_gate",
    "lever_arm_x_state_m",
    "lever_arm_y_state_m",
    "ctx_yaw_rate_radps",
    "abs_yaw_rate_radps",
    "ctx_lateral_accel_mps2",
    "note",
]


def _build_config(*, velocity_vehicle_reference: bool):
    config = build_stable_replay_config(enable_progress_log=False)
    config.filter.enable_yaw_mount_residual_state = True
    config.filter.enable_vehicle_reference_lever_arm_xy_state = True
    config.filter.enable_gnss_position_vehicle_reference_measurement = False
    config.filter.enable_gnss_velocity_vehicle_reference_measurement = velocity_vehicle_reference
    return config


def _pick_worst_cases() -> list[dict[str, float | int]]:
    dataframe = pd.read_csv(WINDOWS_CSV)
    cases: list[dict[str, float | int]] = []
    for horizon_s in FOCUS_HORIZONS_S:
        horizon_df = dataframe[dataframe["horizon_s"] == horizon_s].copy()
        if horizon_df.empty:
            raise RuntimeError(f"找不到 horizon={horizon_s:.0f}s 的窗口")
        row = horizon_df.sort_values("drift_m", ascending=False).iloc[0].to_dict()
        row["rank"] = 1
        cases.append(row)
    return cases


def _build_window_dataframe(
    history,
    *,
    start_timestamp_ms: int,
    reference_timestamp_ms: int,
    reference_window_end_timestamp_ms: int,
    history_base_timestamp_ms: int,
) -> pd.DataFrame:
    start_time_s = (start_timestamp_ms - history_base_timestamp_ms) * 1e-3
    reference_time_s = (reference_timestamp_ms - history_base_timestamp_ms) * 1e-3
    reference_window_end_time_s = (
        (reference_window_end_timestamp_ms - history_base_timestamp_ms) * 1e-3
    )
    window_start_s = max(0.0, start_time_s - WINDOW_PRE_S)
    window_end_s = reference_window_end_time_s + WINDOW_POST_S

    window_df = history_to_dataframe(
        history,
        start_time_s=window_start_s,
        end_time_s=window_end_s,
    )
    window_df["within_outage_eval_window"] = (
        (window_df["time_s"] >= start_time_s) &
        (window_df["time_s"] <= reference_time_s)
    )
    window_df["gnss_vel_measured_speed_xy_mps"] = (
        window_df["gnss_vel_measured_n"] ** 2 +
        window_df["gnss_vel_measured_e"] ** 2
    ) ** 0.5
    window_df["gnss_vel_predicted_speed_xy_mps"] = (
        window_df["gnss_vel_predicted_n"] ** 2 +
        window_df["gnss_vel_predicted_e"] ** 2
    ) ** 0.5
    window_df["abs_yaw_rate_radps"] = window_df["ctx_yaw_rate_radps"].abs()
    return window_df


def _build_case_dir_name(case: dict[str, float | int]) -> str:
    return f"h{int(round(float(case['horizon_s']))):02d}_rank01"


def _load_variant_window(
    config,
    *,
    start_timestamp_ms: int,
    reference_timestamp_ms: int,
    reference_window_end_timestamp_ms: int,
) -> tuple[pd.DataFrame, str]:
    history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config)
    history_base_timestamp_ms = history.steps[0].event_timestamp_ms
    window_df = _build_window_dataframe(
        history,
        start_timestamp_ms=start_timestamp_ms,
        reference_timestamp_ms=reference_timestamp_ms,
        reference_window_end_timestamp_ms=reference_window_end_timestamp_ms,
        history_base_timestamp_ms=history_base_timestamp_ms,
    )
    return window_df, describe_replay_config(config)


def _build_gnss_rows(window_df: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    gnss_df = window_df[window_df["gnss_vel_attempted"] > 0].copy()
    renamed = gnss_df[GNSS_COMPARE_COLUMNS].rename(
        columns={column: f"{prefix}_{column}" for column in GNSS_COMPARE_COLUMNS if column != "timestamp_ms"}
    )
    return renamed


def _merge_variants(dev_df: pd.DataFrame, veh_df: pd.DataFrame) -> pd.DataFrame:
    merged = dev_df.merge(
        veh_df,
        on="timestamp_ms",
        how="outer",
        sort=True,
        validate="one_to_one",
    )
    merged["predicted_delta_n_mps"] = (
        merged["devveh_gnss_vel_predicted_n"] - merged["devdev_gnss_vel_predicted_n"]
    )
    merged["predicted_delta_e_mps"] = (
        merged["devveh_gnss_vel_predicted_e"] - merged["devdev_gnss_vel_predicted_e"]
    )
    merged["predicted_delta_d_mps"] = (
        merged["devveh_gnss_vel_predicted_d"] - merged["devdev_gnss_vel_predicted_d"]
    )
    merged["predicted_delta_speed_xy_mps"] = (
        merged["devveh_gnss_vel_predicted_speed_xy_mps"] -
        merged["devdev_gnss_vel_predicted_speed_xy_mps"]
    )
    merged["innovation_delta_n_mps"] = (
        merged["devveh_gnss_vel_innovation_n"] - merged["devdev_gnss_vel_innovation_n"]
    )
    merged["innovation_delta_e_mps"] = (
        merged["devveh_gnss_vel_innovation_e"] - merged["devdev_gnss_vel_innovation_e"]
    )
    merged["innovation_delta_norm_mps"] = (
        merged["devveh_gnss_vel_innovation_norm"] - merged["devdev_gnss_vel_innovation_norm"]
    )
    return merged


def _annotate_markers(axes, *, start_time_s: float, reference_time_s: float) -> None:
    for axis in axes:
        axis.axvline(start_time_s, color="#d62728", linestyle="--", linewidth=1.0)
        axis.axvline(reference_time_s, color="#9467bd", linestyle="--", linewidth=1.0)


def _plot_case(
    merged_df: pd.DataFrame,
    *,
    case_title: str,
    start_time_s: float,
    reference_time_s: float,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(5, 1, figsize=(15, 17), constrained_layout=True)
    figure.suptitle(case_title)

    axes[0].plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_gnss_vel_measured_n"],
        marker="o",
        markersize=3.2,
        linewidth=1.0,
        color="#1f77b4",
        label="measured north",
    )
    axes[0].plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_gnss_vel_predicted_n"],
        linewidth=1.3,
        color="#2ca02c",
        label="pred north dev/dev",
    )
    axes[0].plot(
        merged_df["devveh_time_s"],
        merged_df["devveh_gnss_vel_predicted_n"],
        linewidth=1.3,
        color="#d62728",
        label="pred north dev/veh",
    )
    axes[0].set_title("北向 predicted GNSS velocity 对比")
    axes[0].set_ylabel("m/s")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_gnss_vel_measured_e"],
        marker="o",
        markersize=3.2,
        linewidth=1.0,
        color="#1f77b4",
        label="measured east",
    )
    axes[1].plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_gnss_vel_predicted_e"],
        linewidth=1.3,
        color="#2ca02c",
        label="pred east dev/dev",
    )
    axes[1].plot(
        merged_df["devveh_time_s"],
        merged_df["devveh_gnss_vel_predicted_e"],
        linewidth=1.3,
        color="#d62728",
        label="pred east dev/veh",
    )
    axes[1].set_title("东向 predicted GNSS velocity 对比")
    axes[1].set_ylabel("m/s")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    axes[2].plot(
        merged_df["devdev_time_s"],
        merged_df["predicted_delta_n_mps"],
        linewidth=1.3,
        color="#1f77b4",
        label="pred delta north (veh-dev)",
    )
    axes[2].plot(
        merged_df["devdev_time_s"],
        merged_df["predicted_delta_e_mps"],
        linewidth=1.3,
        color="#ff7f0e",
        label="pred delta east (veh-dev)",
    )
    axes[2].plot(
        merged_df["devdev_time_s"],
        merged_df["predicted_delta_speed_xy_mps"],
        linewidth=1.3,
        color="#9467bd",
        label="pred speed delta xy",
    )
    axes[2].set_title("dev/veh 相对 dev/dev 多出来的 predicted velocity")
    axes[2].set_ylabel("m/s")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best")

    axes[3].plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_gnss_vel_innovation_norm"],
        linewidth=1.2,
        color="#2ca02c",
        label="innovation norm dev/dev",
    )
    axes[3].plot(
        merged_df["devveh_time_s"],
        merged_df["devveh_gnss_vel_innovation_norm"],
        linewidth=1.2,
        color="#d62728",
        label="innovation norm dev/veh",
    )
    axes[3].set_title("两套语义下的 innovation norm")
    axes[3].set_ylabel("m/s")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best")

    lower_ax = axes[4]
    lower_ax.plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_abs_yaw_rate_radps"],
        linewidth=1.2,
        color="#ff7f0e",
        label="|yaw rate|",
    )
    lower_ax.set_title("lever-arm 状态与 yaw rate")
    lower_ax.set_xlabel("Time [s]")
    lower_ax.set_ylabel("|yaw rate| [rad/s]")
    lower_ax.grid(True, alpha=0.3)
    lever_ax = lower_ax.twinx()
    lever_ax.plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_lever_arm_x_state_m"],
        linewidth=1.1,
        color="#1f77b4",
        alpha=0.7,
        label="lever x dev/dev",
    )
    lever_ax.plot(
        merged_df["devveh_time_s"],
        merged_df["devveh_lever_arm_x_state_m"],
        linewidth=1.1,
        color="#d62728",
        alpha=0.7,
        label="lever x dev/veh",
    )
    lever_ax.plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_lever_arm_y_state_m"],
        linewidth=1.0,
        color="#1f77b4",
        linestyle="--",
        alpha=0.6,
        label="lever y dev/dev",
    )
    lever_ax.plot(
        merged_df["devveh_time_s"],
        merged_df["devveh_lever_arm_y_state_m"],
        linewidth=1.0,
        color="#d62728",
        linestyle="--",
        alpha=0.6,
        label="lever y dev/veh",
    )
    lever_ax.set_ylabel("lever-arm [m]")
    lower_handles, lower_labels = lower_ax.get_legend_handles_labels()
    lever_handles, lever_labels = lever_ax.get_legend_handles_labels()
    lower_ax.legend(lower_handles + lever_handles, lower_labels + lever_labels, loc="best")

    _annotate_markers(
        axes,
        start_time_s=start_time_s,
        reference_time_s=reference_time_s,
    )

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _series_quantile(series: pd.Series, q: float) -> float:
    if series.empty:
        return float("nan")
    return float(series.quantile(q))


def _write_case_summary(
    case: dict[str, float | int],
    merged_df: pd.DataFrame,
    *,
    start_time_s: float,
    reference_time_s: float,
    devdev_config_summary: str,
    devveh_config_summary: str,
    output_path: Path,
) -> None:
    outage_df = merged_df[merged_df["devdev_within_outage_eval_window"]].copy()
    peak_row = outage_df.loc[outage_df["predicted_delta_speed_xy_mps"].abs().idxmax()]

    summary_lines = [
        "=== dev/dev vs dev/veh GNSS velocity 语义对比 ===",
        f"- horizon_s: {float(case['horizon_s']):.1f}",
        f"- drift_m(dev/veh): {float(case['drift_m']):.3f}",
        f"- course_error_deg(dev/veh): {float(case['course_error_deg']):.3f}",
        f"- start_timestamp_ms: {int(case['start_timestamp_ms'])}",
        f"- reference_timestamp_ms: {int(case['reference_timestamp_ms'])}",
        f"- start_time_s: {start_time_s:.3f}",
        f"- reference_time_s: {reference_time_s:.3f}",
        f"- devdev_config: {devdev_config_summary}",
        f"- devveh_config: {devveh_config_summary}",
        f"- merged_row_count: {len(merged_df)}",
        f"- outage_eval_row_count: {len(outage_df)}",
        (
            "- predicted_delta_n_mean_mps: "
            f"{float(outage_df['predicted_delta_n_mps'].mean()):.3f}"
        ),
        (
            "- predicted_delta_e_mean_mps: "
            f"{float(outage_df['predicted_delta_e_mps'].mean()):.3f}"
        ),
        (
            "- predicted_delta_speed_xy_mean_mps: "
            f"{float(outage_df['predicted_delta_speed_xy_mps'].mean()):.3f}"
        ),
        (
            "- predicted_delta_speed_xy_std_mps: "
            f"{float(outage_df['predicted_delta_speed_xy_mps'].std()):.3f}"
        ),
        (
            "- predicted_delta_speed_xy_p90_mps: "
            f"{_series_quantile(outage_df['predicted_delta_speed_xy_mps'], 0.9):.3f}"
        ),
        (
            "- predicted_delta_speed_xy_abs_max_mps: "
            f"{float(outage_df['predicted_delta_speed_xy_mps'].abs().max()):.3f}"
        ),
        (
            "- innovation_norm_mean_devdev_mps: "
            f"{float(outage_df['devdev_gnss_vel_innovation_norm'].mean()):.3f}"
        ),
        (
            "- innovation_norm_mean_devveh_mps: "
            f"{float(outage_df['devveh_gnss_vel_innovation_norm'].mean()):.3f}"
        ),
        (
            "- innovation_norm_mean_gap_mps: "
            f"{float((outage_df['devveh_gnss_vel_innovation_norm'] - outage_df['devdev_gnss_vel_innovation_norm']).mean()):.3f}"
        ),
        (
            "- lever_arm_x_mean_devdev_m: "
            f"{float(outage_df['devdev_lever_arm_x_state_m'].mean()):.4f}"
        ),
        (
            "- lever_arm_x_mean_devveh_m: "
            f"{float(outage_df['devveh_lever_arm_x_state_m'].mean()):.4f}"
        ),
        (
            "- lever_arm_x_mean_gap_m: "
            f"{float((outage_df['devveh_lever_arm_x_state_m'] - outage_df['devdev_lever_arm_x_state_m']).mean()):.4f}"
        ),
        (
            "- lever_arm_y_mean_devdev_m: "
            f"{float(outage_df['devdev_lever_arm_y_state_m'].mean()):.4f}"
        ),
        (
            "- lever_arm_y_mean_devveh_m: "
            f"{float(outage_df['devveh_lever_arm_y_state_m'].mean()):.4f}"
        ),
        (
            "- lever_arm_y_mean_gap_m: "
            f"{float((outage_df['devveh_lever_arm_y_state_m'] - outage_df['devdev_lever_arm_y_state_m']).mean()):.4f}"
        ),
        f"- abs_yaw_rate_max_radps: {float(outage_df['devdev_abs_yaw_rate_radps'].max()):.3f}",
        "=== 峰值 predicted-delta 对应工况 ===",
        f"- peak_time_s: {float(peak_row['devdev_time_s']):.3f}",
        f"- peak_time_since_outage_start_s: {float(peak_row['devdev_time_s']) - start_time_s:.3f}",
        f"- peak_predicted_delta_n_mps: {float(peak_row['predicted_delta_n_mps']):.3f}",
        f"- peak_predicted_delta_e_mps: {float(peak_row['predicted_delta_e_mps']):.3f}",
        f"- peak_predicted_delta_speed_xy_mps: {float(peak_row['predicted_delta_speed_xy_mps']):.3f}",
        f"- peak_devdev_predicted_ne_mps: ({float(peak_row['devdev_gnss_vel_predicted_n']):.3f}, {float(peak_row['devdev_gnss_vel_predicted_e']):.3f})",
        f"- peak_devveh_predicted_ne_mps: ({float(peak_row['devveh_gnss_vel_predicted_n']):.3f}, {float(peak_row['devveh_gnss_vel_predicted_e']):.3f})",
        f"- peak_measured_ne_mps: ({float(peak_row['devdev_gnss_vel_measured_n']):.3f}, {float(peak_row['devdev_gnss_vel_measured_e']):.3f})",
        f"- peak_devdev_innovation_norm_mps: {float(peak_row['devdev_gnss_vel_innovation_norm']):.3f}",
        f"- peak_devveh_innovation_norm_mps: {float(peak_row['devveh_gnss_vel_innovation_norm']):.3f}",
        f"- peak_abs_yaw_rate_radps: {float(peak_row['devdev_abs_yaw_rate_radps']):.3f}",
        f"- peak_devdev_lever_xy_m: ({float(peak_row['devdev_lever_arm_x_state_m']):.4f}, {float(peak_row['devdev_lever_arm_y_state_m']):.4f})",
        f"- peak_devveh_lever_xy_m: ({float(peak_row['devveh_lever_arm_x_state_m']):.4f}, {float(peak_row['devveh_lever_arm_y_state_m']):.4f})",
        f"- peak_note_devdev: {peak_row['devdev_note']}",
        f"- peak_note_devveh: {peak_row['devveh_note']}",
    ]
    output_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def main() -> None:
    total_start = time.perf_counter()
    if not WINDOWS_CSV.exists():
        raise FileNotFoundError(f"找不到评估窗口文件: {WINDOWS_CSV}")

    cases = _pick_worst_cases()
    devdev_config = _build_config(velocity_vehicle_reference=False)
    devveh_config = _build_config(velocity_vehicle_reference=True)
    devdev_config_summary = describe_replay_config(devdev_config)
    devveh_config_summary = describe_replay_config(devveh_config)

    print(f"[config] dev/dev: {devdev_config_summary}", flush=True)
    print(f"[config] dev/veh: {devveh_config_summary}", flush=True)
    print("[1/3] 回放 dev/dev ...", flush=True)
    devdev_history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, devdev_config)
    devdev_base_timestamp_ms = devdev_history.steps[0].event_timestamp_ms
    print("[2/3] 回放 dev/veh ...", flush=True)
    devveh_history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, devveh_config)
    devveh_base_timestamp_ms = devveh_history.steps[0].event_timestamp_ms

    manifest_rows: list[dict[str, object]] = []
    print("[3/3] 逐窗口导出并排对比 ...", flush=True)
    for case in cases:
        start_timestamp_ms = int(case["start_timestamp_ms"])
        reference_timestamp_ms = int(case["reference_timestamp_ms"])
        reference_window_end_timestamp_ms = int(case["reference_window_end_timestamp_ms"])
        start_time_s = (start_timestamp_ms - devdev_base_timestamp_ms) * 1e-3
        reference_time_s = (reference_timestamp_ms - devdev_base_timestamp_ms) * 1e-3

        devdev_window_df = _build_window_dataframe(
            devdev_history,
            start_timestamp_ms=start_timestamp_ms,
            reference_timestamp_ms=reference_timestamp_ms,
            reference_window_end_timestamp_ms=reference_window_end_timestamp_ms,
            history_base_timestamp_ms=devdev_base_timestamp_ms,
        )
        devveh_window_df = _build_window_dataframe(
            devveh_history,
            start_timestamp_ms=start_timestamp_ms,
            reference_timestamp_ms=reference_timestamp_ms,
            reference_window_end_timestamp_ms=reference_window_end_timestamp_ms,
            history_base_timestamp_ms=devveh_base_timestamp_ms,
        )

        merged_df = _merge_variants(
            _build_gnss_rows(devdev_window_df, prefix="devdev"),
            _build_gnss_rows(devveh_window_df, prefix="devveh"),
        )

        case_prefix = _build_case_dir_name(case)
        case_dir = OUTPUT_DIR / case_prefix
        case_dir.mkdir(parents=True, exist_ok=True)
        plot_path = case_dir / f"{case_prefix}_predicted_velocity_compare.png"
        merged_csv_path = case_dir / f"{case_prefix}_gnss_velocity_compare.csv"
        summary_path = case_dir / f"{case_prefix}_summary.txt"

        case_title = (
            f"{int(round(float(case['horizon_s'])))}s 同窗对比 | "
            f"dev/veh drift={float(case['drift_m']):.2f} m | "
            "compare dev/dev vs dev/veh predicted GNSS velocity"
        )
        merged_df.to_csv(merged_csv_path, index=False)
        _plot_case(
            merged_df,
            case_title=case_title,
            start_time_s=start_time_s,
            reference_time_s=reference_time_s,
            output_path=plot_path,
        )
        _write_case_summary(
            case,
            merged_df,
            start_time_s=start_time_s,
            reference_time_s=reference_time_s,
            devdev_config_summary=devdev_config_summary,
            devveh_config_summary=devveh_config_summary,
            output_path=summary_path,
        )

        manifest_rows.append(
            {
                "case_prefix": case_prefix,
                "horizon_s": float(case["horizon_s"]),
                "start_timestamp_ms": start_timestamp_ms,
                "reference_timestamp_ms": reference_timestamp_ms,
                "drift_m_devveh": float(case["drift_m"]),
                "course_error_deg_devveh": float(case["course_error_deg"]),
                "merged_csv_path": str(merged_csv_path),
                "plot_path": str(plot_path),
                "summary_path": str(summary_path),
            }
        )
        print(
            f"[case] {case_prefix}: merged_csv={merged_csv_path.name}, plot={plot_path.name}",
            flush=True,
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = OUTPUT_DIR / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    summary_lines = [
        "=== dev/dev vs dev/veh predicted GNSS velocity 并排对比 ===",
        f"- windows_csv: {WINDOWS_CSV}",
        f"- devdev_config: {devdev_config_summary}",
        f"- devveh_config: {devveh_config_summary}",
        f"- case_count: {len(manifest_df)}",
        f"- manifest_path: {manifest_path}",
    ]
    for row in manifest_rows:
        summary_lines.append(
            "- "
            f"{row['case_prefix']}: drift_m_devveh={row['drift_m_devveh']:.3f}, "
            f"plot={Path(str(row['plot_path'])).name}"
        )
    summary_lines.append(f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}")
    summary_path = OUTPUT_DIR / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(summary_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
