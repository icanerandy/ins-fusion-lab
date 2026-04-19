"""导出 dev/dev vs dev/veh 在敏感 outage 窗口前后的状态分叉过程。

当前默认盯住逐窗差分里最明显被 `dev/veh` 拉坏的窗口：
- start_timestamp_ms = 1759200813524
- reference_timestamp_ms = 1759200843530

核心目标：
1. 不是只看 outage 内部，而是看 outage 前 60s 的分叉过程
2. 直观看到：
   - 哪一段高 yaw-rate 转弯开始把两条链带开
   - 带开的主要是 yaw / 位置 / 车辆参考速度 / lever-arm 哪一项
3. 保留一份可重复跑的产物，而不是每次都靠临时命令排查

使用方式：
PYTHONPATH=build_py/bindings:python MPLCONFIGDIR=$PWD/.mpl-cache MPLBACKEND=Agg \
  .venv/bin/python python/notebooks/replay_semantics_sensitive_case_pretrace.py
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
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "semantics_sensitive_case_pretrace"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CASE_START_TIMESTAMP_MS = 1759200813524
CASE_REFERENCE_TIMESTAMP_MS = 1759200843530
CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS = 1759200844044
LOOKBACK_S = 60.0
POST_S = 5.0
TOP_K = 12


def _build_config(*, velocity_vehicle_reference: bool):
    config = build_stable_replay_config(enable_progress_log=False)
    config.filter.enable_yaw_mount_residual_state = True
    config.filter.enable_vehicle_reference_lever_arm_xy_state = True
    config.filter.enable_gnss_position_vehicle_reference_measurement = False
    config.filter.enable_gnss_velocity_vehicle_reference_measurement = velocity_vehicle_reference
    return config


def _wrap_angle_rad(angle_rad: float) -> float:
    while angle_rad > math.pi:
        angle_rad -= 2.0 * math.pi
    while angle_rad < -math.pi:
        angle_rad += 2.0 * math.pi
    return angle_rad


def _build_window_dataframe(
    history,
    *,
    start_timestamp_ms: int,
    reference_timestamp_ms: int,
    reference_window_end_timestamp_ms: int,
    lookback_s: float,
    post_s: float,
    history_base_timestamp_ms: int,
) -> pd.DataFrame:
    start_time_s = (start_timestamp_ms - history_base_timestamp_ms) * 1e-3
    reference_time_s = (reference_timestamp_ms - history_base_timestamp_ms) * 1e-3
    reference_window_end_time_s = (
        (reference_window_end_timestamp_ms - history_base_timestamp_ms) * 1e-3
    )
    window_start_s = max(0.0, start_time_s - lookback_s)
    window_end_s = reference_window_end_time_s + post_s

    window_df = history_to_dataframe(
        history,
        start_time_s=window_start_s,
        end_time_s=window_end_s,
    )
    window_df["within_outage_eval_window"] = (
        (window_df["time_s"] >= start_time_s) &
        (window_df["time_s"] <= reference_time_s)
    )
    window_df["before_outage_window"] = window_df["time_s"] < start_time_s
    window_df["gnss_vel_predicted_speed_xy_mps"] = (
        window_df["gnss_vel_predicted_n"] ** 2 +
        window_df["gnss_vel_predicted_e"] ** 2
    ) ** 0.5
    window_df["gnss_vel_measured_speed_xy_mps"] = (
        window_df["gnss_vel_measured_n"] ** 2 +
        window_df["gnss_vel_measured_e"] ** 2
    ) ** 0.5
    window_df["abs_yaw_rate_radps"] = window_df["ctx_yaw_rate_radps"].abs()
    return window_df


def _merge_variants(devdev_df: pd.DataFrame, devveh_df: pd.DataFrame) -> pd.DataFrame:
    merged = devdev_df.merge(
        devveh_df,
        on=["event_index", "timestamp_ms", "time_s", "event_kind"],
        how="inner",
        suffixes=("_devdev", "_devveh"),
        validate="one_to_one",
    )

    merged["p_diff_n_m"] = merged["p_n_devveh"] - merged["p_n_devdev"]
    merged["p_diff_e_m"] = merged["p_e_devveh"] - merged["p_e_devdev"]
    merged["p_diff_norm_m"] = (
        merged["p_diff_n_m"] ** 2 + merged["p_diff_e_m"] ** 2
    ) ** 0.5

    merged["v_diff_n_mps"] = merged["v_n_devveh"] - merged["v_n_devdev"]
    merged["v_diff_e_mps"] = merged["v_e_devveh"] - merged["v_e_devdev"]
    merged["v_diff_norm_mps"] = (
        merged["v_diff_n_mps"] ** 2 + merged["v_diff_e_mps"] ** 2
    ) ** 0.5

    merged["vref_diff_n_mps"] = merged["v_ref_n_devveh"] - merged["v_ref_n_devdev"]
    merged["vref_diff_e_mps"] = merged["v_ref_e_devveh"] - merged["v_ref_e_devdev"]
    merged["vref_diff_norm_mps"] = (
        merged["vref_diff_n_mps"] ** 2 + merged["vref_diff_e_mps"] ** 2
    ) ** 0.5

    merged["yaw_diff_deg"] = [
        math.degrees(_wrap_angle_rad(yaw_veh - yaw_dev))
        for yaw_veh, yaw_dev in zip(merged["yaw_rad_devveh"], merged["yaw_rad_devdev"])
    ]
    merged["lever_x_gap_m"] = (
        merged["lever_arm_x_state_m_devveh"] - merged["lever_arm_x_state_m_devdev"]
    )
    merged["lever_y_gap_m"] = (
        merged["lever_arm_y_state_m_devveh"] - merged["lever_arm_y_state_m_devdev"]
    )
    merged["predicted_delta_n_mps"] = (
        merged["gnss_vel_predicted_n_devveh"] - merged["gnss_vel_predicted_n_devdev"]
    )
    merged["predicted_delta_e_mps"] = (
        merged["gnss_vel_predicted_e_devveh"] - merged["gnss_vel_predicted_e_devdev"]
    )
    merged["predicted_delta_speed_xy_mps"] = (
        merged["gnss_vel_predicted_speed_xy_mps_devveh"] -
        merged["gnss_vel_predicted_speed_xy_mps_devdev"]
    )
    merged["innovation_norm_gap_mps"] = (
        merged["gnss_vel_innovation_norm_devveh"] -
        merged["gnss_vel_innovation_norm_devdev"]
    )

    prev_p_n_devdev = merged["p_n_devdev"].shift(1)
    prev_p_e_devdev = merged["p_e_devdev"].shift(1)
    prev_p_n_devveh = merged["p_n_devveh"].shift(1)
    prev_p_e_devveh = merged["p_e_devveh"].shift(1)
    merged["p_jump_norm_devdev_m"] = (
        (merged["p_n_devdev"] - prev_p_n_devdev) ** 2 +
        (merged["p_e_devdev"] - prev_p_e_devdev) ** 2
    ) ** 0.5
    merged["p_jump_norm_devveh_m"] = (
        (merged["p_n_devveh"] - prev_p_n_devveh) ** 2 +
        (merged["p_e_devveh"] - prev_p_e_devveh) ** 2
    ) ** 0.5
    merged["p_jump_gap_m"] = (
        merged["p_jump_norm_devveh_m"] - merged["p_jump_norm_devdev_m"]
    )

    prev_v_n_devdev = merged["v_n_devdev"].shift(1)
    prev_v_e_devdev = merged["v_e_devdev"].shift(1)
    prev_v_n_devveh = merged["v_n_devveh"].shift(1)
    prev_v_e_devveh = merged["v_e_devveh"].shift(1)
    merged["v_jump_norm_devdev_mps"] = (
        (merged["v_n_devdev"] - prev_v_n_devdev) ** 2 +
        (merged["v_e_devdev"] - prev_v_e_devdev) ** 2
    ) ** 0.5
    merged["v_jump_norm_devveh_mps"] = (
        (merged["v_n_devveh"] - prev_v_n_devveh) ** 2 +
        (merged["v_e_devveh"] - prev_v_e_devveh) ** 2
    ) ** 0.5
    merged["v_jump_gap_mps"] = (
        merged["v_jump_norm_devveh_mps"] - merged["v_jump_norm_devdev_mps"]
    )

    prev_yaw_devdev = merged["yaw_rad_devdev"].shift(1)
    prev_yaw_devveh = merged["yaw_rad_devveh"].shift(1)
    merged["yaw_jump_devdev_deg"] = [
        math.degrees(_wrap_angle_rad(curr - prev))
        if not pd.isna(prev) else float("nan")
        for curr, prev in zip(merged["yaw_rad_devdev"], prev_yaw_devdev)
    ]
    merged["yaw_jump_devveh_deg"] = [
        math.degrees(_wrap_angle_rad(curr - prev))
        if not pd.isna(prev) else float("nan")
        for curr, prev in zip(merged["yaw_rad_devveh"], prev_yaw_devveh)
    ]
    merged["yaw_jump_gap_deg"] = (
        merged["yaw_jump_devveh_deg"] - merged["yaw_jump_devdev_deg"]
    )
    return merged


def _compute_local_max_abs_yaw_rate(
    merged_df: pd.DataFrame,
    *,
    half_window_s: float = 0.2,
) -> pd.Series:
    times = merged_df["time_s"].to_numpy()
    abs_yaw = merged_df["abs_yaw_rate_radps_devdev"].to_numpy()
    values: list[float] = []
    for current_time_s in times:
        left = times.searchsorted(current_time_s - half_window_s, side="left")
        right = times.searchsorted(current_time_s + half_window_s, side="right")
        if right <= left:
            values.append(0.0)
            continue
        values.append(float(abs_yaw[left:right].max()))
    return pd.Series(values, index=merged_df.index, dtype=float)


def _annotate_markers(axes, *, start_time_s: float, reference_time_s: float) -> None:
    for axis in axes:
        axis.axvline(start_time_s, color="#d62728", linestyle="--", linewidth=1.0)
        axis.axvline(reference_time_s, color="#9467bd", linestyle="--", linewidth=1.0)


def _plot_state_trace(
    merged_df: pd.DataFrame,
    *,
    title: str,
    start_time_s: float,
    reference_time_s: float,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(5, 1, figsize=(15, 17), constrained_layout=True)
    figure.suptitle(title)

    axes[0].plot(
        merged_df["time_s"],
        merged_df["p_diff_norm_m"],
        color="#1f77b4",
        linewidth=1.3,
        label="position diff norm",
    )
    axes[0].set_title("位置分叉量级")
    axes[0].set_ylabel("m")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        merged_df["time_s"],
        merged_df["yaw_diff_deg"],
        color="#d62728",
        linewidth=1.3,
        label="yaw diff (dev/veh - dev/dev)",
    )
    axes[1].set_title("yaw 分叉")
    axes[1].set_ylabel("deg")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    axes[2].plot(
        merged_df["time_s"],
        merged_df["vref_diff_norm_mps"],
        color="#2ca02c",
        linewidth=1.3,
        label="vehicle-ref velocity diff norm",
    )
    axes[2].plot(
        merged_df["time_s"],
        merged_df["v_diff_norm_mps"],
        color="#ff7f0e",
        linewidth=1.1,
        alpha=0.8,
        label="state velocity diff norm",
    )
    axes[2].set_title("速度分叉")
    axes[2].set_ylabel("m/s")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best")

    axes[3].plot(
        merged_df["time_s"],
        merged_df["lever_x_gap_m"],
        color="#1f77b4",
        linewidth=1.2,
        label="lever x gap",
    )
    axes[3].plot(
        merged_df["time_s"],
        merged_df["lever_y_gap_m"],
        color="#9467bd",
        linewidth=1.2,
        label="lever y gap",
    )
    axes[3].set_title("lever-arm 状态差")
    axes[3].set_ylabel("m")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best")

    yaw_axis = axes[4]
    yaw_axis.plot(
        merged_df["time_s"],
        merged_df["abs_yaw_rate_radps_devdev"],
        color="#8c564b",
        linewidth=1.2,
        label="|yaw rate| dev/dev",
    )
    yaw_axis.set_title("激励与 GNSS velocity 接入")
    yaw_axis.set_xlabel("Time [s]")
    yaw_axis.set_ylabel("|yaw rate| [rad/s]")
    yaw_axis.grid(True, alpha=0.3)
    flag_axis = yaw_axis.twinx()
    gnss_rows = merged_df[
        (merged_df["gnss_vel_attempted_devdev"]) |
        (merged_df["gnss_vel_attempted_devveh"])
    ].copy()
    flag_axis.step(
        gnss_rows["time_s"],
        gnss_rows["gnss_vel_attempted_devdev"].astype(float),
        where="mid",
        color="#7f7f7f",
        linewidth=1.0,
        label="vel attempted",
    )
    flag_axis.step(
        gnss_rows["time_s"],
        gnss_rows["gnss_vel_accepted_devdev"].astype(float),
        where="mid",
        color="#2ca02c",
        linewidth=1.0,
        label="vel accepted dev/dev",
    )
    flag_axis.step(
        gnss_rows["time_s"],
        gnss_rows["gnss_vel_accepted_devveh"].astype(float),
        where="mid",
        color="#d62728",
        linewidth=1.0,
        label="vel accepted dev/veh",
    )
    flag_axis.set_ylabel("flag")
    flag_axis.set_ylim(-0.1, 1.2)
    yaw_handles, yaw_labels = yaw_axis.get_legend_handles_labels()
    flag_handles, flag_labels = flag_axis.get_legend_handles_labels()
    yaw_axis.legend(yaw_handles + flag_handles, yaw_labels + flag_labels, loc="best")

    _annotate_markers(
        axes,
        start_time_s=start_time_s,
        reference_time_s=reference_time_s,
    )

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_gnss_trace(
    merged_df: pd.DataFrame,
    *,
    title: str,
    start_time_s: float,
    reference_time_s: float,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    gnss_df = merged_df[
        (merged_df["gnss_vel_attempted_devdev"]) |
        (merged_df["gnss_vel_attempted_devveh"])
    ].copy()

    figure, axes = plt.subplots(4, 1, figsize=(15, 15), constrained_layout=True)
    figure.suptitle(title)

    axes[0].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_measured_speed_xy_mps_devdev"],
        marker="o",
        markersize=3.2,
        linewidth=1.0,
        color="#1f77b4",
        label="measured speed xy",
    )
    axes[0].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_predicted_speed_xy_mps_devdev"],
        linewidth=1.2,
        color="#2ca02c",
        label="pred speed dev/dev",
    )
    axes[0].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_predicted_speed_xy_mps_devveh"],
        linewidth=1.2,
        color="#d62728",
        label="pred speed dev/veh",
    )
    axes[0].set_title("GNSS velocity 平面速度")
    axes[0].set_ylabel("m/s")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        gnss_df["time_s"],
        gnss_df["predicted_delta_n_mps"],
        linewidth=1.2,
        color="#1f77b4",
        label="pred delta north",
    )
    axes[1].plot(
        gnss_df["time_s"],
        gnss_df["predicted_delta_e_mps"],
        linewidth=1.2,
        color="#ff7f0e",
        label="pred delta east",
    )
    axes[1].plot(
        gnss_df["time_s"],
        gnss_df["predicted_delta_speed_xy_mps"],
        linewidth=1.2,
        color="#9467bd",
        label="pred delta speed xy",
    )
    axes[1].set_title("dev/veh - dev/dev 的 predicted velocity 差")
    axes[1].set_ylabel("m/s")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    axes[2].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_innovation_norm_devdev"],
        linewidth=1.2,
        color="#2ca02c",
        label="innovation norm dev/dev",
    )
    axes[2].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_innovation_norm_devveh"],
        linewidth=1.2,
        color="#d62728",
        label="innovation norm dev/veh",
    )
    axes[2].plot(
        gnss_df["time_s"],
        gnss_df["innovation_norm_gap_mps"],
        linewidth=1.0,
        color="#8c564b",
        linestyle="--",
        label="innovation gap",
    )
    axes[2].set_title("GNSS velocity innovation 对比")
    axes[2].set_ylabel("m/s")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best")

    axes[3].plot(
        gnss_df["time_s"],
        gnss_df["yaw_diff_deg"],
        linewidth=1.2,
        color="#d62728",
        label="yaw diff",
    )
    axes[3].plot(
        gnss_df["time_s"],
        gnss_df["p_diff_norm_m"],
        linewidth=1.2,
        color="#1f77b4",
        label="position diff norm",
    )
    axes[3].plot(
        gnss_df["time_s"],
        gnss_df["abs_yaw_rate_radps_devdev"],
        linewidth=1.2,
        color="#ff7f0e",
        label="|yaw rate|",
    )
    axes[3].set_title("GNSS 接入点处的状态差与激励")
    axes[3].set_xlabel("Time [s]")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best")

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


def _write_summary(
    merged_df: pd.DataFrame,
    *,
    start_time_s: float,
    reference_time_s: float,
    devdev_config_summary: str,
    devveh_config_summary: str,
    output_path: Path,
) -> None:
    pre_df = merged_df[merged_df["time_s"] < start_time_s].copy()
    outage_df = merged_df[
        (merged_df["time_s"] >= start_time_s) &
        (merged_df["time_s"] <= reference_time_s)
    ].copy()
    pre_gnss_df = pre_df[pre_df["gnss_pos_attempted_devdev"]].copy()
    outage_gnss_df = outage_df[
        (outage_df["gnss_vel_attempted_devdev"]) |
        (outage_df["gnss_vel_attempted_devveh"])
    ].copy()
    pre_gnss_df["p_diff_step_delta_m"] = pre_gnss_df["p_diff_norm_m"].diff()
    pre_gnss_df["yaw_diff_step_delta_deg"] = pre_gnss_df["yaw_diff_deg"].diff()
    top_yaw_pre = pre_df.reindex(
        pre_df["abs_yaw_rate_radps_devdev"].sort_values(ascending=False).index
    ).head(TOP_K)
    top_pre_gnss_expand = pre_gnss_df.reindex(
        pre_gnss_df["p_diff_step_delta_m"].sort_values(ascending=False).index
    ).head(6)
    top_pre_gnss_shrink = pre_gnss_df.reindex(
        pre_gnss_df["p_diff_step_delta_m"].sort_values(ascending=True).index
    ).head(6)
    top_pred_delta_out = outage_gnss_df.reindex(
        outage_gnss_df["predicted_delta_speed_xy_mps"].abs().sort_values(ascending=False).index
    ).head(TOP_K)

    summary_lines = [
        "=== 语义敏感窗口 pre-trace 摘要 ===",
        f"- start_timestamp_ms: {CASE_START_TIMESTAMP_MS}",
        f"- reference_timestamp_ms: {CASE_REFERENCE_TIMESTAMP_MS}",
        f"- reference_window_end_timestamp_ms: {CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS}",
        f"- start_time_s: {start_time_s:.3f}",
        f"- reference_time_s: {reference_time_s:.3f}",
        f"- lookback_s: {LOOKBACK_S:.1f}",
        f"- post_s: {POST_S:.1f}",
        f"- devdev_config: {devdev_config_summary}",
        f"- devveh_config: {devveh_config_summary}",
        f"- merged_row_count: {len(merged_df)}",
        f"- pre_row_count: {len(pre_df)}",
        f"- outage_row_count: {len(outage_df)}",
        f"- outage_gnss_row_count: {len(outage_gnss_df)}",
        "",
        "=== 失锁前分叉统计 ===",
        f"- pre_p_diff_norm_mean_m: {float(pre_df['p_diff_norm_m'].mean()):.4f}",
        f"- pre_p_diff_norm_p90_m: {_series_quantile(pre_df['p_diff_norm_m'], 0.9):.4f}",
        f"- pre_p_diff_norm_max_m: {float(pre_df['p_diff_norm_m'].max()):.4f}",
        f"- pre_yaw_diff_mean_deg: {float(pre_df['yaw_diff_deg'].mean()):.4f}",
        f"- pre_yaw_diff_p90_deg: {_series_quantile(pre_df['yaw_diff_deg'].abs(), 0.9):.4f}",
        f"- pre_yaw_diff_abs_max_deg: {float(pre_df['yaw_diff_deg'].abs().max()):.4f}",
        f"- pre_vref_diff_norm_mean_mps: {float(pre_df['vref_diff_norm_mps'].mean()):.4f}",
        f"- pre_vref_diff_norm_p90_mps: {_series_quantile(pre_df['vref_diff_norm_mps'], 0.9):.4f}",
        f"- pre_vref_diff_norm_max_mps: {float(pre_df['vref_diff_norm_mps'].max()):.4f}",
        f"- pre_lever_x_gap_mean_m: {float(pre_df['lever_x_gap_m'].mean()):.4f}",
        f"- pre_lever_x_gap_abs_max_m: {float(pre_df['lever_x_gap_m'].abs().max()):.4f}",
        f"- pre_lever_y_gap_mean_m: {float(pre_df['lever_y_gap_m'].mean()):.4f}",
        f"- pre_lever_y_gap_abs_max_m: {float(pre_df['lever_y_gap_m'].abs().max()):.4f}",
        f"- pre_abs_yaw_rate_max_radps: {float(pre_df['abs_yaw_rate_radps_devdev'].max()):.4f}",
        "",
        "=== outage 内部统计 ===",
        f"- outage_p_diff_norm_mean_m: {float(outage_df['p_diff_norm_m'].mean()):.4f}",
        f"- outage_p_diff_norm_p90_m: {_series_quantile(outage_df['p_diff_norm_m'], 0.9):.4f}",
        f"- outage_p_diff_norm_max_m: {float(outage_df['p_diff_norm_m'].max()):.4f}",
        f"- outage_yaw_diff_mean_deg: {float(outage_df['yaw_diff_deg'].mean()):.4f}",
        f"- outage_yaw_diff_p90_deg: {_series_quantile(outage_df['yaw_diff_deg'].abs(), 0.9):.4f}",
        f"- outage_yaw_diff_abs_max_deg: {float(outage_df['yaw_diff_deg'].abs().max()):.4f}",
        f"- outage_predicted_delta_speed_xy_mean_mps: {float(outage_gnss_df['predicted_delta_speed_xy_mps'].mean()):.4f}",
        f"- outage_predicted_delta_speed_xy_p90_mps: {_series_quantile(outage_gnss_df['predicted_delta_speed_xy_mps'].abs(), 0.9):.4f}",
        f"- outage_predicted_delta_speed_xy_abs_max_mps: {float(outage_gnss_df['predicted_delta_speed_xy_mps'].abs().max()):.4f}",
        f"- outage_innovation_norm_gap_mean_mps: {float(outage_gnss_df['innovation_norm_gap_mps'].mean()):.4f}",
        f"- outage_innovation_norm_gap_abs_max_mps: {float(outage_gnss_df['innovation_norm_gap_mps'].abs().max()):.4f}",
        f"- outage_abs_yaw_rate_max_radps: {float(outage_df['abs_yaw_rate_radps_devdev'].max()):.4f}",
        "",
        "=== 失锁前高 yaw-rate 关键行 ===",
    ]

    for _, row in top_yaw_pre.iterrows():
        summary_lines.append(
            "- "
            f"t={float(row['time_s']):.3f}s, "
            f"|yaw_rate|={float(row['abs_yaw_rate_radps_devdev']):.4f}, "
            f"p_diff={float(row['p_diff_norm_m']):.4f}m, "
            f"yaw_diff={float(row['yaw_diff_deg']):.4f}deg, "
            f"vref_diff={float(row['vref_diff_norm_mps']):.4f}m/s, "
            f"lever_gap=({float(row['lever_x_gap_m']):.4f}, {float(row['lever_y_gap_m']):.4f})"
        )

    summary_lines.append("")
    summary_lines.append("=== 失锁前让分叉放大的 GNSS 行 ===")
    for _, row in top_pre_gnss_expand.iterrows():
        summary_lines.append(
            "- "
            f"t={float(row['time_s']):.3f}s, "
            f"p_diff={float(row['p_diff_norm_m']):.4f}m, "
            f"p_step_delta={float(row['p_diff_step_delta_m']):.4f}m, "
            f"yaw_diff={float(row['yaw_diff_deg']):.4f}deg, "
            f"yaw_step_delta={float(row['yaw_diff_step_delta_deg']):.4f}deg, "
            f"local|yaw_rate|max={float(row['local_abs_yaw_rate_max_200ms_radps']):.4f}, "
            "pos_innov(dev/dev,dev/veh)="
            f"({float(row['gnss_pos_innovation_norm_devdev']):.4f}, {float(row['gnss_pos_innovation_norm_devveh']):.4f}), "
            "vel_innov(dev/dev,dev/veh)="
            f"({float(row['gnss_vel_innovation_norm_devdev']):.4f}, {float(row['gnss_vel_innovation_norm_devveh']):.4f}), "
            "p_jump(dev/dev,dev/veh)="
            f"({float(row['p_jump_norm_devdev_m']):.4f}, {float(row['p_jump_norm_devveh_m']):.4f}), "
            "yaw_jump(dev/dev,dev/veh)="
            f"({float(row['yaw_jump_devdev_deg']):.4f}, {float(row['yaw_jump_devveh_deg']):.4f}), "
            "course_acc(dev/dev,dev/veh)="
            f"({int(bool(row['gnss_course_accepted_devdev']))}, {int(bool(row['gnss_course_accepted_devveh']))}), "
            f"note={row['note_devdev']}"
        )

    summary_lines.append("")
    summary_lines.append("=== 失锁前把分叉往回收的 GNSS 行 ===")
    for _, row in top_pre_gnss_shrink.iterrows():
        summary_lines.append(
            "- "
            f"t={float(row['time_s']):.3f}s, "
            f"p_diff={float(row['p_diff_norm_m']):.4f}m, "
            f"p_step_delta={float(row['p_diff_step_delta_m']):.4f}m, "
            f"yaw_diff={float(row['yaw_diff_deg']):.4f}deg, "
            f"yaw_step_delta={float(row['yaw_diff_step_delta_deg']):.4f}deg, "
            f"local|yaw_rate|max={float(row['local_abs_yaw_rate_max_200ms_radps']):.4f}, "
            "pos_innov(dev/dev,dev/veh)="
            f"({float(row['gnss_pos_innovation_norm_devdev']):.4f}, {float(row['gnss_pos_innovation_norm_devveh']):.4f}), "
            "vel_innov(dev/dev,dev/veh)="
            f"({float(row['gnss_vel_innovation_norm_devdev']):.4f}, {float(row['gnss_vel_innovation_norm_devveh']):.4f}), "
            "p_jump(dev/dev,dev/veh)="
            f"({float(row['p_jump_norm_devdev_m']):.4f}, {float(row['p_jump_norm_devveh_m']):.4f}), "
            "yaw_jump(dev/dev,dev/veh)="
            f"({float(row['yaw_jump_devdev_deg']):.4f}, {float(row['yaw_jump_devveh_deg']):.4f}), "
            "course_acc(dev/dev,dev/veh)="
            f"({int(bool(row['gnss_course_accepted_devdev']))}, {int(bool(row['gnss_course_accepted_devveh']))}), "
            f"note={row['note_devdev']}"
        )

    summary_lines.append("")
    summary_lines.append("=== outage 内 predicted-delta 最大的 GNSS 行 ===")
    for _, row in top_pred_delta_out.iterrows():
        summary_lines.append(
            "- "
            f"t={float(row['time_s']):.3f}s, "
            f"dt_from_start={float(row['time_s']) - start_time_s:.3f}s, "
            f"pred_delta_ne=({float(row['predicted_delta_n_mps']):.4f}, {float(row['predicted_delta_e_mps']):.4f}), "
            f"pred_delta_speed={float(row['predicted_delta_speed_xy_mps']):.4f}, "
            f"innov_norm(dev/dev,dev/veh)=({float(row['gnss_vel_innovation_norm_devdev']):.4f}, {float(row['gnss_vel_innovation_norm_devveh']):.4f}), "
            f"yaw_diff={float(row['yaw_diff_deg']):.4f}deg, "
            f"p_diff={float(row['p_diff_norm_m']):.4f}m"
        )

    output_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def main() -> None:
    total_start = time.perf_counter()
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

    start_time_s = (CASE_START_TIMESTAMP_MS - devdev_base_timestamp_ms) * 1e-3
    reference_time_s = (CASE_REFERENCE_TIMESTAMP_MS - devdev_base_timestamp_ms) * 1e-3

    print("[3/3] 构建分叉窗口并导出图/摘要 ...", flush=True)
    devdev_df = _build_window_dataframe(
        devdev_history,
        start_timestamp_ms=CASE_START_TIMESTAMP_MS,
        reference_timestamp_ms=CASE_REFERENCE_TIMESTAMP_MS,
        reference_window_end_timestamp_ms=CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS,
        lookback_s=LOOKBACK_S,
        post_s=POST_S,
        history_base_timestamp_ms=devdev_base_timestamp_ms,
    )
    devveh_df = _build_window_dataframe(
        devveh_history,
        start_timestamp_ms=CASE_START_TIMESTAMP_MS,
        reference_timestamp_ms=CASE_REFERENCE_TIMESTAMP_MS,
        reference_window_end_timestamp_ms=CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS,
        lookback_s=LOOKBACK_S,
        post_s=POST_S,
        history_base_timestamp_ms=devveh_base_timestamp_ms,
    )
    merged_df = _merge_variants(devdev_df, devveh_df)
    merged_df["local_abs_yaw_rate_max_200ms_radps"] = _compute_local_max_abs_yaw_rate(
        merged_df,
        half_window_s=0.2,
    )

    csv_path = OUTPUT_DIR / "sensitive_case_pretrace.csv"
    state_plot_path = OUTPUT_DIR / "sensitive_case_state_trace.png"
    gnss_plot_path = OUTPUT_DIR / "sensitive_case_gnss_trace.png"
    summary_path = OUTPUT_DIR / "summary.txt"
    merged_df.to_csv(csv_path, index=False)

    title_prefix = (
        "敏感窗口 pre-trace | "
        f"start_ts={CASE_START_TIMESTAMP_MS} | "
        "dev/dev vs dev/veh"
    )
    _plot_state_trace(
        merged_df,
        title=title_prefix,
        start_time_s=start_time_s,
        reference_time_s=reference_time_s,
        output_path=state_plot_path,
    )
    _plot_gnss_trace(
        merged_df,
        title=title_prefix,
        start_time_s=start_time_s,
        reference_time_s=reference_time_s,
        output_path=gnss_plot_path,
    )
    _write_summary(
        merged_df,
        start_time_s=start_time_s,
        reference_time_s=reference_time_s,
        devdev_config_summary=devdev_config_summary,
        devveh_config_summary=devveh_config_summary,
        output_path=summary_path,
    )

    manifest_lines = [
        "=== sensitive case pre-trace ===",
        f"- csv_path: {csv_path}",
        f"- state_plot_path: {state_plot_path}",
        f"- gnss_plot_path: {gnss_plot_path}",
        f"- summary_path: {summary_path}",
        f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}",
    ]
    manifest_path = OUTPUT_DIR / "manifest.txt"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(manifest_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
