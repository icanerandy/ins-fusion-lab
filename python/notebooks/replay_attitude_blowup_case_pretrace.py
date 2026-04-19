"""围绕单个爆炸窗口做 OFF vs static_tilt+xy_gyro 的姿态链 pretrace 诊断。

当前默认盯住：
- start_timestamp_ms = 1759200228884

核心目标：
1. 看 outage 前更长时间里，姿态基线是从哪一段开始分叉的
2. 看 gyro / accel bias 有没有一起被带偏
3. 看 static_tilt 在哪一段命中过、最后一次命中离 outage 起点有多远

大白话：
- 我们已经知道 `static_tilt + xy_gyro_tilt` 在整体统计上会炸
- 现在更关心的是：它到底是“从哪一段开始变歪”的
- 这个脚本不再盯几十个窗口，而是只盯一个 start_timestamp，做更长时间的姿态链回看
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE_DIR = PROJECT_ROOT / ".mpl-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import ins_fusion_cpp as cpp
from ins_fusion.analysis import (
    _configure_matplotlib_fonts,
    _prepare_matplotlib_cache_dir,
    history_to_dataframe,
    run_log_files,
)
from ins_fusion.stable_replay_config import (
    build_stable_replay_config,
    describe_replay_config,
)


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "attitude_blowup_case_pretrace"
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTAGE_HORIZONS_S = [5.0, 10.0, 20.0, 30.0]
START_STRIDE_S = 10.0
REFERENCE_MAX_HDOP = 2.0
REFERENCE_MIN_SATELLITES = 8
REFERENCE_MIN_SPEED_MPS = 5.0
REFERENCE_MAX_DELAY_S = 1.5
REFERENCE_AVERAGE_WINDOW_S = 1.0
REFERENCE_AVERAGE_MAX_FIX_COUNT = 3


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对单个爆炸窗口做姿态链 pretrace 诊断"
    )
    parser.add_argument(
        "--start-timestamp-ms",
        type=int,
        default=1759200228884,
        help="要诊断的 outage 起点 timestamp_ms",
    )
    parser.add_argument(
        "--horizons",
        type=str,
        default="20,30",
        help="逗号分隔的 horizon 列表，默认 20,30",
    )
    parser.add_argument(
        "--lookback-s",
        type=float,
        default=90.0,
        help="向 outage 起点前回看的时长，默认 90 s",
    )
    parser.add_argument(
        "--post-s",
        type=float,
        default=8.0,
        help="在最后一个参考点之后再往后看的时长，默认 8 s",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default="",
        help="输出目录后缀",
    )
    parser.add_argument(
        "--on-enable-static-tilt",
        action="store_true",
        help="ON 侧是否打开 static_tilt",
    )
    parser.add_argument(
        "--on-enable-xy-gyro-tilt",
        action="store_true",
        help="ON 侧是否打开 xy_gyro_tilt_propagation",
    )
    parser.add_argument(
        "--on-disable-xy-gyro-measurement-correction",
        action="store_true",
        help="ON 侧是否关闭 wheel/NHC 对 xy tilt 与 bg_x/bg_y 的量测修正",
    )
    parser.add_argument(
        "--on-disable-xy-gyro-wheel-measurement-correction",
        action="store_true",
        help="ON 侧是否单独关闭 wheel 对 xy tilt 与 bg_x/bg_y 的量测修正",
    )
    parser.add_argument(
        "--on-disable-xy-gyro-wheel-theta-measurement-correction",
        action="store_true",
        help="ON 侧是否单独关闭 wheel 对 theta_x/theta_y 的量测修正",
    )
    parser.add_argument(
        "--on-disable-xy-gyro-wheel-gyro-bias-measurement-correction",
        action="store_true",
        help="ON 侧是否单独关闭 wheel 对 bg_x/bg_y 的量测修正",
    )
    parser.add_argument(
        "--on-disable-xy-gyro-nhc-measurement-correction",
        action="store_true",
        help="ON 侧是否单独关闭 NHC 对 xy tilt 与 bg_x/bg_y 的量测修正",
    )
    return parser.parse_args()


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_tag.strip():
        output_dir = PROJECT_ROOT / "artifacts" / f"attitude_blowup_case_pretrace_{args.output_tag.strip()}"
    else:
        output_dir = DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _parse_horizons(raw: str) -> list[float]:
    values = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        values.append(float(token))
    if not values:
        raise RuntimeError("horizons 不能为空")
    return values


def _build_variant_config(
    *,
    enable_static_tilt: bool,
    enable_xy_gyro_tilt: bool,
    enable_xy_gyro_tilt_measurement_correction: bool = True,
    enable_xy_gyro_tilt_wheel_measurement_correction: bool = True,
    enable_xy_gyro_tilt_wheel_theta_measurement_correction: bool = True,
    enable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction: bool = True,
    enable_xy_gyro_tilt_nhc_measurement_correction: bool = True,
) -> cpp.ReplayRunnerConfig:
    config = build_stable_replay_config(enable_progress_log=False)
    config.filter.enable_yaw_mount_residual_state = True
    config.filter.enable_vehicle_reference_lever_arm_xy_state = True
    config.filter.enable_device_to_gnss_antenna_xy_state = True
    config.filter.enable_gnss_position_external_antenna_measurement = True
    config.filter.enable_gnss_velocity_external_antenna_measurement = True
    config.filter.enable_gnss_position_external_antenna_xy_state_update = True
    config.filter.enable_static_tilt_update = enable_static_tilt
    config.filter.enable_xy_gyro_tilt_propagation = enable_xy_gyro_tilt
    config.filter.enable_xy_gyro_tilt_measurement_correction = (
        enable_xy_gyro_tilt_measurement_correction
    )
    config.filter.enable_xy_gyro_tilt_wheel_measurement_correction = (
        enable_xy_gyro_tilt_wheel_measurement_correction
    )
    config.filter.enable_xy_gyro_tilt_wheel_theta_measurement_correction = (
        enable_xy_gyro_tilt_wheel_theta_measurement_correction
    )
    config.filter.enable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction = (
        enable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction
    )
    config.filter.enable_xy_gyro_tilt_nhc_measurement_correction = (
        enable_xy_gyro_tilt_nhc_measurement_correction
    )
    config.filter.static_tilt_min_update_interval_s = 0.5 if enable_static_tilt else 0.0
    config.filter.static_tilt_min_static_duration_s = 1.0 if enable_static_tilt else 0.0
    return config


def _evaluate_short_outages(
    variant_name: str,
    config: cpp.ReplayRunnerConfig,
) -> pd.DataFrame:
    evaluator_config = cpp.ShortOutageEvaluatorConfig()
    evaluator_config.horizons_s = OUTAGE_HORIZONS_S
    evaluator_config.start_stride_s = START_STRIDE_S
    evaluator_config.reference_max_hdop = REFERENCE_MAX_HDOP
    evaluator_config.reference_min_satellites = REFERENCE_MIN_SATELLITES
    evaluator_config.reference_min_speed_mps = REFERENCE_MIN_SPEED_MPS
    evaluator_config.reference_max_delay_s = REFERENCE_MAX_DELAY_S
    evaluator_config.reference_average_window_s = REFERENCE_AVERAGE_WINDOW_S
    evaluator_config.reference_average_max_fix_count = REFERENCE_AVERAGE_MAX_FIX_COUNT

    results = cpp.evaluate_short_outages_from_logs(
        str(WHEEL_SPEED_LOG),
        str(IMU_LOG),
        str(GNSS_JSON_LOG),
        config,
        evaluator_config,
        True,
    )
    dataframe = pd.DataFrame(
        [
            {
                "variant": variant_name,
                "start_timestamp_ms": item.start_timestamp_ms,
                "horizon_s": item.horizon_s,
                "reference_timestamp_ms": item.reference_timestamp_ms,
                "reference_window_end_timestamp_ms": item.reference_window_end_timestamp_ms,
                "drift_m": item.drift_m,
                "course_error_deg": item.course_error_deg,
                "reference_fix_count": item.reference_fix_count,
                "ref_hdop": item.ref_hdop,
            }
            for item in results
        ]
    )
    if dataframe.empty:
        raise RuntimeError(f"{variant_name} 没有产出任何短时失锁结果")
    return dataframe


def _select_case_rows(
    merged_df: pd.DataFrame,
    *,
    start_timestamp_ms: int,
    horizons: list[float],
) -> pd.DataFrame:
    case_df = merged_df[
        (merged_df["start_timestamp_ms"] == start_timestamp_ms) &
        (merged_df["horizon_s"].isin(horizons))
    ].copy()
    if case_df.empty:
        raise RuntimeError(
            f"找不到 start_timestamp_ms={start_timestamp_ms}, horizons={horizons} 对应窗口"
        )
    case_df = case_df.sort_values("horizon_s").reset_index(drop=True)
    return case_df


def _wrap_angle_rad(angle_rad: float) -> float:
    while angle_rad > math.pi:
        angle_rad -= 2.0 * math.pi
    while angle_rad < -math.pi:
        angle_rad += 2.0 * math.pi
    return angle_rad


def _unwrap_deg(series: pd.Series) -> np.ndarray:
    if series.empty:
        return np.array([], dtype=float)
    return np.degrees(np.unwrap(series.to_numpy(dtype=float)))


def _merge_variants(off_df: pd.DataFrame, on_df: pd.DataFrame) -> pd.DataFrame:
    merged = off_df.merge(
        on_df,
        on=["event_index", "timestamp_ms", "time_s", "event_kind"],
        how="inner",
        suffixes=("_off", "_on"),
        validate="one_to_one",
    )
    merged["yaw_diff_deg"] = [
        math.degrees(_wrap_angle_rad(on_yaw - off_yaw))
        for on_yaw, off_yaw in zip(merged["yaw_rad_on"], merged["yaw_rad_off"])
    ]
    merged["roll_diff_deg"] = np.degrees(
        merged["roll_rad_on"].to_numpy(dtype=float) -
        merged["roll_rad_off"].to_numpy(dtype=float)
    )
    merged["pitch_diff_deg"] = np.degrees(
        merged["pitch_rad_on"].to_numpy(dtype=float) -
        merged["pitch_rad_off"].to_numpy(dtype=float)
    )
    merged["gyro_bias_diff_norm_radps"] = np.sqrt(
        (merged["gyro_bias_x_radps_on"] - merged["gyro_bias_x_radps_off"]) ** 2 +
        (merged["gyro_bias_y_radps_on"] - merged["gyro_bias_y_radps_off"]) ** 2 +
        (merged["gyro_bias_z_radps_on"] - merged["gyro_bias_z_radps_off"]) ** 2
    )
    merged["accel_bias_diff_norm_mps2"] = np.sqrt(
        (merged["accel_bias_x_mps2_on"] - merged["accel_bias_x_mps2_off"]) ** 2 +
        (merged["accel_bias_y_mps2_on"] - merged["accel_bias_y_mps2_off"]) ** 2 +
        (merged["accel_bias_z_mps2_on"] - merged["accel_bias_z_mps2_off"]) ** 2
    )
    merged["p_diff_norm_m"] = np.sqrt(
        (merged["p_n_on"] - merged["p_n_off"]) ** 2 +
        (merged["p_e_on"] - merged["p_e_off"]) ** 2
    )
    merged["v_diff_norm_mps"] = np.sqrt(
        (merged["v_n_on"] - merged["v_n_off"]) ** 2 +
        (merged["v_e_on"] - merged["v_e_off"]) ** 2
    )
    return merged


def _last_static_tilt_accept_age(window_df: pd.DataFrame, outage_start_time_s: float) -> float:
    accepted_df = window_df[
        (window_df["time_s"] <= outage_start_time_s) &
        (window_df["static_tilt_accepted"] > 0)
    ].copy()
    if accepted_df.empty:
        return float("nan")
    return float(outage_start_time_s - accepted_df["time_s"].iloc[-1])


def _top_static_tilt_rows(window_df: pd.DataFrame, *, top_k: int = 8) -> pd.DataFrame:
    accepted_df = window_df[window_df["static_tilt_accepted"] > 0].copy()
    if accepted_df.empty:
        return accepted_df
    return accepted_df.sort_values("static_tilt_nis", ascending=False).head(top_k).copy()


def _write_summary(
    case_df: pd.DataFrame,
    merged_window_df: pd.DataFrame,
    off_window_df: pd.DataFrame,
    on_window_df: pd.DataFrame,
    *,
    start_time_s: float,
    reference_times_s: list[float],
    output_path: Path,
    off_config_summary: str,
    on_config_summary: str,
) -> None:
    pre_df = merged_window_df[merged_window_df["time_s"] < start_time_s].copy()
    pre5_df = merged_window_df[
        (merged_window_df["time_s"] >= start_time_s - 5.0) &
        (merged_window_df["time_s"] <= start_time_s)
    ].copy()
    top_tilt_df = _top_static_tilt_rows(on_window_df, top_k=10)

    lines = [
        "=== Attitude Blowup Case Pretrace Summary ===",
        f"- off_config: {off_config_summary}",
        f"- on_config: {on_config_summary}",
        f"- outage_start_time_s: {start_time_s:.3f}",
        f"- lookback_start_time_s: {float(merged_window_df['time_s'].min()):.3f}",
        f"- window_end_time_s: {float(merged_window_df['time_s'].max()):.3f}",
        "",
        "=== Horizon Rows ===",
    ]

    for _, row in case_df.iterrows():
        lines.extend(
            [
                (
                    f"- horizon_{int(row['horizon_s'])}s: "
                    f"off_drift={float(row['drift_m_off']):.3f} m, "
                    f"on_drift={float(row['drift_m_on']):.3f} m, "
                    f"delta={float(row['drift_m_on'] - row['drift_m_off']):+.3f} m, "
                    f"off_course_err={float(row['course_error_deg_off']):.3f} deg, "
                    f"on_course_err={float(row['course_error_deg_on']):.3f} deg, "
                    f"ref_time_s={((int(row['reference_timestamp_ms_off']) - int(off_window_df['timestamp_ms'].iloc[0])) * 1e-3 + float(off_window_df['time_s'].iloc[0])):.3f}"
                )
            ]
        )

    lines.extend(
        [
            "",
            "=== Outage Start State ===",
            f"- roll_off_deg: {math.degrees(float(_nearest_row(off_window_df, start_time_s)['roll_rad'])):.3f}",
            f"- roll_on_deg: {math.degrees(float(_nearest_row(on_window_df, start_time_s)['roll_rad'])):.3f}",
            f"- pitch_off_deg: {math.degrees(float(_nearest_row(off_window_df, start_time_s)['pitch_rad'])):.3f}",
            f"- pitch_on_deg: {math.degrees(float(_nearest_row(on_window_df, start_time_s)['pitch_rad'])):.3f}",
            f"- yaw_off_deg: {math.degrees(float(_nearest_row(off_window_df, start_time_s)['yaw_rad'])):.3f}",
            f"- yaw_on_deg: {math.degrees(float(_nearest_row(on_window_df, start_time_s)['yaw_rad'])):.3f}",
            f"- gyro_bias_diff_norm_radps: {float(_nearest_row(merged_window_df, start_time_s)['gyro_bias_diff_norm_radps']):.6f}",
            f"- accel_bias_diff_norm_mps2: {float(_nearest_row(merged_window_df, start_time_s)['accel_bias_diff_norm_mps2']):.6f}",
            "",
            "=== Pretrace Stats ===",
            f"- pre_roll_diff_abs_max_deg: {float(pre_df['roll_diff_deg'].abs().max()):.3f}",
            f"- pre_pitch_diff_abs_max_deg: {float(pre_df['pitch_diff_deg'].abs().max()):.3f}",
            f"- pre_yaw_diff_abs_max_deg: {float(pre_df['yaw_diff_deg'].abs().max()):.3f}",
            f"- pre_position_diff_abs_max_m: {float(pre_df['p_diff_norm_m'].max()):.3f}",
            f"- pre_velocity_diff_abs_max_mps: {float(pre_df['v_diff_norm_mps'].max()):.3f}",
            f"- pre_gyro_bias_diff_abs_max_radps: {float(pre_df['gyro_bias_diff_norm_radps'].max()):.6f}",
            f"- pre_accel_bias_diff_abs_max_mps2: {float(pre_df['accel_bias_diff_norm_mps2'].max()):.6f}",
            "",
            "=== Static Tilt History (ON) ===",
            f"- static_tilt_accept_count_pre_window: {int((on_window_df['time_s'] < start_time_s).sum() and on_window_df[on_window_df['time_s'] < start_time_s]['static_tilt_accepted'].sum())}",
            f"- static_tilt_accept_count_pre5s: {int(pre5_df['static_tilt_accepted_on'].sum())}",
            f"- static_tilt_last_accept_age_s: {_last_static_tilt_accept_age(on_window_df, start_time_s):.3f}",
            f"- static_tilt_pre_window_max_nis: {float(on_window_df[on_window_df['time_s'] < start_time_s]['static_tilt_nis'].max() if not on_window_df[on_window_df['time_s'] < start_time_s].empty else float('nan')):.3f}",
            "",
            "=== Top Static Tilt Accepts Before Outage ===",
        ]
    )

    if top_tilt_df.empty:
        lines.append("- none")
    else:
        for _, row in top_tilt_df.iterrows():
            if float(row["time_s"]) > start_time_s:
                continue
            lines.append(
                "- "
                f"t={float(row['time_s']):.3f}s, "
                f"age_to_outage={start_time_s - float(row['time_s']):.3f}s, "
                f"nis={float(row['static_tilt_nis']):.3f}, "
                f"meas_roll={math.degrees(float(row['static_tilt_measured_roll_rad'])):.3f}deg, "
                f"pred_roll={math.degrees(float(row['static_tilt_predicted_roll_rad'])):.3f}deg, "
                f"meas_pitch={math.degrees(float(row['static_tilt_measured_pitch_rad'])):.3f}deg, "
                f"pred_pitch={math.degrees(float(row['static_tilt_predicted_pitch_rad'])):.3f}deg"
            )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _nearest_row(dataframe: pd.DataFrame, target_time_s: float) -> pd.Series:
    index = (dataframe["time_s"] - target_time_s).abs().idxmin()
    return dataframe.loc[index]


def _annotate_markers(axes, *, start_time_s: float, reference_times_s: list[float]) -> None:
    for axis in axes:
        axis.axvline(start_time_s, color="#d62728", linestyle="--", linewidth=1.0)
        for ref_time_s in reference_times_s:
            axis.axvline(ref_time_s, color="#9467bd", linestyle=":", linewidth=1.0)


def _plot_pretrace(
    merged_window_df: pd.DataFrame,
    off_window_df: pd.DataFrame,
    on_window_df: pd.DataFrame,
    *,
    start_time_s: float,
    reference_times_s: list[float],
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    accepted_gnss_df = on_window_df[on_window_df["gnss_pos_accepted"] > 0].copy()
    course_df = on_window_df[on_window_df["gnss_course_accepted"] > 0].copy()

    figure, axes = plt.subplots(6, 1, figsize=(16, 20), constrained_layout=True)
    figure.suptitle("OFF vs static_tilt + xy_gyro 的姿态链 pretrace")

    axes[0].plot(off_window_df["p_e"], off_window_df["p_n"], label="OFF fused", linewidth=1.2)
    axes[0].plot(on_window_df["p_e"], on_window_df["p_n"], label="ON fused", linewidth=1.2)
    if not accepted_gnss_df.empty:
        axes[0].scatter(
            accepted_gnss_df["gnss_pos_measured_e"],
            accepted_gnss_df["gnss_pos_measured_n"],
            s=16,
            alpha=0.6,
            label="accepted GNSS",
        )
    axes[0].set_title("局部轨迹")
    axes[0].set_xlabel("East [m]")
    axes[0].set_ylabel("North [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(off_window_df["time_s"], _unwrap_deg(off_window_df["yaw_rad"]), label="yaw OFF")
    axes[1].plot(on_window_df["time_s"], _unwrap_deg(on_window_df["yaw_rad"]), label="yaw ON")
    if not course_df.empty:
        axes[1].scatter(
            course_df["time_s"],
            _unwrap_deg(course_df["gnss_course_measured_rad"]),
            s=16,
            alpha=0.7,
            label="GNSS course",
        )
    axes[1].set_title("yaw / course")
    axes[1].set_ylabel("deg")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    axes[2].plot(off_window_df["time_s"], np.degrees(off_window_df["roll_rad"]), label="roll OFF")
    axes[2].plot(on_window_df["time_s"], np.degrees(on_window_df["roll_rad"]), label="roll ON")
    axes[2].plot(off_window_df["time_s"], np.degrees(off_window_df["pitch_rad"]), label="pitch OFF")
    axes[2].plot(on_window_df["time_s"], np.degrees(on_window_df["pitch_rad"]), label="pitch ON")
    axes[2].set_title("roll / pitch")
    axes[2].set_ylabel("deg")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best")

    axes[3].plot(off_window_df["time_s"], off_window_df["gyro_bias_x_radps"], label="bg_x OFF")
    axes[3].plot(on_window_df["time_s"], on_window_df["gyro_bias_x_radps"], label="bg_x ON")
    axes[3].plot(off_window_df["time_s"], off_window_df["gyro_bias_y_radps"], label="bg_y OFF")
    axes[3].plot(on_window_df["time_s"], on_window_df["gyro_bias_y_radps"], label="bg_y ON")
    axes[3].plot(off_window_df["time_s"], off_window_df["gyro_bias_z_radps"], label="bg_z OFF")
    axes[3].plot(on_window_df["time_s"], on_window_df["gyro_bias_z_radps"], label="bg_z ON")
    axes[3].set_title("gyro bias")
    axes[3].set_ylabel("rad/s")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best", ncol=3)

    axes[4].plot(off_window_df["time_s"], off_window_df["accel_bias_x_mps2"], label="ba_x OFF")
    axes[4].plot(on_window_df["time_s"], on_window_df["accel_bias_x_mps2"], label="ba_x ON")
    axes[4].plot(off_window_df["time_s"], off_window_df["accel_bias_y_mps2"], label="ba_y OFF")
    axes[4].plot(on_window_df["time_s"], on_window_df["accel_bias_y_mps2"], label="ba_y ON")
    axes[4].plot(off_window_df["time_s"], off_window_df["accel_bias_z_mps2"], label="ba_z OFF")
    axes[4].plot(on_window_df["time_s"], on_window_df["accel_bias_z_mps2"], label="ba_z ON")
    axes[4].set_title("accel bias")
    axes[4].set_ylabel("m/s^2")
    axes[4].grid(True, alpha=0.3)
    axes[4].legend(loc="best", ncol=3)

    static_ax = axes[5]
    static_ax.plot(on_window_df["time_s"], on_window_df["static_detected"].astype(float), label="static_detected")
    static_ax.plot(on_window_df["time_s"], on_window_df["static_tilt_accepted"].astype(float), label="static_tilt_accepted")
    static_ax.plot(on_window_df["time_s"], on_window_df["ctx_yaw_rate_radps"].abs(), label="|yaw_rate|", alpha=0.8)
    nis_ax = static_ax.twinx()
    nis_ax.plot(on_window_df["time_s"], on_window_df["static_tilt_nis"], color="#9467bd", label="static_tilt_nis")
    static_ax.set_title("static_tilt 历史")
    static_ax.set_xlabel("Time [s]")
    static_ax.set_ylabel("flag / rad/s")
    nis_ax.set_ylabel("NIS")
    static_ax.grid(True, alpha=0.3)
    left_handles, left_labels = static_ax.get_legend_handles_labels()
    right_handles, right_labels = nis_ax.get_legend_handles_labels()
    static_ax.legend(left_handles + right_handles, left_labels + right_labels, loc="best")

    _annotate_markers(axes[1:], start_time_s=start_time_s, reference_times_s=reference_times_s)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    args = _parse_args()
    output_dir = _resolve_output_dir(args)
    horizons = _parse_horizons(args.horizons)

    off_config = _build_variant_config(
        enable_static_tilt=False,
        enable_xy_gyro_tilt=False,
    )
    on_config = _build_variant_config(
        enable_static_tilt=args.on_enable_static_tilt,
        enable_xy_gyro_tilt=args.on_enable_xy_gyro_tilt,
        enable_xy_gyro_tilt_measurement_correction=
            not args.on_disable_xy_gyro_measurement_correction,
        enable_xy_gyro_tilt_wheel_measurement_correction=
            not args.on_disable_xy_gyro_wheel_measurement_correction,
        enable_xy_gyro_tilt_wheel_theta_measurement_correction=
            not args.on_disable_xy_gyro_wheel_theta_measurement_correction,
        enable_xy_gyro_tilt_wheel_gyro_bias_measurement_correction=
            not args.on_disable_xy_gyro_wheel_gyro_bias_measurement_correction,
        enable_xy_gyro_tilt_nhc_measurement_correction=
            not args.on_disable_xy_gyro_nhc_measurement_correction,
    )

    print(f"[config:off] {describe_replay_config(off_config)}", flush=True)
    print(f"[config:on ] {describe_replay_config(on_config)}", flush=True)

    print("[1/4] 评估目标窗口对应的 outage 结果...", flush=True)
    off_outage_df = _evaluate_short_outages("off", off_config)
    on_outage_df = _evaluate_short_outages("on_static_tilt_plus_xy_gyro", on_config)
    merged_case_df = off_outage_df.merge(
        on_outage_df,
        on=["start_timestamp_ms", "horizon_s"],
        suffixes=("_off", "_on"),
    )
    case_df = _select_case_rows(
        merged_case_df,
        start_timestamp_ms=args.start_timestamp_ms,
        horizons=horizons,
    )
    case_df.to_csv(output_dir / "case_rows.csv", index=False)

    print("[2/4] 回放 OFF / ON 全量历史...", flush=True)
    off_history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, off_config)
    on_history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, on_config)

    print("[3/4] 构造 pretrace DataFrame...", flush=True)
    off_df = history_to_dataframe(off_history, show_progress=True, progress_every_rows=100_000)
    on_df = history_to_dataframe(on_history, show_progress=True, progress_every_rows=100_000)

    base_timestamp_ms = int(off_df["timestamp_ms"].iloc[0])
    start_time_s = (args.start_timestamp_ms - base_timestamp_ms) * 1e-3
    reference_times_s = sorted(
        {
            (int(reference_timestamp_ms) - base_timestamp_ms) * 1e-3
            for reference_timestamp_ms in case_df["reference_timestamp_ms_off"].tolist()
        }
    )
    reference_window_end_times_s = sorted(
        {
            (int(reference_end_ms) - base_timestamp_ms) * 1e-3
            for reference_end_ms in case_df["reference_window_end_timestamp_ms_off"].tolist()
        }
    )
    window_start_s = max(0.0, start_time_s - args.lookback_s)
    window_end_s = max(reference_window_end_times_s) + args.post_s

    off_window_df = off_df[
        (off_df["time_s"] >= window_start_s) &
        (off_df["time_s"] <= window_end_s)
    ].copy()
    on_window_df = on_df[
        (on_df["time_s"] >= window_start_s) &
        (on_df["time_s"] <= window_end_s)
    ].copy()
    merged_window_df = _merge_variants(off_window_df, on_window_df)

    off_window_df.to_csv(output_dir / "window_off.csv", index=False)
    on_window_df.to_csv(output_dir / "window_on.csv", index=False)
    merged_window_df.to_csv(output_dir / "window_merged.csv", index=False)

    print("[4/4] 导出摘要和图...", flush=True)
    summary_path = output_dir / "summary.txt"
    _write_summary(
        case_df,
        merged_window_df,
        off_window_df,
        on_window_df,
        start_time_s=start_time_s,
        reference_times_s=reference_times_s,
        output_path=summary_path,
        off_config_summary=describe_replay_config(off_config),
        on_config_summary=describe_replay_config(on_config),
    )
    _plot_pretrace(
        merged_window_df,
        off_window_df,
        on_window_df,
        start_time_s=start_time_s,
        reference_times_s=reference_times_s,
        output_path=output_dir / "pretrace_compare.png",
    )

    print(summary_path.read_text(encoding="utf-8"), flush=True)
    print(f"已保存图: {output_dir / 'pretrace_compare.png'}", flush=True)


if __name__ == "__main__":
    main()
