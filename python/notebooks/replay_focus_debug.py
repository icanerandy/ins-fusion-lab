"""局部异常窗口调试脚本。

这个脚本不再默认生成全量 DataFrame，
而是先跑轻量摘要，再自动挑出 top 异常窗口，
最后只生成这些窗口的局部诊断图。
"""

import math
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE_DIR = PROJECT_ROOT / ".mpl-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

from ins_fusion.analysis import (
    find_attitude_anomaly_windows,
    format_summary_report,
    history_to_dataframe,
    plot_window_panels,
    run_log_files,
    summarize_history,
)


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")


def _env_flag(name: str, default: bool = False) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float = 0.0) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return default
    return float(raw_value)


def _build_replay_config():
    import ins_fusion_cpp as cpp

    config = cpp.ReplayRunnerConfig()
    config.enable_progress_log = True
    config.progress_every_events = 50_000
    config.enable_nhc = _env_flag("INS_FUSION_ENABLE_NHC", False)

    config.filter.enable_full_3d_nominal_attitude = _env_flag(
        "INS_FUSION_ENABLE_FULL_3D",
        False,
    )
    config.filter.enable_xy_gyro_tilt_propagation = _env_flag(
        "INS_FUSION_ENABLE_XY_GYRO_TILT_PROPAGATION",
        config.filter.enable_xy_gyro_tilt_propagation,
    )
    config.filter.imu_to_vehicle_roll_rad = math.radians(
        _env_float("INS_FUSION_IMU_TO_VEHICLE_ROLL_DEG", 0.0)
    )
    config.filter.imu_to_vehicle_pitch_rad = math.radians(
        _env_float("INS_FUSION_IMU_TO_VEHICLE_PITCH_DEG", 0.0)
    )
    config.filter.imu_to_vehicle_yaw_rad = math.radians(
        _env_float("INS_FUSION_IMU_TO_VEHICLE_YAW_DEG", 0.0)
    )
    config.filter.enable_vehicle_reference_lever_arm_compensation = _env_flag(
        "INS_FUSION_ENABLE_LEVER_ARM_COMPENSATION",
        config.filter.enable_vehicle_reference_lever_arm_compensation,
    )
    config.filter.vehicle_ref_to_imu_x_m = _env_float(
        "INS_FUSION_VEHICLE_REF_TO_IMU_X_M",
        config.filter.vehicle_ref_to_imu_x_m,
    )
    config.filter.vehicle_ref_to_imu_y_m = _env_float(
        "INS_FUSION_VEHICLE_REF_TO_IMU_Y_M",
        config.filter.vehicle_ref_to_imu_y_m,
    )
    config.filter.vehicle_ref_to_imu_z_m = _env_float(
        "INS_FUSION_VEHICLE_REF_TO_IMU_Z_M",
        config.filter.vehicle_ref_to_imu_z_m,
    )
    config.filter.enable_nhc_outage_aware_gate = _env_flag(
        "INS_FUSION_ENABLE_NHC_OUTAGE_AWARE",
        config.filter.enable_nhc_outage_aware_gate,
    )
    config.filter.enable_nhc_relax_lateral_when_gnss_available = _env_flag(
        "INS_FUSION_ENABLE_NHC_RELAX_LATERAL_WHEN_GNSS_AVAILABLE",
        config.filter.enable_nhc_relax_lateral_when_gnss_available,
    )
    config.filter.nhc_lateral_noise_scale_when_gnss_available = _env_float(
        "INS_FUSION_NHC_LATERAL_NOISE_SCALE_WHEN_GNSS_AVAILABLE",
        config.filter.nhc_lateral_noise_scale_when_gnss_available,
    )
    config.filter.nhc_outage_initial_hold_s = _env_float(
        "INS_FUSION_NHC_OUTAGE_INITIAL_HOLD_S",
        config.filter.nhc_outage_initial_hold_s,
    )
    config.filter.nhc_outage_noise_ramp_s = _env_float(
        "INS_FUSION_NHC_OUTAGE_NOISE_RAMP_S",
        config.filter.nhc_outage_noise_ramp_s,
    )
    config.filter.nhc_outage_initial_noise_scale = _env_float(
        "INS_FUSION_NHC_OUTAGE_INITIAL_NOISE_SCALE",
        config.filter.nhc_outage_initial_noise_scale,
    )
    config.filter.enable_tilt_leveling = _env_flag(
        "INS_FUSION_ENABLE_TILT_LEVELING",
        config.filter.enable_tilt_leveling,
    )
    config.filter.tilt_leveling_accel_abs_error_mps2 = _env_float(
        "INS_FUSION_TILT_LEVELING_ACCEL_ABS_ERROR_MPS2",
        config.filter.tilt_leveling_accel_abs_error_mps2,
    )
    config.filter.tilt_leveling_gyro_abs_threshold_radps = _env_float(
        "INS_FUSION_TILT_LEVELING_GYRO_ABS_THRESHOLD_RADPS",
        config.filter.tilt_leveling_gyro_abs_threshold_radps,
    )
    config.filter.tilt_leveling_time_constant_s = _env_float(
        "INS_FUSION_TILT_LEVELING_TIME_CONSTANT_S",
        config.filter.tilt_leveling_time_constant_s,
    )
    config.filter.enable_static_gyro_bias_blend = _env_flag(
        "INS_FUSION_ENABLE_STATIC_GYRO_BIAS_BLEND",
        config.filter.enable_static_gyro_bias_blend,
    )
    config.filter.static_gyro_bias_blend_alpha = _env_float(
        "INS_FUSION_STATIC_GYRO_BIAS_BLEND_ALPHA",
        config.filter.static_gyro_bias_blend_alpha,
    )
    config.filter.enable_static_tilt_update = _env_flag(
        "INS_FUSION_ENABLE_STATIC_TILT_UPDATE",
        config.filter.enable_static_tilt_update,
    )
    config.filter.static_tilt_std_rad = math.radians(
        _env_float(
            "INS_FUSION_STATIC_TILT_STD_DEG",
            math.degrees(config.filter.static_tilt_std_rad),
        )
    )
    config.filter.static_tilt_nis_gate = _env_float(
        "INS_FUSION_STATIC_TILT_NIS_GATE",
        config.filter.static_tilt_nis_gate,
    )
    config.filter.static_tilt_min_update_interval_s = _env_float(
        "INS_FUSION_STATIC_TILT_MIN_UPDATE_INTERVAL_S",
        config.filter.static_tilt_min_update_interval_s,
    )
    config.filter.static_tilt_min_static_duration_s = _env_float(
        "INS_FUSION_STATIC_TILT_MIN_STATIC_DURATION_S",
        config.filter.static_tilt_min_static_duration_s,
    )
    config.filter.enable_static_tilt_hard_reset = _env_flag(
        "INS_FUSION_ENABLE_STATIC_TILT_HARD_RESET",
        config.filter.enable_static_tilt_hard_reset,
    )
    return config


def _describe_replay_config(config) -> str:
    return (
        "full3d="
        f"{config.filter.enable_full_3d_nominal_attitude}, "
        f"xy_gyro_tilt={config.filter.enable_xy_gyro_tilt_propagation}, "
        f"nhc={config.enable_nhc}, "
        f"tilt={config.filter.enable_tilt_leveling}, "
        "tilt_params="
        f"({config.filter.tilt_leveling_accel_abs_error_mps2:.2f}, "
        f"{config.filter.tilt_leveling_gyro_abs_threshold_radps:.2f}, "
        f"{config.filter.tilt_leveling_time_constant_s:.1f}), "
        f"static_tilt={config.filter.enable_static_tilt_update}, "
        f"static_tilt_std_deg={math.degrees(config.filter.static_tilt_std_rad):.1f}, "
        f"static_tilt_gate={config.filter.static_tilt_nis_gate:.1f}, "
        f"static_tilt_min_interval_s={config.filter.static_tilt_min_update_interval_s:.2f}, "
        f"static_tilt_min_static_duration_s={config.filter.static_tilt_min_static_duration_s:.2f}, "
        f"static_tilt_hard_reset={config.filter.enable_static_tilt_hard_reset}, "
        f"static_bias_blend={config.filter.enable_static_gyro_bias_blend}, "
        f"static_bias_alpha={config.filter.static_gyro_bias_blend_alpha:.2f}, "
        "imu_to_vehicle_deg="
        f"({math.degrees(config.filter.imu_to_vehicle_roll_rad):.1f}, "
        f"{math.degrees(config.filter.imu_to_vehicle_pitch_rad):.1f}, "
        f"{math.degrees(config.filter.imu_to_vehicle_yaw_rad):.1f}), "
        "lever_arm_m="
        f"({config.filter.vehicle_ref_to_imu_x_m:.2f}, "
        f"{config.filter.vehicle_ref_to_imu_y_m:.2f}, "
        f"{config.filter.vehicle_ref_to_imu_z_m:.2f}), "
        "nhc_outage="
        f"{config.filter.enable_nhc_outage_aware_gate}, "
        "nhc_relax_lat_when_gnss="
        f"{config.filter.enable_nhc_relax_lateral_when_gnss_available}, "
        "nhc_relax_lat_scale="
        f"{config.filter.nhc_lateral_noise_scale_when_gnss_available:.1f}"
    )


def save_window_plot(
    history,
    *,
    center_time_s: float,
    half_window_s: float,
    title_prefix: str,
    file_prefix: str,
    output_dir: Path,
) -> None:
    start_time_s = max(0.0, center_time_s - half_window_s)
    end_time_s = center_time_s + half_window_s

    print(
        f"[window] 构建窗口数据: center={center_time_s:.1f}s, "
        f"range=[{start_time_s:.1f}, {end_time_s:.1f}]",
        flush=True,
    )
    window_df = history_to_dataframe(
        history,
        start_time_s=start_time_s,
        end_time_s=end_time_s,
    )

    figure = plot_window_panels(
        window_df,
        start_time_s=start_time_s,
        end_time_s=end_time_s,
        title_prefix=title_prefix,
    )

    output_path = output_dir / f"{file_prefix}_{start_time_s:.1f}_{end_time_s:.1f}.png"
    figure.savefig(output_path, dpi=150)
    print(f"[window] 已保存: {output_path}", flush=True)


def main() -> None:
    output_tag = os.environ.get("INS_FUSION_OUTPUT_TAG", "").strip()
    output_dir_name = "focus_debug" if not output_tag else f"focus_debug_{output_tag}"
    output_dir = PROJECT_ROOT / "artifacts" / output_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)

    config = _build_replay_config()

    total_start = time.perf_counter()

    print(f"[config] {_describe_replay_config(config)}", flush=True)

    print("[1/3] 开始回放原始日志...", flush=True)
    history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config)
    print(
        f"[1/3] 回放完成，steps={len(history.steps)}, "
        f"elapsed={time.perf_counter() - total_start:.1f} s",
        flush=True,
    )

    print("[2/3] 开始生成摘要...", flush=True)
    summary = summarize_history(
        history,
        show_progress=True,
        progress_every_rows=100_000,
        top_k=5,
    )
    report_text = format_summary_report(summary)
    report_path = output_dir / "summary.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text, flush=True)
    print(f"[2/3] 摘要已保存: {report_path}", flush=True)

    print("[3/3] 开始生成局部异常窗口图...", flush=True)

    if summary["gnss_pos_top_nis"]:
        top_gnss = summary["gnss_pos_top_nis"][0]
        save_window_plot(
            history,
            center_time_s=top_gnss.time_s,
            half_window_s=15.0,
            title_prefix="Top GNSS 位置 NIS 窗口",
            file_prefix="top_gnss_pos_nis",
            output_dir=output_dir,
        )

    if summary["gnss_reacquire_events"]:
        first_reacquire = summary["gnss_reacquire_events"][0]
        save_window_plot(
            history,
            center_time_s=first_reacquire.time_s,
            half_window_s=18.0,
            title_prefix="GNSS 重捕获窗口",
            file_prefix="gnss_reacquire",
            output_dir=output_dir,
        )

    if summary["gnss_vel_top_nis"]:
        top_gnss_vel = summary["gnss_vel_top_nis"][0]
        save_window_plot(
            history,
            center_time_s=top_gnss_vel.time_s,
            half_window_s=12.0,
            title_prefix="Top GNSS 速度 NIS 窗口",
            file_prefix="top_gnss_vel_nis",
            output_dir=output_dir,
        )

    if summary["nhc_top_nis"]:
        top_nhc = summary["nhc_top_nis"][0]
        save_window_plot(
            history,
            center_time_s=top_nhc.time_s,
            half_window_s=12.0,
            title_prefix="Top NHC NIS 窗口",
            file_prefix="top_nhc_nis",
            output_dir=output_dir,
        )

    if summary["wheel_top_nis"]:
        top_wheel = summary["wheel_top_nis"][0]
        save_window_plot(
            history,
            center_time_s=top_wheel.time_s,
            half_window_s=12.0,
            title_prefix="Top wheel NIS 窗口",
            file_prefix="top_wheel_nis",
            output_dir=output_dir,
        )

    if summary["static_tilt_top_nis"]:
        top_static_tilt = summary["static_tilt_top_nis"][0]
        save_window_plot(
            history,
            center_time_s=top_static_tilt.time_s,
            half_window_s=12.0,
            title_prefix="Top static tilt NIS 窗口",
            file_prefix="top_static_tilt_nis",
            output_dir=output_dir,
        )

    print("[3/3] 开始查找姿态异常窗口...", flush=True)
    full_df = history_to_dataframe(history)
    attitude_windows = find_attitude_anomaly_windows(
        full_df,
        roll_deg_threshold=_env_float("INS_FUSION_ATTITUDE_ROLL_THRESHOLD_DEG", 45.0),
        pitch_deg_threshold=_env_float("INS_FUSION_ATTITUDE_PITCH_THRESHOLD_DEG", 20.0),
        min_duration_s=0.5,
        top_k=3,
    )
    if attitude_windows:
        for index, window in enumerate(attitude_windows, start=1):
            print(
                f"[attitude] #{index}: "
                f"[{window.start_time_s:.1f}, {window.end_time_s:.1f}] s, "
                f"dur={window.duration_s:.1f}s, "
                f"max|roll|={window.max_abs_roll_deg:.1f} deg, "
                f"max|pitch|={window.max_abs_pitch_deg:.1f} deg, "
                f"tilt_candidate_count={window.tilt_candidate_count}, "
                f"tilt_applied_count={window.tilt_applied_count}",
                flush=True,
            )
        top_attitude = attitude_windows[0]
        save_window_plot(
            history,
            center_time_s=0.5 * (top_attitude.start_time_s + top_attitude.end_time_s),
            half_window_s=max(8.0, 0.5 * top_attitude.duration_s + 4.0),
            title_prefix="姿态异常窗口",
            file_prefix="top_attitude_anomaly",
            output_dir=output_dir,
        )

    print(
        f"[done] Focus debug 完成，总耗时={time.perf_counter() - total_start:.1f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
