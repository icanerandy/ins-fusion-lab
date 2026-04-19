"""导出真实日志上的 device->GNSS antenna x/y 在线状态估计结果并画图。"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE_DIR = PROJECT_ROOT / ".mpl-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import ins_fusion_cpp as cpp
from ins_fusion.analysis import _configure_matplotlib_fonts, _prepare_matplotlib_cache_dir
from ins_fusion.stable_replay_config import (
    build_stable_realtime_fusion_config,
    describe_replay_config,
)


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="导出真实日志上的 device->GNSS antenna x/y 在线状态估计结果"
    )
    parser.add_argument("--wheel-log", type=Path, default=WHEEL_SPEED_LOG)
    parser.add_argument("--imu-log", type=Path, default=IMU_LOG)
    parser.add_argument("--gnss-log", type=Path, default=GNSS_JSON_LOG)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-tag", type=str, default="")
    parser.add_argument(
        "--tail-window-s",
        type=float,
        default=120.0,
        help="用于判断尾段是否稳定的时间窗长度，默认 120 s",
    )
    parser.add_argument(
        "--init-antenna-x-m",
        type=float,
        default=0.0,
        help="device->GNSS antenna x 初值，默认 0 m",
    )
    parser.add_argument(
        "--init-antenna-y-m",
        type=float,
        default=0.0,
        help="device->GNSS antenna y 初值，默认 0 m",
    )
    parser.add_argument(
        "--antenna-z-m",
        type=float,
        default=0.0,
        help="device->GNSS antenna z 固定值，默认 0 m",
    )
    return parser.parse_args()


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        directory_name = "antenna_xy_state_analysis"
        if args.output_tag.strip():
            directory_name += f"_{args.output_tag.strip()}"
        output_dir = PROJECT_ROOT / "artifacts" / directory_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _build_output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "full_csv": output_dir / "antenna_xy_state_full.csv",
        "summary": output_dir / "summary.txt",
        "state_plot": output_dir / "antenna_xy_state.png",
        "observability_plot": output_dir / "antenna_xy_observability.png",
        "velocity_plot": output_dir / "antenna_xy_gnss_velocity.png",
    }


def _output_to_row(
    output,
    *,
    event_index: int,
    base_timestamp_ms: int,
    observable_yaw_rate_threshold_radps: float,
) -> dict[str, object]:
    position_innovation_norm_m = (
        output.debug.gnss_position.innovation.x ** 2 +
        output.debug.gnss_position.innovation.y ** 2 +
        output.debug.gnss_position.innovation.z ** 2
    ) ** 0.5
    antenna_x_dx = float(output.debug.gnss_velocity.correction_dx[19])
    antenna_y_dx = float(output.debug.gnss_velocity.correction_dx[20])
    position_antenna_x_dx = float(output.debug.gnss_position.correction_dx[19])
    position_antenna_y_dx = float(output.debug.gnss_position.correction_dx[20])
    innovation_norm_mps = (
        output.debug.gnss_velocity.innovation.x ** 2 +
        output.debug.gnss_velocity.innovation.y ** 2 +
        output.debug.gnss_velocity.innovation.z ** 2
    ) ** 0.5
    measured_speed_xy_mps = (
        output.debug.gnss_velocity.measured.x ** 2 +
        output.debug.gnss_velocity.measured.y ** 2
    ) ** 0.5
    predicted_speed_xy_mps = (
        output.debug.gnss_velocity.predicted.x ** 2 +
        output.debug.gnss_velocity.predicted.y ** 2
    ) ** 0.5
    innovation_speed_xy_mps = (
        output.debug.gnss_velocity.innovation.x ** 2 +
        output.debug.gnss_velocity.innovation.y ** 2
    ) ** 0.5
    yaw_rate_radps = output.debug.motion_context.yaw_rate_radps
    return {
        "event_index": event_index,
        "timestamp_ms": output.solution.timestamp_ms,
        "time_s": (output.solution.timestamp_ms - base_timestamp_ms) * 1e-3,
        "input_kind": output.input_kind.name,
        "yaw_rad": output.solution.yaw_rad,
        "device_to_gnss_antenna_x_state_m": output.mode.device_to_gnss_antenna_x_state_m,
        "device_to_gnss_antenna_y_state_m": output.mode.device_to_gnss_antenna_y_state_m,
        "device_to_gnss_antenna_x_state_std_m": output.mode.device_to_gnss_antenna_x_state_std_m,
        "device_to_gnss_antenna_y_state_std_m": output.mode.device_to_gnss_antenna_y_state_std_m,
        "gnss_position_applied": output.flags.gnss_position_applied,
        "gnss_velocity_applied": output.flags.gnss_velocity_applied,
        "measurement_rejected": output.flags.measurement_rejected,
        "gnss_pos_attempted": output.debug.gnss_position.attempted,
        "gnss_pos_accepted": output.debug.gnss_position.accepted,
        "gnss_pos_nis": output.debug.gnss_position.nis,
        "gnss_pos_gate": output.debug.gnss_position.gate,
        "gnss_pos_measured_n": output.debug.gnss_position.measured.x,
        "gnss_pos_measured_e": output.debug.gnss_position.measured.y,
        "gnss_pos_predicted_n": output.debug.gnss_position.predicted.x,
        "gnss_pos_predicted_e": output.debug.gnss_position.predicted.y,
        "gnss_pos_innovation_n": output.debug.gnss_position.innovation.x,
        "gnss_pos_innovation_e": output.debug.gnss_position.innovation.y,
        "gnss_pos_innovation_norm": position_innovation_norm_m,
        "gnss_pos_antenna_x_dx": position_antenna_x_dx,
        "gnss_pos_antenna_y_dx": position_antenna_y_dx,
        "gnss_pos_directly_drove_antenna_xy": (
            abs(position_antenna_x_dx) > 1e-9 or abs(position_antenna_y_dx) > 1e-9
        ),
        "gnss_vel_attempted": output.debug.gnss_velocity.attempted,
        "gnss_vel_accepted": output.debug.gnss_velocity.accepted,
        "gnss_vel_nis": output.debug.gnss_velocity.nis,
        "gnss_vel_gate": output.debug.gnss_velocity.gate,
        "gnss_vel_measured_n": output.debug.gnss_velocity.measured.x,
        "gnss_vel_measured_e": output.debug.gnss_velocity.measured.y,
        "gnss_vel_predicted_n": output.debug.gnss_velocity.predicted.x,
        "gnss_vel_predicted_e": output.debug.gnss_velocity.predicted.y,
        "gnss_vel_innovation_n": output.debug.gnss_velocity.innovation.x,
        "gnss_vel_innovation_e": output.debug.gnss_velocity.innovation.y,
        "gnss_vel_innovation_norm": innovation_norm_mps,
        "gnss_vel_antenna_x_dx": antenna_x_dx,
        "gnss_vel_antenna_y_dx": antenna_y_dx,
        "gnss_vel_directly_drove_antenna_xy": (
            abs(antenna_x_dx) > 1e-9 or abs(antenna_y_dx) > 1e-9
        ),
        "gnss_vel_measured_speed_xy_mps": measured_speed_xy_mps,
        "gnss_vel_predicted_speed_xy_mps": predicted_speed_xy_mps,
        "gnss_vel_innovation_speed_xy_mps": innovation_speed_xy_mps,
        "yaw_rate_radps": yaw_rate_radps,
        "abs_yaw_rate_radps": abs(yaw_rate_radps),
        "lateral_accel_mps2": output.debug.motion_context.lateral_accel_mps2,
        "observable_yaw_rate_threshold_radps": observable_yaw_rate_threshold_radps,
        "wheel_applied": output.flags.wheel_applied,
        "nhc_applied": output.flags.nhc_applied,
        "note": output.note,
    }


def _tail_window(df: pd.DataFrame, tail_window_s: float) -> pd.DataFrame:
    if df.empty:
        return df
    end_time_s = float(df["time_s"].iloc[-1])
    start_time_s = max(0.0, end_time_s - tail_window_s)
    tail_df = df[df["time_s"] >= start_time_s].copy()
    if tail_df.empty:
        return df.tail(min(len(df), 1)).copy()
    return tail_df


def _describe_series(series: pd.Series, prefix: str) -> list[str]:
    if series.empty:
        return [
            f"- {prefix}_mean: nan",
            f"- {prefix}_std: nan",
            f"- {prefix}_abs_max: nan",
            f"- {prefix}_final: nan",
            f"- {prefix}_range: nan",
        ]
    return [
        f"- {prefix}_mean: {series.mean():.4f}",
        f"- {prefix}_std: {series.std():.4f}",
        f"- {prefix}_abs_max: {series.abs().max():.4f}",
        f"- {prefix}_final: {series.iloc[-1]:.4f}",
        f"- {prefix}_range: {(series.max() - series.min()):.4f}",
    ]


def _plot_state(df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    axes[0].plot(
        df["time_s"],
        df["device_to_gnss_antenna_x_state_m"],
        color="#1f77b4",
        linewidth=1.2,
        label="antenna x state [m]",
    )
    axes[0].fill_between(
        df["time_s"],
        df["device_to_gnss_antenna_x_state_m"] - df["device_to_gnss_antenna_x_state_std_m"],
        df["device_to_gnss_antenna_x_state_m"] + df["device_to_gnss_antenna_x_state_std_m"],
        color="#1f77b4",
        alpha=0.14,
        label="x ±1σ",
    )
    axes[0].set_title("device->GNSS antenna x 在线状态")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("x [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        df["time_s"],
        df["device_to_gnss_antenna_y_state_m"],
        color="#d62728",
        linewidth=1.2,
        label="antenna y state [m]",
    )
    axes[1].fill_between(
        df["time_s"],
        df["device_to_gnss_antenna_y_state_m"] - df["device_to_gnss_antenna_y_state_std_m"],
        df["device_to_gnss_antenna_y_state_m"] + df["device_to_gnss_antenna_y_state_std_m"],
        color="#d62728",
        alpha=0.14,
        label="y ±1σ",
    )
    axes[1].set_title("device->GNSS antenna y 在线状态")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("y [m]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(output_path, dpi=150)


def _plot_observability(df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    axes[0].plot(
        df["time_s"],
        df["abs_yaw_rate_radps"],
        color="#9467bd",
        label="|yaw rate| [rad/s]",
    )
    axes[0].plot(
        df["time_s"],
        df["lateral_accel_mps2"].abs(),
        color="#2ca02c",
        label="|lateral accel| [m/s^2]",
    )
    axes[0].set_title("antenna x/y 可观测激励")
    axes[0].set_xlabel("Time [s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        df["time_s"],
        df["gnss_vel_directly_drove_antenna_xy"].astype(float),
        label="gnss_vel_directly_drove_antenna_xy",
    )
    axes[1].plot(df["time_s"], df["gnss_vel_attempted"].astype(float), label="gnss_vel_attempted")
    axes[1].plot(df["time_s"], df["gnss_vel_accepted"].astype(float), label="gnss_vel_accepted")
    axes[1].plot(
        df["time_s"],
        df["measurement_rejected"].astype(float),
        label="measurement_rejected",
    )
    axes[1].set_title("相关门控 / 接入状态")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylim(-0.1, 1.2)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(output_path, dpi=150)


def _plot_velocity(df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    gnss_df = df[df["gnss_vel_attempted"] > 0].copy()

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    axes[0].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_measured_speed_xy_mps"],
        color="#1f77b4",
        linewidth=1.2,
        label="measured speed_xy",
    )
    axes[0].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_predicted_speed_xy_mps"],
        color="#d62728",
        linewidth=1.1,
        label="predicted speed_xy",
    )
    axes[0].set_title("GNSS velocity speed_xy 对比")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("m/s")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_nis"],
        color="#9467bd",
        linewidth=1.1,
        label="gnss_vel_nis",
    )
    axes[1].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_gate"],
        color="#7f7f7f",
        linewidth=1.0,
        linestyle="--",
        label="gnss_vel_gate",
    )
    axes[1].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_innovation_norm"],
        color="#2ca02c",
        linewidth=1.0,
        label="innovation_norm [m/s]",
    )
    axes[1].set_title("GNSS velocity 一致性")
    axes[1].set_xlabel("Time [s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(output_path, dpi=150)


def _build_replay_config_for_description(
    realtime_config: cpp.RealtimeFusionConfig,
) -> cpp.ReplayRunnerConfig:
    replay_config = cpp.ReplayRunnerConfig()
    replay_config.filter = realtime_config.filter
    replay_config.enable_gnss_position_update = realtime_config.enable_gnss_position_update
    replay_config.enable_wheel_speed_update = realtime_config.enable_wheel_speed_update
    replay_config.enable_nhc = realtime_config.enable_nhc
    replay_config.enable_static_constraint = realtime_config.enable_static_constraint
    return replay_config


def main() -> None:
    total_start = time.perf_counter()
    args = _parse_args()
    output_dir = _resolve_output_dir(args)
    output_paths = _build_output_paths(output_dir)

    config = build_stable_realtime_fusion_config()
    config.filter.enable_yaw_mount_residual_state = True
    config.filter.enable_vehicle_reference_lever_arm_xy_state = True
    config.filter.enable_device_to_gnss_antenna_xy_state = True
    config.filter.enable_gnss_position_vehicle_reference_measurement = False
    config.filter.enable_gnss_velocity_vehicle_reference_measurement = False
    config.filter.enable_gnss_position_external_antenna_measurement = True
    config.filter.enable_gnss_velocity_external_antenna_measurement = True
    config.filter.device_to_gnss_antenna_x_m = args.init_antenna_x_m
    config.filter.device_to_gnss_antenna_y_m = args.init_antenna_y_m
    config.filter.device_to_gnss_antenna_z_m = args.antenna_z_m

    replay_config = _build_replay_config_for_description(config)
    observable_yaw_rate_threshold_radps = (
        config.filter.device_to_gnss_antenna_xy_state_min_observable_yaw_rate_radps
    )

    print(f"[config] {describe_replay_config(replay_config)}", flush=True)
    print("[1/3] 在线逐条处理事件...", flush=True)
    history = cpp.run_realtime_fusion_log_files(
        str(args.wheel_log),
        str(args.imu_log),
        str(args.gnss_log),
        config,
        True,
        50_000,
    )

    base_timestamp_ms = (
        history.outputs[0].solution.timestamp_ms if history.outputs else 0
    )
    rows: list[dict[str, object]] = []
    for event_index, output in enumerate(history.outputs):
        rows.append(
            _output_to_row(
                output,
                event_index=event_index,
                base_timestamp_ms=base_timestamp_ms,
                observable_yaw_rate_threshold_radps=observable_yaw_rate_threshold_radps,
            )
        )

    print("[2/3] 导出 CSV ...", flush=True)
    full_df = pd.DataFrame(rows)
    full_df.to_csv(output_paths["full_csv"], index=False)

    tail_df = _tail_window(full_df, args.tail_window_s)
    gnss_df = full_df[full_df["gnss_vel_attempted"] > 0].copy()
    direct_drive_df = gnss_df[gnss_df["gnss_vel_directly_drove_antenna_xy"]].copy()
    accepted_df = gnss_df[gnss_df["gnss_vel_accepted"] > 0].copy()
    direct_drive_accepted_df = direct_drive_df[direct_drive_df["gnss_vel_accepted"] > 0].copy()
    pos_drive_df = full_df[full_df["gnss_pos_directly_drove_antenna_xy"]].copy()

    summary_lines = [
        "=== antenna x/y 在线状态导出 ===",
        "",
        "=== 这份结果在看什么（大白话） ===",
        "- 这两个状态表示：设备点(IMU点)到 GNSS 天线点在车体前后 / 左右方向差了多少。",
        "- 如果它们是稳定在收敛，说明 GNSS velocity 在转弯时，确实能看见“天线和设备不在同一个点”这件事。",
        "- 如果它们乱跳、频繁撞限，通常不是几何真在变，而是模型还不够干净，状态在替别的误差背锅。",
        "",
        "=== 配置摘要 ===",
        f"- config: {describe_replay_config(replay_config)}",
        f"- init_device_to_gnss_antenna_m: ({args.init_antenna_x_m:.3f}, {args.init_antenna_y_m:.3f}, {args.antenna_z_m:.3f})",
        f"- observable_yaw_rate_threshold_radps: {observable_yaw_rate_threshold_radps:.4f}",
        f"- full_csv: {output_paths['full_csv']}",
        f"- state_plot: {output_paths['state_plot']}",
        f"- observability_plot: {output_paths['observability_plot']}",
        f"- velocity_plot: {output_paths['velocity_plot']}",
        "",
        "=== 全量统计 ===",
        f"- event_count: {len(full_df)}",
        f"- gnss_vel_attempted_count: {int(gnss_df['gnss_vel_attempted'].sum())}",
        f"- gnss_vel_accepted_count: {int(gnss_df['gnss_vel_accepted'].sum())}",
        f"- gnss_pos_direct_drive_count: {len(pos_drive_df)}",
        f"- gnss_vel_direct_drive_count: {len(direct_drive_df)}",
        f"- gnss_vel_direct_drive_and_accepted_count: {len(direct_drive_accepted_df)}",
        f"- measurement_rejected_count: {int(full_df['measurement_rejected'].sum())}",
    ]
    summary_lines.extend(
        _describe_series(full_df["device_to_gnss_antenna_x_state_m"], "antenna_x_state_m")
    )
    summary_lines.extend(
        _describe_series(full_df["device_to_gnss_antenna_y_state_m"], "antenna_y_state_m")
    )
    summary_lines.extend(
        _describe_series(
            full_df["device_to_gnss_antenna_x_state_std_m"],
            "antenna_x_state_std_m",
        )
    )
    summary_lines.extend(
        _describe_series(
            full_df["device_to_gnss_antenna_y_state_std_m"],
            "antenna_y_state_std_m",
        )
    )

    summary_lines.extend(
        [
            "",
            f"=== 尾段统计（最后 {args.tail_window_s:.0f} s） ===",
        ]
    )
    summary_lines.extend(
        _describe_series(tail_df["device_to_gnss_antenna_x_state_m"], "tail_antenna_x_state_m")
    )
    summary_lines.extend(
        _describe_series(tail_df["device_to_gnss_antenna_y_state_m"], "tail_antenna_y_state_m")
    )

    if not gnss_df.empty:
        summary_lines.extend(
            [
                "",
                "=== GNSS velocity 一致性统计 ===",
                f"- gnss_vel_nis_mean: {gnss_df['gnss_vel_nis'].mean():.4f}",
                f"- gnss_vel_nis_p90: {gnss_df['gnss_vel_nis'].quantile(0.9):.4f}",
                f"- gnss_vel_innovation_norm_mean_mps: {gnss_df['gnss_vel_innovation_norm'].mean():.4f}",
                f"- gnss_vel_innovation_norm_p90_mps: {gnss_df['gnss_vel_innovation_norm'].quantile(0.9):.4f}",
            ]
        )
    if not pos_drive_df.empty:
        summary_lines.extend(
            [
                "",
                "=== GNSS position 正门接入的 antenna 样本 ===",
                f"- direct_position_abs_dx_x_max_m: {pos_drive_df['gnss_pos_antenna_x_dx'].abs().max():.4f}",
                f"- direct_position_abs_dx_y_max_m: {pos_drive_df['gnss_pos_antenna_y_dx'].abs().max():.4f}",
                f"- direct_position_abs_dx_x_mean_m: {pos_drive_df['gnss_pos_antenna_x_dx'].abs().mean():.4f}",
                f"- direct_position_abs_dx_y_mean_m: {pos_drive_df['gnss_pos_antenna_y_dx'].abs().mean():.4f}",
            ]
        )
    if not direct_drive_df.empty:
        summary_lines.extend(
            [
                "",
                "=== 仅看 GNSS velocity 直接推动 antenna x/y 的样本 ===",
                f"- direct_drive_gnss_vel_nis_mean: {direct_drive_df['gnss_vel_nis'].mean():.4f}",
                f"- direct_drive_gnss_vel_nis_p90: {direct_drive_df['gnss_vel_nis'].quantile(0.9):.4f}",
                f"- direct_drive_innovation_norm_mean_mps: {direct_drive_df['gnss_vel_innovation_norm'].mean():.4f}",
                f"- direct_drive_innovation_norm_p90_mps: {direct_drive_df['gnss_vel_innovation_norm'].quantile(0.9):.4f}",
                f"- direct_drive_abs_dx_x_max_m: {direct_drive_df['gnss_vel_antenna_x_dx'].abs().max():.4f}",
                f"- direct_drive_abs_dx_y_max_m: {direct_drive_df['gnss_vel_antenna_y_dx'].abs().max():.4f}",
            ]
        )
    if not direct_drive_accepted_df.empty:
        summary_lines.extend(
            [
                "",
                "=== GNSS velocity 正门接入的 antenna 样本 ===",
                f"- direct_drive_accepted_antenna_x_mean_m: {direct_drive_accepted_df['device_to_gnss_antenna_x_state_m'].mean():.4f}",
                f"- direct_drive_accepted_antenna_y_mean_m: {direct_drive_accepted_df['device_to_gnss_antenna_y_state_m'].mean():.4f}",
                f"- direct_drive_accepted_abs_dx_x_mean_m: {direct_drive_accepted_df['gnss_vel_antenna_x_dx'].abs().mean():.4f}",
                f"- direct_drive_accepted_abs_dx_y_mean_m: {direct_drive_accepted_df['gnss_vel_antenna_y_dx'].abs().mean():.4f}",
            ]
        )

    summary_lines.append("")
    summary_lines.append(f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}")
    output_paths["summary"].write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("[3/3] 画图 ...", flush=True)
    _plot_state(full_df, output_paths["state_plot"])
    _plot_observability(full_df, output_paths["observability_plot"])
    _plot_velocity(full_df, output_paths["velocity_plot"])

    print(output_paths["summary"].read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
