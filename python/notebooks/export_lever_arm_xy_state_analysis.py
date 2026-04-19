"""导出真实日志上的 lever-arm x/y 在线状态估计结果并画图。"""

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
        description="导出真实日志上的 lever-arm x/y 在线状态估计结果"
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
    return parser.parse_args()


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        directory_name = "lever_arm_xy_state_analysis"
        if args.output_tag.strip():
            directory_name += f"_{args.output_tag.strip()}"
        output_dir = PROJECT_ROOT / "artifacts" / directory_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _build_output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "full_csv": output_dir / "lever_arm_xy_state_full.csv",
        "summary": output_dir / "summary.txt",
        "state_plot": output_dir / "lever_arm_xy_state.png",
        "observability_plot": output_dir / "lever_arm_xy_observability.png",
    }


def _output_to_row(output, *, event_index: int, base_timestamp_ms: int) -> dict[str, object]:
    return {
        "event_index": event_index,
        "timestamp_ms": output.solution.timestamp_ms,
        "time_s": (output.solution.timestamp_ms - base_timestamp_ms) * 1e-3,
        "input_kind": output.input_kind.name,
        "lever_arm_x_state_m": output.mode.lever_arm_x_state_m,
        "lever_arm_y_state_m": output.mode.lever_arm_y_state_m,
        "lever_arm_x_state_std_m": output.mode.lever_arm_x_state_std_m,
        "lever_arm_y_state_std_m": output.mode.lever_arm_y_state_std_m,
        "yaw_rate_radps": output.debug.motion_context.yaw_rate_radps,
        "lateral_accel_mps2": output.debug.motion_context.lateral_accel_mps2,
        "high_dynamic_turn": output.debug.motion_context.high_dynamic_turn,
        "allow_nhc": output.mode.allow_nhc,
        "nhc_applied": output.flags.nhc_applied,
        "wheel_applied": output.flags.wheel_applied,
        "gnss_position_applied": output.flags.gnss_position_applied,
        "current_forward_speed_mps": output.debug.current_forward_speed_mps,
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
        df["lever_arm_x_state_m"],
        color="#1f77b4",
        linewidth=1.2,
        label="lever-arm x state [m]",
    )
    axes[0].fill_between(
        df["time_s"],
        df["lever_arm_x_state_m"] - df["lever_arm_x_state_std_m"],
        df["lever_arm_x_state_m"] + df["lever_arm_x_state_std_m"],
        color="#1f77b4",
        alpha=0.14,
        label="x ±1σ",
    )
    axes[0].set_title("lever-arm x 在线状态")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("x [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        df["time_s"],
        df["lever_arm_y_state_m"],
        color="#d62728",
        linewidth=1.2,
        label="lever-arm y state [m]",
    )
    axes[1].fill_between(
        df["time_s"],
        df["lever_arm_y_state_m"] - df["lever_arm_y_state_std_m"],
        df["lever_arm_y_state_m"] + df["lever_arm_y_state_std_m"],
        color="#d62728",
        alpha=0.14,
        label="y ±1σ",
    )
    axes[1].set_title("lever-arm y 在线状态")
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
        df["yaw_rate_radps"].abs(),
        color="#9467bd",
        label="|yaw rate| [rad/s]",
    )
    axes[0].plot(
        df["time_s"],
        df["lateral_accel_mps2"].abs(),
        color="#2ca02c",
        label="|lateral accel| [m/s^2]",
    )
    axes[0].set_title("lever-arm 可观测激励")
    axes[0].set_xlabel("Time [s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(df["time_s"], df["allow_nhc"].astype(float), label="allow_nhc")
    axes[1].plot(df["time_s"], df["nhc_applied"].astype(float), label="nhc_applied")
    axes[1].plot(df["time_s"], df["wheel_applied"].astype(float), label="wheel_applied")
    axes[1].plot(
        df["time_s"],
        df["high_dynamic_turn"].astype(float),
        label="high_dynamic_turn",
    )
    axes[1].set_title("相关更新/门控状态")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylim(-0.1, 1.2)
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
    config.filter.enable_vehicle_reference_lever_arm_xy_state = True
    replay_config = _build_replay_config_for_description(config)

    print(f"[config] {describe_replay_config(replay_config)}", flush=True)
    print("[1/3] 在线逐条处理事件...", flush=True)
    history = cpp.run_realtime_fusion_log_files(
        str(args.wheel_log),
        str(args.imu_log),
        str(args.gnss_log),
        config,
        True,
        50000,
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
            )
        )

    print("[2/3] 导出 CSV ...", flush=True)
    full_df = pd.DataFrame(rows)
    full_df.to_csv(output_paths["full_csv"], index=False)

    print("[3/3] 生成图和摘要 ...", flush=True)
    _plot_state(full_df, output_paths["state_plot"])
    _plot_observability(full_df, output_paths["observability_plot"])

    tail_df = _tail_window(full_df, args.tail_window_s)
    observable_count = int(
        (full_df["yaw_rate_radps"].abs() >=
         config.filter.vehicle_reference_lever_arm_xy_state_min_observable_yaw_rate_radps).sum()
    )
    stable_x = (
        not tail_df.empty and
        float(tail_df["lever_arm_x_state_m"].std()) < 0.05
    )
    stable_y = (
        not tail_df.empty and
        float(tail_df["lever_arm_y_state_m"].std()) < 0.05
    )

    summary_lines = [
        "=== lever-arm x/y 在线状态估计摘要 ===",
        f"- config: {describe_replay_config(replay_config)}",
        f"- wheel_log: {args.wheel_log}",
        f"- imu_log: {args.imu_log}",
        f"- gnss_log: {args.gnss_log}",
        f"- output_dir: {output_dir}",
        f"- output_count: {len(full_df)}",
        f"- tail_window_s: {args.tail_window_s:.1f}",
        (
            "- min_observable_yaw_rate_radps: "
            f"{config.filter.vehicle_reference_lever_arm_xy_state_min_observable_yaw_rate_radps:.3f}"
        ),
        f"- observable_event_count: {observable_count}",
        f"- nhc_applied_count: {int(full_df['nhc_applied'].sum())}",
        f"- wheel_applied_count: {int(full_df['wheel_applied'].sum())}",
        f"- stable_x_tail_std_lt_0p05m: {stable_x}",
        f"- stable_y_tail_std_lt_0p05m: {stable_y}",
        * _describe_series(full_df["lever_arm_x_state_m"], "x_full"),
        * _describe_series(full_df["lever_arm_y_state_m"], "y_full"),
        * _describe_series(tail_df["lever_arm_x_state_m"], "x_tail"),
        * _describe_series(tail_df["lever_arm_y_state_m"], "y_tail"),
        (
            f"- x_tail_std_mean_sigma_m: {tail_df['lever_arm_x_state_std_m'].mean():.4f}"
            if not tail_df.empty else "- x_tail_std_mean_sigma_m: nan"
        ),
        (
            f"- y_tail_std_mean_sigma_m: {tail_df['lever_arm_y_state_std_m'].mean():.4f}"
            if not tail_df.empty else "- y_tail_std_mean_sigma_m: nan"
        ),
        f"- full_csv: {output_paths['full_csv']}",
        f"- state_plot: {output_paths['state_plot']}",
        f"- observability_plot: {output_paths['observability_plot']}",
        f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}",
    ]
    summary_text = "\n".join(summary_lines) + "\n"
    output_paths["summary"].write_text(summary_text, encoding="utf-8")
    print(summary_text, flush=True)


if __name__ == "__main__":
    main()
