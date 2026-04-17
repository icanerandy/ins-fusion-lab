"""导出当前稳定主线的一整套结果包。

目标：
1. 一次回放，统一产出轨迹 CSV、lat/lon、摘要和基础图
2. 不再把导出能力分散在多个脚本里
3. 输出尽量面向“结果交付 + 本地排查”两种用途
"""

from __future__ import annotations

import argparse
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

import ins_fusion_cpp as cpp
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

EARTH_RADIUS_M = 6378137.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="导出当前稳定主线的一整套回放结果包"
    )
    parser.add_argument(
        "--wheel-log",
        type=Path,
        default=WHEEL_SPEED_LOG,
        help="wheel speed 日志路径",
    )
    parser.add_argument(
        "--imu-log",
        type=Path,
        default=IMU_LOG,
        help="IMU 日志路径",
    )
    parser.add_argument(
        "--gnss-log",
        type=Path,
        default=GNSS_JSON_LOG,
        help="GNSS JSON 日志路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="导出目录；默认输出到 artifacts/replay_bundle_export",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default="",
        help="给导出目录附加 tag，例如 demo 会输出到 replay_bundle_export_demo",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="只导出 CSV 和摘要，不生成 PNG 图",
    )
    return parser.parse_args()


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        directory_name = "replay_bundle_export"
        if args.output_tag.strip():
            directory_name += f"_{args.output_tag.strip()}"
        output_dir = PROJECT_ROOT / "artifacts" / directory_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _build_output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "summary": output_dir / "summary.txt",
        "fused_dedup_csv": output_dir / "fused_replay_dedup.csv",
        "fused_latlon_csv": output_dir / "fused_latlon.csv",
        "fused_latlon_txt": output_dir / "fused_latlon.txt",
        "trajectory_plot": output_dir / "trajectory_overview.png",
        "heading_speed_plot": output_dir / "heading_speed_overview.png",
        "innovation_plot": output_dir / "innovation_overview.png",
        "mode_policy_plot": output_dir / "mode_policy_overview.png",
    }


def _find_reference_fix(dataset: cpp.ReplayDataset):
    for fix in dataset.gnss_fixes:
        if fix.useful:
            return fix
    raise RuntimeError("找不到 useful=true 的 GNSS 参考点，无法反算经纬度")


def _ned_to_latlon(
    north_m: float,
    east_m: float,
    *,
    ref_lat_deg: float,
    ref_lon_deg: float,
) -> tuple[float, float]:
    ref_lat_rad = math.radians(ref_lat_deg)
    lat_deg = ref_lat_deg + math.degrees(north_m / EARTH_RADIUS_M)
    lon_deg = ref_lon_deg + math.degrees(east_m / (EARTH_RADIUS_M * math.cos(ref_lat_rad)))
    return lat_deg, lon_deg


def _build_dedup_dataframe(history) -> pd.DataFrame:
    dataframe = history_to_dataframe(
        history,
        show_progress=True,
        progress_every_rows=100_000,
    )
    dedup_df = (
        dataframe
        .sort_values(["timestamp_ms", "event_index"])
        .drop_duplicates(subset=["timestamp_ms"], keep="last")
        .reset_index(drop=True)
    )
    return dedup_df


def _append_latlon_columns(
    dataframe: pd.DataFrame,
    *,
    ref_lat_deg: float,
    ref_lon_deg: float,
) -> pd.DataFrame:
    lat_lon = dataframe.apply(
        lambda row: _ned_to_latlon(
            row["p_n"],
            row["p_e"],
            ref_lat_deg=ref_lat_deg,
            ref_lon_deg=ref_lon_deg,
        ),
        axis=1,
        result_type="expand",
    )
    lat_lon.columns = ["lat_deg", "lon_deg"]
    return pd.concat([dataframe.copy(), lat_lon], axis=1)


def _export_latlon_text(dataframe: pd.DataFrame, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as output_file:
        for row in dataframe.itertuples(index=False):
            output_file.write(f"{row.lat_deg:.9f},{row.lon_deg:.9f}\n")


def _plot_trajectory_overview(
    fused_df: pd.DataFrame,
    dataset: cpp.ReplayDataset,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    useful_gnss = [
        measurement for measurement in dataset.local_gnss_measurements
        if measurement.useful and measurement.has_position
    ]

    accepted_gnss = fused_df[fused_df["gnss_pos_accepted"]]
    rejected_gnss = fused_df[
        fused_df["gnss_pos_attempted"] & (~fused_df["gnss_pos_accepted"])
    ]

    figure, axis = plt.subplots(figsize=(10, 8), constrained_layout=True)
    axis.plot(
        fused_df["p_e"],
        fused_df["p_n"],
        color="#1f77b4",
        linewidth=1.4,
        label="fused track",
    )
    axis.plot(
        [item.position_ned_m.y for item in useful_gnss],
        [item.position_ned_m.x for item in useful_gnss],
        color="#bdbdbd",
        linewidth=1.0,
        alpha=0.85,
        label="useful GNSS",
    )
    if not accepted_gnss.empty:
        axis.scatter(
            accepted_gnss["gnss_pos_measured_e"],
            accepted_gnss["gnss_pos_measured_n"],
            s=14,
            c="#2ca02c",
            label="accepted GNSS",
        )
    if not rejected_gnss.empty:
        axis.scatter(
            rejected_gnss["gnss_pos_measured_e"],
            rejected_gnss["gnss_pos_measured_n"],
            s=18,
            c="#d62728",
            marker="x",
            label="rejected GNSS",
        )

    axis.set_title("融合轨迹与 GNSS 叠加")
    axis.set_xlabel("East [m]")
    axis.set_ylabel("North [m]")
    axis.grid(True, alpha=0.3)
    axis.axis("equal")
    axis.legend(loc="best")
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_heading_speed_overview(fused_df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    axes[0].plot(
        fused_df["time_s"],
        np.unwrap(fused_df["yaw_rad"].to_numpy()),
        color="#1f77b4",
        label="fused yaw",
    )
    course_rows = fused_df[fused_df["gnss_course_attempted"]]
    if not course_rows.empty:
        axes[0].scatter(
            course_rows["time_s"],
            np.unwrap(course_rows["gnss_course_measured_rad"].to_numpy()),
            s=14,
            c="#2ca02c",
            label="gnss course",
        )
    axes[0].set_title("航向与 GNSS 航迹角")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("Angle [rad]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        fused_df["time_s"],
        fused_df["forward_speed_mps"],
        label="fused forward speed",
        color="#1f77b4",
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["ctx_wheel_speed_mps"],
        label="wheel speed",
        color="#ff7f0e",
        alpha=0.9,
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["lateral_speed_mps"],
        label="lateral speed",
        color="#d62728",
        alpha=0.8,
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["vertical_speed_mps"],
        label="vertical speed",
        color="#9467bd",
        alpha=0.8,
    )
    axes[1].set_title("车体系速度")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Speed [m/s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_innovation_overview(fused_df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    axes[0].plot(
        fused_df["time_s"],
        fused_df["gnss_pos_innovation_norm"],
        label="gnss pos innovation",
    )
    axes[0].plot(
        fused_df["time_s"],
        fused_df["gnss_vel_innovation_norm"],
        label="gnss vel innovation",
    )
    axes[0].plot(
        fused_df["time_s"],
        fused_df["wheel_innovation_mps"].abs(),
        label="|wheel innovation|",
    )
    axes[0].set_title("创新幅值")
    axes[0].set_xlabel("Time [s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(fused_df["time_s"], fused_df["gnss_pos_nis"], label="gnss pos NIS")
    axes[1].plot(fused_df["time_s"], fused_df["gnss_vel_nis"], label="gnss vel NIS")
    axes[1].plot(fused_df["time_s"], fused_df["gnss_course_nis"], label="gnss course NIS")
    axes[1].plot(fused_df["time_s"], fused_df["wheel_nis"], label="wheel NIS")
    axes[1].plot(fused_df["time_s"], fused_df["nhc_nis"], label="nhc NIS")
    axes[1].set_title("NIS 总览")
    axes[1].set_xlabel("Time [s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_mode_policy_overview(fused_df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    axes[0].plot(
        fused_df["time_s"],
        fused_df["ctx_gnss_outage_active"].astype(float),
        label="ctx_gnss_outage_active",
    )
    axes[0].plot(
        fused_df["time_s"],
        fused_df["ctx_static_candidate"].astype(float),
        label="ctx_static_candidate",
    )
    axes[0].plot(
        fused_df["time_s"],
        fused_df["ctx_low_dynamic_tilt_candidate"].astype(float),
        label="ctx_low_dynamic_tilt_candidate",
    )
    axes[0].plot(
        fused_df["time_s"],
        fused_df["ctx_high_dynamic_turn"].astype(float),
        label="ctx_high_dynamic_turn",
    )
    axes[0].plot(
        fused_df["time_s"],
        fused_df["ctx_nhc_outage_initial_hold_active"].astype(float),
        label="ctx_nhc_outage_hold",
    )
    axes[0].set_title("工况上下文")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylim(-0.1, 1.2)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        fused_df["time_s"],
        fused_df["policy_allow_nhc"].astype(float),
        label="policy_allow_nhc",
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["policy_allow_tilt_leveling"].astype(float),
        label="policy_allow_tilt_leveling",
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["gnss_position_applied"].astype(float),
        label="gnss_position_applied",
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["gnss_velocity_applied"].astype(float),
        label="gnss_velocity_applied",
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["gnss_course_applied"].astype(float),
        label="gnss_course_applied",
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["nhc_applied"].astype(float),
        label="nhc_applied",
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["static_zero_applied"].astype(float),
        label="static_zero_applied",
    )
    axes[1].plot(
        fused_df["time_s"],
        fused_df["measurement_rejected"].astype(float),
        label="measurement_rejected",
    )
    axes[1].set_title("策略放行与实际更新")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylim(-0.1, 1.2)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    args = _parse_args()
    output_dir = _resolve_output_dir(args)
    output_paths = _build_output_paths(output_dir)

    total_start = time.perf_counter()
    config = build_stable_replay_config(enable_progress_log=False)
    print(f"[config] {describe_replay_config(config)}", flush=True)

    print("[1/4] 加载原始数据集并确定经纬度参考点...", flush=True)
    dataset = cpp.load_replay_dataset(
        str(args.wheel_log),
        str(args.imu_log),
        str(args.gnss_log),
        True,
    )
    ref_fix = _find_reference_fix(dataset)

    print("[2/4] 回放当前稳定配置...", flush=True)
    history = run_log_files(args.wheel_log, args.imu_log, args.gnss_log, config)

    print("[3/4] 构建去重后的导出表...", flush=True)
    dedup_df = _build_dedup_dataframe(history)
    dedup_df = _append_latlon_columns(
        dedup_df,
        ref_lat_deg=ref_fix.latitude_deg,
        ref_lon_deg=ref_fix.longitude_deg,
    )

    print("[4/4] 导出文件与基础图...", flush=True)
    dedup_df.to_csv(output_paths["fused_dedup_csv"], index=False)
    dedup_df[
        [
            "timestamp_ms",
            "time_s",
            "lat_deg",
            "lon_deg",
            "p_n",
            "p_e",
            "p_d",
            "yaw_rad",
            "forward_speed_mps",
            "lateral_speed_mps",
            "vertical_speed_mps",
        ]
    ].to_csv(output_paths["fused_latlon_csv"], index=False)
    _export_latlon_text(dedup_df, output_paths["fused_latlon_txt"])

    if not args.skip_plots:
        _plot_trajectory_overview(dedup_df, dataset, output_paths["trajectory_plot"])
        _plot_heading_speed_overview(dedup_df, output_paths["heading_speed_plot"])
        _plot_innovation_overview(dedup_df, output_paths["innovation_plot"])
        _plot_mode_policy_overview(dedup_df, output_paths["mode_policy_plot"])

    summary_lines = [
        "=== 回放结果导出包摘要 ===",
        f"- config: {describe_replay_config(config)}",
        f"- wheel_log: {args.wheel_log}",
        f"- imu_log: {args.imu_log}",
        f"- gnss_log: {args.gnss_log}",
        f"- output_dir: {output_dir}",
        f"- dedup_row_count: {len(dedup_df)}",
        f"- first_timestamp_ms: {int(dedup_df.iloc[0]['timestamp_ms']) if not dedup_df.empty else 0}",
        f"- last_timestamp_ms: {int(dedup_df.iloc[-1]['timestamp_ms']) if not dedup_df.empty else 0}",
        f"- first_latlon: {dedup_df.iloc[0]['lat_deg']:.9f},{dedup_df.iloc[0]['lon_deg']:.9f}",
        f"- last_latlon: {dedup_df.iloc[-1]['lat_deg']:.9f},{dedup_df.iloc[-1]['lon_deg']:.9f}",
        f"- gnss_position_accept_count: {int(dedup_df['gnss_pos_accepted'].sum())}",
        f"- gnss_position_reject_count: {int((dedup_df['gnss_pos_attempted'] & (~dedup_df['gnss_pos_accepted'])).sum())}",
        f"- gnss_velocity_accept_count: {int(dedup_df['gnss_vel_accepted'].sum())}",
        f"- gnss_course_accept_count: {int(dedup_df['gnss_course_accepted'].sum())}",
        f"- nhc_apply_count: {int(dedup_df['nhc_applied'].sum())}",
        f"- static_apply_count: {int(dedup_df['static_zero_applied'].sum())}",
        f"- measurement_rejected_count: {int(dedup_df['measurement_rejected'].sum())}",
        f"- output_csv: {output_paths['fused_dedup_csv']}",
        f"- output_latlon_csv: {output_paths['fused_latlon_csv']}",
        f"- output_latlon_txt: {output_paths['fused_latlon_txt']}",
        f"- trajectory_plot: {output_paths['trajectory_plot'] if not args.skip_plots else 'skipped'}",
        f"- heading_speed_plot: {output_paths['heading_speed_plot'] if not args.skip_plots else 'skipped'}",
        f"- innovation_plot: {output_paths['innovation_plot'] if not args.skip_plots else 'skipped'}",
        f"- mode_policy_plot: {output_paths['mode_policy_plot'] if not args.skip_plots else 'skipped'}",
        f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}",
    ]
    summary_text = "\n".join(summary_lines) + "\n"
    output_paths["summary"].write_text(summary_text, encoding="utf-8")
    print(summary_text, flush=True)
    print(f"已保存摘要: {output_paths['summary']}", flush=True)


if __name__ == "__main__":
    main()
