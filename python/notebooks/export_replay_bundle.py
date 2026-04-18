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
from ins_fusion.stable_replay_config import (
    build_stable_realtime_fusion_config,
    build_stable_replay_config,
    describe_replay_config,
)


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
        "yaw_mount_residual_plot": output_dir / "yaw_mount_residual_overview.png",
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


def _build_realtime_yaw_mount_dataframe(history: cpp.FusionHistory) -> pd.DataFrame:
    """把 RealtimeFusion 的在线 yaw 小残差输出整理成可合并的表。

    这里单独再跑一遍 RealtimeFusion，不是为了替代主回放，而是为了把
    “安装角 yaw 小残差”这条实验观察量也塞进统一导出包里。

    这样做的实际意义是：
    1. 每次导出时都能顺手看到这条量，不再额外跑单独脚本
    2. 先把它变成稳定的常规观察量
    3. 先观察它是否长期稳定，再决定未来要不要反馈回主滤波器
    """

    rows: list[dict[str, object]] = []
    for event_index, output in enumerate(history.outputs):
        rows.append(
            {
                "event_index": event_index,
                "timestamp_ms": output.solution.timestamp_ms,
                "yaw_mount_residual_candidate": output.mode.yaw_mount_residual_candidate,
                "yaw_mount_residual_valid": output.mode.yaw_mount_residual_valid,
                "yaw_mount_residual_consecutive_hits": (
                    output.mode.yaw_mount_residual_consecutive_hits
                ),
                "yaw_mount_residual_estimate_rad": output.mode.yaw_mount_residual_estimate_rad,
                "yaw_mount_residual_estimate_deg": math.degrees(
                    output.mode.yaw_mount_residual_estimate_rad
                ),
                "yaw_mount_state_rad": output.mode.yaw_mount_state_rad,
                "yaw_mount_state_deg": math.degrees(output.mode.yaw_mount_state_rad),
                "yaw_mount_state_std_rad": output.mode.yaw_mount_state_std_rad,
                "yaw_mount_state_std_deg": math.degrees(output.mode.yaw_mount_state_std_rad),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "timestamp_ms",
                "yaw_mount_residual_candidate",
                "yaw_mount_residual_valid",
                "yaw_mount_residual_consecutive_hits",
                "yaw_mount_residual_estimate_rad",
                "yaw_mount_residual_estimate_deg",
                "yaw_mount_state_rad",
                "yaw_mount_state_deg",
                "yaw_mount_state_std_rad",
                "yaw_mount_state_std_deg",
            ]
        )

    return (
        pd.DataFrame(rows)
        .sort_values(["timestamp_ms", "event_index"])
        .drop_duplicates(subset=["timestamp_ms"], keep="last")
        .drop(columns=["event_index"])
        .reset_index(drop=True)
    )


def _merge_yaw_mount_residual_columns(
    fused_df: pd.DataFrame,
    yaw_mount_df: pd.DataFrame,
) -> pd.DataFrame:
    """把在线 yaw 小残差观察量按时间戳并回主导出表。

    主回放表和 RealtimeFusion 表都来自同一批事件流，但它们职责不同：
    - 主回放表：看主滤波器状态、创新、门控
    - RealtimeFusion 表：补充上层在线观察量

    这里用 timestamp 做 left merge，保证不影响现有主导出内容。
    """

    # `history_to_dataframe()` 现在已经直接导出了 yaw_mount_state_rad/deg。
    # 因此这里不能再把同名列整表 merge 进来，否则 pandas 会自动改成
    # `_x/_y` 后缀，后面的调试摘要再按原列名取值就会 KeyError。
    #
    # 这里的原则是：
    # 1. 主回放表里已经有的列，优先保留主回放表版本
    # 2. RealtimeFusion 只补“主回放表还没有”的上层观察量
    # 3. 对当前链路来说，最关键的新补充是：
    #    - candidate / valid / consecutive_hits / legacy estimate
    #    - yaw_mount_state_std
    if yaw_mount_df.empty:
        merged_df = fused_df.copy()
    else:
        columns_to_merge = [
            "timestamp_ms",
            *[
                column
                for column in yaw_mount_df.columns
                if column != "timestamp_ms" and column not in fused_df.columns
            ],
        ]
        merged_df = fused_df.merge(
            yaw_mount_df[columns_to_merge],
            on="timestamp_ms",
            how="left",
        )

    # 合并后没有命中的行，统一补成“未触发/零值”，
    # 这样后面的摘要统计和画图逻辑就不用到处判空。
    fill_specs = {
        "yaw_mount_residual_candidate": (False, bool),
        "yaw_mount_residual_valid": (False, bool),
        "yaw_mount_residual_consecutive_hits": (0, int),
        "yaw_mount_residual_estimate_rad": (0.0, float),
        "yaw_mount_residual_estimate_deg": (0.0, float),
        "yaw_mount_state_rad": (0.0, float),
        "yaw_mount_state_deg": (0.0, float),
        "yaw_mount_state_std_rad": (0.0, float),
        "yaw_mount_state_std_deg": (0.0, float),
    }
    for column, (default_value, dtype) in fill_specs.items():
        if column not in merged_df.columns:
            merged_df[column] = default_value
        merged_df[column] = merged_df[column].fillna(default_value).astype(dtype)
    return merged_df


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


def _plot_yaw_mount_residual_overview(
    fused_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """给在线 yaw 小残差做一张统一总览图。

    这张图是后面排查“航向慢偏到底是不是安装角小误差在作怪”的入口图：
    - 第一幅看估计值本身有没有慢慢漂到一个稳定偏差
    - 第二幅看连续命中数有没有真正积累起来
    - 第三幅看它是在什么工况下被允许观察的
    """

    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, figsize=(14, 11), constrained_layout=True)

    axes[0].plot(
        fused_df["time_s"],
        fused_df["yaw_mount_residual_estimate_deg"],
        color="#1f77b4",
        linewidth=1.2,
        label="yaw residual estimate [deg]",
    )
    axes[0].plot(
        fused_df["time_s"],
        fused_df["yaw_mount_state_deg"],
        color="#d62728",
        linewidth=1.0,
        label="yaw mount state [deg]",
    )
    if "yaw_mount_state_std_deg" in fused_df.columns:
        axes[0].fill_between(
            fused_df["time_s"],
            fused_df["yaw_mount_state_deg"] - fused_df["yaw_mount_state_std_deg"],
            fused_df["yaw_mount_state_deg"] + fused_df["yaw_mount_state_std_deg"],
            color="#d62728",
            alpha=0.12,
            label="state ±1σ",
        )
    candidate_df = fused_df[fused_df["yaw_mount_residual_candidate"]]
    valid_df = fused_df[fused_df["yaw_mount_residual_valid"]]
    if not candidate_df.empty:
        axes[0].scatter(
            candidate_df["time_s"],
            candidate_df["yaw_mount_residual_estimate_deg"],
            s=10,
            c="#ff7f0e",
            label="candidate",
        )
    if not valid_df.empty:
        axes[0].scatter(
            valid_df["time_s"],
            valid_df["yaw_mount_residual_estimate_deg"],
            s=12,
            c="#2ca02c",
            label="valid",
        )
    axes[0].set_title("在线 yaw 安装角小残差估计")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("Estimate [deg]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        fused_df["time_s"],
        fused_df["yaw_mount_residual_consecutive_hits"],
        color="#9467bd",
        label="consecutive hits",
    )
    axes[1].set_title("连续命中计数")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    axes[2].plot(
        fused_df["time_s"],
        fused_df["yaw_mount_residual_candidate"].astype(float),
        label="candidate",
    )
    axes[2].plot(
        fused_df["time_s"],
        fused_df["yaw_mount_residual_valid"].astype(float),
        label="valid",
    )
    axes[2].plot(
        fused_df["time_s"],
        fused_df["gnss_course_accepted"].astype(float),
        label="gnss_course_accepted",
    )
    axes[2].plot(
        fused_df["time_s"],
        fused_df["ctx_high_dynamic_turn"].astype(float),
        label="ctx_high_dynamic_turn",
    )
    axes[2].set_title("门控状态总览")
    axes[2].set_xlabel("Time [s]")
    axes[2].set_ylim(-0.1, 1.2)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best")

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

    print("[2/5] 回放当前稳定配置...", flush=True)
    history = run_log_files(args.wheel_log, args.imu_log, args.gnss_log, config)

    print("[3/5] 在线回放 yaw 小残差观察量...", flush=True)
    realtime_config = build_stable_realtime_fusion_config()
    realtime_config.enable_yaw_mount_residual_estimator = True
    yaw_mount_state_enabled = realtime_config.filter.enable_yaw_mount_residual_state
    legacy_estimator_effective = (
        realtime_config.enable_yaw_mount_residual_estimator and
        (not yaw_mount_state_enabled)
    )
    realtime_history = cpp.run_realtime_fusion_log_files(
        str(args.wheel_log),
        str(args.imu_log),
        str(args.gnss_log),
        realtime_config,
        False,
        50000,
    )

    print("[4/5] 构建去重后的导出表...", flush=True)
    dedup_df = _build_dedup_dataframe(history)
    yaw_mount_df = _build_realtime_yaw_mount_dataframe(realtime_history)
    dedup_df = _merge_yaw_mount_residual_columns(dedup_df, yaw_mount_df)
    dedup_df = _append_latlon_columns(
        dedup_df,
        ref_lat_deg=ref_fix.latitude_deg,
        ref_lon_deg=ref_fix.longitude_deg,
    )

    print("[5/5] 导出文件与基础图...", flush=True)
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
        _plot_yaw_mount_residual_overview(
            dedup_df,
            output_paths["yaw_mount_residual_plot"],
        )

    valid_yaw_mount_df = dedup_df[dedup_df["yaw_mount_residual_valid"]].copy()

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
        f"- yaw_mount_state_enabled: {yaw_mount_state_enabled}",
        f"- legacy_estimator_requested: {realtime_config.enable_yaw_mount_residual_estimator}",
        f"- legacy_estimator_effective: {legacy_estimator_effective}",
        (
            "- legacy_estimator_disabled_reason: yaw_mount_state_enabled"
            if realtime_config.enable_yaw_mount_residual_estimator and not legacy_estimator_effective
            else "- legacy_estimator_disabled_reason: none"
        ),
        f"- yaw_mount_residual_candidate_count: {int(dedup_df['yaw_mount_residual_candidate'].sum())}",
        f"- yaw_mount_residual_valid_count: {int(dedup_df['yaw_mount_residual_valid'].sum())}",
        f"- yaw_mount_residual_estimate_mean_deg: {dedup_df['yaw_mount_residual_estimate_deg'].mean():.3f}",
        f"- yaw_mount_residual_estimate_std_deg: {dedup_df['yaw_mount_residual_estimate_deg'].std():.3f}",
        f"- yaw_mount_residual_estimate_abs_max_deg: {dedup_df['yaw_mount_residual_estimate_deg'].abs().max():.3f}",
        f"- yaw_mount_state_mean_deg: {dedup_df['yaw_mount_state_deg'].mean():.3f}",
        f"- yaw_mount_state_std_deg: {dedup_df['yaw_mount_state_deg'].std():.3f}",
        f"- yaw_mount_state_abs_max_deg: {dedup_df['yaw_mount_state_deg'].abs().max():.3f}",
        (
            "- yaw_mount_residual_valid_estimate_mean_deg: "
            f"{valid_yaw_mount_df['yaw_mount_residual_estimate_deg'].mean():.3f}"
            if not valid_yaw_mount_df.empty
            else "- yaw_mount_residual_valid_estimate_mean_deg: nan"
        ),
        (
            "- yaw_mount_residual_valid_estimate_std_deg: "
            f"{valid_yaw_mount_df['yaw_mount_residual_estimate_deg'].std():.3f}"
            if not valid_yaw_mount_df.empty
            else "- yaw_mount_residual_valid_estimate_std_deg: nan"
        ),
        f"- output_csv: {output_paths['fused_dedup_csv']}",
        f"- output_latlon_csv: {output_paths['fused_latlon_csv']}",
        f"- output_latlon_txt: {output_paths['fused_latlon_txt']}",
        f"- trajectory_plot: {output_paths['trajectory_plot'] if not args.skip_plots else 'skipped'}",
        f"- heading_speed_plot: {output_paths['heading_speed_plot'] if not args.skip_plots else 'skipped'}",
        f"- innovation_plot: {output_paths['innovation_plot'] if not args.skip_plots else 'skipped'}",
        f"- mode_policy_plot: {output_paths['mode_policy_plot'] if not args.skip_plots else 'skipped'}",
        (
            f"- yaw_mount_residual_plot: {output_paths['yaw_mount_residual_plot']}"
            if not args.skip_plots else "- yaw_mount_residual_plot: skipped"
        ),
        f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}",
    ]
    summary_text = "\n".join(summary_lines) + "\n"
    output_paths["summary"].write_text(summary_text, encoding="utf-8")
    print(summary_text, flush=True)
    print(f"已保存摘要: {output_paths['summary']}", flush=True)


if __name__ == "__main__":
    main()
