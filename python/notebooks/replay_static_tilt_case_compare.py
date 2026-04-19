"""对比当前主线 OFF 和一个姿态增强 ON 变体在 20s/30s focus case 上的局部行为。

这份脚本专门回答一个更聚焦的问题：
1. 哪些 20s / 30s case 被某条姿态增强链拉好了
2. 哪些 case 反而被拉差了
3. 被拉差的 case 里，到底是 roll/pitch 基线、yaw/course，还是局部静止/动态判定在起主要作用

大白话：
- 我们已经知道整体分位数能告诉我们“平均上更好还是更差”
- 但整体变好，不代表每个 worst case 都会一起变好
- 这个脚本就是把某一批固定的 case 单独拎出来盯图，避免每次对比都换题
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

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "static_tilt_case_focus_compare"
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTAGE_HORIZONS_S = [5.0, 10.0, 20.0, 30.0]
FOCUS_HORIZONS_S = [20.0, 30.0]
START_STRIDE_S = 10.0
REFERENCE_MAX_HDOP = 2.0
REFERENCE_MIN_SATELLITES = 8
REFERENCE_MIN_SPEED_MPS = 5.0
REFERENCE_MAX_DELAY_S = 1.5
REFERENCE_AVERAGE_WINDOW_S = 1.0
REFERENCE_AVERAGE_MAX_FIX_COUNT = 3


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对比 static tilt OFF / ON(0.5s) 在 20s/30s case 上的局部行为"
    )
    parser.add_argument(
        "--top-k-per-horizon",
        type=int,
        default=3,
        help="每个 horizon 取多少个最差化 case，默认 3",
    )
    parser.add_argument(
        "--window-pre-s",
        type=float,
        default=8.0,
        help="每个 case 向 outage 起点前回看多少秒，默认 8 s",
    )
    parser.add_argument(
        "--window-post-s",
        type=float,
        default=8.0,
        help="每个 case 在 horizon 结束后再往后看多少秒，默认 8 s",
    )
    parser.add_argument(
        "--focus-manifest",
        type=Path,
        default=None,
        help="如果给定，则直接按这份 manifest 里的 case 做对比，不重新挑 case",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default="",
        help="输出目录后缀，便于并排保存多轮实验",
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
        "--on-static-tilt-min-update-interval-s",
        type=float,
        default=0.5,
        help="ON 侧 static_tilt 最小更新间隔，默认 0.5 s",
    )
    parser.add_argument(
        "--on-static-tilt-min-static-duration-s",
        type=float,
        default=1.0,
        help="ON 侧 static_tilt 最小连续静止时长，默认 1.0 s",
    )
    parser.add_argument(
        "--on-label",
        type=str,
        default="",
        help="ON 侧标签，默认按开关自动生成",
    )
    return parser.parse_args()


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_tag.strip():
        output_dir = PROJECT_ROOT / "artifacts" / f"static_tilt_case_focus_compare_{args.output_tag.strip()}"
    else:
        output_dir = DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _build_variant_config(
    *,
    enable_static_tilt: bool,
    enable_xy_gyro_tilt: bool = False,
    static_tilt_min_update_interval_s: float = 0.5,
    static_tilt_min_static_duration_s: float = 1.0,
) -> cpp.ReplayRunnerConfig:
    config = build_stable_replay_config(enable_progress_log=False)

    # 这里直接把当前实验主线需要的开关显式钉死，避免脚本依赖外部 env。
    config.filter.enable_yaw_mount_residual_state = True
    config.filter.enable_vehicle_reference_lever_arm_xy_state = True
    config.filter.enable_device_to_gnss_antenna_xy_state = True
    config.filter.enable_gnss_position_external_antenna_measurement = True
    config.filter.enable_gnss_velocity_external_antenna_measurement = True
    config.filter.enable_gnss_position_external_antenna_xy_state_update = True
    config.filter.enable_xy_gyro_tilt_propagation = enable_xy_gyro_tilt
    config.filter.enable_static_tilt_update = enable_static_tilt
    config.filter.static_tilt_min_update_interval_s = (
        static_tilt_min_update_interval_s if enable_static_tilt else 0.0
    )
    config.filter.static_tilt_min_static_duration_s = (
        static_tilt_min_static_duration_s if enable_static_tilt else 0.0
    )
    return config


def _build_on_variant_label(args: argparse.Namespace) -> str:
    if args.on_label.strip():
        return args.on_label.strip()
    labels: list[str] = []
    if args.on_enable_static_tilt:
        labels.append("static_tilt")
    if args.on_enable_xy_gyro_tilt:
        labels.append("xy_gyro_tilt")
    if not labels:
        labels.append("baseline_clone")
    return "_plus_".join(labels)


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
                "start_gnss_index": item.start_gnss_index,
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


def _pick_worsened_cases(merged_df: pd.DataFrame, *, top_k_per_horizon: int) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for horizon_s in FOCUS_HORIZONS_S:
        horizon_df = merged_df[merged_df["horizon_s"] == horizon_s].copy()
        if horizon_df.empty:
            continue
        worsened_df = horizon_df.sort_values("drift_delta_m", ascending=False).head(top_k_per_horizon)
        rows.append(worsened_df)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _load_focus_cases_from_manifest(
    manifest_path: Path,
    merged_df: pd.DataFrame,
) -> pd.DataFrame:
    manifest_df = pd.read_csv(manifest_path)
    required_columns = {"start_timestamp_ms", "horizon_s"}
    if not required_columns.issubset(manifest_df.columns):
        raise RuntimeError(
            f"focus manifest 缺少必要列: {required_columns}，实际列={list(manifest_df.columns)}"
        )
    focus_keys = manifest_df[["start_timestamp_ms", "horizon_s"]].drop_duplicates().copy()
    focus_df = merged_df.merge(
        focus_keys,
        on=["start_timestamp_ms", "horizon_s"],
        how="inner",
    ).copy()
    if focus_df.empty:
        raise RuntimeError(f"focus manifest {manifest_path} 没有命中任何当前窗口")
    focus_df = focus_df.sort_values(["horizon_s", "start_timestamp_ms"]).reset_index(drop=True)
    return focus_df


def _unwrap_deg(series: pd.Series) -> np.ndarray:
    if series.empty:
        return np.array([], dtype=float)
    return np.degrees(np.unwrap(series.to_numpy(dtype=float)))


def _nearest_row(dataframe: pd.DataFrame, target_time_s: float) -> pd.Series:
    if dataframe.empty:
        raise RuntimeError("window dataframe is empty")
    index = (dataframe["time_s"] - target_time_s).abs().idxmin()
    return dataframe.loc[index]


def _last_static_tilt_before(dataframe: pd.DataFrame, target_time_s: float) -> float:
    accepted_df = dataframe[
        (dataframe["time_s"] <= target_time_s) &
        (dataframe["static_tilt_accepted"] > 0)
    ].copy()
    if accepted_df.empty:
        return float("nan")
    return float(target_time_s - accepted_df["time_s"].iloc[-1])


def _format_case_summary(
    case_row: pd.Series,
    off_window_df: pd.DataFrame,
    on_window_df: pd.DataFrame,
    *,
    outage_start_time_s: float,
    reference_time_s: float,
) -> str:
    off_start_row = _nearest_row(off_window_df, outage_start_time_s)
    on_start_row = _nearest_row(on_window_df, outage_start_time_s)

    pre_mask_off = (
        (off_window_df["time_s"] >= outage_start_time_s - 5.0) &
        (off_window_df["time_s"] <= outage_start_time_s)
    )
    pre_mask_on = (
        (on_window_df["time_s"] >= outage_start_time_s - 5.0) &
        (on_window_df["time_s"] <= outage_start_time_s)
    )

    off_pre_df = off_window_df[pre_mask_off].copy()
    on_pre_df = on_window_df[pre_mask_on].copy()

    off_static_tilt_count = int(off_pre_df["static_tilt_accepted"].sum())
    on_static_tilt_count = int(on_pre_df["static_tilt_accepted"].sum())
    on_static_tilt_max_nis = (
        float(on_pre_df["static_tilt_nis"].max()) if not on_pre_df.empty else float("nan")
    )

    lines = [
        "=== Static Tilt Case Focus Summary ===",
        f"- horizon_s: {float(case_row['horizon_s']):.1f}",
        f"- start_timestamp_ms: {int(case_row['start_timestamp_ms'])}",
        f"- outage_start_time_s: {outage_start_time_s:.3f}",
        f"- reference_time_s: {reference_time_s:.3f}",
        f"- drift_off_m: {float(case_row['drift_m_off']):.3f}",
        f"- drift_on_m: {float(case_row['drift_m_on']):.3f}",
        f"- drift_delta_m: {float(case_row['drift_delta_m']):+.3f}",
        f"- course_error_off_deg: {float(case_row['course_error_deg_off']):.3f}",
        f"- course_error_on_deg: {float(case_row['course_error_deg_on']):.3f}",
        f"- reference_fix_count: {int(case_row['reference_fix_count_off'])}",
        f"- ref_hdop: {float(case_row['ref_hdop_off']):.3f}",
        f"- roll_start_off_deg: {math.degrees(float(off_start_row['roll_rad'])):.3f}",
        f"- roll_start_on_deg: {math.degrees(float(on_start_row['roll_rad'])):.3f}",
        f"- pitch_start_off_deg: {math.degrees(float(off_start_row['pitch_rad'])):.3f}",
        f"- pitch_start_on_deg: {math.degrees(float(on_start_row['pitch_rad'])):.3f}",
        f"- yaw_start_off_deg: {math.degrees(float(off_start_row['yaw_rad'])):.3f}",
        f"- yaw_start_on_deg: {math.degrees(float(on_start_row['yaw_rad'])):.3f}",
        f"- static_tilt_accept_count_off_pre5s: {off_static_tilt_count}",
        f"- static_tilt_accept_count_on_pre5s: {on_static_tilt_count}",
        f"- static_tilt_last_accept_age_on_s: {_last_static_tilt_before(on_window_df, outage_start_time_s):.3f}",
        f"- static_tilt_max_nis_on_pre5s: {on_static_tilt_max_nis:.3f}",
        f"- gnss_pos_innovation_norm_off_pre5s_mean_m: {off_pre_df['gnss_pos_innovation_norm'].mean():.3f}",
        f"- gnss_pos_innovation_norm_on_pre5s_mean_m: {on_pre_df['gnss_pos_innovation_norm'].mean():.3f}",
        f"- measurement_rejected_off_pre5s: {int(off_pre_df['measurement_rejected'].sum())}",
        f"- measurement_rejected_on_pre5s: {int(on_pre_df['measurement_rejected'].sum())}",
    ]
    return "\n".join(lines) + "\n"


def _plot_case(
    case_row: pd.Series,
    off_window_df: pd.DataFrame,
    on_window_df: pd.DataFrame,
    *,
    outage_start_time_s: float,
    reference_time_s: float,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 2, figsize=(16, 12), constrained_layout=True)
    figure.suptitle(
        f"h{int(case_row['horizon_s'])} | start={int(case_row['start_timestamp_ms'])} | "
        f"off={float(case_row['drift_m_off']):.2f} m -> on={float(case_row['drift_m_on']):.2f} m "
        f"({float(case_row['drift_delta_m']):+.2f})"
    )

    accepted_gnss_df = on_window_df[on_window_df["gnss_pos_accepted"] > 0].copy()
    course_df = on_window_df[on_window_df["gnss_course_accepted"] > 0].copy()

    track_ax = axes[0, 0]
    track_ax.plot(off_window_df["p_e"], off_window_df["p_n"], label="OFF fused", linewidth=1.2)
    track_ax.plot(on_window_df["p_e"], on_window_df["p_n"], label="ON fused", linewidth=1.2)
    if not accepted_gnss_df.empty:
        track_ax.scatter(
            accepted_gnss_df["gnss_pos_measured_e"],
            accepted_gnss_df["gnss_pos_measured_n"],
            s=18,
            alpha=0.7,
            label="accepted GNSS",
        )
    track_ax.set_title("局部轨迹")
    track_ax.set_xlabel("East [m]")
    track_ax.set_ylabel("North [m]")
    track_ax.grid(True, alpha=0.3)
    track_ax.legend(loc="best")

    roll_ax = axes[0, 1]
    roll_ax.plot(off_window_df["time_s"], np.degrees(off_window_df["roll_rad"]), label="roll OFF")
    roll_ax.plot(on_window_df["time_s"], np.degrees(on_window_df["roll_rad"]), label="roll ON")
    roll_ax.plot(off_window_df["time_s"], np.degrees(off_window_df["pitch_rad"]), label="pitch OFF")
    roll_ax.plot(on_window_df["time_s"], np.degrees(on_window_df["pitch_rad"]), label="pitch ON")
    roll_ax.set_title("roll / pitch 对照")
    roll_ax.set_ylabel("deg")
    roll_ax.grid(True, alpha=0.3)
    roll_ax.legend(loc="best")

    yaw_ax = axes[1, 0]
    yaw_ax.plot(off_window_df["time_s"], _unwrap_deg(off_window_df["yaw_rad"]), label="yaw OFF")
    yaw_ax.plot(on_window_df["time_s"], _unwrap_deg(on_window_df["yaw_rad"]), label="yaw ON")
    if not course_df.empty:
        yaw_ax.scatter(
            course_df["time_s"],
            _unwrap_deg(course_df["gnss_course_measured_rad"]),
            s=18,
            alpha=0.8,
            label="GNSS course",
        )
    yaw_ax.set_title("yaw / course 对照")
    yaw_ax.set_ylabel("deg")
    yaw_ax.grid(True, alpha=0.3)
    yaw_ax.legend(loc="best")

    speed_ax = axes[1, 1]
    speed_ax.plot(off_window_df["time_s"], off_window_df["forward_speed_mps"], label="forward OFF")
    speed_ax.plot(on_window_df["time_s"], on_window_df["forward_speed_mps"], label="forward ON")
    speed_ax.plot(off_window_df["time_s"], off_window_df["lateral_speed_mps"], label="lateral OFF", alpha=0.8)
    speed_ax.plot(on_window_df["time_s"], on_window_df["lateral_speed_mps"], label="lateral ON", alpha=0.8)
    speed_ax.set_title("车体系速度对照")
    speed_ax.set_ylabel("m/s")
    speed_ax.grid(True, alpha=0.3)
    speed_ax.legend(loc="best")

    static_ax = axes[2, 0]
    static_ax.plot(
        on_window_df["time_s"],
        on_window_df["static_detected"].astype(float),
        label="static_detected",
        color="#2ca02c",
    )
    static_ax.plot(
        on_window_df["time_s"],
        on_window_df["static_tilt_accepted"].astype(float),
        label="static_tilt_accepted ON",
        color="#d62728",
    )
    tilt_nis_ax = static_ax.twinx()
    tilt_nis_ax.plot(
        on_window_df["time_s"],
        on_window_df["static_tilt_nis"],
        label="static_tilt_nis ON",
        color="#9467bd",
        alpha=0.85,
    )
    static_ax.set_title("static_tilt 命中与 NIS")
    static_ax.set_ylabel("flag")
    tilt_nis_ax.set_ylabel("NIS")
    static_ax.grid(True, alpha=0.3)
    left_handles, left_labels = static_ax.get_legend_handles_labels()
    right_handles, right_labels = tilt_nis_ax.get_legend_handles_labels()
    static_ax.legend(left_handles + right_handles, left_labels + right_labels, loc="best")

    innovation_ax = axes[2, 1]
    innovation_ax.plot(
        off_window_df["time_s"],
        off_window_df["gnss_pos_innovation_norm"],
        label="gnss_pos_innov OFF",
    )
    innovation_ax.plot(
        on_window_df["time_s"],
        on_window_df["gnss_pos_innovation_norm"],
        label="gnss_pos_innov ON",
    )
    innovation_ax.plot(
        off_window_df["time_s"],
        off_window_df["measurement_rejected"].astype(float),
        label="measurement_rejected OFF",
        alpha=0.6,
    )
    innovation_ax.plot(
        on_window_df["time_s"],
        on_window_df["measurement_rejected"].astype(float),
        label="measurement_rejected ON",
        alpha=0.6,
    )
    innovation_ax.set_title("GNSS position 创新与拒绝")
    innovation_ax.set_ylabel("m / flag")
    innovation_ax.grid(True, alpha=0.3)
    innovation_ax.legend(loc="best")

    for axis_row in axes:
        for axis in axis_row:
            axis.axvline(outage_start_time_s, color="#d62728", linestyle="--", alpha=0.8)
            axis.axvline(reference_time_s, color="#9467bd", linestyle=":", alpha=0.8)
            axis.set_xlabel("Time [s]")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    args = _parse_args()
    output_dir = _resolve_output_dir(args)
    on_variant_label = _build_on_variant_label(args)

    off_config = _build_variant_config(enable_static_tilt=False)
    on_config = _build_variant_config(
        enable_static_tilt=args.on_enable_static_tilt,
        enable_xy_gyro_tilt=args.on_enable_xy_gyro_tilt,
        static_tilt_min_update_interval_s=args.on_static_tilt_min_update_interval_s,
        static_tilt_min_static_duration_s=args.on_static_tilt_min_static_duration_s,
    )

    print(f"[config:off] {describe_replay_config(off_config)}", flush=True)
    print(f"[config:on ] {describe_replay_config(on_config)}", flush=True)

    print("[1/4] 评估 OFF / ON 短时失锁窗口...", flush=True)
    off_outage_df = _evaluate_short_outages("off", off_config)
    on_outage_df = _evaluate_short_outages(on_variant_label, on_config)
    merged_df = off_outage_df.merge(
        on_outage_df,
        on=["start_timestamp_ms", "start_gnss_index", "horizon_s"],
        suffixes=("_off", "_on"),
    )
    merged_df["drift_delta_m"] = merged_df["drift_m_on"] - merged_df["drift_m_off"]
    merged_df["course_error_delta_deg"] = (
        merged_df["course_error_deg_on"] - merged_df["course_error_deg_off"]
    )
    merged_csv_path = output_dir / "off_vs_on_windows.csv"
    merged_df.to_csv(merged_csv_path, index=False)

    if args.focus_manifest is not None:
        focus_cases_df = _load_focus_cases_from_manifest(
            args.focus_manifest.expanduser().resolve(),
            merged_df,
        )
    else:
        focus_cases_df = _pick_worsened_cases(
            merged_df,
            top_k_per_horizon=args.top_k_per_horizon,
        )
    if focus_cases_df.empty:
        raise RuntimeError("没有找到要分析的 worsened case")

    manifest_path = output_dir / "focus_case_manifest.csv"
    focus_cases_df.to_csv(manifest_path, index=False)

    print("[2/4] 回放 OFF / ON 全量历史...", flush=True)
    off_history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, off_config)
    on_history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, on_config)

    print("[3/4] 展平 DataFrame...", flush=True)
    off_df = history_to_dataframe(off_history, show_progress=True, progress_every_rows=100_000)
    on_df = history_to_dataframe(on_history, show_progress=True, progress_every_rows=100_000)
    base_timestamp_ms = int(off_df["timestamp_ms"].iloc[0])

    print("[4/4] 导出 focus case 局部图和摘要...", flush=True)
    overall_lines = [
        "=== Attitude Variant Focus Compare ===",
        f"- off_config: {describe_replay_config(off_config)}",
        f"- on_config: {describe_replay_config(on_config)}",
        f"- on_variant_label: {on_variant_label}",
        f"- top_k_per_horizon: {args.top_k_per_horizon}",
        f"- focus_case_count: {len(focus_cases_df)}",
        f"- merged_csv: {merged_csv_path}",
        f"- manifest_csv: {manifest_path}",
        "",
    ]

    for _, case_row in focus_cases_df.iterrows():
        horizon_s = float(case_row["horizon_s"])
        start_time_s = (int(case_row["start_timestamp_ms"]) - base_timestamp_ms) * 1e-3
        reference_time_s = (int(case_row["reference_timestamp_ms_off"]) - base_timestamp_ms) * 1e-3
        window_start_s = max(0.0, start_time_s - args.window_pre_s)
        window_end_s = reference_time_s + args.window_post_s

        off_window_df = off_df[
            (off_df["time_s"] >= window_start_s) &
            (off_df["time_s"] <= window_end_s)
        ].copy()
        on_window_df = on_df[
            (on_df["time_s"] >= window_start_s) &
            (on_df["time_s"] <= window_end_s)
        ].copy()

        case_prefix = (
            f"h{int(horizon_s):02d}_start_{int(case_row['start_timestamp_ms'])}"
        )
        case_dir = output_dir / case_prefix
        case_dir.mkdir(parents=True, exist_ok=True)

        off_window_df.to_csv(case_dir / "window_off.csv", index=False)
        on_window_df.to_csv(case_dir / "window_on.csv", index=False)

        summary_text = _format_case_summary(
            case_row,
            off_window_df,
            on_window_df,
            outage_start_time_s=start_time_s,
            reference_time_s=reference_time_s,
        )
        (case_dir / "summary.txt").write_text(summary_text, encoding="utf-8")

        _plot_case(
            case_row,
            off_window_df,
            on_window_df,
            outage_start_time_s=start_time_s,
            reference_time_s=reference_time_s,
            output_path=case_dir / "focus_compare.png",
        )

        overall_lines.extend(
            [
                f"=== {case_prefix} ===",
                f"- drift_off_m: {float(case_row['drift_m_off']):.3f}",
                f"- drift_on_m: {float(case_row['drift_m_on']):.3f}",
                f"- drift_delta_m: {float(case_row['drift_delta_m']):+.3f}",
                f"- ref_hdop: {float(case_row['ref_hdop_off']):.3f}",
                f"- summary: {case_dir / 'summary.txt'}",
                f"- plot: {case_dir / 'focus_compare.png'}",
                "",
            ]
        )

    overall_summary_path = output_dir / "summary.txt"
    overall_summary_path.write_text("\n".join(overall_lines), encoding="utf-8")
    print("\n".join(overall_lines), flush=True)
    print(f"已保存总摘要: {overall_summary_path}", flush=True)


if __name__ == "__main__":
    main()
