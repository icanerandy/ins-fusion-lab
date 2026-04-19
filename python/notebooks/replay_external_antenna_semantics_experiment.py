"""在真实日志上对比 external antenna 语义的短时失锁统计和局部速度窗口。

这个脚本专门回答两个问题：
1. 如果把 GNSS position / velocity 从设备点语义切到 external antenna 语义，
   在短时失锁统计上会发生什么变化？
2. 在之前已经定位出来的敏感窗口里，predicted GNSS velocity / innovation
   会不会被天线几何明显推开？

注意：
1. 当前仓库里没有这份真实日志对应的“设备点 -> GNSS 天线点”实测杆臂。
2. 所以这里默认同时跑两组 ant/ant：
   - ant/ant_zero：天线杆臂 = (0, 0, 0)，它应该基本退化成 dev/dev，
     主要用来验证代码路径和语义切换有没有接通。
   - ant/ant_example：默认使用一组明确标注为“示例”的非零杆臂，
     它只能回答“如果天线确实离设备点有这类固定偏移，几何会把哪些量推开”，
     不能当作这台设备的真实结论。

使用方式：
PYTHONPATH=build_py/bindings:python MPLCONFIGDIR=$PWD/.mpl-cache MPLBACKEND=Agg \
  .venv/bin/python python/notebooks/replay_external_antenna_semantics_experiment.py
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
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

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "external_antenna_semantics_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTAGE_HORIZONS_S = [5.0, 10.0, 20.0, 30.0]
START_STRIDE_S = 10.0
REFERENCE_MAX_HDOP = 2.0
REFERENCE_MIN_SATELLITES = 8
REFERENCE_MIN_SPEED_MPS = 5.0
REFERENCE_MAX_DELAY_S = 1.5
REFERENCE_AVERAGE_WINDOW_S = 1.0
REFERENCE_AVERAGE_MAX_FIX_COUNT = 3

SENSITIVE_CASE_START_TIMESTAMP_MS = 1759200813524
SENSITIVE_CASE_REFERENCE_TIMESTAMP_MS = 1759200843530
SENSITIVE_CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS = 1759200844044
SENSITIVE_CASE_LOOKBACK_S = 12.0
SENSITIVE_CASE_POST_S = 5.0

GNSS_VELOCITY_COLUMNS = [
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
    "gnss_vel_innovation_n",
    "gnss_vel_innovation_e",
    "gnss_vel_innovation_d",
    "gnss_vel_innovation_norm",
    "gnss_vel_nis",
    "gnss_vel_gate",
    "lever_arm_x_state_m",
    "lever_arm_y_state_m",
    "ctx_yaw_rate_radps",
    "note",
]


@dataclass(frozen=True)
class SemanticsVariant:
    name: str
    position_ref: str
    velocity_ref: str
    antenna_m: tuple[float, float, float]
    note: str


def _env_float(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    return float(raw_value)


def _build_example_antenna_m() -> tuple[float, float, float]:
    return (
        _env_float("INS_FUSION_EXAMPLE_DEVICE_TO_GNSS_ANTENNA_X_M", 0.8),
        _env_float("INS_FUSION_EXAMPLE_DEVICE_TO_GNSS_ANTENNA_Y_M", -0.4),
        _env_float("INS_FUSION_EXAMPLE_DEVICE_TO_GNSS_ANTENNA_Z_M", 0.0),
    )


def _variants() -> list[SemanticsVariant]:
    example_antenna_m = _build_example_antenna_m()
    return [
        SemanticsVariant(
            name="devdev",
            position_ref="dev",
            velocity_ref="dev",
            antenna_m=(0.0, 0.0, 0.0),
            note="position/velocity 都按设备点语义",
        ),
        SemanticsVariant(
            name="devveh",
            position_ref="dev",
            velocity_ref="veh",
            antenna_m=(0.0, 0.0, 0.0),
            note="position 按设备点，velocity 按车辆参考点",
        ),
        SemanticsVariant(
            name="antant_zero",
            position_ref="ant",
            velocity_ref="ant",
            antenna_m=(0.0, 0.0, 0.0),
            note="external antenna 语义但杆臂为零，主要用于验证代码路径",
        ),
        SemanticsVariant(
            name="antant_example",
            position_ref="ant",
            velocity_ref="ant",
            antenna_m=example_antenna_m,
            note="external antenna 语义 + 示例非零杆臂，仅用于几何灵敏度实验",
        ),
    ]


def _apply_reference_flags(
    config: cpp.ReplayRunnerConfig,
    *,
    position_ref: str,
    velocity_ref: str,
) -> None:
    config.filter.enable_gnss_position_vehicle_reference_measurement = False
    config.filter.enable_gnss_position_external_antenna_measurement = False
    config.filter.enable_gnss_velocity_vehicle_reference_measurement = False
    config.filter.enable_gnss_velocity_external_antenna_measurement = False

    if position_ref == "veh":
        config.filter.enable_gnss_position_vehicle_reference_measurement = True
    elif position_ref == "ant":
        config.filter.enable_gnss_position_external_antenna_measurement = True

    if velocity_ref == "veh":
        config.filter.enable_gnss_velocity_vehicle_reference_measurement = True
    elif velocity_ref == "ant":
        config.filter.enable_gnss_velocity_external_antenna_measurement = True


def _build_config(variant: SemanticsVariant) -> cpp.ReplayRunnerConfig:
    config = build_stable_replay_config(enable_progress_log=False)
    config.filter.enable_yaw_mount_residual_state = True
    config.filter.enable_vehicle_reference_lever_arm_xy_state = True
    _apply_reference_flags(
        config,
        position_ref=variant.position_ref,
        velocity_ref=variant.velocity_ref,
    )
    config.filter.device_to_gnss_antenna_x_m = variant.antenna_m[0]
    config.filter.device_to_gnss_antenna_y_m = variant.antenna_m[1]
    config.filter.device_to_gnss_antenna_z_m = variant.antenna_m[2]
    return config


def _build_evaluator_config() -> cpp.ShortOutageEvaluatorConfig:
    config = cpp.ShortOutageEvaluatorConfig()
    config.horizons_s = OUTAGE_HORIZONS_S
    config.start_stride_s = START_STRIDE_S
    config.reference_max_hdop = REFERENCE_MAX_HDOP
    config.reference_min_satellites = REFERENCE_MIN_SATELLITES
    config.reference_min_speed_mps = REFERENCE_MIN_SPEED_MPS
    config.reference_max_delay_s = REFERENCE_MAX_DELAY_S
    config.reference_average_window_s = REFERENCE_AVERAGE_WINDOW_S
    config.reference_average_max_fix_count = REFERENCE_AVERAGE_MAX_FIX_COUNT
    return config


def _evaluate_windows(config: cpp.ReplayRunnerConfig) -> pd.DataFrame:
    results = cpp.evaluate_short_outages_from_logs(
        str(WHEEL_SPEED_LOG),
        str(IMU_LOG),
        str(GNSS_JSON_LOG),
        config,
        _build_evaluator_config(),
        True,
    )
    return pd.DataFrame(
        [
            {
                "start_timestamp_ms": item.start_timestamp_ms,
                "start_gnss_index": item.start_gnss_index,
                "horizon_s": item.horizon_s,
                "reference_timestamp_ms": item.reference_timestamp_ms,
                "reference_window_end_timestamp_ms": item.reference_window_end_timestamp_ms,
                "drift_m": item.drift_m,
                "course_error_deg": item.course_error_deg,
            }
            for item in results
        ]
    )


def _build_window_dataframe(
    history: cpp.ReplayHistory,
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
    window_start_s = max(0.0, start_time_s - SENSITIVE_CASE_LOOKBACK_S)
    window_end_s = reference_window_end_time_s + SENSITIVE_CASE_POST_S

    window_df = history_to_dataframe(
        history,
        start_time_s=window_start_s,
        end_time_s=window_end_s,
    )
    window_df["within_outage_eval_window"] = (
        (window_df["time_s"] >= start_time_s) &
        (window_df["time_s"] <= reference_time_s)
    )
    return window_df


def _build_gnss_velocity_rows(window_df: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    gnss_df = window_df[window_df["gnss_vel_attempted"] > 0].copy()
    return gnss_df[GNSS_VELOCITY_COLUMNS].rename(
        columns={column: f"{prefix}_{column}" for column in GNSS_VELOCITY_COLUMNS if column != "timestamp_ms"}
    )


def _series_quantile(series: pd.Series, q: float) -> float:
    if series.empty:
        return float("nan")
    return float(series.quantile(q))


def _plot_sensitive_case(merged_df: pd.DataFrame, *, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 1, figsize=(15, 14), constrained_layout=True)
    figure.suptitle("敏感窗口下的 GNSS velocity 语义对比")

    axes[0].plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_gnss_vel_measured_n"],
        marker="o",
        markersize=3.0,
        linewidth=1.0,
        color="#1f77b4",
        label="measured north",
    )
    for variant_name, color in (
        ("devdev", "#2ca02c"),
        ("devveh", "#d62728"),
        ("antant_example", "#9467bd"),
    ):
        axes[0].plot(
            merged_df[f"{variant_name}_time_s"],
            merged_df[f"{variant_name}_gnss_vel_predicted_n"],
            linewidth=1.2,
            color=color,
            label=f"pred north {variant_name}",
        )
    axes[0].set_title("北向 predicted GNSS velocity")
    axes[0].set_ylabel("m/s")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        merged_df["devdev_time_s"],
        merged_df["delta_devveh_vs_devdev_speed_xy_mps"],
        linewidth=1.2,
        color="#d62728",
        label="devveh - devdev",
    )
    axes[1].plot(
        merged_df["devdev_time_s"],
        merged_df["delta_antant_example_vs_devdev_speed_xy_mps"],
        linewidth=1.2,
        color="#9467bd",
        label="antant_example - devdev",
    )
    axes[1].plot(
        merged_df["devdev_time_s"],
        merged_df["delta_antant_zero_vs_devdev_speed_xy_mps"],
        linewidth=1.0,
        color="#7f7f7f",
        linestyle="--",
        label="antant_zero - devdev",
    )
    axes[1].set_title("相对 dev/dev 多出来的 predicted speed_xy")
    axes[1].set_ylabel("m/s")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    for variant_name, color in (
        ("devdev", "#2ca02c"),
        ("devveh", "#d62728"),
        ("antant_example", "#9467bd"),
    ):
        axes[2].plot(
            merged_df[f"{variant_name}_time_s"],
            merged_df[f"{variant_name}_gnss_vel_innovation_norm"],
            linewidth=1.2,
            color=color,
            label=f"innovation {variant_name}",
        )
    axes[2].set_title("GNSS velocity innovation norm")
    axes[2].set_ylabel("m/s")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best")

    lower_ax = axes[3]
    lower_ax.plot(
        merged_df["devdev_time_s"],
        merged_df["devdev_abs_yaw_rate_radps"],
        linewidth=1.2,
        color="#ff7f0e",
        label="|yaw rate|",
    )
    lower_ax.set_title("当前 lever-arm 状态与 yaw rate")
    lower_ax.set_xlabel("Time [s]")
    lower_ax.set_ylabel("|yaw rate| [rad/s]")
    lower_ax.grid(True, alpha=0.3)
    lever_ax = lower_ax.twinx()
    lever_ax.plot(
        merged_df["devveh_time_s"],
        merged_df["devveh_lever_arm_x_state_m"],
        linewidth=1.0,
        color="#d62728",
        label="lever x devveh",
    )
    lever_ax.plot(
        merged_df["antant_example_time_s"],
        merged_df["antant_example_lever_arm_x_state_m"],
        linewidth=1.0,
        color="#9467bd",
        label="lever x antant_example",
    )
    lever_ax.plot(
        merged_df["devveh_time_s"],
        merged_df["devveh_lever_arm_y_state_m"],
        linewidth=1.0,
        linestyle="--",
        color="#d62728",
        label="lever y devveh",
    )
    lever_ax.plot(
        merged_df["antant_example_time_s"],
        merged_df["antant_example_lever_arm_y_state_m"],
        linewidth=1.0,
        linestyle="--",
        color="#9467bd",
        label="lever y antant_example",
    )
    lever_ax.set_ylabel("lever-arm [m]")
    lower_handles, lower_labels = lower_ax.get_legend_handles_labels()
    lever_handles, lever_labels = lever_ax.get_legend_handles_labels()
    lower_ax.legend(lower_handles + lever_handles, lower_labels + lever_labels, loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    total_start_s = time.perf_counter()
    variants = _variants()
    variant_by_name = {variant.name: variant for variant in variants}

    summary_lines = [
        "=== external antenna 真实日志实验 ===",
        "- 说明：当前仓库没有这份日志对应的真实 device->antenna 杆臂。",
        "- antant_zero 主要用于验证 external antenna 代码路径已经接通。",
        "- antant_example 只是示例几何灵敏度实验，不能当作这台设备的真实安装参数结论。",
        "",
        "=== 语义和几何定义（大白话） ===",
        "- 天线点：GNSS 天线相位中心那个“空间里的点”。GNSS 原始位置/速度最先对应的是它。",
        "- 设备点：当前滤波器 nominal state 所在的点，实际可以理解为 IMU/设备安装点对应的那个点，不是“IMU 坐标系本身”。",
        "- 车辆参考点：车体上人为选定的一个固定参考点，比如后轴中心附近；它也是一个点，不是“车辆坐标系本身”。",
        "- 杆臂修正就是在说：这些点不在同一个地方，所以同一时刻的位置和速度也不完全一样，尤其转弯时速度差会被放大。",
        "",
        "=== 变体配置 ===",
    ]

    variant_results: dict[str, pd.DataFrame] = {}
    variant_config_summaries: dict[str, str] = {}
    for variant in variants:
        config = _build_config(variant)
        config_summary = describe_replay_config(config)
        variant_config_summaries[variant.name] = config_summary
        summary_lines.extend(
            [
                f"- {variant.name}: {variant.note}",
                f"  config: {config_summary}",
            ]
        )
        print(f"[short_outage] 评估 {variant.name} ...", flush=True)
        variant_df = _evaluate_windows(config)
        variant_results[variant.name] = variant_df
        variant_dir = OUTPUT_DIR / variant.name
        variant_dir.mkdir(parents=True, exist_ok=True)
        variant_df.to_csv(variant_dir / "short_outage_windows.csv", index=False)

    base_df = variant_results["devdev"].rename(
        columns={
            "drift_m": "drift_m_devdev",
            "course_error_deg": "course_error_deg_devdev",
        }
    )
    for other_name in ("devveh", "antant_zero", "antant_example"):
        other_df = variant_results[other_name].rename(
            columns={
                "drift_m": f"drift_m_{other_name}",
                "course_error_deg": f"course_error_deg_{other_name}",
            }
        )
        base_df = base_df.merge(
            other_df[
                [
                    "start_timestamp_ms",
                    "start_gnss_index",
                    "horizon_s",
                    "reference_timestamp_ms",
                    "reference_window_end_timestamp_ms",
                    f"drift_m_{other_name}",
                    f"course_error_deg_{other_name}",
                ]
            ],
            on=[
                "start_timestamp_ms",
                "start_gnss_index",
                "horizon_s",
                "reference_timestamp_ms",
                "reference_window_end_timestamp_ms",
            ],
            how="inner",
            validate="one_to_one",
        )
        base_df[f"drift_delta_{other_name}_vs_devdev_m"] = (
            base_df[f"drift_m_{other_name}"] - base_df["drift_m_devdev"]
        )
        base_df[f"course_error_delta_{other_name}_vs_devdev_deg"] = (
            base_df[f"course_error_deg_{other_name}"] - base_df["course_error_deg_devdev"]
        )

    matrix_csv_path = OUTPUT_DIR / "short_outage_semantics_matrix.csv"
    base_df.to_csv(matrix_csv_path, index=False)

    summary_lines.extend(
        [
            "",
            "=== 短时失锁矩阵差分摘要（相对 dev/dev） ===",
            f"- merged_case_count: {len(base_df)}",
            f"- matrix_csv_path: {matrix_csv_path}",
        ]
    )
    for horizon_s in OUTAGE_HORIZONS_S:
        horizon_df = base_df[base_df["horizon_s"] == horizon_s].copy()
        summary_lines.append(f"- horizon={int(round(horizon_s))}s")
        for other_name in ("devveh", "antant_zero", "antant_example"):
            delta_key = f"drift_delta_{other_name}_vs_devdev_m"
            summary_lines.append(
                "  "
                f"{other_name}: mean={float(horizon_df[delta_key].mean()):.3f} m, "
                f"p90={_series_quantile(horizon_df[delta_key], 0.9):.3f} m, "
                f"max={float(horizon_df[delta_key].max()):.3f} m, "
                f"min={float(horizon_df[delta_key].min()):.3f} m"
            )

    history_windows: dict[str, pd.DataFrame] = {}
    history_summaries: dict[str, str] = {}
    for variant_name in ("devdev", "devveh", "antant_zero", "antant_example"):
        variant = variant_by_name[variant_name]
        config = _build_config(variant)
        config_summary = describe_replay_config(config)
        history_summaries[variant_name] = config_summary
        print(f"[sensitive_case] 回放 {variant_name} ...", flush=True)
        history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config)
        base_timestamp_ms = history.steps[0].event_timestamp_ms
        window_df = _build_window_dataframe(
            history,
            start_timestamp_ms=SENSITIVE_CASE_START_TIMESTAMP_MS,
            reference_timestamp_ms=SENSITIVE_CASE_REFERENCE_TIMESTAMP_MS,
            reference_window_end_timestamp_ms=SENSITIVE_CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS,
            history_base_timestamp_ms=base_timestamp_ms,
        )
        history_windows[variant_name] = window_df

    merged_velocity_df = _build_gnss_velocity_rows(history_windows["devdev"], prefix="devdev")
    for variant_name in ("devveh", "antant_zero", "antant_example"):
        merged_velocity_df = merged_velocity_df.merge(
            _build_gnss_velocity_rows(history_windows[variant_name], prefix=variant_name),
            on="timestamp_ms",
            how="outer",
            sort=True,
            validate="one_to_one",
        )

    for variant_name in ("devveh", "antant_zero", "antant_example"):
        merged_velocity_df[f"{variant_name}_gnss_vel_predicted_speed_xy_mps"] = (
            merged_velocity_df[f"{variant_name}_gnss_vel_predicted_n"] ** 2 +
            merged_velocity_df[f"{variant_name}_gnss_vel_predicted_e"] ** 2
        ) ** 0.5
    merged_velocity_df["devdev_gnss_vel_predicted_speed_xy_mps"] = (
        merged_velocity_df["devdev_gnss_vel_predicted_n"] ** 2 +
        merged_velocity_df["devdev_gnss_vel_predicted_e"] ** 2
    ) ** 0.5
    merged_velocity_df["devdev_abs_yaw_rate_radps"] = merged_velocity_df[
        "devdev_ctx_yaw_rate_radps"
    ].abs()
    for variant_name in ("devveh", "antant_zero", "antant_example"):
        merged_velocity_df[f"delta_{variant_name}_vs_devdev_speed_xy_mps"] = (
            merged_velocity_df[f"{variant_name}_gnss_vel_predicted_speed_xy_mps"] -
            merged_velocity_df["devdev_gnss_vel_predicted_speed_xy_mps"]
        )

    sensitive_case_csv_path = OUTPUT_DIR / "sensitive_case_gnss_velocity_compare.csv"
    merged_velocity_df.to_csv(sensitive_case_csv_path, index=False)
    sensitive_case_plot_path = OUTPUT_DIR / "sensitive_case_gnss_velocity_compare.png"
    _plot_sensitive_case(merged_velocity_df, output_path=sensitive_case_plot_path)

    outage_mask = merged_velocity_df["devdev_within_outage_eval_window"].fillna(False)
    outage_velocity_df = merged_velocity_df[outage_mask].copy()
    summary_lines.extend(
        [
            "",
            "=== 敏感窗口局部诊断 ===",
            f"- case_start_timestamp_ms: {SENSITIVE_CASE_START_TIMESTAMP_MS}",
            f"- case_reference_timestamp_ms: {SENSITIVE_CASE_REFERENCE_TIMESTAMP_MS}",
            f"- devdev_config: {history_summaries['devdev']}",
            f"- devveh_config: {history_summaries['devveh']}",
            f"- antant_zero_config: {history_summaries['antant_zero']}",
            f"- antant_example_config: {history_summaries['antant_example']}",
            f"- sensitive_case_csv_path: {sensitive_case_csv_path}",
            f"- sensitive_case_plot_path: {sensitive_case_plot_path}",
            (
                "- outage_window_predicted_speed_delta_mean_mps: "
                f"devveh={float(outage_velocity_df['delta_devveh_vs_devdev_speed_xy_mps'].mean()):.3f}, "
                f"antant_zero={float(outage_velocity_df['delta_antant_zero_vs_devdev_speed_xy_mps'].mean()):.3f}, "
                f"antant_example={float(outage_velocity_df['delta_antant_example_vs_devdev_speed_xy_mps'].mean()):.3f}"
            ),
            (
                "- outage_window_predicted_speed_delta_abs_max_mps: "
                f"devveh={float(outage_velocity_df['delta_devveh_vs_devdev_speed_xy_mps'].abs().max()):.3f}, "
                f"antant_zero={float(outage_velocity_df['delta_antant_zero_vs_devdev_speed_xy_mps'].abs().max()):.3f}, "
                f"antant_example={float(outage_velocity_df['delta_antant_example_vs_devdev_speed_xy_mps'].abs().max()):.3f}"
            ),
            (
                "- outage_window_innovation_norm_mean_mps: "
                f"devdev={float(outage_velocity_df['devdev_gnss_vel_innovation_norm'].mean()):.3f}, "
                f"devveh={float(outage_velocity_df['devveh_gnss_vel_innovation_norm'].mean()):.3f}, "
                f"antant_example={float(outage_velocity_df['antant_example_gnss_vel_innovation_norm'].mean()):.3f}"
            ),
        ]
    )

    summary_lines.append("")
    summary_lines.append(f"- total_elapsed_s: {time.perf_counter() - total_start_s:.1f}")
    summary_path = OUTPUT_DIR / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(summary_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
