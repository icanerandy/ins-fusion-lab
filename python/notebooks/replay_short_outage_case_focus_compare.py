"""最差短时中断 case 的速度 / 航向 / NHC 门控对照图。

这个脚本不重新跑全量回放，而是直接读取：
1. `replay_short_outage_worst_cases.py` 已经生成好的 case CSV
2. 为每个 case 追加一张更聚焦的动态对照图
3. 同时输出一份更面向“问题定位”的数值摘要

这样做的好处是：
1. 不需要每次都重新回放十几万事件
2. 更适合围绕同一批 worst case 反复盯图
3. 更容易直接回答：
   - wheel 和 GNSS speed 谁偏了
   - yaw 和 GNSS course 谁跟不上
   - lateral accel 大的时候 NHC 是不是被关掉了
"""

from __future__ import annotations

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

from ins_fusion.analysis import _configure_matplotlib_fonts, _prepare_matplotlib_cache_dir


CASES_DIR = PROJECT_ROOT / "artifacts" / "short_outage_worst_cases"
MANIFEST_PATH = CASES_DIR / "manifest.csv"
TOP_SUMMARY_PATH = CASES_DIR / "focus_compare_summary.txt"


def _unwrap_from_series(angle_series: pd.Series) -> np.ndarray:
    values = angle_series.to_numpy(dtype=float)
    if values.size == 0:
        return values
    return np.unwrap(values)


def _compute_gnss_speed(window_df: pd.DataFrame) -> pd.Series:
    return np.sqrt(
        window_df["gnss_vel_measured_n"] ** 2 +
        window_df["gnss_vel_measured_e"] ** 2
    )


def _count_note_contains(window_df: pd.DataFrame, pattern: str) -> int:
    return int(window_df["note"].fillna("").str.contains(pattern, regex=False).sum())


def _format_case_summary(case_row: pd.Series, window_df: pd.DataFrame) -> str:
    gnss_vel_rows = window_df[window_df["gnss_vel_accepted"]].copy()
    gnss_course_rows = window_df[window_df["gnss_course_accepted"]].copy()
    wheel_rows = window_df[window_df["wheel_accepted"]].copy()

    gnss_speed_mps = _compute_gnss_speed(gnss_vel_rows) if not gnss_vel_rows.empty else pd.Series(dtype=float)
    wheel_speed_mps = wheel_rows["wheel_measured_mps"] if not wheel_rows.empty else pd.Series(dtype=float)
    fused_forward_speed_mps = window_df["forward_speed_mps"]
    yaw_unwrap = _unwrap_from_series(window_df["yaw_rad"])
    gnss_course_unwrap = _unwrap_from_series(gnss_course_rows["gnss_course_measured_rad"])

    lines = [
        "=== Focus Compare Summary ===",
        f"- case_prefix: {case_row['case_prefix']}",
        f"- horizon_s: {float(case_row['horizon_s']):.1f}",
        f"- drift_m: {float(case_row['drift_m']):.3f}",
        f"- course_error_deg: {float(case_row['course_error_deg']):.3f}",
        f"- reference_fix_count: {int(case_row['reference_fix_count'])}",
        f"- reference_timestamp_ms: {int(case_row['reference_timestamp_ms'])}",
        f"- reference_window_end_timestamp_ms: {int(case_row['reference_window_end_timestamp_ms'])}",
        f"- fused_forward_speed_mean_mps: {fused_forward_speed_mps.mean():.3f}",
        f"- fused_forward_speed_max_mps: {fused_forward_speed_mps.max():.3f}",
        f"- wheel_speed_mean_mps: {wheel_speed_mps.mean():.3f}" if not wheel_speed_mps.empty else "- wheel_speed_mean_mps: nan",
        f"- wheel_speed_max_mps: {wheel_speed_mps.max():.3f}" if not wheel_speed_mps.empty else "- wheel_speed_max_mps: nan",
        f"- gnss_speed_mean_mps: {gnss_speed_mps.mean():.3f}" if not gnss_speed_mps.empty else "- gnss_speed_mean_mps: nan",
        f"- gnss_speed_max_mps: {gnss_speed_mps.max():.3f}" if not gnss_speed_mps.empty else "- gnss_speed_max_mps: nan",
        f"- fused_yaw_delta_deg: {(yaw_unwrap[-1] - yaw_unwrap[0]) * 180.0 / math.pi:.3f}",
        (
            f"- gnss_course_span_deg: {(gnss_course_unwrap.max() - gnss_course_unwrap.min()) * 180.0 / math.pi:.3f}"
            if gnss_course_unwrap.size > 0 else "- gnss_course_span_deg: nan"
        ),
        f"- lateral_accel_abs_max_mps2: {window_df['imu_body_accel_y_mps2'].abs().max():.3f}",
        f"- gyro_z_abs_max_radps: {window_df['imu_body_gyro_z_radps'].abs().max():.3f}",
        f"- nhc_attempted_count: {int(window_df['nhc_attempted'].sum())}",
        f"- nhc_accepted_count: {int(window_df['nhc_accepted'].sum())}",
        f"- nhc_skip_high_dynamic_count: {_count_note_contains(window_df, 'skip NHC update: high-dynamic motion gate')}",
        f"- nhc_skip_low_speed_count: {_count_note_contains(window_df, 'skip NHC update: speed below activation threshold')}",
        f"- gnss_pos_innovation_mean_m: {window_df.loc[window_df['gnss_pos_accepted'], 'gnss_pos_innovation_norm'].mean():.3f}",
        f"- gnss_pos_innovation_max_m: {window_df.loc[window_df['gnss_pos_accepted'], 'gnss_pos_innovation_norm'].max():.3f}",
    ]
    return "\n".join(lines) + "\n"


def _plot_case(case_row: pd.Series, window_df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    start_time_s = float(window_df["time_s"].min())
    end_time_s = float(window_df["time_s"].max())
    gnss_vel_rows = window_df[window_df["gnss_vel_accepted"]].copy()
    gnss_course_rows = window_df[window_df["gnss_course_accepted"]].copy()
    wheel_rows = window_df[window_df["wheel_accepted"]].copy()
    nhc_attempt_rows = window_df[window_df["nhc_attempted"]].copy()
    nhc_accept_rows = window_df[window_df["nhc_accepted"]].copy()
    nhc_skip_dynamic_rows = window_df[
        window_df["note"].fillna("").str.contains("skip NHC update: high-dynamic motion gate", regex=False)
    ].copy()
    nhc_skip_low_speed_rows = window_df[
        window_df["note"].fillna("").str.contains("skip NHC update: speed below activation threshold", regex=False)
    ].copy()

    gnss_speed_mps = _compute_gnss_speed(gnss_vel_rows)
    yaw_unwrap = _unwrap_from_series(window_df["yaw_rad"])
    gnss_course_unwrap = _unwrap_from_series(gnss_course_rows["gnss_course_measured_rad"])

    figure, axes = plt.subplots(3, 1, figsize=(14, 10), constrained_layout=True)
    figure.suptitle(
        f"{case_row['case_prefix']} | drift={float(case_row['drift_m']):.1f} m | "
        f"course_err={float(case_row['course_error_deg']):.2f} deg | "
        f"ref_fix_count={int(case_row['reference_fix_count'])}"
    )

    speed_ax = axes[0]
    speed_ax.plot(
        window_df["time_s"],
        window_df["forward_speed_mps"],
        color="#1f77b4",
        linewidth=1.8,
        label="fused forward speed",
    )
    if not wheel_rows.empty:
        speed_ax.step(
            wheel_rows["time_s"],
            wheel_rows["wheel_measured_mps"],
            where="post",
            color="#ff7f0e",
            linewidth=1.3,
            label="wheel speed",
        )
    if not gnss_vel_rows.empty:
        speed_ax.scatter(
            gnss_vel_rows["time_s"],
            gnss_speed_mps,
            s=28,
            color="#2ca02c",
            label="GNSS speed",
        )
    speed_ax.set_title("速度对照")
    speed_ax.set_ylabel("Speed [m/s]")
    speed_ax.set_xlim(start_time_s, end_time_s)
    speed_ax.grid(True, alpha=0.3)
    speed_ax.legend(loc="best")

    yaw_ax = axes[1]
    yaw_ax.plot(
        window_df["time_s"],
        yaw_unwrap,
        color="#1f77b4",
        linewidth=1.8,
        label="fused yaw",
    )
    if gnss_course_rows.shape[0] > 0:
        yaw_ax.scatter(
            gnss_course_rows["time_s"],
            gnss_course_unwrap,
            s=28,
            color="#d62728",
            label="GNSS course",
        )
    yaw_ax.set_title("航向 / 航迹角对照")
    yaw_ax.set_ylabel("Angle [rad]")
    yaw_ax.set_xlim(start_time_s, end_time_s)
    yaw_ax.grid(True, alpha=0.3)
    yaw_ax.legend(loc="best")

    dynamics_ax = axes[2]
    dynamics_ax.plot(
        window_df["time_s"],
        window_df["imu_body_accel_y_mps2"],
        color="#9467bd",
        linewidth=1.6,
        label="body lateral accel",
    )
    gyro_ax = dynamics_ax.twinx()
    gyro_ax.plot(
        window_df["time_s"],
        window_df["imu_body_gyro_z_radps"],
        color="#8c564b",
        linewidth=1.1,
        alpha=0.85,
        label="body gyro z",
    )
    if not nhc_attempt_rows.empty:
        dynamics_ax.scatter(
            nhc_attempt_rows["time_s"],
            np.full(len(nhc_attempt_rows), 0.92),
            s=14,
            color="#7f7f7f",
            marker="|",
            label="NHC attempted",
            transform=dynamics_ax.get_xaxis_transform(),
        )
    if not nhc_accept_rows.empty:
        dynamics_ax.scatter(
            nhc_accept_rows["time_s"],
            np.full(len(nhc_accept_rows), 0.82),
            s=22,
            color="#2ca02c",
            marker="|",
            label="NHC accepted",
            transform=dynamics_ax.get_xaxis_transform(),
        )
    if not nhc_skip_dynamic_rows.empty:
        dynamics_ax.scatter(
            nhc_skip_dynamic_rows["time_s"],
            np.full(len(nhc_skip_dynamic_rows), 0.72),
            s=22,
            color="#d62728",
            marker="|",
            label="NHC skip: high dynamic",
            transform=dynamics_ax.get_xaxis_transform(),
        )
    if not nhc_skip_low_speed_rows.empty:
        dynamics_ax.scatter(
            nhc_skip_low_speed_rows["time_s"],
            np.full(len(nhc_skip_low_speed_rows), 0.62),
            s=22,
            color="#ff7f0e",
            marker="|",
            label="NHC skip: low speed",
            transform=dynamics_ax.get_xaxis_transform(),
        )

    dynamics_ax.set_title("横向动态与 NHC 门控")
    dynamics_ax.set_xlabel("Time [s]")
    dynamics_ax.set_ylabel("a_lat [m/s^2]")
    gyro_ax.set_ylabel("gyro_z [rad/s]")
    dynamics_ax.set_xlim(start_time_s, end_time_s)
    dynamics_ax.grid(True, alpha=0.3)

    left_handles, left_labels = dynamics_ax.get_legend_handles_labels()
    right_handles, right_labels = gyro_ax.get_legend_handles_labels()
    dynamics_ax.legend(left_handles + right_handles, left_labels + right_labels, loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise RuntimeError(
            "找不到 worst case manifest，请先运行 replay_short_outage_worst_cases.py"
        )

    manifest_df = pd.read_csv(MANIFEST_PATH)
    top_summary_lines = [
        "=== Worst Case Focus Compare Summary ===",
        f"- manifest_path: {MANIFEST_PATH}",
        f"- case_count: {len(manifest_df)}",
    ]

    for _, case_row in manifest_df.iterrows():
        case_prefix = str(case_row["case_prefix"])
        case_dir = CASES_DIR / case_prefix
        window_csv_path = case_dir / f"{case_prefix}_window.csv"
        compare_plot_path = case_dir / f"{case_prefix}_compare.png"
        compare_summary_path = case_dir / f"{case_prefix}_compare_summary.txt"

        window_df = pd.read_csv(window_csv_path)
        summary_text = _format_case_summary(case_row, window_df)
        compare_summary_path.write_text(summary_text, encoding="utf-8")
        _plot_case(case_row, window_df, compare_plot_path)

        top_summary_lines.extend(
            [
                f"- {case_prefix}:",
                f"  compare_plot={compare_plot_path.name}",
                f"  compare_summary={compare_summary_path.name}",
                f"  drift_m={float(case_row['drift_m']):.3f}",
                f"  course_error_deg={float(case_row['course_error_deg']):.3f}",
                f"  reference_fix_count={int(case_row['reference_fix_count'])}",
            ]
        )

        print(
            f"[focus] {case_prefix}: compare_plot={compare_plot_path.name}, "
            f"compare_summary={compare_summary_path.name}",
            flush=True,
        )

    TOP_SUMMARY_PATH.write_text("\n".join(top_summary_lines) + "\n", encoding="utf-8")
    print(f"已保存总摘要: {TOP_SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
