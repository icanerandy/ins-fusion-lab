"""抽取 dev/veh 最差 20s / 30s 短时失锁窗口，专门诊断 GNSS velocity 链。

这个脚本只做一件事：
1. 读取已经导出的 `dev/veh` 短时失锁评估结果
2. 分别拿出 20s / 30s 漂移最差的窗口
3. 回到主回放历史里，导出这两个窗口附近的
   - GNSS velocity measured / predicted / innovation
   - 当前 lever-arm x/y 状态
   - 当前 yaw rate
   - GNSS velocity attempted / accepted / rejected 行为

使用方式：
PYTHONPATH=build_py/bindings:python MPLCONFIGDIR=$PWD/.mpl-cache MPLBACKEND=Agg \
  .venv/bin/python python/notebooks/replay_dev_veh_velocity_worst_windows.py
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
WINDOWS_CSV = (
    PROJECT_ROOT / "artifacts" / "short_outage_eval_matrix" / "dev_veh" / "short_outage_windows.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "dev_veh_velocity_worst_windows"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOCUS_HORIZONS_S = [20.0, 30.0]
WINDOW_PRE_S = 8.0
WINDOW_POST_S = 5.0
GNSS_ONLY_COLUMNS = [
    "time_s",
    "timestamp_ms",
    "event_kind",
    "note",
    "within_outage_eval_window",
    "gnss_vel_attempted",
    "gnss_vel_accepted",
    "gnss_velocity_applied",
    "gnss_position_applied",
    "gnss_course_applied",
    "measurement_rejected",
    "gnss_vel_measured_n",
    "gnss_vel_measured_e",
    "gnss_vel_measured_d",
    "gnss_vel_predicted_n",
    "gnss_vel_predicted_e",
    "gnss_vel_predicted_d",
    "gnss_vel_measured_speed_xy_mps",
    "gnss_vel_predicted_speed_xy_mps",
    "gnss_vel_innovation_n",
    "gnss_vel_innovation_e",
    "gnss_vel_innovation_d",
    "gnss_vel_innovation_norm",
    "gnss_vel_nis",
    "gnss_vel_gate",
    "v_n",
    "v_e",
    "v_d",
    "v_ref_n",
    "v_ref_e",
    "v_ref_d",
    "lever_arm_x_state_m",
    "lever_arm_y_state_m",
    "ctx_yaw_rate_radps",
    "abs_yaw_rate_radps",
    "ctx_lateral_accel_mps2",
    "ctx_effective_speed_mps",
]


def _build_dev_veh_config():
    config = build_stable_replay_config(enable_progress_log=False)
    config.filter.enable_yaw_mount_residual_state = True
    config.filter.enable_vehicle_reference_lever_arm_xy_state = True
    config.filter.enable_gnss_position_vehicle_reference_measurement = False
    config.filter.enable_gnss_velocity_vehicle_reference_measurement = True
    return config


def _pick_worst_cases(windows_csv: Path) -> list[dict[str, float | int]]:
    dataframe = pd.read_csv(windows_csv)
    cases: list[dict[str, float | int]] = []
    for horizon_s in FOCUS_HORIZONS_S:
        horizon_df = dataframe[dataframe["horizon_s"] == horizon_s].copy()
        if horizon_df.empty:
            raise RuntimeError(f"找不到 horizon={horizon_s:.0f}s 的窗口")
        row = horizon_df.sort_values("drift_m", ascending=False).iloc[0].to_dict()
        row["rank"] = 1
        cases.append(row)
    return cases


def _build_window_dataframe(
    history,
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
    window_start_s = max(0.0, start_time_s - WINDOW_PRE_S)
    window_end_s = reference_window_end_time_s + WINDOW_POST_S

    window_df = history_to_dataframe(
        history,
        start_time_s=window_start_s,
        end_time_s=window_end_s,
    )
    window_df["within_outage_eval_window"] = (
        (window_df["time_s"] >= start_time_s) &
        (window_df["time_s"] <= reference_time_s)
    )
    window_df["gnss_vel_measured_speed_xy_mps"] = (
        window_df["gnss_vel_measured_n"] ** 2 +
        window_df["gnss_vel_measured_e"] ** 2
    ) ** 0.5
    window_df["gnss_vel_predicted_speed_xy_mps"] = (
        window_df["gnss_vel_predicted_n"] ** 2 +
        window_df["gnss_vel_predicted_e"] ** 2
    ) ** 0.5
    window_df["abs_yaw_rate_radps"] = window_df["ctx_yaw_rate_radps"].abs()
    return window_df


def _build_case_title(case: dict[str, float | int]) -> str:
    return (
        f"dev/veh | {int(round(float(case['horizon_s'])))}s 最差窗口 | "
        f"drift={float(case['drift_m']):.2f} m | "
        f"course_err={float(case['course_error_deg']):.2f} deg"
    )


def _annotate_markers(axes, *, start_time_s: float, reference_time_s: float) -> None:
    for axis in axes:
        axis.axvline(start_time_s, color="#d62728", linestyle="--", linewidth=1.0)
        axis.axvline(reference_time_s, color="#9467bd", linestyle="--", linewidth=1.0)


def _plot_case(
    window_df: pd.DataFrame,
    gnss_df: pd.DataFrame,
    *,
    case_title: str,
    start_time_s: float,
    reference_time_s: float,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(5, 1, figsize=(15, 16), constrained_layout=True)
    figure.suptitle(case_title)

    axes[0].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_measured_n"],
        marker="o",
        markersize=3.5,
        linewidth=1.1,
        color="#1f77b4",
        label="GNSS measured north",
    )
    axes[0].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_predicted_n"],
        linewidth=1.4,
        color="#ff7f0e",
        label="filter predicted north",
    )
    axes[0].set_title("GNSS velocity 北向分量")
    axes[0].set_ylabel("m/s")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_measured_e"],
        marker="o",
        markersize=3.5,
        linewidth=1.1,
        color="#2ca02c",
        label="GNSS measured east",
    )
    axes[1].plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_predicted_e"],
        linewidth=1.4,
        color="#d62728",
        label="filter predicted east",
    )
    axes[1].set_title("GNSS velocity 东向分量")
    axes[1].set_ylabel("m/s")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    innovation_ax = axes[2]
    innovation_ax.plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_innovation_norm"],
        color="#8c564b",
        linewidth=1.4,
        label="innovation norm",
    )
    innovation_ax.plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_innovation_n"],
        color="#1f77b4",
        alpha=0.6,
        linewidth=1.0,
        label="innovation north",
    )
    innovation_ax.plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_innovation_e"],
        color="#2ca02c",
        alpha=0.6,
        linewidth=1.0,
        label="innovation east",
    )
    innovation_ax.set_title("GNSS velocity 创新")
    innovation_ax.set_ylabel("m/s")
    innovation_ax.grid(True, alpha=0.3)
    nis_ax = innovation_ax.twinx()
    nis_ax.plot(
        gnss_df["time_s"],
        gnss_df["gnss_vel_nis"],
        color="#9467bd",
        linestyle="--",
        linewidth=1.2,
        label="NIS",
    )
    nis_ax.set_ylabel("NIS")
    innovation_handles, innovation_labels = innovation_ax.get_legend_handles_labels()
    nis_handles, nis_labels = nis_ax.get_legend_handles_labels()
    innovation_ax.legend(
        innovation_handles + nis_handles,
        innovation_labels + nis_labels,
        loc="best",
    )

    axes[3].plot(
        window_df["time_s"],
        window_df["lever_arm_x_state_m"],
        color="#1f77b4",
        linewidth=1.3,
        label="lever-arm x state",
    )
    axes[3].plot(
        window_df["time_s"],
        window_df["lever_arm_y_state_m"],
        color="#d62728",
        linewidth=1.3,
        label="lever-arm y state",
    )
    axes[3].set_title("当前 lever-arm x/y 状态")
    axes[3].set_ylabel("m")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best")

    yaw_ax = axes[4]
    yaw_ax.plot(
        window_df["time_s"],
        window_df["abs_yaw_rate_radps"],
        color="#ff7f0e",
        linewidth=1.2,
        label="|yaw rate|",
    )
    yaw_ax.set_title("yaw rate 与 GNSS velocity 接入行为")
    yaw_ax.set_xlabel("Time [s]")
    yaw_ax.set_ylabel("|yaw rate| [rad/s]")
    yaw_ax.grid(True, alpha=0.3)
    flags_ax = yaw_ax.twinx()
    flags_ax.step(
        gnss_df["time_s"],
        gnss_df["gnss_vel_attempted"].astype(float),
        where="mid",
        color="#7f7f7f",
        linewidth=1.0,
        label="vel attempted",
    )
    flags_ax.step(
        gnss_df["time_s"],
        gnss_df["gnss_vel_accepted"].astype(float),
        where="mid",
        color="#2ca02c",
        linewidth=1.1,
        label="vel accepted",
    )
    flags_ax.step(
        gnss_df["time_s"],
        gnss_df["measurement_rejected"].astype(float),
        where="mid",
        color="#d62728",
        linewidth=1.0,
        label="measurement rejected",
    )
    flags_ax.set_ylabel("flag")
    flags_ax.set_ylim(-0.1, 1.2)
    yaw_handles, yaw_labels = yaw_ax.get_legend_handles_labels()
    flags_handles, flags_labels = flags_ax.get_legend_handles_labels()
    yaw_ax.legend(yaw_handles + flags_handles, yaw_labels + flags_labels, loc="best")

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


def _classify_turn_condition(abs_yaw_rate_radps: float) -> str:
    if abs_yaw_rate_radps >= 0.15:
        return "高转弯"
    if abs_yaw_rate_radps >= 0.06:
        return "中等转弯"
    return "低转弯/近直行"


def _write_case_summary(
    case: dict[str, float | int],
    window_df: pd.DataFrame,
    gnss_df: pd.DataFrame,
    *,
    start_time_s: float,
    reference_time_s: float,
    config_summary: str,
    output_path: Path,
) -> None:
    if gnss_df.empty:
        raise RuntimeError("窗口内没有 GNSS velocity attempted 样本，无法生成摘要")

    peak_row = gnss_df.loc[gnss_df["gnss_vel_innovation_norm"].idxmax()]
    accepted_df = gnss_df[gnss_df["gnss_vel_accepted"] > 0].copy()
    outage_gnss_df = gnss_df[gnss_df["within_outage_eval_window"]].copy()
    peak_turn_label = _classify_turn_condition(abs(float(peak_row["ctx_yaw_rate_radps"])))
    pred_speed_mean = float(gnss_df["gnss_vel_predicted_speed_xy_mps"].mean())
    meas_speed_mean = float(gnss_df["gnss_vel_measured_speed_xy_mps"].mean())

    summary_lines = [
        "=== dev/veh 最差窗口速度链诊断摘要 ===",
        f"- config: {config_summary}",
        f"- horizon_s: {float(case['horizon_s']):.1f}",
        f"- rank: {int(case['rank'])}",
        f"- drift_m: {float(case['drift_m']):.3f}",
        f"- course_error_deg: {float(case['course_error_deg']):.3f}",
        f"- start_timestamp_ms: {int(case['start_timestamp_ms'])}",
        f"- reference_timestamp_ms: {int(case['reference_timestamp_ms'])}",
        f"- start_time_s: {start_time_s:.3f}",
        f"- reference_time_s: {reference_time_s:.3f}",
        f"- window_row_count: {len(window_df)}",
        f"- gnss_velocity_attempt_count: {len(gnss_df)}",
        f"- gnss_velocity_accept_count: {int(gnss_df['gnss_vel_accepted'].sum())}",
        f"- gnss_velocity_reject_count: {int((gnss_df['measurement_rejected'] > 0).sum())}",
        (
            "- outage_eval_window_attempt_count: "
            f"{int(outage_gnss_df['gnss_vel_attempted'].sum())}"
        ),
        (
            "- outage_eval_window_accept_count: "
            f"{int(outage_gnss_df['gnss_vel_accepted'].sum())}"
        ),
        (
            "- gnss_vel_innovation_norm_p90_mps: "
            f"{_series_quantile(gnss_df['gnss_vel_innovation_norm'], 0.9):.3f}"
        ),
        (
            "- gnss_vel_innovation_norm_p95_mps: "
            f"{_series_quantile(gnss_df['gnss_vel_innovation_norm'], 0.95):.3f}"
        ),
        f"- gnss_vel_innovation_norm_max_mps: {float(gnss_df['gnss_vel_innovation_norm'].max()):.3f}",
        f"- gnss_vel_innovation_n_mean_mps: {float(gnss_df['gnss_vel_innovation_n'].mean()):.3f}",
        f"- gnss_vel_innovation_e_mean_mps: {float(gnss_df['gnss_vel_innovation_e'].mean()):.3f}",
        f"- gnss_vel_innovation_d_mean_mps: {float(gnss_df['gnss_vel_innovation_d'].mean()):.3f}",
        f"- gnss_vel_nis_p90: {_series_quantile(gnss_df['gnss_vel_nis'], 0.9):.3f}",
        f"- gnss_vel_nis_p95: {_series_quantile(gnss_df['gnss_vel_nis'], 0.95):.3f}",
        f"- gnss_vel_nis_max: {float(gnss_df['gnss_vel_nis'].max()):.3f}",
        f"- gnss_vel_predicted_speed_xy_mean_mps: {pred_speed_mean:.3f}",
        f"- gnss_vel_measured_speed_xy_mean_mps: {meas_speed_mean:.3f}",
        f"- gnss_vel_speed_xy_mean_gap_mps: {meas_speed_mean - pred_speed_mean:.3f}",
        f"- abs_yaw_rate_max_radps: {float(window_df['abs_yaw_rate_radps'].max()):.3f}",
        (
            "- abs_yaw_rate_p90_on_attempt_radps: "
            f"{_series_quantile(gnss_df['abs_yaw_rate_radps'], 0.9):.3f}"
        ),
        f"- lever_arm_x_range_m: {(float(window_df['lever_arm_x_state_m'].max()) - float(window_df['lever_arm_x_state_m'].min())):.4f}",
        f"- lever_arm_y_range_m: {(float(window_df['lever_arm_y_state_m'].max()) - float(window_df['lever_arm_y_state_m'].min())):.4f}",
        f"- lever_arm_x_final_m: {float(window_df['lever_arm_x_state_m'].iloc[-1]):.4f}",
        f"- lever_arm_y_final_m: {float(window_df['lever_arm_y_state_m'].iloc[-1]):.4f}",
        "=== 峰值创新对应工况 ===",
        f"- peak_time_s: {float(peak_row['time_s']):.3f}",
        f"- peak_time_since_outage_start_s: {float(peak_row['time_s']) - start_time_s:.3f}",
        f"- peak_turn_condition: {peak_turn_label}",
        f"- peak_abs_yaw_rate_radps: {abs(float(peak_row['ctx_yaw_rate_radps'])):.3f}",
        f"- peak_lateral_accel_mps2: {abs(float(peak_row['ctx_lateral_accel_mps2'])):.3f}",
        f"- peak_lever_arm_x_m: {float(peak_row['lever_arm_x_state_m']):.4f}",
        f"- peak_lever_arm_y_m: {float(peak_row['lever_arm_y_state_m']):.4f}",
        f"- peak_predicted_vel_ne_mps: ({float(peak_row['gnss_vel_predicted_n']):.3f}, {float(peak_row['gnss_vel_predicted_e']):.3f})",
        f"- peak_measured_vel_ne_mps: ({float(peak_row['gnss_vel_measured_n']):.3f}, {float(peak_row['gnss_vel_measured_e']):.3f})",
        f"- peak_innovation_ne_mps: ({float(peak_row['gnss_vel_innovation_n']):.3f}, {float(peak_row['gnss_vel_innovation_e']):.3f})",
        f"- peak_innovation_norm_mps: {float(peak_row['gnss_vel_innovation_norm']):.3f}",
        f"- peak_nis: {float(peak_row['gnss_vel_nis']):.3f}",
        f"- peak_note: {peak_row['note']}",
    ]

    if not accepted_df.empty:
        accepted_peak_row = accepted_df.loc[accepted_df["gnss_vel_innovation_norm"].idxmax()]
        summary_lines.extend(
            [
                "=== 已接收 GNSS velocity 里最激烈的一帧 ===",
                f"- accepted_peak_time_s: {float(accepted_peak_row['time_s']):.3f}",
                f"- accepted_peak_abs_yaw_rate_radps: {abs(float(accepted_peak_row['ctx_yaw_rate_radps'])):.3f}",
                f"- accepted_peak_innovation_norm_mps: {float(accepted_peak_row['gnss_vel_innovation_norm']):.3f}",
                f"- accepted_peak_nis: {float(accepted_peak_row['gnss_vel_nis']):.3f}",
                f"- accepted_peak_lever_arm_x_m: {float(accepted_peak_row['lever_arm_x_state_m']):.4f}",
                f"- accepted_peak_lever_arm_y_m: {float(accepted_peak_row['lever_arm_y_state_m']):.4f}",
            ]
        )

    output_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def main() -> None:
    total_start = time.perf_counter()
    if not WINDOWS_CSV.exists():
        raise FileNotFoundError(f"找不到评估窗口文件: {WINDOWS_CSV}")

    cases = _pick_worst_cases(WINDOWS_CSV)
    config = _build_dev_veh_config()
    config_summary = describe_replay_config(config)

    print(f"[config] {config_summary}", flush=True)
    print("[1/3] 回放 dev/veh 主配置...", flush=True)
    history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config)
    history_base_timestamp_ms = history.steps[0].event_timestamp_ms

    manifest_rows: list[dict[str, object]] = []
    print("[2/3] 抽取 20s / 30s 最差窗口...", flush=True)
    for case in cases:
        start_timestamp_ms = int(case["start_timestamp_ms"])
        reference_timestamp_ms = int(case["reference_timestamp_ms"])
        reference_window_end_timestamp_ms = int(case["reference_window_end_timestamp_ms"])

        start_time_s = (start_timestamp_ms - history_base_timestamp_ms) * 1e-3
        reference_time_s = (reference_timestamp_ms - history_base_timestamp_ms) * 1e-3

        window_df = _build_window_dataframe(
            history,
            start_timestamp_ms=start_timestamp_ms,
            reference_timestamp_ms=reference_timestamp_ms,
            reference_window_end_timestamp_ms=reference_window_end_timestamp_ms,
            history_base_timestamp_ms=history_base_timestamp_ms,
        )
        gnss_df = window_df[window_df["gnss_vel_attempted"] > 0].copy()

        case_prefix = f"h{int(round(float(case['horizon_s']))):02d}_rank01"
        case_dir = OUTPUT_DIR / case_prefix
        case_dir.mkdir(parents=True, exist_ok=True)
        case_title = _build_case_title(case)

        full_csv_path = case_dir / f"{case_prefix}_window_full.csv"
        gnss_csv_path = case_dir / f"{case_prefix}_gnss_velocity_rows.csv"
        plot_path = case_dir / f"{case_prefix}_velocity_diagnostic.png"
        summary_path = case_dir / f"{case_prefix}_summary.txt"

        window_df.to_csv(full_csv_path, index=False)
        gnss_df[GNSS_ONLY_COLUMNS].to_csv(gnss_csv_path, index=False)
        _plot_case(
            window_df,
            gnss_df,
            case_title=case_title,
            start_time_s=start_time_s,
            reference_time_s=reference_time_s,
            output_path=plot_path,
        )
        _write_case_summary(
            case,
            window_df,
            gnss_df,
            start_time_s=start_time_s,
            reference_time_s=reference_time_s,
            config_summary=config_summary,
            output_path=summary_path,
        )

        manifest_rows.append(
            {
                "case_prefix": case_prefix,
                "horizon_s": float(case["horizon_s"]),
                "drift_m": float(case["drift_m"]),
                "course_error_deg": float(case["course_error_deg"]),
                "start_timestamp_ms": start_timestamp_ms,
                "reference_timestamp_ms": reference_timestamp_ms,
                "window_full_csv": str(full_csv_path),
                "gnss_velocity_rows_csv": str(gnss_csv_path),
                "plot_path": str(plot_path),
                "summary_path": str(summary_path),
            }
        )
        print(
            f"[case] {case_prefix}: drift={float(case['drift_m']):.2f} m, "
            f"plot={plot_path.name}",
            flush=True,
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = OUTPUT_DIR / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    summary_lines = [
        "=== dev/veh 最差 20s / 30s 速度链诊断 ===",
        f"- config: {config_summary}",
        f"- windows_csv: {WINDOWS_CSV}",
        f"- case_count: {len(manifest_df)}",
        f"- manifest_path: {manifest_path}",
    ]
    for row in manifest_rows:
        summary_lines.append(
            "- "
            f"{row['case_prefix']}: drift_m={row['drift_m']:.3f}, "
            f"course_error_deg={row['course_error_deg']:.3f}, "
            f"plot={Path(str(row['plot_path'])).name}"
        )
    summary_lines.append(f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}")

    summary_path = OUTPUT_DIR / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("[3/3] 导出完成。", flush=True)
    print(summary_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
