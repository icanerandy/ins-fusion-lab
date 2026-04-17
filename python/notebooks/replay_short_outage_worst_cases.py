"""最差 5s / 10s 短时中断窗口逐帧排查。

这个脚本的定位是“调试工具”，不是总览报告：
1. 先找出 5s / 10s 中漂得最厉害的窗口
2. 对每个窗口，同时保留两套视角
   - 人工屏蔽 GNSS 后的分叉预测轨迹
   - 同一时间段主回放里的真实量测接入 / 门控行为
3. 把每个窗口对应的图、CSV、文字摘要都落盘
"""

from __future__ import annotations

import os
import time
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
    plot_window_panels,
    run_log_files,
)
from ins_fusion.short_outage_debug import (
    build_event_refs,
    collect_snapshots_from_history,
    select_candidate_windows,
    simulate_outage_branch,
)
from ins_fusion.stable_replay_config import build_stable_replay_config, describe_replay_config


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "short_outage_worst_cases"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTAGE_HORIZONS_S = [5.0, 10.0, 20.0, 30.0]
START_STRIDE_S = 10.0
REFERENCE_MAX_HDOP = 2.0
REFERENCE_MIN_SATELLITES = 8
REFERENCE_MIN_SPEED_MPS = 5.0
REFERENCE_MAX_DELAY_S = 1.5
REFERENCE_AVERAGE_WINDOW_S = 1.0
REFERENCE_AVERAGE_MAX_FIX_COUNT = 3

FOCUS_HORIZONS_S = [5.0, 10.0]
TOP_K_PER_HORIZON = 2
WINDOW_PRE_S = 10.0
WINDOW_POST_S = 5.0


def _evaluate_short_outages(config: cpp.ReplayRunnerConfig) -> pd.DataFrame:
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
                "start_timestamp_ms": item.start_timestamp_ms,
                "start_gnss_index": item.start_gnss_index,
                "horizon_s": item.horizon_s,
                "reference_timestamp_ms": item.reference_timestamp_ms,
                "reference_window_end_timestamp_ms": item.reference_window_end_timestamp_ms,
                "start_n_m": item.start_n_m,
                "start_e_m": item.start_e_m,
                "pred_n_m": item.pred_n_m,
                "pred_e_m": item.pred_e_m,
                "ref_n_m": item.ref_n_m,
                "ref_e_m": item.ref_e_m,
                "drift_m": item.drift_m,
                "pred_speed_mps": item.pred_speed_mps,
                "ref_speed_mps": item.ref_speed_mps,
                "ref_hdop": item.ref_hdop,
                "ref_satellites": item.ref_satellites,
                "reference_fix_count": item.reference_fix_count,
                "course_error_deg": item.course_error_deg,
            }
            for item in results
        ]
    )
    if dataframe.empty:
        raise RuntimeError("短时中断评估为空，无法生成最差窗口排查")
    return dataframe


def _pick_cases(outage_df: pd.DataFrame) -> list[dict[str, float | int]]:
    cases: list[dict[str, float | int]] = []
    for horizon_s in FOCUS_HORIZONS_S:
        horizon_df = outage_df[outage_df["horizon_s"] == horizon_s].copy()
        if horizon_df.empty:
            continue
        top_df = horizon_df.sort_values("drift_m", ascending=False).head(TOP_K_PER_HORIZON)
        for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
            case = row.to_dict()
            case["rank"] = rank
            cases.append(case)
    return cases


def _plot_branch_case(
    branch_df: pd.DataFrame,
    window_df: pd.DataFrame,
    *,
    case_title: str,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    figure.suptitle(case_title)

    map_ax = axes[0]
    map_ax.plot(
        window_df["p_e"],
        window_df["p_n"],
        color="#bdbdbd",
        linewidth=1.0,
        label="main replay track",
    )
    map_ax.plot(
        branch_df["p_e"],
        branch_df["p_n"],
        color="#ff7f0e",
        linewidth=2.0,
        label="GNSS outage branch",
    )

    suppressed_gnss = branch_df[branch_df["is_suppressed_gnss"]]
    if not suppressed_gnss.empty:
        map_ax.scatter(
            suppressed_gnss["gnss_e"],
            suppressed_gnss["gnss_n"],
            s=20,
            c="#2ca02c",
            alpha=0.7,
            label="suppressed GNSS fixes",
        )

    start_row = branch_df.iloc[0]
    end_row = branch_df.iloc[-1]
    ref_rows = branch_df[branch_df["is_reference_gnss"]]
    map_ax.scatter(
        start_row["p_e"],
        start_row["p_n"],
        s=85,
        c="#1f77b4",
        marker="o",
        label="outage start",
    )
    map_ax.scatter(
        end_row["p_e"],
        end_row["p_n"],
        s=95,
        c="#ff7f0e",
        marker="s",
        label="predicted end",
    )
    if not ref_rows.empty:
        ref_row = ref_rows.iloc[-1]
        map_ax.scatter(
            ref_row["gnss_e"],
            ref_row["gnss_n"],
            s=110,
            c="#d62728",
            marker="x",
            label="reference GNSS",
        )
        map_ax.plot(
            [end_row["p_e"], ref_row["gnss_e"]],
            [end_row["p_n"], ref_row["gnss_n"]],
            linestyle="--",
            color="#d62728",
            alpha=0.8,
        )

    map_ax.set_title("分叉预测轨迹 vs 参考 GNSS")
    map_ax.set_xlabel("East [m]")
    map_ax.set_ylabel("North [m]")
    map_ax.grid(True, alpha=0.3)
    map_ax.axis("equal")
    map_ax.legend(loc="best")

    yaw_ax = axes[1]
    speed_ax = yaw_ax.twinx()
    yaw_ax.plot(
        branch_df["time_since_start_s"],
        np.unwrap(branch_df["yaw_rad"].to_numpy()),
        color="#1f77b4",
        label="branch yaw",
    )
    speed_ax.plot(
        branch_df["time_since_start_s"],
        branch_df["forward_speed_mps"],
        color="#ff7f0e",
        label="branch speed",
    )
    yaw_ax.set_title("分叉预测航向与速度")
    yaw_ax.set_xlabel("Time Since Outage Start [s]")
    yaw_ax.set_ylabel("Yaw [rad]")
    speed_ax.set_ylabel("Speed [m/s]")
    yaw_ax.grid(True, alpha=0.3)

    yaw_handles, yaw_labels = yaw_ax.get_legend_handles_labels()
    speed_handles, speed_labels = speed_ax.get_legend_handles_labels()
    yaw_ax.legend(yaw_handles + speed_handles, yaw_labels + speed_labels, loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_pre_outage_diagnostic(
    window_df: pd.DataFrame,
    *,
    case_title: str,
    outage_start_time_s: float,
    reference_time_s: float,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 2, figsize=(18, 16), constrained_layout=True)
    figure.suptitle(f"{case_title} | 起点前后诊断")

    def _mark_time(ax):
        ax.axvline(outage_start_time_s, color="#d62728", linestyle="--", alpha=0.8)
        ax.axvline(reference_time_s, color="#9467bd", linestyle=":", alpha=0.8)

    axes[0, 0].plot(window_df["p_e"], window_df["p_n"], color="#1f77b4", linewidth=1.2)
    axes[0, 0].scatter(
        window_df.iloc[0]["p_e"],
        window_df.iloc[0]["p_n"],
        c="#7f7f7f",
        s=50,
        label="window start",
    )
    start_rows = window_df[np.isclose(window_df["time_s"], outage_start_time_s, atol=0.03)]
    if not start_rows.empty:
        axes[0, 0].scatter(
            start_rows.iloc[-1]["p_e"],
            start_rows.iloc[-1]["p_n"],
            c="#d62728",
            s=70,
            label="outage start",
        )
    ref_rows = window_df[np.isclose(window_df["time_s"], reference_time_s, atol=0.03)]
    if not ref_rows.empty:
        axes[0, 0].scatter(
            ref_rows.iloc[-1]["p_e"],
            ref_rows.iloc[-1]["p_n"],
            c="#9467bd",
            s=70,
            label="reference time",
        )
    axes[0, 0].set_title("局部轨迹")
    axes[0, 0].set_xlabel("East [m]")
    axes[0, 0].set_ylabel("North [m]")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    yaw_axis = axes[0, 1]
    yaw_axis.plot(
        window_df["time_s"],
        np.unwrap(window_df["yaw_rad"].to_numpy()),
        label="fused yaw",
        color="#1f77b4",
    )
    course_points = window_df[window_df["gnss_course_attempted"]]
    if not course_points.empty:
        yaw_axis.scatter(
            course_points["time_s"],
            np.unwrap(course_points["gnss_course_measured_rad"].to_numpy()),
            s=18,
            c="#2ca02c",
            label="gnss course",
        )
    yaw_axis.set_title("航向与 GNSS 航迹角")
    yaw_axis.set_xlabel("Time [s]")
    yaw_axis.set_ylabel("Angle [rad]")
    yaw_axis.grid(True, alpha=0.3)
    _mark_time(yaw_axis)
    yaw_axis.legend(loc="best")

    speed_axis = axes[1, 0]
    speed_axis.plot(
        window_df["time_s"],
        window_df["forward_speed_mps"],
        label="fused forward",
        color="#1f77b4",
    )
    speed_axis.plot(
        window_df["time_s"],
        window_df["ctx_wheel_speed_mps"],
        label="wheel speed",
        color="#ff7f0e",
        alpha=0.9,
    )
    gnss_speed_attempted = window_df[window_df["gnss_vel_attempted"]]
    if not gnss_speed_attempted.empty:
        gnss_speed_norm = np.sqrt(
            gnss_speed_attempted["gnss_vel_measured_n"] ** 2 +
            gnss_speed_attempted["gnss_vel_measured_e"] ** 2
        )
        speed_axis.scatter(
            gnss_speed_attempted["time_s"],
            gnss_speed_norm,
            s=18,
            c="#2ca02c",
            label="gnss speed",
        )
    speed_axis.set_title("前向速度对比")
    speed_axis.set_xlabel("Time [s]")
    speed_axis.set_ylabel("Speed [m/s]")
    speed_axis.grid(True, alpha=0.3)
    _mark_time(speed_axis)
    speed_axis.legend(loc="best")

    axes[1, 1].plot(
        window_df["time_s"],
        window_df["gnss_pos_innovation_norm"],
        label="gnss pos innovation",
    )
    axes[1, 1].plot(
        window_df["time_s"],
        window_df["gnss_vel_innovation_norm"],
        label="gnss vel innovation",
    )
    axes[1, 1].plot(
        window_df["time_s"],
        np.abs(window_df["gnss_course_innovation_rad"]),
        label="|gnss course innovation|",
    )
    axes[1, 1].set_title("GNSS 创新")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].grid(True, alpha=0.3)
    _mark_time(axes[1, 1])
    axes[1, 1].legend(loc="best")

    axes[2, 0].plot(window_df["time_s"], window_df["gnss_pos_nis"], label="gnss pos NIS")
    axes[2, 0].plot(window_df["time_s"], window_df["gnss_vel_nis"], label="gnss vel NIS")
    axes[2, 0].plot(window_df["time_s"], window_df["gnss_course_nis"], label="gnss course NIS")
    axes[2, 0].plot(window_df["time_s"], window_df["wheel_nis"], label="wheel NIS")
    axes[2, 0].plot(window_df["time_s"], window_df["nhc_nis"], label="nhc NIS")
    axes[2, 0].set_title("量测 NIS")
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 0].grid(True, alpha=0.3)
    _mark_time(axes[2, 0])
    axes[2, 0].legend(loc="best")

    axes[2, 1].plot(
        window_df["time_s"],
        window_df["ctx_accel_abs_error_mps2"],
        label="||a|-g|",
    )
    axes[2, 1].plot(
        window_df["time_s"],
        np.abs(window_df["ctx_longitudinal_accel_mps2"]),
        label="|a_long|",
    )
    axes[2, 1].plot(
        window_df["time_s"],
        np.abs(window_df["ctx_lateral_accel_mps2"]),
        label="|a_lat|",
    )
    axes[2, 1].plot(
        window_df["time_s"],
        window_df["ctx_gyro_abs_radps"],
        label="|gyro|",
    )
    axes[2, 1].plot(
        window_df["time_s"],
        np.abs(window_df["ctx_yaw_rate_radps"]),
        label="|yaw rate|",
    )
    axes[2, 1].set_title("工况量")
    axes[2, 1].set_xlabel("Time [s]")
    axes[2, 1].grid(True, alpha=0.3)
    _mark_time(axes[2, 1])
    axes[2, 1].legend(loc="best")

    axes[3, 0].plot(
        window_df["time_s"],
        window_df["ctx_static_candidate"].astype(float),
        label="ctx_static_candidate",
    )
    axes[3, 0].plot(
        window_df["time_s"],
        window_df["ctx_low_dynamic_tilt_candidate"].astype(float),
        label="ctx_low_dynamic_tilt_candidate",
    )
    axes[3, 0].plot(
        window_df["time_s"],
        window_df["ctx_high_dynamic_turn"].astype(float),
        label="ctx_high_dynamic_turn",
    )
    axes[3, 0].plot(
        window_df["time_s"],
        window_df["ctx_gnss_outage_active"].astype(float),
        label="ctx_gnss_outage_active",
    )
    axes[3, 0].plot(
        window_df["time_s"],
        window_df["ctx_nhc_outage_initial_hold_active"].astype(float),
        label="ctx_nhc_outage_hold",
    )
    axes[3, 0].set_title("工况上下文")
    axes[3, 0].set_xlabel("Time [s]")
    axes[3, 0].set_ylim(-0.1, 1.2)
    axes[3, 0].grid(True, alpha=0.3)
    _mark_time(axes[3, 0])
    axes[3, 0].legend(loc="best")

    axes[3, 1].plot(
        window_df["time_s"],
        window_df["policy_allow_nhc"].astype(float),
        label="policy_allow_nhc",
    )
    axes[3, 1].plot(
        window_df["time_s"],
        window_df["policy_allow_tilt_leveling"].astype(float),
        label="policy_allow_tilt_leveling",
    )
    axes[3, 1].plot(
        window_df["time_s"],
        window_df["gnss_position_applied"].astype(float),
        label="gnss_position_applied",
    )
    axes[3, 1].plot(
        window_df["time_s"],
        window_df["gnss_velocity_applied"].astype(float),
        label="gnss_velocity_applied",
    )
    axes[3, 1].plot(
        window_df["time_s"],
        window_df["gnss_course_applied"].astype(float),
        label="gnss_course_applied",
    )
    axes[3, 1].plot(
        window_df["time_s"],
        window_df["nhc_applied"].astype(float),
        label="nhc_applied",
    )
    axes[3, 1].plot(
        window_df["time_s"],
        window_df["tilt_applied"].astype(float),
        label="tilt_applied",
    )
    axes[3, 1].plot(
        window_df["time_s"],
        window_df["measurement_rejected"].astype(float),
        label="measurement_rejected",
    )
    axes[3, 1].set_title("策略放行与实际更新")
    axes[3, 1].set_xlabel("Time [s]")
    axes[3, 1].set_ylim(-0.1, 1.2)
    axes[3, 1].grid(True, alpha=0.3)
    _mark_time(axes[3, 1])
    axes[3, 1].legend(loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _build_key_events_csv(window_df: pd.DataFrame) -> pd.DataFrame:
    key_mask = (
        window_df["measurement_rejected"] |
        window_df["gnss_pos_attempted"] |
        window_df["gnss_vel_attempted"] |
        window_df["gnss_course_attempted"] |
        window_df["wheel_attempted"] |
        window_df["nhc_attempted"] |
        window_df["static_detected"]
    )
    key_columns = [
        "time_s",
        "event_kind",
        "note",
        "p_n",
        "p_e",
        "yaw_rad",
        "forward_speed_mps",
        "lateral_speed_mps",
        "vertical_speed_mps",
        "wheel_attempted",
        "wheel_accepted",
        "wheel_nis",
        "gnss_pos_attempted",
        "gnss_pos_accepted",
        "gnss_pos_innovation_norm",
        "gnss_pos_nis",
        "gnss_vel_attempted",
        "gnss_vel_accepted",
        "gnss_vel_innovation_norm",
        "gnss_vel_nis",
        "gnss_course_attempted",
        "gnss_course_accepted",
        "gnss_course_nis",
        "nhc_attempted",
        "nhc_accepted",
        "nhc_nis",
        "static_detected",
        "ctx_gnss_outage_active",
        "ctx_static_candidate",
        "ctx_low_dynamic_tilt_candidate",
        "ctx_high_dynamic_turn",
        "ctx_nhc_outage_initial_hold_active",
        "policy_allow_nhc",
        "policy_allow_tilt_leveling",
        "policy_nhc_lateral_noise_scale",
        "policy_nhc_vertical_noise_scale",
        "measurement_rejected",
    ]
    return window_df.loc[key_mask, key_columns].copy()


def _format_case_summary(
    case: dict[str, float | int],
    *,
    start_fix,
    branch_df: pd.DataFrame,
    outage_window_df: pd.DataFrame,
    pre_outage_window_df: pd.DataFrame,
    window_start_s: float,
    window_end_s: float,
) -> str:
    pred_end = branch_df.iloc[-1]
    ref_rows = branch_df[branch_df["is_reference_gnss"]]
    ref_row = ref_rows.iloc[-1] if not ref_rows.empty else None

    lines = [
        "=== 最差短时中断窗口 ===",
        f"- horizon_s: {float(case['horizon_s']):.1f}",
        f"- rank: {int(case['rank'])}",
        f"- start_timestamp_ms: {int(case['start_timestamp_ms'])}",
        f"- reference_timestamp_ms: {int(case['reference_timestamp_ms'])}",
        f"- reference_window_end_timestamp_ms: {int(case['reference_window_end_timestamp_ms'])}",
        f"- drift_m: {float(case['drift_m']):.3f}",
        f"- course_error_deg: {float(case['course_error_deg']):.3f}",
        f"- start_hdop: {start_fix.hdop:.3f}",
        f"- start_satellites: {start_fix.satellites_used}",
        f"- ref_hdop: {float(case['ref_hdop']):.3f}",
        f"- ref_satellites: {int(case['ref_satellites'])}",
        f"- reference_fix_count: {int(case['reference_fix_count'])}",
        f"- window_time_range_s: [{window_start_s:.3f}, {window_end_s:.3f}]",
        f"- outage_window_rows: {len(outage_window_df)}",
        f"- pre_outage_window_rows: {len(pre_outage_window_df)}",
        f"- gnss_pos_attempted_in_window: {int(outage_window_df['gnss_pos_attempted'].sum())}",
        f"- gnss_pos_accepted_in_window: {int(outage_window_df['gnss_pos_accepted'].sum())}",
        f"- gnss_pos_rejected_in_window: {int((outage_window_df['gnss_pos_attempted'] & (~outage_window_df['gnss_pos_accepted'])).sum())}",
        f"- gnss_vel_attempted_in_window: {int(outage_window_df['gnss_vel_attempted'].sum())}",
        f"- gnss_vel_accepted_in_window: {int(outage_window_df['gnss_vel_accepted'].sum())}",
        f"- gnss_course_attempted_in_window: {int(outage_window_df['gnss_course_attempted'].sum())}",
        f"- gnss_course_accepted_in_window: {int(outage_window_df['gnss_course_accepted'].sum())}",
        f"- wheel_attempted_in_window: {int(outage_window_df['wheel_attempted'].sum())}",
        f"- wheel_accepted_in_window: {int(outage_window_df['wheel_accepted'].sum())}",
        f"- nhc_attempted_in_window: {int(outage_window_df['nhc_attempted'].sum())}",
        f"- nhc_accepted_in_window: {int(outage_window_df['nhc_accepted'].sum())}",
        f"- measurement_rejected_in_window: {int(outage_window_df['measurement_rejected'].sum())}",
        f"- max_gnss_pos_nis_in_window: {float(outage_window_df['gnss_pos_nis'].max()):.3f}",
        f"- max_gnss_vel_nis_in_window: {float(outage_window_df['gnss_vel_nis'].max()):.3f}",
        f"- max_gnss_course_nis_in_window: {float(outage_window_df['gnss_course_nis'].max()):.3f}",
        f"- max_wheel_nis_in_window: {float(outage_window_df['wheel_nis'].max()):.3f}",
        f"- max_nhc_nis_in_window: {float(outage_window_df['nhc_nis'].max()):.3f}",
        f"- pre_max_gnss_pos_nis: {float(pre_outage_window_df['gnss_pos_nis'].max()):.3f}",
        f"- pre_max_gnss_vel_nis: {float(pre_outage_window_df['gnss_vel_nis'].max()):.3f}",
        f"- pre_max_gnss_course_nis: {float(pre_outage_window_df['gnss_course_nis'].max()):.3f}",
        f"- pre_max_wheel_nis: {float(pre_outage_window_df['wheel_nis'].max()):.3f}",
        f"- pre_max_nhc_nis: {float(pre_outage_window_df['nhc_nis'].max()):.3f}",
        f"- pre_max_abs_lateral_speed_mps: {float(pre_outage_window_df['lateral_speed_mps'].abs().max()):.3f}",
        f"- pre_max_abs_vertical_speed_mps: {float(pre_outage_window_df['vertical_speed_mps'].abs().max()):.3f}",
        f"- pre_ctx_high_dynamic_turn_count: {int(pre_outage_window_df['ctx_high_dynamic_turn'].sum())}",
        f"- pre_policy_allow_nhc_count: {int(pre_outage_window_df['policy_allow_nhc'].sum())}",
        f"- pre_policy_allow_tilt_leveling_count: {int(pre_outage_window_df['policy_allow_tilt_leveling'].sum())}",
        f"- branch_end_position_ne_m: ({float(pred_end['p_n']):.3f}, {float(pred_end['p_e']):.3f})",
    ]

    pre_course_rows = pre_outage_window_df[pre_outage_window_df["gnss_course_attempted"]]
    if not pre_course_rows.empty:
        lines.append(
            "- pre_mean_abs_course_innovation_deg: "
            f"{float(np.degrees(pre_course_rows['gnss_course_innovation_rad'].abs().mean())):.3f}"
        )
        lines.append(
            "- pre_max_abs_course_innovation_deg: "
            f"{float(np.degrees(pre_course_rows['gnss_course_innovation_rad'].abs().max())):.3f}"
        )

    if ref_row is not None:
        lines.extend(
            [
                f"- reference_position_ne_m: ({float(ref_row['gnss_n']):.3f}, {float(ref_row['gnss_e']):.3f})",
                f"- branch_end_to_reference_m: {float(case['drift_m']):.3f}",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    total_start = time.perf_counter()
    config = build_stable_replay_config(enable_progress_log=False)
    print(f"[config] {describe_replay_config(config)}", flush=True)

    print("[1/5] 加载原始数据集...", flush=True)
    dataset = cpp.load_replay_dataset(
        str(WHEEL_SPEED_LOG),
        str(IMU_LOG),
        str(GNSS_JSON_LOG),
        True,
    )

    print("[2/5] 回放当前稳定配置...", flush=True)
    history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config)
    history_base_timestamp_ms = history.steps[0].event_timestamp_ms

    print("[3/5] 评估短时中断并筛最差窗口...", flush=True)
    outage_df = _evaluate_short_outages(config)
    cases = _pick_cases(outage_df)
    if not cases:
        raise RuntimeError("没有找到 5s / 10s 的最差窗口")

    print("[4/5] 构造分叉快照索引...", flush=True)
    events = build_event_refs(dataset)
    candidates = select_candidate_windows(
        dataset,
        events,
        horizons_s=OUTAGE_HORIZONS_S,
        start_stride_s=START_STRIDE_S,
        reference_max_hdop=REFERENCE_MAX_HDOP,
        reference_min_satellites=REFERENCE_MIN_SATELLITES,
        reference_min_speed_mps=REFERENCE_MIN_SPEED_MPS,
        reference_max_delay_s=REFERENCE_MAX_DELAY_S,
    )
    snapshots = collect_snapshots_from_history(dataset, events, candidates, history)
    candidate_by_start_ts = {
        candidate.start_timestamp_ms: candidate
        for candidate in candidates
    }
    snapshot_by_start_ts = {
        snapshot["candidate"].start_timestamp_ms: snapshot
        for snapshot in snapshots
    }

    manifest_rows: list[dict[str, float | int | str]] = []

    print("[5/5] 逐个窗口输出图和摘要...", flush=True)
    for case in cases:
        start_timestamp_ms = int(case["start_timestamp_ms"])
        horizon_s = float(case["horizon_s"])
        rank = int(case["rank"])

        candidate = candidate_by_start_ts[start_timestamp_ms]
        snapshot = snapshot_by_start_ts[start_timestamp_ms]
        start_fix = dataset.local_gnss_measurements[candidate.start_gnss_index]

        branch_rows, _reference_measurement = simulate_outage_branch(
            snapshot,
            candidate,
            horizon_s=horizon_s,
            dataset=dataset,
            events=events,
            config=config,
            history_base_timestamp_ms=history_base_timestamp_ms,
            reference_max_hdop=REFERENCE_MAX_HDOP,
            reference_min_satellites=REFERENCE_MIN_SATELLITES,
            reference_min_speed_mps=REFERENCE_MIN_SPEED_MPS,
            reference_average_window_s=REFERENCE_AVERAGE_WINDOW_S,
            reference_average_max_fix_count=REFERENCE_AVERAGE_MAX_FIX_COUNT,
        )
        branch_df = pd.DataFrame(branch_rows)

        start_time_s = (start_timestamp_ms - history_base_timestamp_ms) * 1e-3
        reference_time_s = (int(case["reference_timestamp_ms"]) - history_base_timestamp_ms) * 1e-3
        reference_window_end_time_s = (
            int(case["reference_window_end_timestamp_ms"]) - history_base_timestamp_ms
        ) * 1e-3
        window_start_s = max(0.0, start_time_s - WINDOW_PRE_S)
        window_end_s = reference_window_end_time_s + WINDOW_POST_S

        window_df = history_to_dataframe(
            history,
            start_time_s=window_start_s,
            end_time_s=window_end_s,
        )
        outage_window_df = window_df[
            (window_df["time_s"] >= start_time_s) &
            (window_df["time_s"] <= reference_time_s)
        ].copy()
        pre_outage_window_df = window_df[
            (window_df["time_s"] >= window_start_s) &
            (window_df["time_s"] <= start_time_s)
        ].copy()

        case_prefix = f"h{int(round(horizon_s)):02d}_rank{rank:02d}"
        case_dir = OUTPUT_DIR / case_prefix
        case_dir.mkdir(parents=True, exist_ok=True)

        case_title = (
            f"{int(round(horizon_s))}s 最差窗口 #{rank} | "
            f"drift={float(case['drift_m']):.1f} m | "
            f"course_err={float(case['course_error_deg']):.2f} deg"
        )

        branch_plot_path = case_dir / f"{case_prefix}_branch.png"
        _plot_branch_case(
            branch_df,
            window_df,
            case_title=case_title,
            output_path=branch_plot_path,
        )

        window_plot = plot_window_panels(
            window_df,
            start_time_s=window_start_s,
            end_time_s=window_end_s,
            title_prefix=case_title,
            marker_times_s=[
                (start_time_s, "失锁起点", "#d62728"),
                (reference_time_s, "参考终点", "#9467bd"),
            ],
        )
        window_plot_path = case_dir / f"{case_prefix}_window.png"
        window_plot.savefig(window_plot_path, dpi=150)
        import matplotlib.pyplot as plt

        plt.close(window_plot)

        diagnostic_plot_path = case_dir / f"{case_prefix}_diagnostic.png"
        _plot_pre_outage_diagnostic(
            window_df,
            case_title=case_title,
            outage_start_time_s=start_time_s,
            reference_time_s=reference_time_s,
            output_path=diagnostic_plot_path,
        )

        key_events_df = _build_key_events_csv(window_df)
        key_events_path = case_dir / f"{case_prefix}_key_events.csv"
        key_events_df.to_csv(key_events_path, index=False)

        branch_csv_path = case_dir / f"{case_prefix}_branch.csv"
        branch_df.to_csv(branch_csv_path, index=False)

        window_csv_path = case_dir / f"{case_prefix}_window.csv"
        window_df.to_csv(window_csv_path, index=False)

        summary_text = _format_case_summary(
            case,
            start_fix=start_fix,
            branch_df=branch_df,
            outage_window_df=outage_window_df,
            pre_outage_window_df=pre_outage_window_df,
            window_start_s=window_start_s,
            window_end_s=window_end_s,
        )
        summary_path = case_dir / f"{case_prefix}_summary.txt"
        summary_path.write_text(summary_text, encoding="utf-8")

        manifest_rows.append(
            {
                "case_prefix": case_prefix,
                "horizon_s": horizon_s,
                "rank": rank,
                "start_timestamp_ms": start_timestamp_ms,
                "reference_timestamp_ms": int(case["reference_timestamp_ms"]),
                "reference_window_end_timestamp_ms": int(case["reference_window_end_timestamp_ms"]),
                "reference_fix_count": int(case["reference_fix_count"]),
                "drift_m": float(case["drift_m"]),
                "course_error_deg": float(case["course_error_deg"]),
                "summary_path": str(summary_path),
                "branch_plot_path": str(branch_plot_path),
                "window_plot_path": str(window_plot_path),
                "diagnostic_plot_path": str(diagnostic_plot_path),
            }
        )

        print(
            f"[case] {case_prefix}: drift={float(case['drift_m']):.2f} m, "
            f"branch_plot={branch_plot_path.name}, "
            f"window_plot={window_plot_path.name}, "
            f"diagnostic_plot={diagnostic_plot_path.name}",
            flush=True,
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = OUTPUT_DIR / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    summary_lines = [
        "=== 最差 5s / 10s 短时中断窗口清单 ===",
        f"- config: {describe_replay_config(config)}",
        f"- reference_average_window_s: {REFERENCE_AVERAGE_WINDOW_S:.1f}",
        f"- reference_average_max_fix_count: {REFERENCE_AVERAGE_MAX_FIX_COUNT}",
        f"- case_count: {len(manifest_df)}",
        f"- manifest_path: {manifest_path}",
    ]
    for row in manifest_rows:
        summary_lines.append(
            "- "
            f"{row['case_prefix']}: drift_m={row['drift_m']:.3f}, "
            f"course_error_deg={row['course_error_deg']:.3f}, "
            f"reference_fix_count={row['reference_fix_count']}, "
            f"window_plot={Path(str(row['window_plot_path'])).name}"
        )
    summary_lines.append(f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}")
    summary_text = "\n".join(summary_lines) + "\n"
    summary_path = OUTPUT_DIR / "summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")

    print(summary_text, flush=True)
    print(f"已保存清单: {manifest_path}", flush=True)
    print(f"已保存摘要: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
