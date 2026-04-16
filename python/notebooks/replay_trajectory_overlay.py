"""全程 GNSS 轨迹与融合轨迹叠加图。

这张图的目标不是替代短时中断统计，而是补一个非常直观的视角：
1. 当前融合轨迹整体有没有贴着 GNSS 走
2. 哪些地方 GNSS 明显被拒绝了
3. 5 s / 10 s 最差短时中断窗口分布在整条路线的哪里
"""

from __future__ import annotations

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
from ins_fusion.analysis import _configure_matplotlib_fonts, _prepare_matplotlib_cache_dir, run_log_files
from ins_fusion.stable_replay_config import build_stable_replay_config, describe_replay_config


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "trajectory_overlay"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTAGE_HORIZONS_S = [5.0, 10.0, 20.0, 30.0]
START_STRIDE_S = 10.0
REFERENCE_MAX_HDOP = 2.0
REFERENCE_MIN_SATELLITES = 8
REFERENCE_MIN_SPEED_MPS = 5.0
REFERENCE_MAX_DELAY_S = 1.5
REFERENCE_AVERAGE_WINDOW_S = 1.0
REFERENCE_AVERAGE_MAX_FIX_COUNT = 3
TOP_K_PER_HORIZON = 3
TRACK_BREAK_GNSS_INNOVATION_M = 100.0


def _iter_last_step_per_timestamp(history: cpp.ReplayHistory):
    last_step = None
    for step in history.steps:
        if last_step is None:
            last_step = step
            continue

        if step.event_timestamp_ms != last_step.event_timestamp_ms:
            yield last_step

        last_step = step

    if last_step is not None:
        yield last_step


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
        raise RuntimeError("短时中断评估为空，无法生成叠加图")
    return dataframe


def _build_track_series(history: cpp.ReplayHistory) -> dict[str, object]:
    fused_segments: list[dict[str, list[float]]] = []
    current_segment_e: list[float] = []
    current_segment_n: list[float] = []
    accepted_gnss_e: list[float] = []
    accepted_gnss_n: list[float] = []
    rejected_gnss_e: list[float] = []
    rejected_gnss_n: list[float] = []
    reacquire_e: list[float] = []
    reacquire_n: list[float] = []
    large_correction_e: list[float] = []
    large_correction_n: list[float] = []
    break_events: list[dict[str, float | str]] = []

    base_timestamp_ms = history.steps[0].event_timestamp_ms
    for step in _iter_last_step_per_timestamp(history):
        current_time_s = (step.event_timestamp_ms - base_timestamp_ms) * 1e-3
        gnss_pos_innovation_norm = (
            step.debug.gnss_position.innovation.x ** 2 +
            step.debug.gnss_position.innovation.y ** 2 +
            step.debug.gnss_position.innovation.z ** 2
        ) ** 0.5

        break_reason = None
        if "apply gnss re-acquisition reset" in step.note:
            break_reason = "reacquire_reset"
        elif (
            step.debug.gnss_position.accepted and
            gnss_pos_innovation_norm >= TRACK_BREAK_GNSS_INNOVATION_M
        ):
            break_reason = "large_gnss_position_correction"

        if break_reason and current_segment_e:
            fused_segments.append({"e": current_segment_e, "n": current_segment_n})
            current_segment_e = []
            current_segment_n = []
            break_events.append(
                {
                    "time_s": current_time_s,
                    "east_m": step.state.position_ned_m.y,
                    "north_m": step.state.position_ned_m.x,
                    "reason": break_reason,
                    "gnss_pos_innovation_norm_m": gnss_pos_innovation_norm,
                }
            )

            if break_reason == "large_gnss_position_correction":
                large_correction_e.append(step.state.position_ned_m.y)
                large_correction_n.append(step.state.position_ned_m.x)

        current_segment_e.append(step.state.position_ned_m.y)
        current_segment_n.append(step.state.position_ned_m.x)

        if step.debug.gnss_position.attempted:
            if step.debug.gnss_position.accepted:
                accepted_gnss_e.append(step.debug.gnss_position.measured.y)
                accepted_gnss_n.append(step.debug.gnss_position.measured.x)
            else:
                rejected_gnss_e.append(step.debug.gnss_position.measured.y)
                rejected_gnss_n.append(step.debug.gnss_position.measured.x)

        if "apply gnss re-acquisition reset" in step.note:
            reacquire_e.append(step.state.position_ned_m.y)
            reacquire_n.append(step.state.position_ned_m.x)

    if current_segment_e:
        fused_segments.append({"e": current_segment_e, "n": current_segment_n})

    return {
        "base_timestamp_ms": base_timestamp_ms,
        "fused_segments": fused_segments,
        "accepted_gnss_e": accepted_gnss_e,
        "accepted_gnss_n": accepted_gnss_n,
        "rejected_gnss_e": rejected_gnss_e,
        "rejected_gnss_n": rejected_gnss_n,
        "reacquire_e": reacquire_e,
        "reacquire_n": reacquire_n,
        "large_correction_e": large_correction_e,
        "large_correction_n": large_correction_n,
        "break_events": break_events,
    }


def _top_windows(dataframe: pd.DataFrame, horizon_s: float, top_k: int) -> pd.DataFrame:
    horizon_df = dataframe[dataframe["horizon_s"] == horizon_s].copy()
    if horizon_df.empty:
        return horizon_df
    return horizon_df.sort_values("drift_m", ascending=False).head(top_k).reset_index(drop=True)


def main() -> None:
    total_start = time.perf_counter()
    config = build_stable_replay_config(enable_progress_log=False)
    print(f"[config] {describe_replay_config(config)}", flush=True)

    print("[1/4] 加载原始数据集...", flush=True)
    dataset = cpp.load_replay_dataset(
        str(WHEEL_SPEED_LOG),
        str(IMU_LOG),
        str(GNSS_JSON_LOG),
        True,
    )

    print("[2/4] 回放当前稳定配置...", flush=True)
    history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config)

    print("[3/4] 评估短时中断并提取最差窗口...", flush=True)
    outage_df = _evaluate_short_outages(config)
    top_5s = _top_windows(outage_df, 5.0, TOP_K_PER_HORIZON)
    top_10s = _top_windows(outage_df, 10.0, TOP_K_PER_HORIZON)

    print("[4/4] 画全程叠加图...", flush=True)
    track = _build_track_series(history)

    useful_gnss = [
        measurement for measurement in dataset.local_gnss_measurements
        if measurement.useful and measurement.has_position
    ]
    gnss_time_s = [
        (measurement.timestamp_ms - track["base_timestamp_ms"]) * 1e-3
        for measurement in dataset.local_gnss_measurements
    ]
    gnss_useful = [
        1.0 if measurement.useful else 0.0
        for measurement in dataset.local_gnss_measurements
    ]
    gnss_hdop = [measurement.hdop for measurement in dataset.local_gnss_measurements]

    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(13, 12), constrained_layout=True)

    track_ax = axes[0]
    track_ax.plot(
        [measurement.position_ned_m.y for measurement in useful_gnss],
        [measurement.position_ned_m.x for measurement in useful_gnss],
        color="#bdbdbd",
        linewidth=1.1,
        alpha=0.85,
        label="useful GNSS",
    )
    for segment_index, segment in enumerate(track["fused_segments"]):
        track_ax.plot(
            segment["e"],
            segment["n"],
            color="#1f77b4",
            linewidth=1.4,
            label="fused track" if segment_index == 0 else None,
        )
    if track["accepted_gnss_e"]:
        track_ax.scatter(
            track["accepted_gnss_e"],
            track["accepted_gnss_n"],
            s=10,
            c="#2ca02c",
            alpha=0.6,
            label="accepted GNSS update",
        )
    if track["rejected_gnss_e"]:
        track_ax.scatter(
            track["rejected_gnss_e"],
            track["rejected_gnss_n"],
            s=20,
            c="#d62728",
            marker="x",
            alpha=0.65,
            label="rejected GNSS update",
        )
    if track["reacquire_e"]:
        track_ax.scatter(
            track["reacquire_e"],
            track["reacquire_n"],
            s=90,
            c="#9467bd",
            marker="*",
            label="GNSS reacquire reset",
        )
    if track["large_correction_e"]:
        track_ax.scatter(
            track["large_correction_e"],
            track["large_correction_n"],
            s=80,
            c="#17becf",
            marker="P",
            label="large GNSS correction break",
        )

    for rank, row in top_5s.iterrows():
        track_ax.scatter(
            row["start_e_m"],
            row["start_n_m"],
            s=85,
            c="#ff7f0e",
            marker="^",
            edgecolors="black",
            linewidths=0.8,
            label="worst 5s start" if rank == 0 else None,
        )
        track_ax.annotate(
            f"5s#{rank + 1} {row['drift_m']:.1f}m",
            xy=(row["start_e_m"], row["start_n_m"]),
            xytext=(6, 6),
            textcoords="offset points",
            color="#ff7f0e",
            fontsize=9,
            weight="bold",
        )

    for rank, row in top_10s.iterrows():
        track_ax.scatter(
            row["start_e_m"],
            row["start_n_m"],
            s=85,
            c="#8c564b",
            marker="D",
            edgecolors="black",
            linewidths=0.8,
            label="worst 10s start" if rank == 0 else None,
        )
        track_ax.annotate(
            f"10s#{rank + 1} {row['drift_m']:.1f}m",
            xy=(row["start_e_m"], row["start_n_m"]),
            xytext=(6, -14),
            textcoords="offset points",
            color="#8c564b",
            fontsize=9,
            weight="bold",
        )

    track_ax.set_title("GNSS 原始轨迹与融合轨迹叠加")
    track_ax.set_xlabel("East [m]")
    track_ax.set_ylabel("North [m]")
    track_ax.grid(True, alpha=0.3)
    track_ax.axis("equal")
    track_ax.legend(loc="best")

    time_ax = axes[1]
    time_ax.step(
        gnss_time_s,
        gnss_useful,
        where="post",
        color="#2ca02c",
        linewidth=1.2,
        label="GNSS useful",
    )
    hdop_ax = time_ax.twinx()
    hdop_ax.plot(
        gnss_time_s,
        gnss_hdop,
        color="#1f77b4",
        alpha=0.75,
        label="HDOP",
    )

    break_labels_shown: set[str] = set()
    for break_event in track["break_events"]:
        if break_event["reason"] == "reacquire_reset":
            color = "#9467bd"
            label = "reacquire reset"
            line_style = "-."
        else:
            color = "#17becf"
            label = "large correction"
            line_style = "--"

        show_label = label not in break_labels_shown
        break_labels_shown.add(label)
        time_ax.axvline(
            break_event["time_s"],
            color=color,
            linestyle=line_style,
            alpha=0.55,
            label=label if show_label else None,
        )

    for rank, row in top_5s.iterrows():
        start_time_s = (row["start_timestamp_ms"] - track["base_timestamp_ms"]) * 1e-3
        time_ax.axvline(start_time_s, color="#ff7f0e", linestyle="--", alpha=0.7)
        time_ax.annotate(
            f"5s#{rank + 1}",
            xy=(start_time_s, 1.02),
            xycoords=("data", "axes fraction"),
            xytext=(4, 0),
            textcoords="offset points",
            color="#ff7f0e",
            fontsize=9,
        )

    for rank, row in top_10s.iterrows():
        start_time_s = (row["start_timestamp_ms"] - track["base_timestamp_ms"]) * 1e-3
        time_ax.axvline(start_time_s, color="#8c564b", linestyle=":", alpha=0.7)
        time_ax.annotate(
            f"10s#{rank + 1}",
            xy=(start_time_s, 0.92),
            xycoords=("data", "axes fraction"),
            xytext=(4, 0),
            textcoords="offset points",
            color="#8c564b",
            fontsize=9,
        )

    time_ax.set_title("GNSS useful / HDOP 与最差窗口起点")
    time_ax.set_xlabel("Time [s]")
    time_ax.set_ylabel("GNSS useful")
    time_ax.set_ylim(-0.05, 1.15)
    time_ax.grid(True, alpha=0.3)
    hdop_ax.set_ylabel("HDOP")

    time_handles, time_labels = time_ax.get_legend_handles_labels()
    hdop_handles, hdop_labels = hdop_ax.get_legend_handles_labels()
    time_ax.legend(time_handles + hdop_handles, time_labels + hdop_labels, loc="best")

    image_path = OUTPUT_DIR / "trajectory_overlay.png"
    figure.savefig(image_path, dpi=150)
    plt.close(figure)

    summary_lines = [
        "=== 全程轨迹叠加摘要 ===",
        f"- config: {describe_replay_config(config)}",
        f"- reference_average_window_s: {REFERENCE_AVERAGE_WINDOW_S:.1f}",
        f"- reference_average_max_fix_count: {REFERENCE_AVERAGE_MAX_FIX_COUNT}",
        f"- useful_gnss_count: {len(useful_gnss)}",
        f"- fused_segment_count: {len(track['fused_segments'])}",
        f"- gnss_pos_accept_count: {len(track['accepted_gnss_e'])}",
        f"- gnss_pos_reject_count: {len(track['rejected_gnss_e'])}",
        f"- gnss_reacquire_reset_count: {len(track['reacquire_e'])}",
        f"- large_gnss_correction_break_count: {len(track['large_correction_e'])}",
        f"- image_path: {image_path}",
        "=== Track Break Events ===",
    ]
    for break_event in track["break_events"]:
        summary_lines.append(
            "- "
            f"time_s={break_event['time_s']:.3f}, "
            f"reason={break_event['reason']}, "
            "gnss_pos_innovation_norm_m="
            f"{break_event['gnss_pos_innovation_norm_m']:.3f}"
        )

    summary_lines.extend(
        [
        "=== Worst 5s Windows ===",
        ]
    )
    for rank, row in top_5s.iterrows():
        summary_lines.append(
            "- "
            f"rank={rank + 1}, start_ts={int(row['start_timestamp_ms'])}, "
            f"drift_m={row['drift_m']:.3f}, ref_hdop={row['ref_hdop']:.3f}, "
            f"reference_fix_count={int(row['reference_fix_count'])}, "
            f"course_error_deg={row['course_error_deg']:.3f}"
        )

    summary_lines.append("=== Worst 10s Windows ===")
    for rank, row in top_10s.iterrows():
        summary_lines.append(
            "- "
            f"rank={rank + 1}, start_ts={int(row['start_timestamp_ms'])}, "
            f"drift_m={row['drift_m']:.3f}, ref_hdop={row['ref_hdop']:.3f}, "
            f"reference_fix_count={int(row['reference_fix_count'])}, "
            f"course_error_deg={row['course_error_deg']:.3f}"
        )

    summary_lines.append(f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}")
    summary_text = "\n".join(summary_lines) + "\n"

    summary_path = OUTPUT_DIR / "summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")

    top_windows_csv = OUTPUT_DIR / "top_windows.csv"
    pd.concat(
        [
            top_5s.assign(rank=lambda df: range(1, len(df) + 1)),
            top_10s.assign(rank=lambda df: range(1, len(df) + 1)),
        ],
        ignore_index=True,
    ).to_csv(top_windows_csv, index=False)

    print(summary_text, flush=True)
    print(f"已保存图片: {image_path}", flush=True)
    print(f"已保存摘要: {summary_path}", flush=True)
    print(f"已保存 top windows CSV: {top_windows_csv}", flush=True)


if __name__ == "__main__":
    main()
