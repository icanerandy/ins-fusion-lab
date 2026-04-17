"""GNSS outage 入口 yaw pre-lock 命中窗口诊断。

目标：
1. 自动找出真实主回放里所有命中的 pre-lock 时刻
2. 对每个时刻同时回放 pre-lock 开 / 关 两个版本
3. 生成局部叠加图，直接看 pre-lock 是否真的把入口 yaw 扶正了
"""

from __future__ import annotations

import math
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

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "prelock_hit_diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.txt"
OVERVIEW_PATH = OUTPUT_DIR / "prelock_hits_overview.png"

WINDOW_PRE_S = 4.0
WINDOW_POST_S = 6.0


def _build_config(*, enable_prelock: bool) -> object:
    config = build_stable_replay_config(enable_progress_log=False)
    config.filter.enable_gnss_outage_entry_yaw_prelock = enable_prelock
    return config


def _dedup_dataframe(history) -> pd.DataFrame:
    dataframe = history_to_dataframe(
        history,
        show_progress=True,
        progress_every_rows=100_000,
    )
    return (
        dataframe
        .sort_values(["timestamp_ms", "event_index"])
        .drop_duplicates(subset=["timestamp_ms"], keep="last")
        .reset_index(drop=True)
    )


def _unwrap(series: pd.Series) -> np.ndarray:
    if series.empty:
        return np.array([], dtype=float)
    return np.unwrap(series.to_numpy(dtype=float))


def _normalize_angle(angle_rad: float) -> float:
    while angle_rad > math.pi:
        angle_rad -= 2.0 * math.pi
    while angle_rad < -math.pi:
        angle_rad += 2.0 * math.pi
    return angle_rad


def _find_last_course_row_before(window_df: pd.DataFrame, event_time_s: float) -> pd.Series | None:
    course_rows = window_df[
        (window_df["gnss_course_accepted"]) &
        (window_df["time_s"] <= event_time_s)
    ]
    if course_rows.empty:
        return None
    return course_rows.iloc[-1]


def _plot_case(
    on_df: pd.DataFrame,
    off_df: pd.DataFrame,
    *,
    event_time_s: float,
    case_title: str,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    figure.suptitle(case_title)

    axes[0, 0].plot(on_df["p_e"], on_df["p_n"], color="#1f77b4", linewidth=1.6, label="prelock ON")
    axes[0, 0].plot(off_df["p_e"], off_df["p_n"], color="#ff7f0e", linewidth=1.2, label="prelock OFF")
    accepted_gnss = on_df[on_df["gnss_pos_accepted"]]
    if not accepted_gnss.empty:
        axes[0, 0].scatter(
            accepted_gnss["gnss_pos_measured_e"],
            accepted_gnss["gnss_pos_measured_n"],
            s=14,
            c="#2ca02c",
            label="accepted GNSS",
        )
    event_rows = on_df[np.isclose(on_df["time_s"], event_time_s, atol=0.03)]
    if not event_rows.empty:
        axes[0, 0].scatter(
            event_rows.iloc[-1]["p_e"],
            event_rows.iloc[-1]["p_n"],
            s=70,
            c="#d62728",
            marker="x",
            label="prelock hit",
        )
    axes[0, 0].set_title("局部轨迹叠加")
    axes[0, 0].set_xlabel("East [m]")
    axes[0, 0].set_ylabel("North [m]")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    axes[0, 1].plot(on_df["time_s"], _unwrap(on_df["yaw_rad"]), color="#1f77b4", label="yaw ON")
    axes[0, 1].plot(off_df["time_s"], _unwrap(off_df["yaw_rad"]), color="#ff7f0e", label="yaw OFF")
    course_rows = on_df[on_df["gnss_course_accepted"]]
    if not course_rows.empty:
        axes[0, 1].scatter(
            course_rows["time_s"],
            _unwrap(course_rows["gnss_course_measured_rad"]),
            s=16,
            c="#2ca02c",
            label="GNSS course",
        )
    axes[0, 1].axvline(event_time_s, color="#d62728", linestyle="--", alpha=0.8)
    axes[0, 1].set_title("yaw / course 叠加")
    axes[0, 1].set_xlabel("Time [s]")
    axes[0, 1].set_ylabel("Angle [rad]")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best")

    axes[1, 0].plot(on_df["time_s"], on_df["forward_speed_mps"], color="#1f77b4", label="forward ON")
    axes[1, 0].plot(off_df["time_s"], off_df["forward_speed_mps"], color="#ff7f0e", label="forward OFF")
    axes[1, 0].plot(on_df["time_s"], on_df["ctx_wheel_speed_mps"], color="#2ca02c", alpha=0.8, label="wheel")
    axes[1, 0].axvline(event_time_s, color="#d62728", linestyle="--", alpha=0.8)
    axes[1, 0].set_title("前向速度叠加")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Speed [m/s]")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best")

    axes[1, 1].plot(
        on_df["time_s"],
        on_df["gnss_course_attempted"].astype(float),
        label="course attempted",
        color="#2ca02c",
    )
    axes[1, 1].plot(
        on_df["time_s"],
        on_df["gnss_course_accepted"].astype(float),
        label="course accepted",
        color="#1f77b4",
    )
    axes[1, 1].plot(
        on_df["time_s"],
        on_df["ctx_high_dynamic_turn"].astype(float),
        label="high dynamic",
        color="#9467bd",
    )
    axes[1, 1].plot(
        on_df["time_s"],
        on_df["measurement_rejected"].astype(float),
        label="measurement rejected",
        color="#d62728",
        alpha=0.8,
    )
    axes[1, 1].axvline(event_time_s, color="#d62728", linestyle="--", alpha=0.8)
    axes[1, 1].set_title("局部门控状态")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylim(-0.1, 1.2)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    total_start = time.perf_counter()
    config_on = _build_config(enable_prelock=True)
    config_off = _build_config(enable_prelock=False)

    print(f"[config_on] {describe_replay_config(config_on)}", flush=True)
    print(f"[config_off] {describe_replay_config(config_off)}", flush=True)

    print("[1/4] 回放 prelock=ON ...", flush=True)
    history_on = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config_on)
    print("[2/4] 回放 prelock=OFF ...", flush=True)
    history_off = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config_off)

    print("[3/4] 构建去重 DataFrame ...", flush=True)
    on_df = _dedup_dataframe(history_on)
    off_df = _dedup_dataframe(history_off)

    prelock_hits = on_df[on_df["note"].fillna("").str.contains("outage-entry yaw pre-lock", regex=False)].copy()
    if prelock_hits.empty:
        raise RuntimeError("当前回放里没有命中任何 outage-entry yaw pre-lock")

    print(f"[4/4] 生成 {len(prelock_hits)} 个命中窗口的局部叠加图 ...", flush=True)
    manifest_rows: list[dict[str, object]] = []

    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    overview_figure, overview_axis = plt.subplots(figsize=(10, 8), constrained_layout=True)
    overview_axis.plot(on_df["p_e"], on_df["p_n"], color="#1f77b4", linewidth=1.2, label="prelock ON")
    overview_axis.plot(off_df["p_e"], off_df["p_n"], color="#ff7f0e", linewidth=1.0, alpha=0.8, label="prelock OFF")

    for rank, row in enumerate(prelock_hits.itertuples(index=False), start=1):
        event_time_s = float(row.time_s)
        event_timestamp_ms = int(row.timestamp_ms)
        window_start_s = max(0.0, event_time_s - WINDOW_PRE_S)
        window_end_s = event_time_s + WINDOW_POST_S

        local_on = on_df[(on_df["time_s"] >= window_start_s) & (on_df["time_s"] <= window_end_s)].copy()
        local_off = off_df[(off_df["time_s"] >= window_start_s) & (off_df["time_s"] <= window_end_s)].copy()

        last_course_row = _find_last_course_row_before(local_on, event_time_s)
        course_measured_rad = float(last_course_row["gnss_course_measured_rad"]) if last_course_row is not None else float("nan")
        matched_on = local_on.iloc[(local_on["timestamp_ms"] - event_timestamp_ms).abs().argmin()]
        yaw_on_rad = float(matched_on["yaw_rad"])
        matched_off = local_off.iloc[(local_off["timestamp_ms"] - event_timestamp_ms).abs().argmin()]
        yaw_off_rad = float(matched_off["yaw_rad"])

        error_on_deg = (
            math.degrees(_normalize_angle(yaw_on_rad - course_measured_rad))
            if not math.isnan(course_measured_rad) else float("nan")
        )
        error_off_deg = (
            math.degrees(_normalize_angle(yaw_off_rad - course_measured_rad))
            if not math.isnan(course_measured_rad) else float("nan")
        )

        case_prefix = f"prelock_hit_{rank:02d}"
        image_path = OUTPUT_DIR / f"{case_prefix}.png"
        _plot_case(
            local_on,
            local_off,
            event_time_s=event_time_s,
            case_title=(
                f"{case_prefix} | ts={event_timestamp_ms} | "
                f"yaw_err_on={error_on_deg:.2f} deg | yaw_err_off={error_off_deg:.2f} deg"
            ),
            output_path=image_path,
        )

        overview_axis.scatter(
            float(row.p_e),
            float(row.p_n),
            s=40,
            c="#d62728",
            label="prelock hit" if rank == 1 else None,
        )
        overview_axis.annotate(
            f"#{rank}",
            xy=(float(row.p_e), float(row.p_n)),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
            color="#d62728",
        )

        manifest_rows.append(
            {
                "case_prefix": case_prefix,
                "timestamp_ms": event_timestamp_ms,
                "time_s": event_time_s,
                "window_start_s": window_start_s,
                "window_end_s": window_end_s,
                "yaw_on_rad": yaw_on_rad,
                "yaw_off_rad": yaw_off_rad,
                "course_measured_rad": course_measured_rad,
                "yaw_error_on_deg": error_on_deg,
                "yaw_error_off_deg": error_off_deg,
                "forward_speed_mps": float(matched_on["forward_speed_mps"]),
                "wheel_speed_mps": float(matched_on["ctx_wheel_speed_mps"]),
                "gnss_course_nis": float(matched_on["gnss_course_nis"]),
                "image_path": str(image_path),
                "note": row.note,
            }
        )

    overview_axis.set_title("pre-lock 命中点全程叠加")
    overview_axis.set_xlabel("East [m]")
    overview_axis.set_ylabel("North [m]")
    overview_axis.grid(True, alpha=0.3)
    overview_axis.axis("equal")
    overview_axis.legend(loc="best")
    overview_figure.savefig(OVERVIEW_PATH, dpi=150)
    plt.close(overview_figure)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(MANIFEST_PATH, index=False)

    summary_lines = [
        "=== GNSS outage-entry yaw pre-lock 命中诊断 ===",
        f"- prelock_hit_count: {len(manifest_df)}",
        f"- overview_path: {OVERVIEW_PATH}",
        f"- manifest_path: {MANIFEST_PATH}",
        f"- mean_abs_yaw_error_on_deg: {manifest_df['yaw_error_on_deg'].abs().mean():.3f}",
        f"- mean_abs_yaw_error_off_deg: {manifest_df['yaw_error_off_deg'].abs().mean():.3f}",
        f"- max_abs_yaw_error_on_deg: {manifest_df['yaw_error_on_deg'].abs().max():.3f}",
        f"- max_abs_yaw_error_off_deg: {manifest_df['yaw_error_off_deg'].abs().max():.3f}",
        f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}",
    ]
    summary_text = "\n".join(summary_lines) + "\n"
    SUMMARY_PATH.write_text(summary_text, encoding="utf-8")
    print(summary_text, flush=True)


if __name__ == "__main__":
    main()
