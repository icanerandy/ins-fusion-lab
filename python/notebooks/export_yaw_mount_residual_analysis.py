"""导出真实日志上的在线 yaw 小残差估计结果并画图。"""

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
        description="导出真实日志上的在线 yaw 小残差估计结果"
    )
    parser.add_argument("--wheel-log", type=Path, default=WHEEL_SPEED_LOG)
    parser.add_argument("--imu-log", type=Path, default=IMU_LOG)
    parser.add_argument("--gnss-log", type=Path, default=GNSS_JSON_LOG)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-tag", type=str, default="")
    return parser.parse_args()


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        directory_name = "yaw_mount_residual_analysis"
        if args.output_tag.strip():
            directory_name += f"_{args.output_tag.strip()}"
        output_dir = PROJECT_ROOT / "artifacts" / directory_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _build_output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "full_csv": output_dir / "yaw_mount_residual_full.csv",
        "gnss_csv": output_dir / "yaw_mount_residual_gnss_only.csv",
        "summary": output_dir / "summary.txt",
        "estimate_plot": output_dir / "yaw_mount_residual_estimate.png",
        "innovation_plot": output_dir / "yaw_mount_residual_innovation.png",
        "speed_plot": output_dir / "yaw_mount_residual_speed.png",
        "gating_plot": output_dir / "yaw_mount_residual_gating.png",
    }


def _safe_abs_quantile(series: pd.Series, quantile: float) -> float:
    if series.empty:
        return float("nan")
    return float(series.abs().quantile(quantile))


def _output_to_row(output, *, event_index: int, base_timestamp_ms: int) -> dict[str, object]:
    gnss_speed_mps = math.sqrt(
        output.debug.gnss_velocity.measured.x * output.debug.gnss_velocity.measured.x +
        output.debug.gnss_velocity.measured.y * output.debug.gnss_velocity.measured.y
    )
    return {
        "event_index": event_index,
        "timestamp_ms": output.solution.timestamp_ms,
        "time_s": (output.solution.timestamp_ms - base_timestamp_ms) * 1e-3,
        "input_kind": output.input_kind.name,
        "yaw_mount_residual_candidate": output.mode.yaw_mount_residual_candidate,
        "yaw_mount_residual_valid": output.mode.yaw_mount_residual_valid,
        "yaw_mount_residual_consecutive_hits": output.mode.yaw_mount_residual_consecutive_hits,
        "yaw_mount_residual_estimate_rad": output.mode.yaw_mount_residual_estimate_rad,
        "yaw_mount_residual_estimate_deg": math.degrees(output.mode.yaw_mount_residual_estimate_rad),
        "yaw_mount_state_rad": output.mode.yaw_mount_state_rad,
        "yaw_mount_state_deg": math.degrees(output.mode.yaw_mount_state_rad),
        "yaw_mount_state_std_rad": output.mode.yaw_mount_state_std_rad,
        "yaw_mount_state_std_deg": math.degrees(output.mode.yaw_mount_state_std_rad),
        "yaw_rad": output.solution.yaw_rad,
        "forward_speed_mps": output.solution.forward_speed_mps,
        "wheel_speed_mps": output.debug.motion_context.wheel_speed_mps,
        "gnss_speed_mps": gnss_speed_mps,
        "gnss_course_attempted": output.debug.gnss_course.attempted,
        "gnss_course_accepted": output.debug.gnss_course.accepted,
        "gnss_course_innovation_rad": output.debug.gnss_course.innovation,
        "gnss_course_nis": output.debug.gnss_course.nis,
        "ctx_yaw_rate_radps": output.debug.motion_context.yaw_rate_radps,
        "ctx_lateral_accel_mps2": output.debug.motion_context.lateral_accel_mps2,
        "ctx_high_dynamic_turn": output.debug.motion_context.high_dynamic_turn,
        "note": output.note,
    }


def _plot_estimate_overview(full_df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    axes[0].plot(
        full_df["time_s"],
        full_df["yaw_mount_residual_estimate_deg"],
        color="#1f77b4",
        linewidth=1.2,
        label="yaw residual estimate [deg]",
    )
    axes[0].plot(
        full_df["time_s"],
        full_df["yaw_mount_state_deg"],
        color="#d62728",
        linewidth=1.0,
        label="yaw mount state [deg]",
    )
    axes[0].fill_between(
        full_df["time_s"],
        full_df["yaw_mount_state_deg"] - full_df["yaw_mount_state_std_deg"],
        full_df["yaw_mount_state_deg"] + full_df["yaw_mount_state_std_deg"],
        color="#d62728",
        alpha=0.12,
        label="state ±1σ",
    )
    candidate_df = full_df[full_df["yaw_mount_residual_candidate"]]
    valid_df = full_df[full_df["yaw_mount_residual_valid"]]
    if not candidate_df.empty:
        axes[0].scatter(
            candidate_df["time_s"],
            candidate_df["yaw_mount_residual_estimate_deg"],
            s=12,
            c="#ff7f0e",
            label="candidate",
        )
    if not valid_df.empty:
        axes[0].scatter(
            valid_df["time_s"],
            valid_df["yaw_mount_residual_estimate_deg"],
            s=14,
            c="#2ca02c",
            label="valid",
        )
    axes[0].set_title("在线 yaw 小残差估计")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("Estimate [deg]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        full_df["time_s"],
        full_df["yaw_mount_residual_consecutive_hits"],
        color="#9467bd",
        label="consecutive hits",
    )
    axes[1].set_title("连续命中计数")
    axes[1].set_xlabel("Time [s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(output_path, dpi=150)


def _plot_innovation_overview(gnss_df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    axes[0].plot(
        gnss_df["time_s"],
        gnss_df["gnss_course_innovation_rad"].abs().apply(math.degrees),
        label="|course innovation| [deg]",
    )
    axes[0].set_title("GNSS course 创新")
    axes[0].set_xlabel("Time [s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        gnss_df["time_s"],
        gnss_df["gnss_course_nis"],
        label="course NIS",
    )
    axes[1].set_title("GNSS course NIS")
    axes[1].set_xlabel("Time [s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(output_path, dpi=150)


def _plot_speed_overview(full_df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)

    axes[0].plot(full_df["time_s"], full_df["forward_speed_mps"], label="fused forward speed")
    axes[0].plot(full_df["time_s"], full_df["wheel_speed_mps"], label="wheel speed", alpha=0.8)
    axes[0].plot(full_df["time_s"], full_df["gnss_speed_mps"], label="gnss speed", alpha=0.8)
    axes[0].set_title("速度对比")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("Speed [m/s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(full_df["time_s"], full_df["ctx_yaw_rate_radps"].abs(), label="|yaw rate|")
    axes[1].plot(full_df["time_s"], full_df["ctx_lateral_accel_mps2"].abs(), label="|lateral accel|")
    axes[1].set_title("估计门控相关动态量")
    axes[1].set_xlabel("Time [s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(output_path, dpi=150)


def _plot_gating_overview(full_df: pd.DataFrame, output_path: Path) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(14, 5), constrained_layout=True)
    axis.plot(
        full_df["time_s"],
        full_df["yaw_mount_residual_candidate"].astype(float),
        label="candidate",
    )
    axis.plot(
        full_df["time_s"],
        full_df["yaw_mount_residual_valid"].astype(float),
        label="valid",
    )
    axis.plot(
        full_df["time_s"],
        full_df["gnss_course_accepted"].astype(float),
        label="gnss_course_accepted",
    )
    axis.plot(
        full_df["time_s"],
        full_df["ctx_high_dynamic_turn"].astype(float),
        label="ctx_high_dynamic_turn",
    )
    axis.set_title("在线 yaw 小残差估计门控状态")
    axis.set_xlabel("Time [s]")
    axis.set_ylim(-0.1, 1.2)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best")

    figure.savefig(output_path, dpi=150)


def main() -> None:
    total_start = time.perf_counter()
    args = _parse_args()
    output_dir = _resolve_output_dir(args)
    output_paths = _build_output_paths(output_dir)

    config = build_stable_realtime_fusion_config()
    config.enable_yaw_mount_residual_estimator = True
    yaw_mount_state_enabled = config.filter.enable_yaw_mount_residual_state
    legacy_estimator_effective = (
        config.enable_yaw_mount_residual_estimator and
        (not yaw_mount_state_enabled)
    )

    print(f"[config] {describe_replay_config(config)}", flush=True)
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
    gnss_df = full_df[full_df["input_kind"] == "GNSS_POSITION"].copy()

    full_df.to_csv(output_paths["full_csv"], index=False)
    gnss_df.to_csv(output_paths["gnss_csv"], index=False)

    print("[3/3] 生成图和摘要 ...", flush=True)
    _plot_estimate_overview(full_df, output_paths["estimate_plot"])
    _plot_innovation_overview(gnss_df, output_paths["innovation_plot"])
    _plot_speed_overview(full_df, output_paths["speed_plot"])
    _plot_gating_overview(full_df, output_paths["gating_plot"])

    valid_df = full_df[full_df["yaw_mount_residual_valid"]].copy()
    candidate_df = full_df[full_df["yaw_mount_residual_candidate"]].copy()
    state_series_deg = full_df["yaw_mount_state_deg"]
    estimate_series_deg = full_df["yaw_mount_residual_estimate_deg"]

    summary_lines = [
        "=== 在线 yaw 小残差估计摘要 ===",
        f"- config: {describe_replay_config(config)}",
        f"- wheel_log: {args.wheel_log}",
        f"- imu_log: {args.imu_log}",
        f"- gnss_log: {args.gnss_log}",
        f"- output_dir: {output_dir}",
        f"- yaw_mount_state_enabled: {yaw_mount_state_enabled}",
        f"- legacy_estimator_requested: {config.enable_yaw_mount_residual_estimator}",
        f"- legacy_estimator_effective: {legacy_estimator_effective}",
        (
            "- legacy_estimator_disabled_reason: yaw_mount_state_enabled"
            if config.enable_yaw_mount_residual_estimator and not legacy_estimator_effective
            else "- legacy_estimator_disabled_reason: none"
        ),
        f"- full_row_count: {len(full_df)}",
        f"- gnss_row_count: {len(gnss_df)}",
        f"- candidate_count: {len(candidate_df)}",
        f"- valid_count: {len(valid_df)}",
        f"- estimate_mean_deg: {estimate_series_deg.mean():.3f}",
        f"- estimate_std_deg: {estimate_series_deg.std():.3f}",
        f"- estimate_abs_max_deg: {estimate_series_deg.abs().max():.3f}",
        f"- estimate_abs_p50_deg: {_safe_abs_quantile(estimate_series_deg, 0.50):.3f}",
        f"- estimate_abs_p90_deg: {_safe_abs_quantile(estimate_series_deg, 0.90):.3f}",
        f"- estimate_abs_p95_deg: {_safe_abs_quantile(estimate_series_deg, 0.95):.3f}",
        f"- state_mean_deg: {state_series_deg.mean():.3f}",
        f"- state_std_deg: {state_series_deg.std():.3f}",
        f"- state_abs_max_deg: {state_series_deg.abs().max():.3f}",
        f"- state_abs_p50_deg: {_safe_abs_quantile(state_series_deg, 0.50):.3f}",
        f"- state_abs_p90_deg: {_safe_abs_quantile(state_series_deg, 0.90):.3f}",
        f"- state_abs_p95_deg: {_safe_abs_quantile(state_series_deg, 0.95):.3f}",
        (
            f"- valid_estimate_mean_deg: {valid_df['yaw_mount_residual_estimate_deg'].mean():.3f}"
            if not valid_df.empty else "- valid_estimate_mean_deg: nan"
        ),
        (
            f"- valid_estimate_std_deg: {valid_df['yaw_mount_residual_estimate_deg'].std():.3f}"
            if not valid_df.empty else "- valid_estimate_std_deg: nan"
        ),
        f"- full_csv: {output_paths['full_csv']}",
        f"- gnss_csv: {output_paths['gnss_csv']}",
        f"- estimate_plot: {output_paths['estimate_plot']}",
        f"- innovation_plot: {output_paths['innovation_plot']}",
        f"- speed_plot: {output_paths['speed_plot']}",
        f"- gating_plot: {output_paths['gating_plot']}",
        f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}",
    ]
    summary_text = "\n".join(summary_lines) + "\n"
    output_paths["summary"].write_text(summary_text, encoding="utf-8")
    print(summary_text, flush=True)


if __name__ == "__main__":
    main()
