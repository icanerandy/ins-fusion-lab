"""对比 dev/dev 与 dev/veh 两种 GNSS velocity 语义下的短时失锁漂移差分。

这个脚本的目标不是重新看单个窗口细节，而是先回答一个更基础的问题：
1. 哪些 outage 窗口，`dev/veh` 真的比 `dev/dev` 更差
2. 差多少
3. 哪些窗口其实差不多，甚至略有改善

使用方式：
PYTHONPATH=build_py/bindings:python MPLCONFIGDIR=$PWD/.mpl-cache MPLBACKEND=Agg \
  .venv/bin/python python/notebooks/replay_short_outage_semantics_delta.py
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
from ins_fusion.stable_replay_config import build_stable_replay_config, describe_replay_config


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")
DEVVEH_WINDOWS_CSV = (
    PROJECT_ROOT / "artifacts" / "short_outage_eval_matrix" / "dev_veh" / "short_outage_windows.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "short_outage_eval_matrix" / "devdev_vs_devveh_delta"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTAGE_HORIZONS_S = [5.0, 10.0, 20.0, 30.0]
START_STRIDE_S = 10.0
REFERENCE_MAX_HDOP = 2.0
REFERENCE_MIN_SATELLITES = 8
REFERENCE_MIN_SPEED_MPS = 5.0
REFERENCE_MAX_DELAY_S = 1.5
REFERENCE_AVERAGE_WINDOW_S = 1.0
REFERENCE_AVERAGE_MAX_FIX_COUNT = 3
TOP_K = 5


def _build_config(*, velocity_vehicle_reference: bool) -> cpp.ReplayRunnerConfig:
    config = build_stable_replay_config(enable_progress_log=False)
    config.filter.enable_yaw_mount_residual_state = True
    config.filter.enable_vehicle_reference_lever_arm_xy_state = True
    config.filter.enable_gnss_position_vehicle_reference_measurement = False
    config.filter.enable_gnss_velocity_vehicle_reference_measurement = velocity_vehicle_reference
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
    rows: list[dict[str, float | int]] = []
    for item in results:
        rows.append(
            {
                "start_timestamp_ms": item.start_timestamp_ms,
                "start_gnss_index": item.start_gnss_index,
                "horizon_s": item.horizon_s,
                "reference_timestamp_ms": item.reference_timestamp_ms,
                "reference_window_end_timestamp_ms": item.reference_window_end_timestamp_ms,
                "drift_m": item.drift_m,
                "course_error_deg": item.course_error_deg,
            }
        )
    return pd.DataFrame(rows)


def _format_top_rows(dataframe: pd.DataFrame, *, ascending: bool) -> list[str]:
    lines: list[str] = []
    ranked = dataframe.sort_values("drift_delta_m", ascending=ascending).head(TOP_K)
    for _, row in ranked.iterrows():
        lines.append(
            "- "
            f"start_ts={int(row['start_timestamp_ms'])}, "
            f"ref_ts={int(row['reference_timestamp_ms'])}, "
            f"drift_devdev={float(row['drift_m_devdev']):.3f}, "
            f"drift_devveh={float(row['drift_m_devveh']):.3f}, "
            f"delta={float(row['drift_delta_m']):.3f}, "
            f"course_devdev={float(row['course_error_deg_devdev']):.3f}, "
            f"course_devveh={float(row['course_error_deg_devveh']):.3f}"
        )
    return lines


def main() -> None:
    total_start = time.perf_counter()
    if not DEVVEH_WINDOWS_CSV.exists():
        raise FileNotFoundError(f"找不到 dev/veh 评估结果: {DEVVEH_WINDOWS_CSV}")

    devveh_df = pd.read_csv(DEVVEH_WINDOWS_CSV)
    devveh_df = devveh_df.rename(
        columns={
            "drift_m": "drift_m_devveh",
            "course_error_deg": "course_error_deg_devveh",
        }
    )

    devdev_config = _build_config(velocity_vehicle_reference=False)
    devveh_config = _build_config(velocity_vehicle_reference=True)
    print(f"[config] dev/dev: {describe_replay_config(devdev_config)}", flush=True)
    print(f"[config] dev/veh: {describe_replay_config(devveh_config)}", flush=True)

    print("[1/2] 重新评估 dev/dev 短时失锁矩阵...", flush=True)
    devdev_df = _evaluate_windows(devdev_config)
    devdev_df = devdev_df.rename(
        columns={
            "drift_m": "drift_m_devdev",
            "course_error_deg": "course_error_deg_devdev",
        }
    )

    print("[2/2] 合并 dev/dev 与 dev/veh 并输出差分摘要...", flush=True)
    merged_df = devdev_df.merge(
        devveh_df[
            [
                "start_timestamp_ms",
                "start_gnss_index",
                "horizon_s",
                "reference_timestamp_ms",
                "reference_window_end_timestamp_ms",
                "drift_m_devveh",
                "course_error_deg_devveh",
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
    merged_df["drift_delta_m"] = merged_df["drift_m_devveh"] - merged_df["drift_m_devdev"]
    merged_df["course_error_delta_deg"] = (
        merged_df["course_error_deg_devveh"] - merged_df["course_error_deg_devdev"]
    )

    merged_csv_path = OUTPUT_DIR / "short_outage_delta_windows.csv"
    merged_df.to_csv(merged_csv_path, index=False)

    summary_lines = [
        "=== dev/dev vs dev/veh 短时失锁差分摘要 ===",
        f"- devdev_config: {describe_replay_config(devdev_config)}",
        f"- devveh_config: {describe_replay_config(devveh_config)}",
        f"- case_count: {len(merged_df)}",
        f"- merged_csv_path: {merged_csv_path}",
        f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}",
    ]

    for horizon_s in OUTAGE_HORIZONS_S:
        horizon_df = merged_df[merged_df["horizon_s"] == horizon_s].copy()
        summary_lines.extend(
            [
                "",
                f"=== Horizon {int(round(horizon_s))}s ===",
                f"- drift_delta_mean_m: {float(horizon_df['drift_delta_m'].mean()):.3f}",
                f"- drift_delta_p90_m: {float(horizon_df['drift_delta_m'].quantile(0.9)):.3f}",
                f"- drift_delta_max_m: {float(horizon_df['drift_delta_m'].max()):.3f}",
                f"- drift_delta_min_m: {float(horizon_df['drift_delta_m'].min()):.3f}",
                "- top worsened by dev/veh:",
                *_format_top_rows(horizon_df, ascending=False),
                "- top improved by dev/veh:",
                *_format_top_rows(horizon_df, ascending=True),
            ]
        )

    summary_text = "\n".join(summary_lines) + "\n"
    summary_path = OUTPUT_DIR / "summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text, flush=True)


if __name__ == "__main__":
    main()
