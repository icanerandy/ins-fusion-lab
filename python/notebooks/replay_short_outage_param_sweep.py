"""短时 GNSS 中断参数扫参脚本。

这不是一个“大而全”的调参平台，而是一个很聚焦的工程工具：
1. 固定同一份日志
2. 固定同一套短时失锁评估口径
3. 只改少数几个当前最可疑的参数
4. 横向比较 5 s / 10 s 漂移，尤其盯住最差尾部窗口

为什么先做这个？
因为我们已经通过 worst case 对照图看到一个比较明确的方向：
- 最差 5 s / 10 s 窗口里，融合前向速度整体偏保守
- NHC 在高动态阶段经常被 motion gate 直接关掉
- yaw/course 有偏差，但看起来不像“航向彻底崩了”

所以这一步不是为了“调出全局最优”，而是先回答两个很务实的问题：
1. 把 NHC 的高动态门控放宽一点，最差窗口会不会先明显改善？
2. 更信任一点 wheel speed，会不会把前向速度偏保守的问题压下去？
"""

from __future__ import annotations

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
from ins_fusion.analysis import _configure_matplotlib_fonts, _prepare_matplotlib_cache_dir
from ins_fusion.stable_replay_config import build_stable_replay_config


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "short_outage_param_sweep"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTAGE_HORIZONS_S = [5.0, 10.0, 20.0, 30.0]
FOCUS_HORIZONS_S = [5.0, 10.0]
START_STRIDE_S = 10.0
REFERENCE_MAX_HDOP = 2.0
REFERENCE_MIN_SATELLITES = 8
REFERENCE_MIN_SPEED_MPS = 5.0
REFERENCE_MAX_DELAY_S = 1.5
REFERENCE_AVERAGE_WINDOW_S = 1.0
REFERENCE_AVERAGE_MAX_FIX_COUNT = 3

# 这里直接锁定我们已经确认过的两段最差起点，
# 防止扫参只改善“总体 p90”，却没有碰到真正最刺眼的尾部 case。
TRACKED_CASES = [
    {"label": "h05_rank01", "horizon_s": 5.0, "start_timestamp_ms": 1759196270495},
    {"label": "h05_rank02", "horizon_s": 5.0, "start_timestamp_ms": 1759196259507},
    {"label": "h10_rank01", "horizon_s": 10.0, "start_timestamp_ms": 1759196270495},
    {"label": "h10_rank02", "horizon_s": 10.0, "start_timestamp_ms": 1759196259507},
]


@dataclass(frozen=True)
class VariantSpec:
    name: str
    description: str
    config_overrides: dict[str, float | bool]
    filter_overrides: dict[str, float | bool]


VARIANTS = [
    VariantSpec(
        name="baseline",
        description="当前稳定配置基线",
        config_overrides={},
        filter_overrides={},
    ),
    VariantSpec(
        name="disable_nhc",
        description="完全关闭 NHC，只保留 IMU + wheel + GNSS 相关更新",
        config_overrides={
            "enable_nhc": False,
        },
        filter_overrides={},
    ),
    VariantSpec(
        name="strict_gate_hold8s",
        description="把 NHC 再收紧一点：更严格的高动态门控，且 outage 前 8 s 基本先不让它介入",
        config_overrides={},
        filter_overrides={
            "nhc_motion_gate_max_gyro_z_radps": 0.02,
            "nhc_motion_gate_max_lateral_accel_mps2": 0.2,
            "nhc_outage_initial_hold_s": 8.0,
            "nhc_outage_noise_ramp_s": 12.0,
        },
    ),
    VariantSpec(
        name="relax_gate_moderate",
        description="放宽 NHC 高动态门控到 gyro=0.05 rad/s, a_lat=0.5 m/s^2",
        config_overrides={},
        filter_overrides={
            "nhc_motion_gate_max_gyro_z_radps": 0.05,
            "nhc_motion_gate_max_lateral_accel_mps2": 0.5,
        },
    ),
    VariantSpec(
        name="relax_gate_aggressive",
        description="进一步放宽 NHC 高动态门控到 gyro=0.08 rad/s, a_lat=0.8 m/s^2",
        config_overrides={},
        filter_overrides={
            "nhc_motion_gate_max_gyro_z_radps": 0.08,
            "nhc_motion_gate_max_lateral_accel_mps2": 0.8,
        },
    ),
    VariantSpec(
        name="relax_gate_hold2s",
        description="放宽高动态门控，并把 outage 初期 hold 从 5 s 缩到 2 s",
        config_overrides={},
        filter_overrides={
            "nhc_motion_gate_max_gyro_z_radps": 0.05,
            "nhc_motion_gate_max_lateral_accel_mps2": 0.5,
            "nhc_outage_initial_hold_s": 2.0,
            "nhc_outage_noise_ramp_s": 6.0,
        },
    ),
    VariantSpec(
        name="relax_gate_hold2s_wheel_trust",
        description="在上面基础上更信任 wheel speed，wheel std 从 0.5 降到 0.2",
        config_overrides={},
        filter_overrides={
            "nhc_motion_gate_max_gyro_z_radps": 0.05,
            "nhc_motion_gate_max_lateral_accel_mps2": 0.5,
            "nhc_outage_initial_hold_s": 2.0,
            "nhc_outage_noise_ramp_s": 6.0,
            "wheel_speed_std_mps": 0.2,
        },
    ),
]


def build_evaluator_config() -> cpp.ShortOutageEvaluatorConfig:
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


def build_variant_config(variant: VariantSpec) -> cpp.ReplayRunnerConfig:
    config = build_stable_replay_config(enable_progress_log=False)
    for field_name, field_value in variant.config_overrides.items():
        setattr(config, field_name, field_value)
    for field_name, field_value in variant.filter_overrides.items():
        setattr(config.filter, field_name, field_value)
    return config


def evaluate_variant(variant: VariantSpec) -> pd.DataFrame:
    config = build_variant_config(variant)
    evaluator_config = build_evaluator_config()
    start_time = time.perf_counter()

    print(
        f"[sweep] start variant={variant.name} | {variant.description}",
        flush=True,
    )
    results = cpp.evaluate_short_outages_from_logs(
        str(WHEEL_SPEED_LOG),
        str(IMU_LOG),
        str(GNSS_JSON_LOG),
        config,
        evaluator_config,
        True,
    )
    elapsed_s = time.perf_counter() - start_time

    dataframe = pd.DataFrame(
        [
            {
                "variant": variant.name,
                "description": variant.description,
                "start_timestamp_ms": item.start_timestamp_ms,
                "horizon_s": item.horizon_s,
                "reference_timestamp_ms": item.reference_timestamp_ms,
                "reference_window_end_timestamp_ms": item.reference_window_end_timestamp_ms,
                "drift_m": item.drift_m,
                "course_error_deg": item.course_error_deg,
                "reference_fix_count": item.reference_fix_count,
                "pred_speed_mps": item.pred_speed_mps,
                "ref_speed_mps": item.ref_speed_mps,
            }
            for item in results
        ]
    )
    if dataframe.empty:
        raise RuntimeError(f"variant={variant.name} 没有产出任何短时失锁结果")

    dataframe["elapsed_s"] = elapsed_s
    print(
        f"[sweep] done variant={variant.name}, rows={len(dataframe)}, elapsed={elapsed_s:.1f} s",
        flush=True,
    )
    return dataframe


def summarize_horizons(result_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for variant_name, variant_df in result_df.groupby("variant", sort=False):
        for horizon_s in FOCUS_HORIZONS_S:
            horizon_df = variant_df[variant_df["horizon_s"] == horizon_s]
            if horizon_df.empty:
                continue

            drift = horizon_df["drift_m"]
            rows.append(
                {
                    "variant": variant_name,
                    "horizon_s": horizon_s,
                    "count": int(len(horizon_df)),
                    "drift_mean_m": float(drift.mean()),
                    "drift_p50_m": float(drift.quantile(0.50)),
                    "drift_p90_m": float(drift.quantile(0.90)),
                    "drift_p95_m": float(drift.quantile(0.95)),
                    "drift_max_m": float(drift.max()),
                }
            )
    return pd.DataFrame(rows)


def summarize_tracked_cases(result_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for variant_name, variant_df in result_df.groupby("variant", sort=False):
        for case in TRACKED_CASES:
            matched_df = variant_df[
                (variant_df["horizon_s"] == case["horizon_s"]) &
                (variant_df["start_timestamp_ms"] == case["start_timestamp_ms"])
            ]
            if matched_df.empty:
                rows.append(
                    {
                        "variant": variant_name,
                        "case_label": case["label"],
                        "horizon_s": case["horizon_s"],
                        "start_timestamp_ms": case["start_timestamp_ms"],
                        "drift_m": float("nan"),
                        "course_error_deg": float("nan"),
                    }
                )
                continue

            row = matched_df.iloc[0]
            rows.append(
                {
                    "variant": variant_name,
                    "case_label": case["label"],
                    "horizon_s": case["horizon_s"],
                    "start_timestamp_ms": case["start_timestamp_ms"],
                    "drift_m": float(row["drift_m"]),
                    "course_error_deg": float(row["course_error_deg"]),
                }
            )
    return pd.DataFrame(rows)


def build_summary_text(
    variant_specs: list[VariantSpec],
    horizon_summary_df: pd.DataFrame,
    tracked_case_df: pd.DataFrame,
) -> str:
    lines = [
        "=== 短时失锁参数扫参摘要 ===",
        f"- 日志: {GNSS_JSON_LOG}",
        f"- variant_count: {len(variant_specs)}",
        f"- tracked_case_count: {len(TRACKED_CASES)}",
        f"- start_stride_s: {START_STRIDE_S:.1f}",
        f"- reference_average_window_s: {REFERENCE_AVERAGE_WINDOW_S:.1f}",
        f"- reference_average_max_fix_count: {REFERENCE_AVERAGE_MAX_FIX_COUNT}",
        "",
    ]

    baseline_horizon_df = horizon_summary_df[horizon_summary_df["variant"] == "baseline"]
    baseline_case_df = tracked_case_df[tracked_case_df["variant"] == "baseline"]

    for variant in variant_specs:
        lines.extend(
            [
                f"=== Variant {variant.name} ===",
                f"- description: {variant.description}",
            ]
        )

        variant_horizon_df = horizon_summary_df[horizon_summary_df["variant"] == variant.name]
        for _, row in variant_horizon_df.sort_values("horizon_s").iterrows():
            baseline_row_df = baseline_horizon_df[baseline_horizon_df["horizon_s"] == row["horizon_s"]]
            baseline_p90 = (
                float(baseline_row_df.iloc[0]["drift_p90_m"])
                if not baseline_row_df.empty else float("nan")
            )
            baseline_max = (
                float(baseline_row_df.iloc[0]["drift_max_m"])
                if not baseline_row_df.empty else float("nan")
            )
            lines.extend(
                [
                    f"- horizon_{int(row['horizon_s'])}s_p50_m: {row['drift_p50_m']:.3f}",
                    (
                        f"- horizon_{int(row['horizon_s'])}s_p90_m: {row['drift_p90_m']:.3f} "
                        f"(vs baseline {row['drift_p90_m'] - baseline_p90:+.3f})"
                    ),
                    (
                        f"- horizon_{int(row['horizon_s'])}s_max_m: {row['drift_max_m']:.3f} "
                        f"(vs baseline {row['drift_max_m'] - baseline_max:+.3f})"
                    ),
                ]
            )

        variant_case_df = tracked_case_df[tracked_case_df["variant"] == variant.name]
        for _, row in variant_case_df.iterrows():
            baseline_row_df = baseline_case_df[baseline_case_df["case_label"] == row["case_label"]]
            baseline_drift = (
                float(baseline_row_df.iloc[0]["drift_m"])
                if not baseline_row_df.empty else float("nan")
            )
            lines.append(
                f"- {row['case_label']}_drift_m: {row['drift_m']:.3f} "
                f"(vs baseline {row['drift_m'] - baseline_drift:+.3f})"
            )

        lines.append("")

    return "\n".join(lines) + "\n"


def save_plot(
    horizon_summary_df: pd.DataFrame,
    tracked_case_df: pd.DataFrame,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    variant_order = [variant.name for variant in VARIANTS]
    horizon_summary_df = horizon_summary_df.copy()
    tracked_case_df = tracked_case_df.copy()
    horizon_summary_df["variant"] = pd.Categorical(
        horizon_summary_df["variant"],
        categories=variant_order,
        ordered=True,
    )
    tracked_case_df["variant"] = pd.Categorical(
        tracked_case_df["variant"],
        categories=variant_order,
        ordered=True,
    )

    figure, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)

    for ax, horizon_s in zip(axes[0], FOCUS_HORIZONS_S):
        plot_df = horizon_summary_df[horizon_summary_df["horizon_s"] == horizon_s].sort_values("variant")
        x_labels = plot_df["variant"].astype(str).tolist()
        x_pos = range(len(plot_df))
        ax.plot(x_pos, plot_df["drift_p90_m"], marker="o", label="p90")
        ax.plot(x_pos, plot_df["drift_p95_m"], marker="s", label="p95")
        ax.plot(x_pos, plot_df["drift_max_m"], marker="^", linestyle="--", label="max")
        ax.set_title(f"{int(horizon_s)} s 短时失锁漂移统计")
        ax.set_ylabel("Drift [m]")
        ax.set_xticks(list(x_pos), x_labels, rotation=20, ha="right")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    case_groups = [
        TRACKED_CASES[:2],
        TRACKED_CASES[2:],
    ]
    for ax, cases in zip(axes[1], case_groups):
        for case in cases:
            case_df = tracked_case_df[tracked_case_df["case_label"] == case["label"]].sort_values("variant")
            x_labels = case_df["variant"].astype(str).tolist()
            x_pos = range(len(case_df))
            ax.plot(
                x_pos,
                case_df["drift_m"],
                marker="o",
                label=f"{case['label']} drift",
            )
        ax.set_title("固定 worst case 起点漂移对照")
        ax.set_ylabel("Drift [m]")
        ax.set_xticks(list(x_pos), x_labels, rotation=20, ha="right")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    start_time = time.perf_counter()

    result_frames = [evaluate_variant(variant) for variant in VARIANTS]
    result_df = pd.concat(result_frames, ignore_index=True)
    horizon_summary_df = summarize_horizons(result_df)
    tracked_case_df = summarize_tracked_cases(result_df)
    summary_text = build_summary_text(VARIANTS, horizon_summary_df, tracked_case_df)

    result_csv_path = OUTPUT_DIR / "variant_results.csv"
    horizon_csv_path = OUTPUT_DIR / "horizon_summary.csv"
    case_csv_path = OUTPUT_DIR / "tracked_case_summary.csv"
    summary_path = OUTPUT_DIR / "summary.txt"
    figure_path = OUTPUT_DIR / "sweep_summary.png"

    result_df.to_csv(result_csv_path, index=False)
    horizon_summary_df.to_csv(horizon_csv_path, index=False)
    tracked_case_df.to_csv(case_csv_path, index=False)
    summary_path.write_text(summary_text, encoding="utf-8")
    save_plot(horizon_summary_df, tracked_case_df, figure_path)

    elapsed_s = time.perf_counter() - start_time
    print(summary_text, flush=True)
    print(f"已保存结果: {result_csv_path}", flush=True)
    print(f"已保存 horizon 摘要: {horizon_csv_path}", flush=True)
    print(f"已保存 tracked case 摘要: {case_csv_path}", flush=True)
    print(f"已保存总摘要: {summary_path}", flush=True)
    print(f"已保存图片: {figure_path}", flush=True)
    print(f"总耗时: {elapsed_s:.1f} s", flush=True)


if __name__ == "__main__":
    main()
