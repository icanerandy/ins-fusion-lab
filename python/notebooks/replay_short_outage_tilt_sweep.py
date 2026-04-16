"""短时失锁里的姿态链路 A/B sweep。

这个脚本专门回答一个很具体的问题：
1. 当前 worst case 里，问题是不是主要来自“姿态链路不够完整”
2. 如果把 static tilt / tilt leveling / xy gyro tilt propagation 逐步打开，
   5 s / 10 s 短时失锁会不会明显改善

为什么单独做这个脚本，而不是直接改主线？
因为“理论上可能有帮助”和“当前日志上真的有帮助”不是一回事。

大白话：
- 你可以怀疑 roll/pitch 没估好、acc bias 没进状态
- 但在真数据上，我们得先看“把姿态链路补强一点”到底是治病，还是添乱
- 如果连轻量姿态增强都没有收益，那就不该马上一口气上更重的完整模型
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
from ins_fusion.analysis import _configure_matplotlib_fonts, _prepare_matplotlib_cache_dir
from ins_fusion.stable_replay_config import build_stable_replay_config


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "short_outage_tilt_sweep"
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

# 当前我们重点盯住的新 worst case 起点。
TRACKED_CASES = [
    {"label": "h05_new_rank01", "horizon_s": 5.0, "start_timestamp_ms": 1759196259507},
    {"label": "h05_new_rank02", "horizon_s": 5.0, "start_timestamp_ms": 1759196270495},
    {"label": "h10_new_rank01", "horizon_s": 10.0, "start_timestamp_ms": 1759196259507},
    {"label": "h10_new_rank02", "horizon_s": 10.0, "start_timestamp_ms": 1759196270495},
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
        description="当前稳定配置基线（3D nominal + yaw-only tilt hold）",
        config_overrides={},
        filter_overrides={},
    ),
    VariantSpec(
        name="static_tilt_only",
        description="只打开静止 tilt KF 更新，验证静止 re-level 是否能改善进入 outage 前的姿态",
        config_overrides={},
        filter_overrides={
            "enable_static_tilt_update": True,
        },
    ),
    VariantSpec(
        name="tilt_leveling_only",
        description="只打开低动态 tilt leveling，验证慢速重力参考是否有收益",
        config_overrides={},
        filter_overrides={
            "enable_tilt_leveling": True,
        },
    ),
    VariantSpec(
        name="static_tilt_plus_leveling",
        description="静止 tilt + 低动态 tilt leveling 一起开，验证轻量姿态补强组合",
        config_overrides={},
        filter_overrides={
            "enable_static_tilt_update": True,
            "enable_tilt_leveling": True,
        },
    ),
    VariantSpec(
        name="xy_gyro_plus_static_tilt",
        description="打开 xy gyro tilt propagation，并保留静止 tilt 回拉，验证更完整的 tilt 传播链",
        config_overrides={},
        filter_overrides={
            "enable_static_tilt_update": True,
            "enable_xy_gyro_tilt_propagation": True,
        },
    ),
    VariantSpec(
        name="xy_gyro_plus_full_tilt_bundle",
        description="xy gyro tilt propagation + static tilt + tilt leveling，全量轻姿态链路实验",
        config_overrides={},
        filter_overrides={
            "enable_static_tilt_update": True,
            "enable_xy_gyro_tilt_propagation": True,
            "enable_tilt_leveling": True,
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
        f"[tilt-sweep] start variant={variant.name} | {variant.description}",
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
            }
            for item in results
        ]
    )
    if dataframe.empty:
        raise RuntimeError(f"variant={variant.name} 没有产出任何短时失锁结果")

    dataframe["elapsed_s"] = elapsed_s
    return dataframe


def summarize_horizons(result_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for variant_name, variant_df in result_df.groupby("variant", sort=False):
        for horizon_s in FOCUS_HORIZONS_S:
            horizon_df = variant_df[variant_df["horizon_s"] == horizon_s]
            if horizon_df.empty:
                continue

            drift = horizon_df["drift_m"]
            course_error = horizon_df["course_error_deg"].abs()
            rows.append(
                {
                    "variant": variant_name,
                    "horizon_s": horizon_s,
                    "count": int(len(horizon_df)),
                    "drift_p50_m": float(drift.quantile(0.50)),
                    "drift_p90_m": float(drift.quantile(0.90)),
                    "drift_p95_m": float(drift.quantile(0.95)),
                    "drift_max_m": float(drift.max()),
                    "course_error_p90_deg": float(course_error.quantile(0.90)),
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
    horizon_summary_df: pd.DataFrame,
    tracked_case_df: pd.DataFrame,
) -> str:
    lines = [
        "=== 短时失锁姿态链路 sweep 摘要 ===",
        f"- 日志: {GNSS_JSON_LOG}",
        f"- variant_count: {len(VARIANTS)}",
        f"- tracked_case_count: {len(TRACKED_CASES)}",
        "",
    ]

    baseline_horizon_df = horizon_summary_df[horizon_summary_df["variant"] == "baseline"]
    baseline_case_df = tracked_case_df[tracked_case_df["variant"] == "baseline"]

    for variant in VARIANTS:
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
                    (
                        f"- horizon_{int(row['horizon_s'])}s_p90_m: {row['drift_p90_m']:.3f} "
                        f"(vs baseline {row['drift_p90_m'] - baseline_p90:+.3f})"
                    ),
                    (
                        f"- horizon_{int(row['horizon_s'])}s_max_m: {row['drift_max_m']:.3f} "
                        f"(vs baseline {row['drift_max_m'] - baseline_max:+.3f})"
                    ),
                    f"- horizon_{int(row['horizon_s'])}s_course_error_p90_deg: {row['course_error_p90_deg']:.3f}",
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
        ax.set_title(f"{int(horizon_s)} s 姿态链路 sweep")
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
        ax.set_title("固定新 worst case 起点漂移对照")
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
    summary_text = build_summary_text(horizon_summary_df, tracked_case_df)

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
